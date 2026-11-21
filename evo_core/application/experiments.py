"""Adapt a serializable experiment capability to the application's query model.

The provider owns execution. This gateway only projects facts and copies artifacts;
it never assumes a remote provider has Python worker/pool objects.
"""
from dataclasses import asdict
from pathlib import Path
import base64
import time

from ..system.domain import Job


class ProviderPool:
    """Compatibility lifecycle for provider-owned scheduling; never launches work."""
    def __init__(self, gateway): self.gateway = gateway
    def submit_async(self, study_id=None): return ProviderFuture(self.gateway, study_id)
    def wait_all(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.gateway.pending() and (deadline is None or time.monotonic() < deadline): time.sleep(.05)
        return []
    def shutdown(self): pass  # Provider close owns its scheduler, if any.


class ProviderFuture:
    def __init__(self, gateway, study_id): self.gateway, self.study_id = gateway, study_id
    def done(self): return not self.gateway.pending(self.study_id)
    def result(self): return None


class ExperimentGateway:
    def __init__(self, registry, store, artifacts):
        self.registry, self.store, self.artifacts = registry, store, artifacts
        self.provider = registry.service("experiment.execution")
        self._studies = set()
        self.execution = {}

    def _project(self, data):
        from .contracts import JOB
        from ..runtime.contracts import validate_payload
        validate_payload(JOB, data)
        job = Job(**data)
        self._studies.add(job.study_id)
        self.store.project_job(job, self.registry.provider("experiment.execution"))
        job = self.store.get_job(job.id)
        digests = list(((job.result or {}).get("artifacts") or {}).values())
        for check in (job.checks or ()):
            digests.extend((check.get("artifacts") or {}).values())
            digests.extend((check.get("source_manifest") or {}).values())
        for key in dict.fromkeys(k for k in digests if k):
            try:
                self.artifacts.read(key)
            except FileNotFoundError:
                value = self.provider.read_artifact(digest=key)
                content = base64.b64decode(value["content"], validate=True)
                if self.artifacts.put(content) != key:
                    raise ValueError("Experiment artifact hash mismatch")
        return job

    def submit(self, study_id, plan_version, spec, request_key, **kwargs):
        study = self.store.get(study_id)
        if study.plan_version != plan_version or study.status != "running":
            raise ValueError("Study is paused or experiment uses an obsolete plan")
        expected_revision = kwargs.get("expected_revision")
        if expected_revision is not None and expected_revision != study.revision:
            raise ValueError("Stale experiment proposal")
        snapshot = self.artifacts.freeze(Path(spec.source_dir), tuple(spec.files))
        expected = kwargs.get("expected_manifest")
        if expected is not None and snapshot != expected:
            raise ValueError("Source changed while freezing the approved submission")
        sources = {name: asdict(self.registry.host.artifacts.put(self.artifacts.read(key))) for name, key in snapshot.items()}
        wire_spec = asdict(spec)
        wire_spec.pop("source_dir")
        from ..system.domain import digest, encode
        fingerprint = digest(encode({"plan_version": plan_version, "spec": wire_spec, "manifest": snapshot}).encode())
        previous = self.store.reserve_execution(study_id, plan_version, request_key, fingerprint,
                                                self.registry.provider("experiment.execution"), name=spec.name)
        if previous: return self.get(previous)
        return self._project(self.provider.submit(study=asdict(study), spec=wire_spec, sources=sources, request_key=request_key,
            expected_manifest=expected, execution=self.execution))

    def get(self, job_id): return self._project(self.provider.get(job_id=job_id))

    def resolve(self, reference, *, study_id=None):
        if self.registry.supports("experiment.execution", "resolve"):
            return self._project(self.provider.resolve(reference=reference, study_id=study_id))
        if study_id is not None: self.list_jobs(study_id)
        return self.get(self.store.resolve_job(reference, study_id=study_id).id)

    def list_jobs(self, study_id):
        return [asdict(self._project(row)) for row in self.provider.list_jobs(study_id=study_id)]

    def pending(self, study_id=None):
        return any(row["status"] in {"queued", "running"} or (row["status"] == "succeeded"
                   and row["spec"].get("check_entrypoint") and not row.get("checks"))
                   for sid in ([study_id] if study_id else tuple(self._studies)) for row in self.list_jobs(sid))

    def verify(self, job_id, check_entrypoint, **kwargs):
        from ..system.storage.artifacts import relative_path
        root = kwargs.pop("source_dir", None)
        names = list(kwargs.pop("files", ()))
        if check_entrypoint not in names: names.append(check_entrypoint)
        sources = {}
        if root is not None:
            root = Path(root).resolve()
            existing = []
            for name in names:
                path = root / relative_path(name)
                if path.is_file(): existing.append(name)
            if existing:
                manifest = self.artifacts.freeze(root, tuple(existing))
                sources = {name: asdict(self.registry.host.artifacts.put(self.artifacts.read(key))) for name, key in manifest.items()}
        return self._project(self.provider.verify(job_id=job_id, check_entrypoint=check_entrypoint, sources=sources, **kwargs))

    def environment_info(self, *, python_executable=None):
        if not self.registry.supports("experiment.execution", "environment_info"):
            return {"backend": self.registry.provider("experiment.execution"), "packages": {}}
        return self.provider.environment_info(python_executable=python_executable)

    def control(self, study_id):
        """Propagate authoritative pause/direction state without exposing a store."""
        result = self.registry.invoke("experiment.execution", "control",
                                      {"study": asdict(self.store.get(study_id)), "execution": self.execution}, actor="host")
        if result.error: raise RuntimeError(result.error.message)
        for row in result.data: self._project(row)

    def worker_pool(self, max_workers=2, *, executor="local", python_executable=None, max_archive_bytes=None):
        self.execution = {
            "max_workers": max_workers,
            "executor": executor,
            "python_executable": python_executable,
        }
        if max_archive_bytes is not None:
            self.execution["max_archive_bytes"] = int(max_archive_bytes)
        return ProviderPool(self)
