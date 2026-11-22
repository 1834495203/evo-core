"""Durable development harness: freeze now, execute later in a separate worker."""

from __future__ import annotations

from pathlib import Path
from dataclasses import replace

from ..domain import ExperimentSpec, Job, checks_passed, digest, document, encode, experiment_name
from ..storage.artifacts import ArtifactStore, relative_path
from ..storage.sqlite import SqliteResearchStore


class LocalExperimentHarness:
    def __init__(self, store: SqliteResearchStore, artifacts: ArtifactStore):
        self.store, self.artifacts = store, artifacts

    def submit(self, study_id: str, plan_version: int, spec: ExperimentSpec,
               request_key: str, *, expected_revision: int | None = None,
               expected_manifest: dict | None = None) -> Job:
        if not all(s.strip() for s in (spec.purpose, spec.protocol, spec.data_version, request_key)):
            raise ValueError("Purpose, protocol, data version and request key are required")
        if spec.timeout_seconds is not None and (type(spec.timeout_seconds) is not int or spec.timeout_seconds < 1):
            raise ValueError("Executor timeout must be positive or null for no time limit")
        cmd = tuple(str(c) for c in (spec.command or ()) if str(c))
        clean_target = str(spec.target or "").strip()
        if not spec.files:
            raise ValueError("At least one source file must be frozen in files")
        metric_path = relative_path(spec.metrics_path)
        if len(metric_path.parts) < 2 or metric_path.parts[0] not in {"outputs", "results"} or metric_path.suffix != ".json":
            raise ValueError("metrics_path must be a JSON file under outputs/ or results/")
        if any(name.startswith("results/") for name in spec.files):
            raise ValueError("Prior results cannot be included in source snapshots")
        if cmd:
            entry_val = spec.entrypoint.strip() if spec.entrypoint else spec.files[0]
            relative_path(entry_val)
            if entry_val not in spec.files:
                raise ValueError("The command entrypoint must be one of the frozen source files")
        else:
            entry_val = spec.entrypoint
            relative_path(entry_val)
            if not entry_val.endswith(".py") or entry_val not in spec.files:
                raise ValueError("The Python entrypoint must be one of the frozen source files")
        if spec.check_entrypoint:
            from .validation import check_runner
            check_runner(spec.check_entrypoint, spec.check_runner)
            relative_path(spec.check_entrypoint)
            if not spec.check_entrypoint.endswith(".py") or spec.check_entrypoint not in spec.files:
                raise ValueError("The check_entrypoint must be a .py file included in frozen files")
        if any(name.startswith("outputs/") or name in {"stdout.log", "stderr.log"} for name in spec.files):
            raise ValueError("Source snapshots cannot include prior experiment outputs")
        if any(not isinstance(arg, str) for arg in spec.args):
            raise ValueError("Experiment arguments must be strings")
        input_ids = []
        for input_id in spec.input_jobs:
            if not isinstance(input_id, str) or not input_id.strip():
                raise ValueError("input_jobs entries must be non-empty job IDs")
            try:
                src_job = self.store.resolve_job(input_id, study_id=study_id)
            except KeyError as exc:
                raise ValueError(f"Unknown input job: {input_id}") from exc
            if src_job.study_id != study_id:
                raise ValueError(f"Input job {input_id} belongs to another study")
            if src_job.status != "succeeded":
                raise ValueError(f"Input job {input_id} has not succeeded (status={src_job.status})")
            if checks_passed(src_job) is False:
                raise ValueError(f"Input job {input_id} failed verification checks and cannot be used as input")
            if src_job.id not in input_ids:
                input_ids.append(src_job.id)
        parent = self.store.resolve_job(spec.parent_id, study_id=study_id).id if spec.parent_id else None
        assets = tuple(dict(a) for a in (spec.data_assets or ()))
        spec = replace(
            spec,
            name=experiment_name(spec.name),
            entrypoint=entry_val,
            input_jobs=tuple(input_ids),
            parent_id=parent,
            data_assets=assets,
            target=clean_target,
            command=cmd,
            env_name=str(spec.env_name or "").strip(),
            environment=dict(spec.environment or {}),
        )
        manifest = self.artifacts.freeze(Path(spec.source_dir), spec.files)
        if expected_manifest is not None and manifest != expected_manifest:
            raise ValueError("Source changed while freezing the approved submission")
        frozen_spec = document(spec)
        frozen_spec.pop("source_dir")
        fingerprint = digest(encode({"plan_version": plan_version, "spec": frozen_spec,
                                     "manifest": manifest}).encode())
        job = Job(self.store.next_id("exp", sep="_"), study_id, plan_version, request_key, fingerprint, frozen_spec, manifest)
        return self.store.enqueue(job, expected_revision=expected_revision)

    def get(self, job_id: str) -> Job:
        return self.resolve(job_id)

    def resolve(self, reference: str, *, study_id: str | None = None) -> Job:
        return self.store.resolve_job(reference, study_id=study_id)
