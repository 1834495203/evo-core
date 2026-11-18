"""Provider-independent experiment preparation and authorization use case."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict
from pathlib import Path
import re
from uuid import uuid4
from typing import Any

from .coding import coding_service
from ..runtime.contracts import Result, plain
from ..system.domain import ExperimentSpec, experiment_name
from ..system.storage.datasets import merge_data_assets, partition_code_and_data

_AUTHORIZED = ContextVar("evo_authorized_execution", default=None)


@contextmanager
def authorization_scope(authorization, spec):
    token = _AUTHORIZED.set((authorization, plain(asdict(spec))))
    try: yield
    finally: _AUTHORIZED.reset(token)


def guard_execution(host, capability, operation, arguments):
    if capability != "experiment.execution" or operation != "submit": return None
    solo = getattr(host, "solo_researcher", False)
    if not solo and not getattr(host, "require_code_review", host.policy.strict): return None
    current = _AUTHORIZED.get()
    if solo:
        if current is None:
            return Result.failure("authorization_required", "Submit workspace experiments through the core experiment service")
        wire_spec = {key: value for key, value in current[1].items() if key != "source_dir"}
        if arguments.get("spec") != wire_spec:
            return Result.failure("authorization_invalid", "Execution differs from the core-frozen specification")
        return None
    if not current or current[0] is None:
        return Result.failure("authorization_required", "Submit reviewed code through the core experiment service")
    authorization, spec = current
    wire_spec = {key: value for key, value in spec.items() if key != "source_dir"}
    sources = arguments.get("sources", {})
    hashes = {name: ref.get("id") for name, ref in sources.items()}
    if arguments.get("spec") != wire_spec or arguments.get("expected_manifest") != authorization.manifest or hashes != authorization.manifest:
        return Result.failure("authorization_invalid", "Execution differs from the core-authorized snapshot")
    return None


def _rel_posix(raw):
    return raw.strip().lstrip("/").replace("\\", "/")


class ResearchExecution:
    def __init__(self, ctx): self.ctx = ctx

    def resolve(self, reference):
        system, study_id = self.ctx.research_system, self.ctx.study_id
        resolver = getattr(system.harness, "resolve", None)
        job = resolver(reference, study_id=study_id) if callable(resolver) else system.harness.get(reference)
        if job.study_id != study_id: raise ValueError("Experiment belongs to another study")
        return job

    def submit(self,
        purpose: str,
        entrypoint: str,
        protocol: str,
        data_version: str,
        files: list[str] | None = None,
        args: list[str] | None = None,
        seed: int | None = None,
        timeout_seconds: int | None = None,
        check_entrypoint: str | None = None,
        parent_id: str | None = None,
        request_key: str = "",
        wait: bool = True,
        metrics_path: str | None = None,
        module: bool | None = None,
        code_submission_id: str = "",
        code_submission: str = "",
        check_runner: str | None = None,
        input_jobs: list[str] | None = None,
        datasets: list[str] | None = None,
        name: str | None = None,
    ):
        ctx = self.ctx
        system, study_id = ctx.research_system, ctx.study_id
        if not system.modules.has_capability("experiment.execution"):
            raise ValueError("Experiment module is disabled")

        approved_run: dict[str, Any] = {}
        approved_files: list[str] | None = None
        sub_ref = str(code_submission or code_submission_id or "").strip()
        canonical_sub_id = sub_ref
        effective_source_dir = str(ctx.workspace)
        if sub_ref and system.modules.has_capability("code.implementation"):
            coding = coding_service(system.modules, ctx.workspace)
            sub_record = coding.inspect(sub_ref)
            canonical_sub_id = str(sub_record["id"])
            submission = coding.submission(canonical_sub_id)
            approved_run = dict(submission.run)
            approved_files = list(submission.manifest)
            sub_details = sub_record.get("details") or {}
            if sub_details.get("origin") == "coder_workspace":
                effective_source_dir = str(coding.materialize_submission(canonical_sub_id))

        resolved_input_jobs: list[str] = []
        raw_inputs = approved_run.get("input_jobs") or [] if input_jobs is None else input_jobs
        for jid in raw_inputs:
            sjid = str(jid).strip()
            if sjid:
                resolved = self.resolve(sjid).id
                if resolved not in resolved_input_jobs: resolved_input_jobs.append(resolved)

        clean_entry = _rel_posix(entrypoint)
        eff_check = approved_run.get("check_entrypoint") or "" if check_entrypoint is None else check_entrypoint
        clean_check = _rel_posix(eff_check) if eff_check else ""
        clean_files: list[str] = []
        if files is not None:
            selected = files
        elif approved_files is not None:
            selected = approved_files
        else:
            selected = [p.relative_to(ctx.workspace).as_posix() for p in (ctx.workspace / "src").rglob("*.py")]

        input_ref_re = re.compile(r"^(?:results|inputs)/(exp_[a-f0-9]+)(?:/.*)?$")
        for f in selected:
            cf = _rel_posix(f)
            if not cf:
                continue
            match = input_ref_re.match(cf)
            if match:
                jid = match.group(1)
                if jid not in resolved_input_jobs:
                    resolved_input_jobs.append(jid)
                continue
            if cf not in clean_files:
                clean_files.append(cf)

        if not clean_files and files is not None:
            fallback = (
                approved_files
                if approved_files is not None
                else [p.relative_to(ctx.workspace).as_posix() for p in (ctx.workspace / "src").rglob("*.py")]
            )
            for f in fallback:
                cf = _rel_posix(f)
                if cf and cf not in clean_files:
                    clean_files.append(cf)

        extra_data_assets: list[dict[str, Any]] = []
        search_roots = (Path(ctx.workspace), Path(ctx.workspace) / "researcher", Path(effective_source_dir))
        for ds_ref in (datasets or ()):
            sref = str(ds_ref).strip()
            if sref:
                extra_data_assets.append(
                    system.datasets.resolve_or_register(sref, search_roots=search_roots, version=data_version)
                )
        merged_data_assets = merge_data_assets(approved_run.get("data_assets"), extra_data_assets)
        mounted_paths = {a["mount_path"] for a in merged_data_assets if a.get("mount_path")}
        if mounted_paths:
            clean_files = [f for f in clean_files if f not in mounted_paths]

        if not canonical_sub_id:
            src_root = Path(effective_source_dir)
            existing = [f for f in clean_files if (src_root / f).is_file()]
            if existing:
                part_code, auto_assets = partition_code_and_data(
                    src_root, existing, system.datasets, version=data_version,
                )
                if auto_assets:
                    missing = [f for f in clean_files if f not in existing]
                    clean_files = part_code + missing
                    merged_data_assets = merge_data_assets(merged_data_assets, auto_assets)

        if clean_entry and clean_entry not in clean_files:
            clean_files.append(clean_entry)
        if clean_check and clean_check not in clean_files:
            clean_files.append(clean_check)

        eff_args = approved_run.get("args", []) if args is None else args
        eff_seed = approved_run.get("seed", 0) if seed is None else seed
        eff_timeout = (
            approved_run.get("timeout_seconds", ctx.config.plugins.harness.experiment_timeout_seconds)
            if timeout_seconds is None
            else timeout_seconds
        )
        eff_parent = approved_run.get("parent_id") if parent_id is None else (parent_id or None)
        if eff_parent: eff_parent = self.resolve(eff_parent).id
        eff_metrics = approved_run.get("metrics_path", "outputs/metrics.json") if metrics_path is None else metrics_path
        eff_module = approved_run.get("module", False) if module is None else module

        study = system.store.get(study_id)
        spec = ExperimentSpec(
            purpose=purpose,
            source_dir=effective_source_dir,
            files=tuple(clean_files),
            entrypoint=clean_entry,
            protocol=protocol,
            data_version=data_version,
            args=tuple(str(a) for a in (eff_args or [])),
            seed=int(eff_seed),
            timeout_seconds=eff_timeout,
            parent_id=eff_parent,
            check_entrypoint=(clean_check or None),
            metrics_path=_rel_posix(eff_metrics),
            module=bool(eff_module),
            check_runner=check_runner or approved_run.get("check_runner", "auto"),
            input_jobs=tuple(resolved_input_jobs),
            name=experiment_name(approved_run.get("name", "") if name is None else name),
            code_submission_id=canonical_sub_id,
            data_assets=tuple(merged_data_assets),
        )
        req_key = request_key.strip() or f"req_{uuid4().hex[:10]}"
        authorization = None
        if system.modules.has_capability("code.implementation"):
            review_required = system.modules.host.policy.strict or bool(
                system.modules.options_for("code.implementation").get("require_review", False))
            if canonical_sub_id or review_required:
                authorization = coding_service(system.modules, ctx.workspace).authorize(
                    canonical_sub_id, spec, resolve_experiment=lambda ref: self.resolve(ref).id,
                    require_tests=ctx.config.plugins.sanity_gate.enabled and
                                  ctx.config.plugins.sanity_gate.enforce_test_before_sweep)
        approval = {"expected_manifest": authorization.manifest} if authorization else {}
        with authorization_scope(authorization, spec):
            job = system.harness.submit(study_id, study.plan_version, spec, req_key, **approval)
        return spec, job
