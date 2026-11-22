"""Provider-independent experiment preparation and authorization use case."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict
from pathlib import Path
import re
import time
from uuid import uuid4
from typing import Any

from ..runtime.contracts import Result, plain
from ..system.domain import ExperimentSpec, experiment_name
from ..system.storage.datasets import merge_data_assets, partition_code_and_data
from .targets import resolve_target

_AUTHORIZED = ContextVar("evo_authorized_execution", default=None)
_SKIP_EXPAND_DIRS = frozenset({
    "__pycache__",
    ".git",
    ".venv",
    "venv",
    "outputs",
    "results",
    ".evo_run",
    ".research_modules",
    ".runtime",
    ".pytest_tmp",
})


def _expand_workspace_files(workspace: Path, entries: list[str] | tuple[str, ...]) -> list[str]:
    """Expand directories and glob patterns into deterministic workspace-relative POSIX paths."""
    root = Path(workspace).resolve()
    input_ref_re = re.compile(r"^(?:results|inputs)/(exp_[a-f0-9]+)(?:/.*)?$")
    expanded: list[str] = []

    def _safe_rel(path: Path) -> str | None:
        if path.is_symlink() or not path.is_file():
            return None
        try:
            resolved = path.resolve()
            rel_path = resolved.relative_to(root)
        except ValueError:
            return None
        if any(part in _SKIP_EXPAND_DIRS for part in rel_path.parts):
            return None
        if resolved.suffix in {".pyc", ".pyo"}:
            return None
        return rel_path.as_posix()

    for raw in entries:
        cf = _rel_posix(str(raw))
        if not cf:
            continue
        if input_ref_re.match(cf):
            expanded.append(cf)
            continue
        if any(ch in cf for ch in ("*", "?", "[")):
            matches = sorted(root.glob(cf))
            added = False
            for match in matches:
                rel = _safe_rel(match)
                if rel:
                    expanded.append(rel)
                    added = True
            if not added:
                expanded.append(cf)
            continue
        candidate = root / cf
        try:
            is_dir = candidate.is_dir() and not candidate.is_symlink() and candidate.resolve().is_relative_to(root)
        except OSError:
            is_dir = False
        if is_dir:
            for item in sorted(candidate.rglob("*")):
                rel = _safe_rel(item)
                if rel:
                    expanded.append(rel)
        else:
            expanded.append(cf)
    return list(dict.fromkeys(expanded))


@contextmanager
def authorization_scope(authorization, spec):
    token = _AUTHORIZED.set((authorization, plain(asdict(spec))))
    try: yield
    finally: _AUTHORIZED.reset(token)


def guard_execution(host, capability, operation, arguments):
    if capability != "experiment.execution" or operation != "submit":
        return None
    current = _AUTHORIZED.get()
    if current is None:
        return Result.failure("authorization_required", "Submit workspace experiments through the core experiment service")
    wire_spec = {key: value for key, value in current[1].items() if key != "source_dir"}
    if arguments.get("spec") != wire_spec:
        return Result.failure("authorization_invalid", "Execution differs from the core-frozen specification")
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
        entrypoint: str = "",
        protocol: str = "",
        data_version: str = "",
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
        check_runner: str | None = None,
        input_jobs: list[str] | None = None,
        datasets: list[str] | None = None,
        name: str | None = None,
        target: str | None = None,
        command: list[str] | tuple[str, ...] | None = None,
        env_name: str | None = None,
    ):
        ctx = self.ctx
        system, study_id = ctx.research_system, ctx.study_id
        if not system.modules.has_capability("experiment.execution"):
            raise ValueError("Experiment module is disabled")

        resolved_target, tcfg = resolve_target(ctx, target)
        clean_cmd = tuple(str(c) for c in (command or ()) if str(c))

        resolved_input_jobs: list[str] = []
        for jid in (input_jobs or ()):
            sjid = str(jid).strip()
            if sjid:
                resolved = self.resolve(sjid).id
                if resolved not in resolved_input_jobs:
                    resolved_input_jobs.append(resolved)

        clean_entry = _rel_posix(entrypoint)
        clean_check = _rel_posix(check_entrypoint) if check_entrypoint else ""
        clean_files: list[str] = []
        if files is not None:
            selected = _expand_workspace_files(Path(ctx.workspace), files)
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

        if not clean_files and files is not None and not clean_entry:
            fallback = [p.relative_to(ctx.workspace).as_posix() for p in (ctx.workspace / "src").rglob("*.py")]
            for f in fallback:
                cf = _rel_posix(f)
                if cf and cf not in clean_files:
                    clean_files.append(cf)

        extra_data_assets: list[dict[str, Any]] = []
        search_roots = (Path(ctx.workspace),)
        for ds_ref in (datasets or ()):
            sref = str(ds_ref).strip()
            if sref:
                extra_data_assets.append(
                    system.datasets.resolve_or_register(sref, search_roots=search_roots, version=data_version)
                )
        merged_data_assets = merge_data_assets((), extra_data_assets)
        for asset in merged_data_assets:
            if asset.get("location") == "remote":
                ds_target = str(asset.get("target") or "").strip()
                if ds_target != resolved_target:
                    raise ValueError(
                        f"Dataset '{asset.get('name') or asset.get('id')}' resides on remote target '{ds_target}' "
                        f"and cannot be used on target '{resolved_target}'"
                    )
        mounted_paths = {a["mount_path"] for a in merged_data_assets if a.get("mount_path")}
        if mounted_paths:
            clean_files = [f for f in clean_files if f not in mounted_paths]

        src_root = Path(ctx.workspace)
        existing = [f for f in clean_files if (src_root / f).is_file()]
        if existing:
            part_code, auto_assets = partition_code_and_data(
                src_root, existing, system.datasets, version=data_version,
            )
            if auto_assets:
                missing = [f for f in clean_files if f not in existing]
                clean_files = part_code + missing
                merged_data_assets = merge_data_assets(merged_data_assets, auto_assets)

        if clean_cmd and not clean_entry:
            if not clean_files:
                raise ValueError("Command experiments require entrypoint or at least one file in files")
            clean_entry = clean_files[0]

        if clean_entry and clean_entry not in clean_files:
            clean_files.append(clean_entry)
        if clean_check and clean_check not in clean_files:
            clean_files.append(clean_check)

        eff_args = [] if args is None else args
        eff_seed = 0 if seed is None else seed
        eff_timeout = None
        eff_parent = parent_id or None
        if eff_parent:
            eff_parent = self.resolve(eff_parent).id
        eff_metrics = "outputs/metrics.json" if metrics_path is None else metrics_path
        eff_module = False if module is None else module

        study = system.store.get(study_id)
        env_store = getattr(system, "environments", None)
        env_spec = env_store.resolve(env_name, target=resolved_target) if env_store is not None else None
        if env_spec is not None and tcfg.kind == "local":
            from ..system.storage.environments import resolve_env_paths

            env_spec = resolve_env_paths(env_spec, str(ctx.workspace), posix=False)
        spec = ExperimentSpec(
            purpose=purpose,
            source_dir=str(ctx.workspace),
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
            check_runner=check_runner or "auto",
            input_jobs=tuple(resolved_input_jobs),
            name=experiment_name("" if name is None else name),
            data_assets=tuple(merged_data_assets),
            target=resolved_target,
            command=clean_cmd,
            env_name=(env_spec["name"] if env_spec else ""),
            environment=(dict(env_spec) if env_spec else {}),
        )
        req_key = request_key.strip() or f"req_{uuid4().hex[:10]}"
        with authorization_scope(None, spec):
            job = system.harness.submit(study_id, study.plan_version, spec, req_key)
        return spec, job
