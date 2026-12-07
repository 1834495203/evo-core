"""Execution target resolution, minimal environment cards, and SSH manager lookup."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
from typing import Any

from ..config import TargetConfig, load_env_file_values, read_secret_file

_TOOLCHAIN_BINARIES = (
    "gcc",
    "g++",
    "clang",
    "cmake",
    "make",
    "ninja",
    "cargo",
    "rustc",
    "go",
    "node",
    "npm",
    "nvcc",
    "nvidia-smi",
)

_FALLBACK_MANAGERS: dict[str, Any] = {}


def _extract_config(ctx_or_cfg: Any) -> Any:
    return getattr(ctx_or_cfg, "config", ctx_or_cfg)


def coerce_target_config(raw: TargetConfig | dict[str, Any]) -> TargetConfig:
    if isinstance(raw, TargetConfig):
        return raw
    data = dict(raw)
    return TargetConfig(
        kind=str(data.get("kind", "local")),
        host=str(data.get("host", "")),
        port=int(data.get("port", 22)),
        user=str(data.get("user", "")),
        password=data.get("password"),
        password_env=data.get("password_env"),
        password_file=data.get("password_file"),
        key_path=data.get("key_path"),
        remote_root=str(data.get("remote_root", "~/.evo_remote")),
        remote_python=str(data.get("remote_python", "python3")),
        max_parallel_workers=max(1, int(data.get("max_parallel_workers", 1))),
        max_archive_bytes=max(1024, int(data.get("max_archive_bytes", 40_000_000))),
        gpu_ids=[str(g) for g in (data.get("gpu_ids") or [])],
        datasets={str(k): str(v) for k, v in (data.get("datasets") or {}).items()},
        allowed_paths=[str(p) for p in (data.get("allowed_paths") or [])],
        env={str(k): str(v) for k, v in (data.get("env") or {}).items()},
        description=str(data.get("description", "")),
    )


def configured_targets(ctx_or_cfg: Any) -> tuple[str, dict[str, TargetConfig]]:
    cfg = _extract_config(ctx_or_cfg)
    if isinstance(cfg, dict):
        raw_targets = cfg.get("targets") or {}
        default_target = str(cfg.get("default_target") or "local").strip() or "local"
    else:
        raw_targets = getattr(cfg, "targets", {}) or {}
        default_target = str(getattr(cfg, "default_target", "local") or "local").strip() or "local"
    resolved: dict[str, TargetConfig] = {}
    for name, value in raw_targets.items():
        resolved[str(name)] = coerce_target_config(value)
    return default_target, resolved


def resolve_target(ctx_or_cfg: Any, target: str | None = None) -> tuple[str, TargetConfig]:
    default_target, targets = configured_targets(ctx_or_cfg)
    name = (target or "").strip() or default_target or "local"
    if name in targets:
        return name, targets[name]
    if name == "local":
        return "local", TargetConfig(kind="local")
    available = ", ".join(sorted({"local", *targets.keys()}))
    raise ValueError(f"Unknown target '{name}'. Configured targets: {available}")


def has_ssh_targets(ctx_or_cfg: Any) -> bool:
    _, targets = configured_targets(ctx_or_cfg)
    if any(tcfg.kind == "ssh" for tcfg in targets.values()):
        return True
    cfg = _extract_config(ctx_or_cfg)
    harness = cfg.get("harness") if isinstance(cfg, dict) else getattr(cfg, "harness", None)
    executor = harness.get("executor") if isinstance(harness, dict) else getattr(harness, "executor", "local")
    return str(executor or "local") == "ssh"


def resolve_target_password(ctx_or_cfg: Any, target_name: str, tcfg: TargetConfig) -> str | None:
    if tcfg.password:
        return str(tcfg.password)
    if tcfg.password_file:
        file_secret = read_secret_file(tcfg.password_file)
        if file_secret:
            return file_secret
    host = getattr(ctx_or_cfg, "host", None)
    provider = getattr(host, "secret_provider", None)
    env_values = load_env_file_values()
    secret_key = f"EVO_TARGET_PASSWORD_{target_name.upper()}"
    for key in (tcfg.password_env, secret_key):
        if not key:
            continue
        if callable(provider):
            val = provider(key)
            if val:
                return str(val)
        env_val = os.environ.get(key) or env_values.get(key)
        if env_val:
            return env_val
    return None


def probe_local_toolchains() -> dict[str, str]:
    found: dict[str, str] = {}
    for binary in _TOOLCHAIN_BINARIES:
        path = shutil.which(binary)
        if path:
            found[binary] = path
    return found


def format_environment_summary(
    ctx_or_cfg: Any,
    local_info: dict[str, Any],
    ssh_cards: dict[str, dict[str, Any]] | None = None,
) -> str:
    pkgs = local_info.get("packages") or {}
    if pkgs:
        avail = [f"{k}=={v['version']}" if v.get("version") else k for k, v in pkgs.items() if v.get("available")]
        missing = [k for k, v in pkgs.items() if not v.get("available")]
    else:
        avail = list(local_info.get("available", ()))
        missing = list(local_info.get("missing", ()))
    exe = local_info.get("executable") or local_info.get("python_executable") or sys.executable
    lines = [
        f"Worker Python ({exe}): available=[{', '.join(avail) or 'none'}]; missing=[{', '.join(missing) or 'none'}]"
    ]

    toolchains = probe_local_toolchains()
    if toolchains:
        lines.append(f"Local toolchains: {', '.join(sorted(toolchains.keys()))}")

    default_target, targets = configured_targets(ctx_or_cfg)
    target_names = ["local", *(name for name in targets if name != "local")]
    if targets:
        lines.append("Available execution targets (minimal cards; inspect details on demand):")
        for name in target_names:
            tcfg = targets.get(name) or TargetConfig(kind="local")
            default_tag = ", default" if name == default_target else ""
            if tcfg.kind == "local":
                local_desc = f" — {tcfg.description}" if tcfg.description else ""
                lines.append(
                    f"  - {name} (kind=local{default_tag}, workers={tcfg.max_parallel_workers}): "
                    f"workspace Python & shell{local_desc}"
                )
                continue
            parts = [f"kind={tcfg.kind}{default_tag}"]
            if tcfg.host:
                endpoint = f"{tcfg.user}@{tcfg.host}:{tcfg.port}" if tcfg.user else f"{tcfg.host}:{tcfg.port}"
                parts.append(f"host={endpoint}")
            parts.append(f"remote_root={tcfg.remote_root}")
            if tcfg.remote_python:
                parts.append(f"python={tcfg.remote_python}")
            if tcfg.gpu_ids:
                parts.append(f"gpus={','.join(tcfg.gpu_ids)}")
            if tcfg.datasets:
                parts.append(f"datasets={list(tcfg.datasets.keys())}")
            parts.append(f"workers={tcfg.max_parallel_workers}")
            card = (ssh_cards or {}).get(name)
            if card:
                card_bits = []
                for field_name, label in (
                    ("os", "os"),
                    ("python", "python"),
                    ("gpus", "gpus"),
                    ("toolchains", "toolchains"),
                    ("scratch_dir", "scratch"),
                ):
                    val = card.get(field_name)
                    if val:
                        card_bits.append(f"{label}={val}")
                if card_bits:
                    parts.append("; ".join(card_bits))
            desc = f" — {tcfg.description}" if tcfg.description else ""
            lines.append(f"  - {name} ({', '.join(parts)}){desc}")
    return "\n".join(lines)


def _manager_holder_key(ctx: Any) -> tuple[Any | None, str]:
    holder = getattr(ctx, "sandbox", None) or getattr(ctx, "host", None)
    run_dir = getattr(ctx, "run_dir", None)
    workspace = getattr(ctx, "workspace", None)
    key = f"{Path(run_dir).resolve() if run_dir else ''}::{Path(workspace).resolve() if workspace else ''}"
    return holder, key


def get_ssh_manager(
    ctx: Any,
    *,
    transport_factory: Any | None = None,
    create: bool = True,
) -> Any | None:
    holder, fallback_key = _manager_holder_key(ctx)
    if holder is not None:
        existing = getattr(holder, "_evo_ssh_manager", None)
        if existing is not None:
            return existing
    else:
        existing = _FALLBACK_MANAGERS.get(fallback_key)
        if existing is not None:
            return existing

    if not create or (not has_ssh_targets(ctx) and transport_factory is None):
        return None

    from ..modules.ssh_remote import SSHRemoteManager

    _, targets = configured_targets(ctx)
    manager = SSHRemoteManager(
        targets=targets,
        password_resolver=lambda name, tcfg: resolve_target_password(ctx, name, tcfg),
        transport_factory=transport_factory,
    )
    if holder is not None:
        setattr(holder, "_evo_ssh_manager", manager)
    else:
        _FALLBACK_MANAGERS[fallback_key] = manager
    return manager


def close_ssh_manager(ctx: Any) -> None:
    holder, fallback_key = _manager_holder_key(ctx)
    manager = None
    if holder is not None:
        manager = getattr(holder, "_evo_ssh_manager", None)
        if manager is not None:
            setattr(holder, "_evo_ssh_manager", None)
    else:
        manager = _FALLBACK_MANAGERS.pop(fallback_key, None)
    if manager is not None and hasattr(manager, "close_all"):
        manager.close_all()


def live_job_tails(ctx: Any, job: Any, max_bytes: int = 1600) -> tuple[str, str]:
    """Read live stdout/stderr tail for a currently running local or SSH experiment."""
    if job is None:
        return "", ""
    is_dict = isinstance(job, dict)
    status = job.get("status") if is_dict else getattr(job, "status", "")
    if status != "running":
        return "", ""
    job_id = str(job.get("id") if is_dict else getattr(job, "id", "") or "")
    spec = (job.get("spec") if is_dict else getattr(job, "spec", {})) or {}
    if not job_id:
        return "", ""
    try:
        target_name, tcfg = resolve_target(ctx, spec.get("target"))
    except Exception:
        target_name, tcfg = "local", TargetConfig(kind="local")

    if tcfg.kind == "ssh":
        sys_obj = getattr(ctx, "research_system", None)
        harness_obj = getattr(sys_obj, "harness", None)
        mgr = getattr(harness_obj, "_ssh_manager", None) or get_ssh_manager(ctx)
        if mgr is not None and hasattr(mgr, "tail_job"):
            try:
                return mgr.tail_job(target_name, job_id, max_bytes=max_bytes)
            except Exception:
                return "", ""
        return "", ""

    def _tail_file(path: Path) -> str:
        if not path.is_file():
            return ""
        try:
            with path.open("rb") as fh:
                fh.seek(max(0, path.stat().st_size - max_bytes))
                return fh.read().decode("utf-8", errors="replace")
        except OSError:
            return ""

    sys_obj = getattr(ctx, "research_system", None)
    sys_root = getattr(sys_obj, "root", None)
    if sys_root is not None:
        base = Path(sys_root)
        for cand_base in (base / "experiments" / "executions", base / "executions"):
            cand_root = cand_base / job_id
            if cand_root.is_dir():
                return _tail_file(cand_root / "stdout.log"), _tail_file(cand_root / "stderr.log")
            if cand_base.is_dir():
                prefixed = sorted(
                    (p for p in cand_base.glob(f"{job_id}_*") if p.is_dir()),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                if prefixed:
                    return _tail_file(prefixed[0] / "stdout.log"), _tail_file(prefixed[0] / "stderr.log")
    return "", ""
