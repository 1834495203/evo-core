"""Direct, strongly-typed service container replacing the microkernel module registry.

Wires the five core local services (literature, notebook, experiments, context, tracing)
with explicit Python types and zero JSON-Schema-over-RPC indirection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ..application.targets import resolve_target_password
from ..config import CoreConfig, TargetConfig
from .local import (
    LocalContexts,
    LocalExperiments,
    LocalLiterature,
    SQLiteDocuments,
    context_factory,
    experiments_factory,
    literature_factory,
    notebook_factory,
    tracing_factory,
)

CAPABILITY_TO_SLOT: dict[str, str] = {
    "literature.library": "literature",
    "notes.store": "notebook",
    "experiment.execution": "experiments",
    "conversation.context": "context",
    "observability.trace": "tracing",
}

SLOT_TO_CAPABILITY: dict[str, str] = {v: k for k, v in CAPABILITY_TO_SLOT.items()}


def call_supported(fn: Any, /, **kwargs: Any) -> Any:
    """Invoke *fn* passing only keyword arguments accepted by its signature."""
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(**kwargs)
    return fn(**{k: v for k, v in kwargs.items() if k in params})


def ledger_refs(system: Any, study_id: str, refs: Any) -> list[str]:
    """Normalize mixed string/dict references into plain ledger IDs."""
    out: list[str] = []
    for ref in refs or ():
        if isinstance(ref, str) and ref.strip():
            out.append(ref.strip())
        elif isinstance(ref, dict) and ref.get("id"):
            out.append(str(ref["id"]).strip())
    return out


def configure_host(host: Any, config: CoreConfig) -> None:
    """Attach config defaults and secret resolution onto the runtime host."""
    targets_meta: dict[str, dict[str, Any]] = {}
    for tname, tcfg in (getattr(config, "targets", {}) or {}).items():
        targets_meta[str(tname)] = {
            "kind": tcfg.kind,
            "host": tcfg.host,
            "port": tcfg.port,
            "user": tcfg.user,
            "password": tcfg.password,
            "password_env": tcfg.password_env,
            "password_file": tcfg.password_file,
            "key_path": tcfg.key_path,
            "remote_root": tcfg.remote_root,
            "remote_python": tcfg.remote_python,
            "max_parallel_workers": tcfg.max_parallel_workers,
            "max_archive_bytes": tcfg.max_archive_bytes,
            "gpu_ids": list(tcfg.gpu_ids),
            "datasets": dict(tcfg.datasets),
            "allowed_paths": list(tcfg.allowed_paths),
            "env": dict(tcfg.env),
            "description": tcfg.description,
        }
    host.provider_defaults = {
        "default_target": getattr(config, "default_target", "local"),
        "targets": targets_meta,
        "max_archive_bytes": getattr(config.plugins.harness, "max_archive_bytes", 40_000_000),
        "mlflow_tracking_uri": getattr(config.plugins.harness, "mlflow_tracking_uri", None),
    }

    def _secret_provider(key: str) -> str | None:
        for tname, tcfg in (getattr(config, "targets", {}) or {}).items():
            if key in {tcfg.password_env, f"EVO_TARGET_PASSWORD_{str(tname).upper()}"}:
                return resolve_target_password(config, str(tname), tcfg)
        return None

    host.secret_provider = _secret_provider


@dataclass
class ServiceRegistry:
    """Typed container for the active research services (no dynamic RPC layer)."""

    root: Path
    host: Any = None
    literature: LocalLiterature | None = None
    notebook: SQLiteDocuments | None = None
    experiments: LocalExperiments | None = None
    context: LocalContexts | None = None
    tracing: Any = None
    _slots: dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        for slot in ("literature", "notebook", "experiments", "context", "tracing"):
            svc = getattr(self, slot, None)
            if svc is not None:
                self._slots[slot] = svc

    def has(self, slot: str) -> bool:
        return slot in self._slots

    def get(self, slot: str) -> Any:
        if slot not in self._slots:
            raise KeyError(f"Service '{slot}' is not enabled")
        return self._slots[slot]

    def has_capability(self, capability: str) -> bool:
        slot = CAPABILITY_TO_SLOT.get(capability)
        return bool(slot and slot in self._slots)

    def is_native_capability(self, capability: str) -> bool:
        return False

    def supports(self, capability: str, operation: str) -> bool:
        if not self.has_capability(capability):
            return False
        return hasattr(self.service(capability), operation)

    def provider(self, capability: str) -> str:
        slot = CAPABILITY_TO_SLOT.get(capability, capability)
        return f"local.{slot}"

    def service(self, capability: str, *, actor: str = "main") -> Any:
        slot = CAPABILITY_TO_SLOT.get(capability)
        if not slot or slot not in self._slots:
            raise KeyError(f"Capability '{capability}' is not enabled")
        return self._slots[slot]

    def describe(self) -> dict[str, Any]:
        return {
            slot: {
                "capability": SLOT_TO_CAPABILITY.get(slot, slot),
                "provider": f"local.{slot}",
                "type": type(svc).__name__,
            }
            for slot, svc in self._slots.items()
        }

    def system_prompt_sections(self, state: Any = None, ctx: Any = None) -> list[str]:
        sections: list[str] = []
        if self.notebook is not None and hasattr(self.notebook, "index"):
            try:
                index = self.notebook.index(limit=15)
                if index:
                    sections.append("# Project memory index\n" + json.dumps(index, ensure_ascii=False))
            except Exception:
                pass
        return sections

    def before_model_call(self, state: Any, messages: list[dict], ctx: Any) -> list[dict]:
        return messages

    def before_tool_call(self, state: Any, tool_name: str, arguments: dict, ctx: Any) -> None:
        return None

    def after_tool_call(self, state: Any, tool_name: str, arguments: dict, result: Any, ctx: Any) -> None:
        return None

    def after_agent_finish(self, state: Any, final_text: str, ctx: Any) -> list[Any]:
        return []

    def close(self) -> None:
        for svc in self._slots.values():
            close_fn = getattr(svc, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass


def build_modules(
    root: str | Path,
    services: Any = None,
    specs: dict[str, Any] | None = None,
    *,
    host: Any = None,
    **kwargs: Any,
) -> ServiceRegistry:
    """Build the strongly-typed ServiceRegistry directly from local implementations."""
    mod_root = Path(root).resolve()
    mod_root.mkdir(parents=True, exist_ok=True)
    ctx = SimpleNamespace(root=mod_root, services=services, host=host)
    reg = ServiceRegistry(root=mod_root, host=host)

    raw_specs = specs if specs else {
        "literature": {"enabled": True},
        "notebook": {"enabled": True},
        "experiments": {"enabled": True},
        "context": {"enabled": True},
        "tracing": {"enabled": True},
    }

    def _enabled(slot: str) -> tuple[bool, dict[str, Any]]:
        val = raw_specs.get(slot)
        if val is None:
            return False, {}
        if isinstance(val, bool):
            return val, {}
        if isinstance(val, dict):
            return bool(val.get("enabled", True)), dict(val)
        return True, {}

    factories = {
        "literature": literature_factory,
        "notebook": notebook_factory,
        "experiments": experiments_factory,
        "context": context_factory,
        "tracing": tracing_factory,
    }
    for slot, factory in factories.items():
        ok, opts = _enabled(slot)
        if not ok:
            continue
        instance = factory(ctx, reg, opts)
        setattr(reg, slot, instance)
        reg._slots[slot] = instance
    return reg
