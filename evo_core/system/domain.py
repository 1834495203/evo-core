"""Shared data contracts. No model SDK, executor, UI or database imports."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import re
import unicodedata
from typing import Any


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def encode(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def experiment_name(value: str, *, allow_id: bool = False) -> str:
    """Normalize an optional human label; labels never become filesystem paths."""
    if not isinstance(value, str):
        raise ValueError("Experiment name must be a string")
    name = unicodedata.normalize("NFC", value).strip()
    if len(name) > 160 or any(unicodedata.category(c) == "Cc" for c in name):
        raise ValueError("Experiment name must be at most 160 characters without control characters")
    if not allow_id and re.fullmatch(r"exp_(?:[a-f0-9]{32}|[0-9]+)", name, flags=re.IGNORECASE):
        raise ValueError("Experiment name cannot impersonate an internal experiment ID")
    return name


def experiment_name_key(value: str) -> str:
    return experiment_name(value, allow_id=True).casefold()


@dataclass(frozen=True)
class Study:
    id: str
    task: str
    direction: str
    revision: int = 0
    plan_version: int = 1
    status: str = "running"
    phase: str = "intake"
    next_action: str = "Review literature and choose a focused question."
    acceptance: str = "pending"
    scientific_outcome: str = "unassessed"
    max_experiments: int | None = None


@dataclass(frozen=True)
class ResearchRecord:
    id: str
    study_id: str
    kind: str
    text: str
    refs: tuple[str, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=now)


@dataclass(frozen=True)
class ExperimentSpec:
    purpose: str
    source_dir: str
    files: tuple[str, ...]
    entrypoint: str
    protocol: str
    data_version: str
    args: tuple[str, ...] = ()
    seed: int = 0
    timeout_seconds: int | None = None
    parent_id: str | None = None
    check_entrypoint: str | None = None
    metrics_path: str = "outputs/metrics.json"
    module: bool = False
    check_runner: str = "auto"
    input_jobs: tuple[str, ...] = ()
    name: str = ""
    code_submission_id: str = ""
    data_assets: tuple[dict[str, Any], ...] = ()
    target: str = ""
    command: tuple[str, ...] = ()
    env_name: str = ""
    environment: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Job:
    id: str
    study_id: str
    plan_version: int
    request_key: str
    fingerprint: str
    spec: dict[str, Any]
    manifest: dict[str, str]
    status: str = "queued"
    worker_id: str | None = None
    result: dict[str, Any] | None = None
    created_at: str = field(default_factory=now)
    checks: list[dict[str, Any]] = field(default_factory=list)


def checks_passed(job: Job | dict[str, Any]) -> bool | None:
    """Return True if succeeded and all recorded checks passed, False if any failed, None if unchecked."""
    if isinstance(job, dict):
        status = job.get("status", "")
        checks = job.get("checks") or []
    else:
        status = job.status
        checks = job.checks or []
    if not checks:
        return None
    return status == "succeeded" and all(bool(c.get("passed", False)) for c in checks)


@dataclass(frozen=True)
class ExecutionResult:
    status: str
    returncode: int | None
    metrics: dict[str, Any]
    artifacts: dict[str, str]
    error: str = ""
    remote_artifacts: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AgentStep:
    """A proposed bounded action, tied to the exact snapshot used by the agent."""

    kind: str
    based_on_revision: int
    payload: dict[str, Any]


def study_from(data: dict[str, Any]) -> Study:
    return Study(**data)


def job_from(data: dict[str, Any]) -> Job:
    return Job(**data)


def document(value: Any) -> dict[str, Any]:
    return asdict(value)
