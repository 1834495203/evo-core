"""Strongly-typed domain models for EvoCore (pure dataclasses, zero I/O)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

SandboxMode = Literal["read_only", "workspace_write", "full_access"]
NetworkMode = Literal["off", "on"]
NoteKind = Literal["goal", "hypothesis", "experiment", "literature", "observation", "decision", "limitation"]
SteerKind = Literal["suggestion", "change_direction", "pause", "resume"]
JobState = Literal["queued", "running", "succeeded", "failed", "cancelled"]


@dataclass(frozen=True)
class MountSpec:
    """Host-to-sandbox directory or file mount."""

    source: str
    target: str
    read_only: bool = True


@dataclass(frozen=True)
class SandboxPolicy:
    """Codex-inspired declarative sandbox policy."""

    mode: SandboxMode = "workspace_write"
    workspace: str = "."
    mounts: tuple[MountSpec, ...] = ()
    network: NetworkMode = "off"
    env: dict[str, str] = field(default_factory=dict)
    python_executable: str = ""


@dataclass(frozen=True)
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    elapsed_seconds: float
    timed_out: bool = False


@dataclass(frozen=True)
class JobLaunchSpec:
    job_id: str
    name: str
    command: list[str]
    workspace_files: tuple[str, ...] = ()
    policy: SandboxPolicy = field(default_factory=SandboxPolicy)
    metrics_path: str = "outputs/metrics.json"
    check_command: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class JobHandle:
    job_id: str
    backend: str
    pid: int | None = None
    run_dir: str = ""


@dataclass(frozen=True)
class JobStatus:
    job_id: str
    state: JobState
    exit_code: int | None = None
    elapsed_seconds: float = 0.0
    error: str = ""


@dataclass(frozen=True)
class LogTail:
    job_id: str
    stdout_tail: str = ""
    stderr_tail: str = ""


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    purpose: str
    comparison: str
    metrics: tuple[str, ...]
    entrypoint: str = ""
    command: str = ""
    files: tuple[str, ...] = ()
    check_entrypoint: str = ""
    metrics_path: str = "outputs/metrics.json"
    parent_id: str | None = None
    backend: str = "local"


@dataclass
class ExperimentRun:
    id: str
    study_id: str
    spec: ExperimentSpec
    status: JobState = "queued"
    exit_code: int | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    checks: list[CheckResult] = field(default_factory=list)
    checks_passed: bool | None = None
    error: str = ""
    artifacts: dict[str, str] = field(default_factory=dict)
    created_at: float = 0.0
    finished_at: float | None = None


@dataclass(frozen=True)
class Note:
    id: str
    study_id: str
    kind: str
    text: str
    status: str = "active"
    refs: tuple[str, ...] = ()
    version: int = 1
    created_at: float = 0.0


@dataclass(frozen=True)
class Paper:
    id: str
    study_id: str
    title: str
    url: str
    abstract: str = ""
    notes: str = ""
    reading_depth: str = "abstract_only"
    content_hash: str = ""
    created_at: float = 0.0


@dataclass(frozen=True)
class SteerCommand:
    id: str
    study_id: str
    kind: SteerKind
    text: str = ""
    status: str = "pending"
    created_at: float = 0.0


@dataclass(frozen=True)
class Study:
    id: str
    task: str
    status: str = "running"
    plan_version: int = 1
    created_at: float = 0.0


@dataclass(frozen=True)
class ToolDef:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True)
class RunResult:
    run_id: str
    study_id: str
    status: str
    final_answer: str
    model_calls: int
    tool_calls_total: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    elapsed_seconds: float
    workspace: str
    run_dir: str
    error: str | None = None
