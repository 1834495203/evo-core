"""Strongly-typed immutable domain models and DTOs for EvoCore (zero untyped dicts)."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict

MetricScalar = float | int | str | bool


class _ImmutableModel(BaseModel):
    """Base class for all immutable value objects and DTOs (Java record semantics)."""

    model_config = ConfigDict(frozen=True, extra="forbid")


# ---- Domain Enumerations ----


class SandboxMode(StrEnum):
    READ_ONLY = "read_only"
    WORKSPACE_WRITE = "workspace_write"
    FULL_ACCESS = "full_access"


class NetworkMode(StrEnum):
    OFF = "off"
    ON = "on"


class StudyStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    PAUSED = "paused"
    BUDGET_EXHAUSTED = "budget_exhausted"
    FAILED = "failed"
    UNKNOWN = "unknown"


class JobState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"

    def is_terminal(self) -> bool:
        return self in {JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED}


class NoteKind(StrEnum):
    GOAL = "goal"
    HYPOTHESIS = "hypothesis"
    EXPERIMENT = "experiment"
    LITERATURE = "literature"
    OBSERVATION = "observation"
    DECISION = "decision"
    LIMITATION = "limitation"


class NoteStatus(StrEnum):
    ACTIVE = "active"
    SUPPORTED = "supported"
    REFUTED = "refuted"
    INCONCLUSIVE = "inconclusive"
    SUPERSEDED = "superseded"
    ARCHIVED = "archived"


class SteerKind(StrEnum):
    SUGGESTION = "suggestion"
    CHANGE_DIRECTION = "change_direction"
    PAUSE = "pause"
    RESUME = "resume"


class CommandStatus(StrEnum):
    PENDING = "pending"
    APPLIED = "applied"


class ReadingDepth(StrEnum):
    ABSTRACT_ONLY = "abstract_only"
    FULLTEXT_READ = "fulltext_read"


class PaperViewMode(StrEnum):
    CONTENT = "content"
    OUTLINE = "outline"
    TABLES = "tables"
    EQUATIONS = "equations"


class AskMode(StrEnum):
    DETERMINISTIC = "deterministic"
    LLM = "llm"


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


# ---- Sandbox & Execution Value Objects ----


class EnvVar(_ImmutableModel):
    name: str
    value: str


class MountSpec(_ImmutableModel):
    source: str
    target: str
    read_only: bool = True


class SandboxPolicy(_ImmutableModel):
    mode: SandboxMode = SandboxMode.WORKSPACE_WRITE
    workspace: str = "."
    mounts: tuple[MountSpec, ...] = ()
    network: NetworkMode = NetworkMode.OFF
    env: tuple[EnvVar, ...] = ()
    python_executable: str = ""


class ExecResult(_ImmutableModel):
    exit_code: int
    stdout: str
    stderr: str
    elapsed_seconds: float
    timed_out: bool = False


class JobLaunchSpec(_ImmutableModel):
    job_id: str
    name: str
    command: tuple[str, ...]
    workspace_files: tuple[str, ...] = ()
    policy: SandboxPolicy = SandboxPolicy()
    metrics_path: str = "outputs/metrics.json"
    check_command: tuple[str, ...] = ()


class JobHandle(_ImmutableModel):
    job_id: str
    backend: str
    pid: int | None = None
    run_dir: str = ""


class JobStatus(_ImmutableModel):
    job_id: str
    state: JobState
    exit_code: int | None = None
    elapsed_seconds: float = 0.0
    error: str = ""


class LogTail(_ImmutableModel):
    job_id: str
    stdout_tail: str = ""
    stderr_tail: str = ""


# ---- Core Research Entities ----


class CheckResult(_ImmutableModel):
    name: str
    passed: bool
    detail: str = ""


class CheckSuitePayload(_ImmutableModel):
    checks: tuple[CheckResult, ...] = ()


class MetricEntry(_ImmutableModel):
    name: str
    value: MetricScalar


class ArtifactEntry(_ImmutableModel):
    relative_path: str
    sha256: str


class ExperimentSpec(_ImmutableModel):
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


class ExperimentRun(_ImmutableModel):
    id: str
    study_id: str
    spec: ExperimentSpec
    status: JobState = JobState.QUEUED
    exit_code: int | None = None
    metrics: tuple[MetricEntry, ...] = ()
    checks: tuple[CheckResult, ...] = ()
    checks_passed: bool | None = None
    error: str = ""
    artifacts: tuple[ArtifactEntry, ...] = ()
    created_at: float = 0.0
    finished_at: float | None = None

    def metric_value(self, name: str) -> MetricScalar | None:
        for entry in self.metrics:
            if entry.name == name:
                return entry.value
        return None

    def artifact_sha(self, relative_path: str) -> str | None:
        for entry in self.artifacts:
            if entry.relative_path == relative_path:
                return entry.sha256
        return None


class Note(_ImmutableModel):
    id: str
    study_id: str
    kind: NoteKind
    text: str
    status: NoteStatus = NoteStatus.ACTIVE
    refs: tuple[str, ...] = ()
    version: int = 1
    created_at: float = 0.0


class Paper(_ImmutableModel):
    id: str
    study_id: str
    title: str
    url: str
    abstract: str = ""
    notes: str = ""
    reading_depth: ReadingDepth = ReadingDepth.ABSTRACT_ONLY
    content_hash: str = ""
    created_at: float = 0.0


class SteerCommand(_ImmutableModel):
    id: str
    study_id: str
    kind: SteerKind
    text: str = ""
    status: CommandStatus = CommandStatus.PENDING
    created_at: float = 0.0


class Study(_ImmutableModel):
    id: str
    task: str
    status: StudyStatus = StudyStatus.RUNNING
    plan_version: int = 1
    created_at: float = 0.0


# ---- Service & Literature Value Objects ----


class DirectoryListing(_ImmutableModel):
    path: str
    entries: tuple[str, ...]


class FileSlice(_ImmutableModel):
    path: str
    text: str
    total_chars: int
    next_offset: int | None = None


class FileWriteReceipt(_ImmutableModel):
    path: str
    bytes_written: int


class TextSearchHit(_ImmutableModel):
    path: str
    line: int
    text: str


class TextSearchResult(_ImmutableModel):
    query: str
    hits: tuple[TextSearchHit, ...] = ()


class FetchedPaper(_ImmutableModel):
    paper_key: str
    title: str
    url: str
    text: str
    reading_depth: ReadingDepth
    locator: str


class PaperReadSlice(_ImmutableModel):
    paper_id: str
    title: str
    url: str
    reading_depth: ReadingDepth
    text: str
    total_chars: int
    next_offset: int | None = None


class ShellExecReceipt(_ImmutableModel):
    purpose: str
    exit_code: int
    timed_out: bool
    elapsed_seconds: float
    stdout: str
    stderr: str


class ArtifactSlice(_ImmutableModel):
    reference: str
    text: str
    total_chars: int
    next_offset: int | None = None


class ExperimentEvidenceView(_ImmutableModel):
    experiment: ExperimentRun
    stdout_tail: str = ""
    stderr_tail: str = ""


class ToolErrorPayload(_ImmutableModel):
    error: str


# ---- LLM & Serialization Value Objects ----


class TokenUsage(_ImmutableModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0

    def add(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
        )


class SerializedToolCall(_ImmutableModel):
    id: str
    name: str
    arguments_json: str
    parse_error: str | None = None


class SerializedMessage(_ImmutableModel):
    role: MessageRole
    content: str = ""
    reasoning_content: str = ""
    tool_calls: tuple[SerializedToolCall, ...] = ()
    tool_call_id: str = ""
    name: str = ""


class ToolParameterProperty(_ImmutableModel):
    name: str
    json_type: str
    description: str = ""
    items_type: str | None = None


class ToolDeclaration(_ImmutableModel):
    name: str
    description: str
    properties: tuple[ToolParameterProperty, ...] = ()
    required: tuple[str, ...] = ()


class CompletionRequest(_ImmutableModel):
    messages: tuple[SerializedMessage, ...]
    tools: tuple[ToolDeclaration, ...] = ()
    model: str | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    thinking_override: str | None = None


class LLMResponse(_ImmutableModel):
    content: str = ""
    reasoning_content: str = ""
    tool_calls: tuple[SerializedToolCall, ...] = ()
    finish_reason: str = "stop"
    usage: TokenUsage = TokenUsage()


# ---- Runtime Checkpoints, Snapshots & Operator Reports ----


class RuntimeSummary(_ImmutableModel):
    run_id: str
    study_id: str
    status: StudyStatus
    model_calls: int
    tool_calls_total: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    elapsed_seconds: float
    workspace: str
    run_dir: str
    error: str | None = None


class StudySnapshot(_ImmutableModel):
    as_of: str
    event_cursor: int
    study: Study
    experiments: tuple[ExperimentRun, ...] = ()
    notes: tuple[Note, ...] = ()
    papers: tuple[Paper, ...] = ()
    runtime: RuntimeSummary | None = None


class PersistedRunState(_ImmutableModel):
    runtime: RuntimeSummary
    messages: tuple[SerializedMessage, ...] = ()


class RunResult(_ImmutableModel):
    run_id: str
    study_id: str
    status: StudyStatus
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


class RunHandle(_ImmutableModel):
    run_dir: str
    workspace: str
    config_path: str
    pid: int
    log_file: str
    started_at: float
    command: tuple[str, ...] = ()


class ExperimentBrief(_ImmutableModel):
    id: str
    name: str
    status: JobState
    checks_passed: bool | None = None
    stdout_tail: str = ""
    stderr_tail: str = ""


class NoteBrief(_ImmutableModel):
    id: str
    kind: NoteKind
    text: str


class RunStatusReport(_ImmutableModel):
    study_id: str
    run_id: str
    status: StudyStatus
    model_calls: int
    tool_calls_total: int
    input_tokens: int
    cached_input_tokens: int
    cache_hit_rate: float
    elapsed_seconds: float
    experiments: tuple[ExperimentBrief, ...] = ()
    recent_notes: tuple[NoteBrief, ...] = ()


class SteerReceipt(_ImmutableModel):
    study_id: str
    command_id: str
    kind: SteerKind
    text: str
    status: CommandStatus


class AskResponse(_ImmutableModel):
    study_id: str
    as_of: str
    event_cursor: int
    mode: AskMode
    answer: str


class RunListItem(_ImmutableModel):
    name: str
    run_dir: str
    run_id: str
    status: StudyStatus
    model_calls: int
    experiments_total: int
    experiments_running: int


# ---- Remote Runner Wire Protocol DTOs ----


class EncodedFile(_ImmutableModel):
    relative_path: str
    content_b64: str


class RemoteHealthResponse(_ImmutableModel):
    ok: bool
    python: str
    root: str


class RemoteSyncRequest(_ImmutableModel):
    files: tuple[EncodedFile, ...] = ()


class RemoteSyncResponse(_ImmutableModel):
    saved: tuple[str, ...] = ()


class RemoteExecRequest(_ImmutableModel):
    cmd: str
    policy: SandboxPolicy
    timeout: float


class RemoteStartJobRequest(_ImmutableModel):
    job_id: str
    spec: JobLaunchSpec
    files: tuple[EncodedFile, ...] = ()


class RemoteOutputsResponse(_ImmutableModel):
    files: tuple[EncodedFile, ...] = ()


class RemoteCancelResponse(_ImmutableModel):
    cancelled: bool


class RemoteErrorResponse(_ImmutableModel):
    error: str
