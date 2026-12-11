"""Abstract interfaces (Ports) decoupling core business logic from infrastructure."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from .events import StudyAuditEvent
from .models import (
    CompletionRequest,
    ExecResult,
    ExperimentRun,
    FetchedPaper,
    JobHandle,
    JobLaunchSpec,
    JobStatus,
    LLMResponse,
    LogTail,
    Note,
    NoteKind,
    NoteStatus,
    Paper,
    PersistedRunState,
    ReadingDepth,
    RuntimeSummary,
    SandboxPolicy,
    SteerCommand,
    SteerKind,
    Study,
    StudySnapshot,
    StudyStatus,
)


class ExecutionBackend(Protocol):
    """Unified 6-method execution boundary implemented by local, Docker, and remote HTTP runners."""

    @property
    def name(self) -> str: ...

    def exec(self, cmd: str, *, policy: SandboxPolicy, timeout: float) -> ExecResult: ...

    def start_job(self, job_id: str, spec: JobLaunchSpec) -> JobHandle: ...

    def job_status(self, job_id: str) -> JobStatus: ...

    def tail_job(self, job_id: str, *, max_bytes: int) -> LogTail: ...

    def cancel_job(self, job_id: str) -> None: ...

    def pull_outputs(self, job_id: str, dest_dir: Path) -> tuple[str, ...]: ...

    def close(self) -> None: ...


class ResearchRepository(Protocol):
    """Persistence port for studies, experiments, notes, papers, steering commands, and CAS artifacts."""

    def put_artifact(self, content: bytes | str) -> str: ...

    def get_artifact(self, sha: str) -> bytes: ...

    def create_study(self, task: str, *, study_id: str | None = None) -> Study: ...

    def get_study(self, study_id: str) -> Study: ...

    def list_studies(self) -> tuple[Study, ...]: ...

    def update_study_status(self, study_id: str, status: StudyStatus) -> None: ...

    def next_experiment_id(self, study_id: str) -> str: ...

    def save_experiment(self, run: ExperimentRun) -> ExperimentRun: ...

    def get_experiment(self, job_id: str) -> ExperimentRun: ...

    def list_experiments(self, study_id: str) -> tuple[ExperimentRun, ...]: ...

    def save_note(
        self,
        study_id: str,
        kind: NoteKind,
        text: str,
        *,
        note_id: str | None = None,
        status: NoteStatus = NoteStatus.ACTIVE,
        refs: tuple[str, ...] = (),
    ) -> Note: ...

    def list_notes(self, study_id: str, *, kind: NoteKind | None = None) -> tuple[Note, ...]: ...

    def save_paper(
        self,
        study_id: str,
        title: str,
        url: str,
        *,
        abstract: str = "",
        notes: str = "",
        reading_depth: ReadingDepth = ReadingDepth.ABSTRACT_ONLY,
        content_hash: str = "",
    ) -> Paper: ...

    def get_paper(self, study_id: str, paper_id: str) -> Paper: ...

    def list_papers(self, study_id: str) -> tuple[Paper, ...]: ...

    def add_command(self, study_id: str, kind: SteerKind, text: str = "") -> SteerCommand: ...

    def pop_pending_commands(self, study_id: str) -> tuple[SteerCommand, ...]: ...

    def append_event(self, study_id: str, event: StudyAuditEvent) -> int: ...

    def event_cursor(self, study_id: str) -> int: ...

    def snapshot(self, study_id: str, *, runtime: RuntimeSummary | None = None) -> StudySnapshot: ...


class CheckpointRepository(Protocol):
    """Persistence port for runtime checkpoints (state.json, summary.json, live_snapshot.json)."""

    def load_state(self) -> PersistedRunState | None: ...

    def load_summary(self) -> RuntimeSummary | None: ...

    def load_live_snapshot(self) -> StudySnapshot | None: ...

    def save_checkpoint(self, state: PersistedRunState, snapshot: StudySnapshot) -> None: ...


class PaperContentFetcherPort(Protocol):
    """Port for retrieving full-text or abstract paper content from arXiv, URLs, or local files."""

    def fetch(self, identifier_or_url: str, *, workspace: Path | None = None) -> FetchedPaper: ...


class LLMClient(Protocol):
    """Strongly-typed chat completion interface."""

    @property
    def api_key(self) -> str | None: ...

    def complete(self, request: CompletionRequest) -> LLMResponse: ...
