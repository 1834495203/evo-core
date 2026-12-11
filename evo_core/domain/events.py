"""Strongly-typed domain audit events and kernel lifecycle events (zero untyped dicts)."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, ConfigDict

from .models import JobState, NoteKind, RunResult, SteerKind, StudyStatus, TokenUsage


class _ImmutableEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# ---- Persistent Study Ledger Audit Events ----


class StudyAuditEvent(_ImmutableEvent):
    event_kind: str


class StudyCreatedAudit(StudyAuditEvent):
    event_kind: str = "study.created"
    task_preview: str


class StudyStatusAudit(StudyAuditEvent):
    event_kind: str = "study.status"
    status: StudyStatus


class ExperimentStartedAudit(StudyAuditEvent):
    event_kind: str = "experiment.started"
    job_id: str
    name: str


class ExperimentFinishedAudit(StudyAuditEvent):
    event_kind: str = "experiment.finished"
    job_id: str
    status: JobState
    checks_passed: bool | None = None


class NoteSavedAudit(StudyAuditEvent):
    event_kind: str = "note.saved"
    note_id: str
    kind: NoteKind
    version: int


class CommandQueuedAudit(StudyAuditEvent):
    event_kind: str = "command.queued"
    command_id: str
    kind: SteerKind


# ---- Kernel Runtime Lifecycle Events ----


class RunStartedEvent(_ImmutableEvent):
    run_id: str
    study_id: str
    model: str
    backend: str
    timestamp: float


class ModelTurnCompletedEvent(_ImmutableEvent):
    call_index: int
    tool_names: tuple[str, ...]
    usage: TokenUsage
    timestamp: float


class ContextCompactedEvent(_ImmutableEvent):
    call_index: int
    timestamp: float


class RunFinishedEvent(_ImmutableEvent):
    result: RunResult
    timestamp: float


KernelEvent = RunStartedEvent | ModelTurnCompletedEvent | ContextCompactedEvent | RunFinishedEvent


class KernelEventListener(Protocol):
    """Typed observer interface for kernel lifecycle notifications."""

    def on_event(self, event: KernelEvent) -> None: ...


class NoopKernelEventListener:
    """Null-object implementation of KernelEventListener."""

    def on_event(self, event: KernelEvent) -> None:
        return None
