"""Abstract ports (Protocols) separating the host control plane from execution backends."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from .models import ExecResult, JobHandle, JobLaunchSpec, JobStatus, LogTail, SandboxPolicy


class ExecutionBackend(Protocol):
    """Unified 6-method execution boundary implemented by local, Docker, and remote HTTP runners."""

    name: str

    def exec(self, cmd: str, *, policy: SandboxPolicy, timeout: float = 120.0) -> ExecResult: ...

    def start_job(self, job_id: str, spec: JobLaunchSpec) -> JobHandle: ...

    def job_status(self, job_id: str) -> JobStatus: ...

    def tail_job(self, job_id: str, *, max_bytes: int = 4000) -> LogTail: ...

    def cancel_job(self, job_id: str) -> None: ...

    def pull_outputs(self, job_id: str, dest_dir: Path) -> list[str]: ...

    def close(self) -> None: ...


class LLMClient(Protocol):
    """Minimal chat completion interface required by the kernel and Q&A agent."""

    api_key: str | None

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        thinking_override: str | None = None,
    ) -> Any: ...
