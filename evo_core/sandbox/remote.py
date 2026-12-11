"""Remote HTTP ExecutionBackend client using strongly-typed wire DTOs (zero untyped dicts)."""

from __future__ import annotations

import base64
from pathlib import Path

import httpx

from ..domain.models import (
    EncodedFile,
    ExecResult,
    JobHandle,
    JobLaunchSpec,
    JobStatus,
    LogTail,
    RemoteExecRequest,
    RemoteOutputsResponse,
    RemoteStartJobRequest,
    RemoteSyncRequest,
    SandboxPolicy,
)


class RemoteHttpBackend:
    """Strongly-typed HTTP client implementing the unified ExecutionBackend Protocol."""

    def __init__(
        self,
        base_url: str,
        *,
        workspace: Path | None = None,
        token: str | None = None,
        timeout: float = 120.0,
        max_sync_file_bytes: int = 2_000_000,
        exec_timeout_padding_seconds: float = 15.0,
    ) -> None:
        if not base_url:
            raise ValueError("RemoteHttpBackend requires a non-empty base_url (e.g. http://127.0.0.1:9000).")
        self.base_url = base_url.rstrip("/")
        self.workspace = workspace.resolve() if workspace else None
        self._max_sync_file_bytes = max_sync_file_bytes
        self._exec_timeout_padding_seconds = exec_timeout_padding_seconds
        header_pairs: list[tuple[str, str]] = [("Content-Type", "application/json")]
        if token:
            header_pairs.append(("Authorization", f"Bearer {token}"))
        self._client = httpx.Client(base_url=self.base_url, headers=header_pairs, timeout=timeout)

    @property
    def name(self) -> str:
        return "remote"

    def _collect_files(self, rel_paths: tuple[str, ...] = ()) -> tuple[EncodedFile, ...]:
        if self.workspace is None or not self.workspace.is_dir():
            return ()
        collected: list[EncodedFile] = []
        seen: set[str] = set()
        if rel_paths:
            targets = [(self.workspace / rel).resolve() for rel in rel_paths]
        else:
            targets = [p for p in self.workspace.rglob("*") if p.is_file()]
        for p in targets:
            if not p.exists() or not p.is_relative_to(self.workspace):
                continue
            if p.is_dir():
                for child in p.rglob("*"):
                    if child.is_file() and "__pycache__" not in child.parts:
                        rel = child.relative_to(self.workspace).as_posix()
                        if rel not in seen:
                            seen.add(rel)
                            b64 = base64.b64encode(child.read_bytes()).decode("ascii")
                            collected.append(EncodedFile(relative_path=rel, content_b64=b64))
            elif p.is_file() and "__pycache__" not in p.parts:
                rel = p.relative_to(self.workspace).as_posix()
                if rel.startswith(("results/", ".")) or p.stat().st_size > self._max_sync_file_bytes or rel in seen:
                    continue
                seen.add(rel)
                b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                collected.append(EncodedFile(relative_path=rel, content_b64=b64))
        return tuple(collected)

    def exec(self, cmd: str, *, policy: SandboxPolicy, timeout: float = 120.0) -> ExecResult:
        files = self._collect_files()
        if files:
            sync_req = RemoteSyncRequest(files=files)
            self._client.post("/v1/sync", content=sync_req.model_dump_json()).raise_for_status()
        exec_req = RemoteExecRequest(cmd=cmd, policy=policy, timeout=timeout)
        resp = self._client.post(
            "/v1/exec",
            content=exec_req.model_dump_json(),
            timeout=timeout + self._exec_timeout_padding_seconds,
        )
        resp.raise_for_status()
        return ExecResult.model_validate_json(resp.text)

    def start_job(self, job_id: str, spec: JobLaunchSpec) -> JobHandle:
        files = self._collect_files(spec.workspace_files)
        req = RemoteStartJobRequest(job_id=job_id, spec=spec, files=files)
        resp = self._client.post("/v1/jobs", content=req.model_dump_json())
        resp.raise_for_status()
        return JobHandle.model_validate_json(resp.text)

    def job_status(self, job_id: str) -> JobStatus:
        resp = self._client.get(f"/v1/jobs/{job_id}")
        resp.raise_for_status()
        return JobStatus.model_validate_json(resp.text)

    def tail_job(self, job_id: str, *, max_bytes: int = 4000) -> LogTail:
        resp = self._client.get(f"/v1/jobs/{job_id}/tail?max_bytes={int(max_bytes)}")
        resp.raise_for_status()
        return LogTail.model_validate_json(resp.text)

    def cancel_job(self, job_id: str) -> None:
        resp = self._client.post(f"/v1/jobs/{job_id}/cancel")
        resp.raise_for_status()

    def pull_outputs(self, job_id: str, dest_dir: Path) -> tuple[str, ...]:
        resp = self._client.get(f"/v1/jobs/{job_id}/outputs")
        resp.raise_for_status()
        outputs = RemoteOutputsResponse.model_validate_json(resp.text)
        dest_dir.mkdir(parents=True, exist_ok=True)
        saved: list[str] = []
        for item in outputs.files:
            target = dest_dir / item.relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(base64.b64decode(item.content_b64))
            saved.append(item.relative_path)
        return tuple(sorted(saved))

    def close(self) -> None:
        self._client.close()
