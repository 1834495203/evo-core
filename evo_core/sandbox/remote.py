"""Remote HTTP ExecutionBackend client for `evocore-runner` daemons."""

from __future__ import annotations

import base64
from dataclasses import asdict
from pathlib import Path

import httpx

from ..domain.models import (
    ExecResult,
    JobHandle,
    JobLaunchSpec,
    JobStatus,
    LogTail,
    SandboxPolicy,
)


class RemoteHttpBackend:
    """Thin HTTP client implementing the unified ExecutionBackend Protocol."""

    name = "remote"

    def __init__(
        self,
        base_url: str,
        *,
        workspace: Path | None = None,
        token: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        if not base_url:
            raise ValueError("RemoteHttpBackend requires a non-empty base_url (e.g. http://127.0.0.1:9000).")
        self.base_url = base_url.rstrip("/")
        self.workspace = workspace.resolve() if workspace else None
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._client = httpx.Client(base_url=self.base_url, headers=headers, timeout=timeout)

    def _collect_files(self, rel_paths: tuple[str, ...] = ()) -> dict[str, str]:
        if self.workspace is None or not self.workspace.is_dir():
            return {}
        files: dict[str, str] = {}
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
                        files[rel] = base64.b64encode(child.read_bytes()).decode("ascii")
            elif p.is_file() and "__pycache__" not in p.parts:
                rel = p.relative_to(self.workspace).as_posix()
                if rel.startswith(("results/", ".")) or p.stat().st_size > 2_000_000:
                    continue
                files[rel] = base64.b64encode(p.read_bytes()).decode("ascii")
        return files

    def exec(self, cmd: str, *, policy: SandboxPolicy, timeout: float = 120.0) -> ExecResult:
        files = self._collect_files()
        if files:
            self._client.post("/v1/sync", json={"files": files}).raise_for_status()
        resp = self._client.post(
            "/v1/exec",
            json={"cmd": cmd, "policy": asdict(policy), "timeout": timeout},
            timeout=timeout + 15.0,
        )
        resp.raise_for_status()
        d = resp.json()
        return ExecResult(
            exit_code=int(d["exit_code"]),
            stdout=str(d.get("stdout", "")),
            stderr=str(d.get("stderr", "")),
            elapsed_seconds=float(d.get("elapsed_seconds", 0.0)),
            timed_out=bool(d.get("timed_out", False)),
        )

    def start_job(self, job_id: str, spec: JobLaunchSpec) -> JobHandle:
        files = self._collect_files(spec.workspace_files)
        resp = self._client.post(
            "/v1/jobs",
            json={"job_id": job_id, "spec": asdict(spec), "files": files},
        )
        resp.raise_for_status()
        d = resp.json()
        return JobHandle(
            job_id=str(d.get("job_id", job_id)),
            backend=self.name,
            pid=d.get("pid"),
            run_dir=str(d.get("run_dir", "")),
        )

    def job_status(self, job_id: str) -> JobStatus:
        resp = self._client.get(f"/v1/jobs/{job_id}")
        resp.raise_for_status()
        d = resp.json()
        return JobStatus(
            job_id=job_id,
            state=d["state"],
            exit_code=d.get("exit_code"),
            elapsed_seconds=float(d.get("elapsed_seconds", 0.0)),
            error=str(d.get("error", "")),
        )

    def tail_job(self, job_id: str, *, max_bytes: int = 4000) -> LogTail:
        resp = self._client.get(f"/v1/jobs/{job_id}/tail", params={"max_bytes": max_bytes})
        resp.raise_for_status()
        d = resp.json()
        return LogTail(
            job_id=job_id,
            stdout_tail=str(d.get("stdout_tail", "")),
            stderr_tail=str(d.get("stderr_tail", "")),
        )

    def cancel_job(self, job_id: str) -> None:
        resp = self._client.post(f"/v1/jobs/{job_id}/cancel")
        resp.raise_for_status()

    def pull_outputs(self, job_id: str, dest_dir: Path) -> list[str]:
        resp = self._client.get(f"/v1/jobs/{job_id}/outputs")
        resp.raise_for_status()
        files = resp.json().get("files") or {}
        dest_dir.mkdir(parents=True, exist_ok=True)
        saved: list[str] = []
        for rel_path, b64_content in files.items():
            target = dest_dir / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(base64.b64decode(b64_content))
            saved.append(rel_path)
        return sorted(saved)

    def close(self) -> None:
        self._client.close()
