"""Strongly-typed HTTP runner daemon (`evocore-runner`) for remote GPU hosts."""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, urlparse

from pydantic import BaseModel

from ..domain.models import (
    EncodedFile,
    EnvVar,
    ExecResult,
    JobHandle,
    JobLaunchSpec,
    JobState,
    JobStatus,
    LogTail,
    RemoteCancelResponse,
    RemoteErrorResponse,
    RemoteExecRequest,
    RemoteHealthResponse,
    RemoteOutputsResponse,
    RemoteStartJobRequest,
    RemoteSyncRequest,
    RemoteSyncResponse,
)
from .local import stage_workspace_files, tail_file


@dataclass
class _Job:
    job_id: str
    proc: subprocess.Popen[bytes]
    run_dir: Path
    started_at: float
    finished_at: float | None = None
    exit_code: int | None = None
    cancelled: bool = False


class RunnerState:
    """Thread-safe strongly-typed remote job runner state."""

    def __init__(self, root: Path, *, python_exe: str, token: str | None = None) -> None:
        self.root = root.resolve()
        self.workspace = self.root / "workspace"
        self.executions = self.root / "executions"
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.executions.mkdir(parents=True, exist_ok=True)
        self.python_exe = python_exe or sys.executable
        self.token = token
        self._lock = threading.RLock()
        self._jobs: list[_Job] = []

    def _find_job(self, job_id: str) -> _Job | None:
        with self._lock:
            for item in self._jobs:
                if item.job_id == job_id:
                    return item
        return None

    def _upsert_job(self, entry: _Job) -> None:
        with self._lock:
            self._jobs = [item for item in self._jobs if item.job_id != entry.job_id]
            self._jobs.append(entry)

    def _safe_ws_path(self, rel: str) -> Path:
        p = (self.workspace / rel).resolve()
        if not p.is_relative_to(self.workspace):
            raise ValueError(f"Path escapes workspace: {rel}")
        return p

    def sync_files(self, files: tuple[EncodedFile, ...]) -> RemoteSyncResponse:
        saved: list[str] = []
        for item in files:
            target = self._safe_ws_path(item.relative_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(base64.b64decode(item.content_b64))
            saved.append(item.relative_path)
        return RemoteSyncResponse(saved=tuple(saved))

    def exec_cmd(self, cmd: str, *, env_extra: tuple[EnvVar, ...], timeout: float = 120.0) -> ExecResult:
        env = os.environ.copy()
        for entry in env_extra:
            env[entry.name] = entry.value
        env["PYTHONUTF8"] = "1"
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.workspace),
                env=env,
                shell=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            return ExecResult(
                exit_code=int(proc.returncode),
                stdout=proc.stdout or "",
                stderr=proc.stderr or "",
                elapsed_seconds=round(time.monotonic() - t0, 3),
                timed_out=False,
            )
        except subprocess.TimeoutExpired as exc:
            return ExecResult(
                exit_code=-1,
                stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                stderr=(exc.stderr or "") if isinstance(exc.stderr, str) else "",
                elapsed_seconds=round(time.monotonic() - t0, 3),
                timed_out=True,
            )

    def start_job(self, job_id: str, spec: JobLaunchSpec, files: tuple[EncodedFile, ...]) -> JobHandle:
        if files:
            self.sync_files(files)
        job_root = self.executions / job_id
        job_ws = job_root / "workspace"
        if job_root.exists():
            shutil.rmtree(job_root, ignore_errors=True)
        stage_workspace_files(self.workspace, job_ws, spec.workspace_files)
        (job_ws / "outputs").mkdir(exist_ok=True)

        argv = list(spec.command)
        if argv and (argv[0] in {"python", "python3"} or argv[0].endswith(("python.exe", "python"))):
            argv[0] = self.python_exe

        env = os.environ.copy()
        for entry in spec.policy.env:
            env[entry.name] = entry.value
        env["PYTHONUTF8"] = "1"

        out_fh = (job_root / "stdout.log").open("wb")
        err_fh = (job_root / "stderr.log").open("wb")
        proc = subprocess.Popen(argv, cwd=str(job_ws), env=env, stdout=out_fh, stderr=err_fh, start_new_session=True)
        out_fh.close()
        err_fh.close()

        self._upsert_job(_Job(job_id=job_id, proc=proc, run_dir=job_root, started_at=time.monotonic()))
        return JobHandle(job_id=job_id, backend="remote", pid=int(proc.pid), run_dir=str(job_root))

    def job_status(self, job_id: str) -> JobStatus:
        entry = self._find_job(job_id)
        if entry is None:
            return JobStatus(job_id=job_id, state=JobState.FAILED, error="Unknown job_id")
        rc = entry.proc.poll()
        if rc is None:
            return JobStatus(
                job_id=job_id,
                state=JobState.RUNNING,
                elapsed_seconds=round(time.monotonic() - entry.started_at, 3),
            )
        if entry.finished_at is None:
            entry.finished_at = time.monotonic()
            entry.exit_code = int(rc)
        state = JobState.CANCELLED if entry.cancelled else (JobState.SUCCEEDED if rc == 0 else JobState.FAILED)
        return JobStatus(
            job_id=job_id,
            state=state,
            exit_code=int(rc),
            elapsed_seconds=round(entry.finished_at - entry.started_at, 3),
            error="" if rc == 0 else f"Process exited with code {rc}",
        )

    def tail_job(self, job_id: str, max_bytes: int = 4000) -> LogTail:
        job_root = self.executions / job_id
        return LogTail(
            job_id=job_id,
            stdout_tail=tail_file(job_root / "stdout.log", max_bytes),
            stderr_tail=tail_file(job_root / "stderr.log", max_bytes),
        )

    def cancel_job(self, job_id: str) -> None:
        entry = self._find_job(job_id)
        if entry and entry.proc.poll() is None:
            entry.cancelled = True
            entry.proc.terminate()

    def pull_outputs(self, job_id: str) -> RemoteOutputsResponse:
        job_root = self.executions / job_id
        outputs_dir = job_root / "workspace" / "outputs"
        collected: list[EncodedFile] = []
        for log_name in ("stdout.log", "stderr.log"):
            src = job_root / log_name
            if src.is_file():
                b64 = base64.b64encode(src.read_bytes()).decode("ascii")
                collected.append(EncodedFile(relative_path=log_name, content_b64=b64))
        if outputs_dir.is_dir():
            for path in outputs_dir.rglob("*"):
                if path.is_file():
                    rel = path.relative_to(outputs_dir).as_posix()
                    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
                    collected.append(EncodedFile(relative_path=rel, content_b64=b64))
        return RemoteOutputsResponse(files=tuple(collected))


def make_handler(state: RunnerState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return None

        def _auth_ok(self) -> bool:
            if not state.token:
                return True
            header = self.headers.get("Authorization") or ""
            expected = f"Bearer {state.token}"
            return hmac.compare_digest(header, expected)

        def _send_model(self, code: int, payload: BaseModel) -> None:
            raw = payload.model_dump_json().encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_body_text(self) -> str:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return raw.decode("utf-8")

        def do_GET(self) -> None:
            if not self._auth_ok():
                return self._send_model(401, RemoteErrorResponse(error="Unauthorized"))
            parsed = urlparse(self.path)
            parts = [p for p in parsed.path.split("/") if p]
            if parsed.path == "/health":
                return self._send_model(200, RemoteHealthResponse(ok=True, python=state.python_exe, root=str(state.root)))
            if len(parts) >= 3 and parts[:2] == ["v1", "jobs"]:
                jid = parts[2]
                if len(parts) == 3:
                    return self._send_model(200, state.job_status(jid))
                if len(parts) == 4 and parts[3] == "tail":
                    qs = parse_qs(parsed.query)
                    mb = int((qs.get("max_bytes") or ["4000"])[0])
                    return self._send_model(200, state.tail_job(jid, max_bytes=mb))
                if len(parts) == 4 and parts[3] == "outputs":
                    return self._send_model(200, state.pull_outputs(jid))
            self._send_model(404, RemoteErrorResponse(error="Not found"))

        def do_POST(self) -> None:
            if not self._auth_ok():
                return self._send_model(401, RemoteErrorResponse(error="Unauthorized"))
            try:
                parsed = urlparse(self.path)
                parts = [p for p in parsed.path.split("/") if p]
                body_text = self._read_body_text()
                if parsed.path == "/v1/sync":
                    sync_req = RemoteSyncRequest.model_validate_json(body_text)
                    return self._send_model(200, state.sync_files(sync_req.files))
                if parsed.path == "/v1/exec":
                    exec_req = RemoteExecRequest.model_validate_json(body_text)
                    return self._send_model(200, state.exec_cmd(exec_req.cmd, env_extra=exec_req.policy.env, timeout=exec_req.timeout))
                if parsed.path == "/v1/jobs":
                    start_req = RemoteStartJobRequest.model_validate_json(body_text)
                    return self._send_model(200, state.start_job(start_req.job_id, start_req.spec, start_req.files))
                if len(parts) == 4 and parts[:2] == ["v1", "jobs"] and parts[3] == "cancel":
                    state.cancel_job(parts[2])
                    return self._send_model(200, RemoteCancelResponse(cancelled=True))
                self._send_model(404, RemoteErrorResponse(error="Not found"))
            except Exception as exc:
                self._send_model(400, RemoteErrorResponse(error=f"{type(exc).__name__}: {exc}"))

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="EvoCore Remote Runner Daemon")
    ap.add_argument("--root", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--token", default=None)
    args = ap.parse_args()
    state = RunnerState(Path(args.root), python_exe=args.python, token=args.token)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"evocore-runner listening on {args.host}:{args.port} root={state.root} python={state.python_exe}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
