"""Standalone lightweight HTTP runner daemon (`evocore-runner`) for remote GPU hosts.

Uses only Python stdlib (`http.server.ThreadingHTTPServer`) so it runs anywhere with zero
extra dependencies. Supports Bearer token auth, `/v1/sync`, `/v1/exec`, `/v1/jobs`,
`/v1/jobs/{id}`, `/v1/jobs/{id}/tail`, `/v1/jobs/{id}/outputs`, and `/v1/jobs/{id}/cancel`.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse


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
    def __init__(self, root: Path, *, python_exe: str, token: str | None = None) -> None:
        self.root = root.resolve()
        self.workspace = self.root / "workspace"
        self.executions = self.root / "executions"
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.executions.mkdir(parents=True, exist_ok=True)
        self.python_exe = python_exe or sys.executable
        self.token = token
        self.lock = threading.RLock()
        self.jobs: dict[str, _Job] = {}

    def _safe_ws_path(self, rel: str) -> Path:
        p = (self.workspace / rel).resolve()
        if not p.is_relative_to(self.workspace):
            raise ValueError(f"Path escapes workspace: {rel}")
        return p

    def sync_files(self, files: dict[str, str]) -> list[str]:
        saved: list[str] = []
        for rel, b64 in files.items():
            target = self._safe_ws_path(rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(base64.b64decode(b64))
            saved.append(rel)
        return saved

    def exec_cmd(self, cmd: str, *, env_extra: dict[str, str], timeout: float = 120.0) -> dict[str, Any]:
        env = dict(os.environ)
        env.update(env_extra)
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
            return {
                "exit_code": int(proc.returncode),
                "stdout": proc.stdout or "",
                "stderr": proc.stderr or "",
                "elapsed_seconds": round(time.monotonic() - t0, 3),
                "timed_out": False,
            }
        except subprocess.TimeoutExpired as exc:
            return {
                "exit_code": -1,
                "stdout": (exc.stdout or "") if isinstance(exc.stdout, str) else "",
                "stderr": (exc.stderr or "") if isinstance(exc.stderr, str) else "",
                "elapsed_seconds": round(time.monotonic() - t0, 3),
                "timed_out": True,
            }

    def start_job(self, job_id: str, spec: dict[str, Any], files_b64: dict[str, str]) -> dict[str, Any]:
        if files_b64:
            self.sync_files(files_b64)
        job_root = self.executions / job_id
        job_ws = job_root / "workspace"
        if job_root.exists():
            shutil.rmtree(job_root, ignore_errors=True)
        job_ws.mkdir(parents=True, exist_ok=True)

        rel_files = spec.get("workspace_files") or []
        if rel_files:
            for rel in rel_files:
                src = self._safe_ws_path(str(rel))
                if src.exists():
                    dest = job_ws / str(rel)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if src.is_dir():
                        shutil.copytree(src, dest, dirs_exist_ok=True)
                    else:
                        shutil.copy2(src, dest)
        else:
            for item in self.workspace.iterdir():
                if item.name.startswith(".") or item.name in {"results", "__pycache__"}:
                    continue
                dest = job_ws / item.name
                if item.is_dir():
                    shutil.copytree(item, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
                elif item.is_file():
                    shutil.copy2(item, dest)
        (job_ws / "outputs").mkdir(exist_ok=True)

        argv = list(spec.get("command") or [])
        if argv and argv[0] in {"python", "python3"} or (argv and argv[0].endswith(("python.exe", "python"))):
            argv[0] = self.python_exe

        env = dict(os.environ)
        policy = spec.get("policy") or {}
        env.update(policy.get("env") or {})
        env["PYTHONUTF8"] = "1"

        out_fh = (job_root / "stdout.log").open("wb")
        err_fh = (job_root / "stderr.log").open("wb")
        proc = subprocess.Popen(argv, cwd=str(job_ws), env=env, stdout=out_fh, stderr=err_fh, start_new_session=True)
        out_fh.close()
        err_fh.close()

        with self.lock:
            self.jobs[job_id] = _Job(job_id=job_id, proc=proc, run_dir=job_root, started_at=time.monotonic())
        return {"job_id": job_id, "pid": int(proc.pid), "run_dir": str(job_root)}

    def job_status(self, job_id: str) -> dict[str, Any]:
        with self.lock:
            entry = self.jobs.get(job_id)
        if entry is None:
            return {"job_id": job_id, "state": "failed", "error": "Unknown job_id"}
        rc = entry.proc.poll()
        if rc is None:
            return {"job_id": job_id, "state": "running", "elapsed_seconds": round(time.monotonic() - entry.started_at, 3)}
        if entry.finished_at is None:
            entry.finished_at = time.monotonic()
            entry.exit_code = int(rc)
        state = "cancelled" if entry.cancelled else ("succeeded" if rc == 0 else "failed")
        return {
            "job_id": job_id,
            "state": state,
            "exit_code": int(rc),
            "elapsed_seconds": round(entry.finished_at - entry.started_at, 3),
            "error": "" if rc == 0 else f"Process exited with code {rc}",
        }

    def tail_job(self, job_id: str, max_bytes: int = 4000) -> dict[str, str]:
        job_root = self.executions / job_id

        def _tail(p: Path) -> str:
            if not p.is_file():
                return ""
            with p.open("rb") as fh:
                fh.seek(max(0, p.stat().st_size - max_bytes))
                return fh.read().decode("utf-8", errors="replace")

        return {
            "job_id": job_id,
            "stdout_tail": _tail(job_root / "stdout.log"),
            "stderr_tail": _tail(job_root / "stderr.log"),
        }

    def cancel_job(self, job_id: str) -> None:
        with self.lock:
            entry = self.jobs.get(job_id)
        if entry and entry.proc.poll() is None:
            entry.cancelled = True
            entry.proc.terminate()

    def pull_outputs(self, job_id: str) -> dict[str, str]:
        job_root = self.executions / job_id
        outputs_dir = job_root / "workspace" / "outputs"
        files: dict[str, str] = {}
        for log_name in ("stdout.log", "stderr.log"):
            src = job_root / log_name
            if src.is_file():
                files[log_name] = base64.b64encode(src.read_bytes()).decode("ascii")
        if outputs_dir.is_dir():
            for path in outputs_dir.rglob("*"):
                if path.is_file():
                    rel = path.relative_to(outputs_dir).as_posix()
                    files[rel] = base64.b64encode(path.read_bytes()).decode("ascii")
        return files


def make_handler(state: RunnerState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _auth_ok(self) -> bool:
            if not state.token:
                return True
            return self.headers.get("Authorization") == f"Bearer {state.token}"

        def _send_json(self, code: int, payload: Any) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if not self._auth_ok():
                return self._send_json(401, {"error": "Unauthorized"})
            parsed = urlparse(self.path)
            parts = [p for p in parsed.path.split("/") if p]
            if parsed.path == "/health":
                return self._send_json(200, {"ok": True, "python": state.python_exe, "root": str(state.root)})
            if len(parts) >= 3 and parts[:2] == ["v1", "jobs"]:
                jid = parts[2]
                if len(parts) == 3:
                    return self._send_json(200, state.job_status(jid))
                if len(parts) == 4 and parts[3] == "tail":
                    qs = parse_qs(parsed.query)
                    mb = int((qs.get("max_bytes") or ["4000"])[0])
                    return self._send_json(200, state.tail_job(jid, max_bytes=mb))
                if len(parts) == 4 and parts[3] == "outputs":
                    return self._send_json(200, {"files": state.pull_outputs(jid)})
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            if not self._auth_ok():
                return self._send_json(401, {"error": "Unauthorized"})
            parsed = urlparse(self.path)
            parts = [p for p in parsed.path.split("/") if p]
            body = self._read_json()
            if parsed.path == "/v1/sync":
                saved = state.sync_files(body.get("files") or {})
                return self._send_json(200, {"saved": saved})
            if parsed.path == "/v1/exec":
                pol = body.get("policy") or {}
                res = state.exec_cmd(body["cmd"], env_extra=pol.get("env") or {}, timeout=float(body.get("timeout", 120.0)))
                return self._send_json(200, res)
            if parsed.path == "/v1/jobs":
                res = state.start_job(body["job_id"], body.get("spec") or {}, body.get("files") or {})
                return self._send_json(200, res)
            if len(parts) == 4 and parts[:2] == ["v1", "jobs"] and parts[3] == "cancel":
                state.cancel_job(parts[2])
                return self._send_json(200, {"cancelled": True})
            self._send_json(404, {"error": "Not found"})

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
