"""Local execution backend with Codex-inspired SandboxPolicy enforcement.

- On Linux with Bubblewrap (`bwrap`), enforces OS-level mount & network isolation.
- On Windows or hosts without `bwrap`, isolates each formal job in a frozen execution
  directory with live stdout.log / stderr.log capture and process-tree cleanup.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

from ..domain.models import (
    ExecResult,
    JobHandle,
    JobLaunchSpec,
    JobStatus,
    LogTail,
    SandboxPolicy,
)


def _tail_file(path: Path, max_bytes: int) -> str:
    if not path.is_file():
        return ""
    try:
        with path.open("rb") as fh:
            size = path.stat().st_size
            fh.seek(max(0, size - max_bytes))
            return fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def _bwrap_available() -> bool:
    if os.name != "posix" or not shutil.which("bwrap"):
        return False
    try:
        probe = subprocess.run(
            ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--", "true"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return probe.returncode == 0
    except Exception:
        return False


def _wrap_bwrap(argv: list[str], cwd: Path, policy: SandboxPolicy) -> list[str]:
    cmd = ["bwrap", "--die-with-parent", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"]
    if policy.mode == "workspace_write":
        cmd.extend(["--bind", str(cwd), str(cwd)])
    elif policy.mode == "full_access":
        cmd.extend(["--bind", "/", "/"])
    for m in policy.mounts:
        src = str(Path(m.source).resolve())
        flag = "--ro-bind" if m.read_only else "--bind"
        cmd.extend([flag, src, m.target])
    if policy.network == "off":
        cmd.append("--unshare-net")
    cmd.extend(["--chdir", str(cwd), "--", *argv])
    return cmd


@dataclass
class _RunningJob:
    job_id: str
    proc: subprocess.Popen[bytes]
    run_dir: Path
    started_at: float
    finished_at: float | None = None
    exit_code: int | None = None
    cancelled: bool = False


class LocalSandboxBackend:
    """Host-local ExecutionBackend supporting native bwrap isolation and frozen job dirs."""

    name = "local"

    def __init__(self, workspace: Path, executions_dir: Path) -> None:
        self.workspace = workspace.resolve()
        self.executions_dir = executions_dir.resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.executions_dir.mkdir(parents=True, exist_ok=True)
        self._use_bwrap = _bwrap_available()
        self._lock = threading.RLock()
        self._jobs: dict[str, _RunningJob] = {}

    def _build_env(self, policy: SandboxPolicy) -> dict[str, str]:
        env = dict(os.environ)
        for key in ("OPENAI_API_KEY", "CUSTOM_OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
            env.pop(key, None)
        env.update(policy.env)
        env["PYTHONUTF8"] = "1"
        return env

    def exec(self, cmd: str, *, policy: SandboxPolicy, timeout: float = 120.0) -> ExecResult:
        cwd = Path(policy.workspace).resolve() if policy.workspace else self.workspace
        cwd.mkdir(parents=True, exist_ok=True)
        env = self._build_env(policy)
        t0 = time.monotonic()

        if self._use_bwrap:
            argv = _wrap_bwrap(["/bin/sh", "-c", cmd], cwd, policy)
            use_shell = False
        else:
            argv = cmd  # type: ignore[assignment]
            use_shell = True

        try:
            proc = subprocess.run(
                argv,
                cwd=str(cwd),
                env=env,
                shell=use_shell,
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

    def _stage_workspace(self, job_ws: Path, files: tuple[str, ...]) -> None:
        job_ws.mkdir(parents=True, exist_ok=True)
        if not files:
            # Stage all non-hidden, non-results workspace files
            for item in self.workspace.iterdir():
                if item.name.startswith(".") or item.name in {"results", "__pycache__"}:
                    continue
                dest = job_ws / item.name
                if item.is_dir():
                    shutil.copytree(item, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
                elif item.is_file():
                    shutil.copy2(item, dest)
            return

        for rel in files:
            src = (self.workspace / rel).resolve()
            if not src.exists() or not src.is_relative_to(self.workspace):
                continue
            dest = job_ws / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(src, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
            else:
                shutil.copy2(src, dest)

    def start_job(self, job_id: str, spec: JobLaunchSpec) -> JobHandle:
        job_root = self.executions_dir / job_id
        job_ws = job_root / "workspace"
        if job_root.exists():
            shutil.rmtree(job_root, ignore_errors=True)
        self._stage_workspace(job_ws, spec.workspace_files)
        (job_ws / "outputs").mkdir(exist_ok=True)

        argv = list(spec.command)
        if argv and argv[0] in {"python", "python3"}:
            argv[0] = spec.policy.python_executable or sys.executable

        if self._use_bwrap:
            argv = _wrap_bwrap(argv, job_ws, spec.policy)

        stdout_path = job_root / "stdout.log"
        stderr_path = job_root / "stderr.log"
        out_fh = stdout_path.open("wb")
        err_fh = stderr_path.open("wb")

        popen_kwargs: dict[str, object] = {
            "cwd": str(job_ws),
            "env": self._build_env(spec.policy),
            "stdout": out_fh,
            "stderr": err_fh,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kwargs["start_new_session"] = True

        proc = subprocess.Popen(argv, **popen_kwargs)  # type: ignore[arg-type]
        out_fh.close()
        err_fh.close()

        entry = _RunningJob(job_id=job_id, proc=proc, run_dir=job_root, started_at=time.monotonic())
        with self._lock:
            self._jobs[job_id] = entry
        return JobHandle(job_id=job_id, backend=self.name, pid=int(proc.pid), run_dir=str(job_root))

    def job_status(self, job_id: str) -> JobStatus:
        with self._lock:
            entry = self._jobs.get(job_id)
        if entry is None:
            return JobStatus(job_id=job_id, state="failed", error="Unknown job_id")

        rc = entry.proc.poll()
        if rc is None:
            return JobStatus(
                job_id=job_id,
                state="running",
                elapsed_seconds=round(time.monotonic() - entry.started_at, 3),
            )
        if entry.finished_at is None:
            entry.finished_at = time.monotonic()
            entry.exit_code = int(rc)
        state = "cancelled" if entry.cancelled else ("succeeded" if rc == 0 else "failed")
        return JobStatus(
            job_id=job_id,
            state=state,
            exit_code=int(rc),
            elapsed_seconds=round(entry.finished_at - entry.started_at, 3),
            error="" if rc == 0 else f"Process exited with code {rc}",
        )

    def tail_job(self, job_id: str, *, max_bytes: int = 4000) -> LogTail:
        job_root = self.executions_dir / job_id
        return LogTail(
            job_id=job_id,
            stdout_tail=_tail_file(job_root / "stdout.log", max_bytes),
            stderr_tail=_tail_file(job_root / "stderr.log", max_bytes),
        )

    def cancel_job(self, job_id: str) -> None:
        with self._lock:
            entry = self._jobs.get(job_id)
        if entry is None or entry.proc.poll() is not None:
            return
        entry.cancelled = True
        try:
            entry.proc.terminate()
            entry.proc.wait(timeout=5)
        except Exception:
            try:
                entry.proc.kill()
            except Exception:
                pass

    def pull_outputs(self, job_id: str, dest_dir: Path) -> list[str]:
        job_root = self.executions_dir / job_id
        outputs_dir = job_root / "workspace" / "outputs"
        dest_dir.mkdir(parents=True, exist_ok=True)
        copied: list[str] = []

        for log_name in ("stdout.log", "stderr.log"):
            src = job_root / log_name
            if src.is_file():
                shutil.copy2(src, dest_dir / log_name)
                copied.append(log_name)

        if outputs_dir.is_dir():
            for path in outputs_dir.rglob("*"):
                if path.is_file():
                    rel = path.relative_to(outputs_dir)
                    target = dest_dir / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, target)
                    copied.append(rel.as_posix())
        return sorted(copied)

    def close(self) -> None:
        with self._lock:
            job_ids = list(self._jobs.keys())
        for jid in job_ids:
            self.cancel_job(jid)
