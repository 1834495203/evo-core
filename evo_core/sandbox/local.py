"""Local execution backend with SandboxPolicy enforcement (strongly-typed)."""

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
    EnvVar,
    ExecResult,
    JobHandle,
    JobLaunchSpec,
    JobState,
    JobStatus,
    LogTail,
    NetworkMode,
    SandboxMode,
    SandboxPolicy,
)

_STRIPPED_ENV_KEYS = ("OPENAI_API_KEY", "CUSTOM_OPENAI_API_KEY", "ANTHROPIC_API_KEY")
_BWRAP_PROBE_TIMEOUT_SECONDS = 5.0


def tail_file(path: Path, max_bytes: int) -> str:
    if not path.is_file():
        return ""
    try:
        with path.open("rb") as fh:
            size = path.stat().st_size
            fh.seek(max(0, size - max_bytes))
            return fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def stage_workspace_files(source_workspace: Path, dest_workspace: Path, files: tuple[str, ...]) -> None:
    dest_workspace.mkdir(parents=True, exist_ok=True)
    if not files:
        for item in source_workspace.iterdir():
            if item.name.startswith(".") or item.name in {"results", "__pycache__"}:
                continue
            dest = dest_workspace / item.name
            if item.is_dir():
                shutil.copytree(item, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            elif item.is_file():
                shutil.copy2(item, dest)
        return

    for rel in files:
        src = (source_workspace / rel).resolve()
        if not src.exists() or not src.is_relative_to(source_workspace):
            continue
        dest = dest_workspace / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(src, dest)


def _bwrap_available() -> bool:
    if os.name != "posix" or not shutil.which("bwrap"):
        return False
    try:
        probe = subprocess.run(
            ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--", "true"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=_BWRAP_PROBE_TIMEOUT_SECONDS,
        )
        return probe.returncode == 0
    except Exception:
        return False


def _wrap_bwrap(argv: list[str], cwd: Path, policy: SandboxPolicy) -> list[str]:
    cmd = ["bwrap", "--die-with-parent", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"]
    if policy.mode == SandboxMode.WORKSPACE_WRITE:
        cmd.extend(["--bind", str(cwd), str(cwd)])
    elif policy.mode == SandboxMode.FULL_ACCESS:
        cmd.extend(["--bind", "/", "/"])
    for mount in policy.mounts:
        src = str(Path(mount.source).resolve())
        flag = "--ro-bind" if mount.read_only else "--bind"
        cmd.extend([flag, src, mount.target])
    if policy.network == NetworkMode.OFF:
        cmd.append("--unshare-net")
    cmd.extend(["--chdir", str(cwd), "--", *argv])
    return cmd


def _build_subprocess_env(extra_env: tuple[EnvVar, ...]) -> os._Environ[str] | object:
    env = os.environ.copy()
    for key in _STRIPPED_ENV_KEYS:
        env.pop(key, None)
    for entry in extra_env:
        env[entry.name] = entry.value
    env["PYTHONUTF8"] = "1"
    return env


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
    """Host-local ExecutionBackend supporting native bwrap isolation and frozen job directories."""

    def __init__(
        self,
        workspace: Path,
        executions_dir: Path,
        *,
        cancel_grace_timeout_seconds: float = 5.0,
    ) -> None:
        self.workspace = workspace.resolve()
        self.executions_dir = executions_dir.resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.executions_dir.mkdir(parents=True, exist_ok=True)
        self._cancel_grace_timeout_seconds = cancel_grace_timeout_seconds
        self._use_bwrap = _bwrap_available()
        self._lock = threading.RLock()
        self._jobs: list[_RunningJob] = []

    @property
    def name(self) -> str:
        return "local"

    def _find_job(self, job_id: str) -> _RunningJob | None:
        with self._lock:
            for item in self._jobs:
                if item.job_id == job_id:
                    return item
        return None

    def _upsert_job(self, entry: _RunningJob) -> None:
        with self._lock:
            self._jobs = [item for item in self._jobs if item.job_id != entry.job_id]
            self._jobs.append(entry)

    def exec(self, cmd: str, *, policy: SandboxPolicy, timeout: float = 120.0) -> ExecResult:
        cwd = Path(policy.workspace).resolve() if policy.workspace else self.workspace
        cwd.mkdir(parents=True, exist_ok=True)
        proc_env = _build_subprocess_env(policy.env)
        t0 = time.monotonic()

        try:
            if self._use_bwrap:
                argv = _wrap_bwrap(["/bin/sh", "-c", cmd], cwd, policy)
                proc = subprocess.run(
                    argv,
                    cwd=str(cwd),
                    env=proc_env,  # type: ignore[arg-type]
                    shell=False,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout,
                )
            else:
                proc = subprocess.run(
                    cmd,
                    cwd=str(cwd),
                    env=proc_env,  # type: ignore[arg-type]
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

    def start_job(self, job_id: str, spec: JobLaunchSpec) -> JobHandle:
        job_root = self.executions_dir / job_id
        job_ws = job_root / "workspace"
        if job_root.exists():
            shutil.rmtree(job_root, ignore_errors=True)
        stage_workspace_files(self.workspace, job_ws, spec.workspace_files)
        (job_ws / "outputs").mkdir(exist_ok=True)

        argv = list(spec.command)
        if argv and argv[0] in {"python", "python3"}:
            argv[0] = spec.policy.python_executable or sys.executable

        if self._use_bwrap:
            argv = _wrap_bwrap(argv, job_ws, spec.policy)

        out_fh = (job_root / "stdout.log").open("wb")
        err_fh = (job_root / "stderr.log").open("wb")
        proc_env = _build_subprocess_env(spec.policy.env)

        if os.name == "nt":
            flags = int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
            proc = subprocess.Popen(
                argv,
                cwd=str(job_ws),
                env=proc_env,  # type: ignore[arg-type]
                stdout=out_fh,
                stderr=err_fh,
                creationflags=flags,
            )
        else:
            proc = subprocess.Popen(
                argv,
                cwd=str(job_ws),
                env=proc_env,  # type: ignore[arg-type]
                stdout=out_fh,
                stderr=err_fh,
                start_new_session=True,
            )
        out_fh.close()
        err_fh.close()

        self._upsert_job(_RunningJob(job_id=job_id, proc=proc, run_dir=job_root, started_at=time.monotonic()))
        return JobHandle(job_id=job_id, backend=self.name, pid=int(proc.pid), run_dir=str(job_root))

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

    def tail_job(self, job_id: str, *, max_bytes: int = 4000) -> LogTail:
        job_root = self.executions_dir / job_id
        return LogTail(
            job_id=job_id,
            stdout_tail=tail_file(job_root / "stdout.log", max_bytes),
            stderr_tail=tail_file(job_root / "stderr.log", max_bytes),
        )

    def cancel_job(self, job_id: str) -> None:
        entry = self._find_job(job_id)
        if entry is None or entry.proc.poll() is not None:
            return
        entry.cancelled = True
        try:
            entry.proc.terminate()
            entry.proc.wait(timeout=self._cancel_grace_timeout_seconds)
        except Exception:
            try:
                entry.proc.kill()
            except Exception:
                pass

    def pull_outputs(self, job_id: str, dest_dir: Path) -> tuple[str, ...]:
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
        return tuple(sorted(copied))

    def close(self) -> None:
        with self._lock:
            job_ids = tuple(item.job_id for item in self._jobs)
        for jid in job_ids:
            self.cancel_job(jid)
