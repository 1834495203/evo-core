"""Docker-based ExecutionBackend enforcing OS-level container isolation & mounts (strongly-typed)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import threading
import time

from ..domain.models import (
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
from .local import stage_workspace_files, tail_file


@dataclass
class _DockerJob:
    job_id: str
    container_name: str
    proc: subprocess.Popen[bytes]
    run_dir: Path
    started_at: float
    finished_at: float | None = None
    cancelled: bool = False


class DockerSandboxBackend:
    """Executes shell commands and jobs inside ephemeral Docker containers."""

    def __init__(self, workspace: Path, executions_dir: Path, *, image: str = "python:3.12-slim") -> None:
        self.workspace = workspace.resolve()
        self.executions_dir = executions_dir.resolve()
        self.image = image
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.executions_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._jobs: list[_DockerJob] = []

    @property
    def name(self) -> str:
        return "docker"

    def _find_job(self, job_id: str) -> _DockerJob | None:
        with self._lock:
            for item in self._jobs:
                if item.job_id == job_id:
                    return item
        return None

    def _upsert_job(self, entry: _DockerJob) -> None:
        with self._lock:
            self._jobs = [item for item in self._jobs if item.job_id != entry.job_id]
            self._jobs.append(entry)

    def _docker_prefix(self, work_host: Path, policy: SandboxPolicy, *, container_name: str = "") -> list[str]:
        cmd = ["docker", "run", "--rm"]
        if container_name:
            cmd.extend(["--name", container_name])
        if policy.network == NetworkMode.OFF:
            cmd.extend(["--network", "none"])
        ws_opt = "readonly" if policy.mode == SandboxMode.READ_ONLY else "consistency=cached"
        cmd.extend(["--mount", f"type=bind,src={work_host},dst=/workspace,{ws_opt}"])
        for mount in policy.mounts:
            ro = ",readonly" if mount.read_only else ""
            cmd.extend(["--mount", f"type=bind,src={Path(mount.source).resolve()},dst={mount.target}{ro}"])
        for entry in policy.env:
            cmd.extend(["-e", f"{entry.name}={entry.value}"])
        cmd.extend(["-w", "/workspace", self.image])
        return cmd

    def exec(self, cmd: str, *, policy: SandboxPolicy, timeout: float = 120.0) -> ExecResult:
        work_host = Path(policy.workspace).resolve() if policy.workspace else self.workspace
        argv = [*self._docker_prefix(work_host, policy), "/bin/sh", "-c", cmd]
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                argv,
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

        cname = f"evocore-{job_id}-{int(time.time())}"
        argv = [*self._docker_prefix(job_ws, spec.policy, container_name=cname), *spec.command]
        out_fh = (job_root / "stdout.log").open("wb")
        err_fh = (job_root / "stderr.log").open("wb")
        proc = subprocess.Popen(argv, stdout=out_fh, stderr=err_fh)
        out_fh.close()
        err_fh.close()

        self._upsert_job(_DockerJob(job_id=job_id, container_name=cname, proc=proc, run_dir=job_root, started_at=time.monotonic()))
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
        state = JobState.CANCELLED if entry.cancelled else (JobState.SUCCEEDED if rc == 0 else JobState.FAILED)
        return JobStatus(
            job_id=job_id,
            state=state,
            exit_code=int(rc),
            elapsed_seconds=round(entry.finished_at - entry.started_at, 3),
            error="" if rc == 0 else f"Container exited with code {rc}",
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
        if entry is None:
            return
        entry.cancelled = True
        subprocess.run(["docker", "rm", "-f", entry.container_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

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
