"""Docker-based ExecutionBackend enforcing OS-level container isolation & mounts."""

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
    JobStatus,
    LogTail,
    SandboxPolicy,
)
from .local import _tail_file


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
    """Executes shell commands and jobs inside ephemeral Docker containers (zero Git Bash)."""

    name = "docker"

    def __init__(self, workspace: Path, executions_dir: Path, *, image: str = "python:3.12-slim") -> None:
        self.workspace = workspace.resolve()
        self.executions_dir = executions_dir.resolve()
        self.image = image
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.executions_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._jobs: dict[str, _DockerJob] = {}

    def _docker_prefix(self, work_host: Path, policy: SandboxPolicy, *, name: str = "") -> list[str]:
        cmd = ["docker", "run", "--rm"]
        if name:
            cmd.extend(["--name", name])
        if policy.network == "off":
            cmd.extend(["--network", "none"])
        ws_opt = "readonly" if policy.mode == "read_only" else "consistency=cached"
        cmd.extend(["--mount", f"type=bind,src={work_host},dst=/workspace,{ws_opt}"])
        for m in policy.mounts:
            ro = ",readonly" if m.read_only else ""
            cmd.extend(["--mount", f"type=bind,src={Path(m.source).resolve()},dst={m.target}{ro}"])
        for k, v in policy.env.items():
            cmd.extend(["-e", f"{k}={v}"])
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
        job_ws.mkdir(parents=True, exist_ok=True)
        for rel in spec.workspace_files or ():
            src = (self.workspace / rel).resolve()
            if src.exists() and src.is_relative_to(self.workspace):
                dest = job_ws / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                if src.is_dir():
                    shutil.copytree(src, dest, dirs_exist_ok=True)
                else:
                    shutil.copy2(src, dest)
        (job_ws / "outputs").mkdir(exist_ok=True)

        cname = f"evocore-{job_id}-{int(time.time())}"
        argv = [*self._docker_prefix(job_ws, spec.policy, name=cname), *spec.command]
        out_fh = (job_root / "stdout.log").open("wb")
        err_fh = (job_root / "stderr.log").open("wb")
        proc = subprocess.Popen(argv, stdout=out_fh, stderr=err_fh)
        out_fh.close()
        err_fh.close()

        entry = _DockerJob(job_id=job_id, container_name=cname, proc=proc, run_dir=job_root, started_at=time.monotonic())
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
            return JobStatus(job_id=job_id, state="running", elapsed_seconds=round(time.monotonic() - entry.started_at, 3))
        if entry.finished_at is None:
            entry.finished_at = time.monotonic()
        state = "cancelled" if entry.cancelled else ("succeeded" if rc == 0 else "failed")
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
            stdout_tail=_tail_file(job_root / "stdout.log", max_bytes),
            stderr_tail=_tail_file(job_root / "stderr.log", max_bytes),
        )

    def cancel_job(self, job_id: str) -> None:
        with self._lock:
            entry = self._jobs.get(job_id)
        if entry is None:
            return
        entry.cancelled = True
        subprocess.run(["docker", "rm", "-f", entry.container_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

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
