"""SSH experiment worker, remote manager, hybrid worker pool, and module factory."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor, wait as wait_futures
from dataclasses import asdict, replace
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable

from ...application.targets import coerce_target_config
from ...config import TargetConfig
from ...system.domain import ExecutionResult, Job
from ...system.storage.artifacts import ArtifactStore
from ...system.storage.sqlite import SqliteResearchStore
from .target import SSHRemoteTarget
from .transport import SSHTransport, current_transport_factory


class SSHExperimentWorker:
    """Worker matching LocalPythonWorker interface, backed by SSHRemoteTarget."""

    def __init__(
        self,
        store: SqliteResearchStore,
        artifacts: ArtifactStore,
        target: SSHRemoteTarget,
        worker_id: str,
        *,
        max_archive_bytes: int | None = None,
    ):
        self.store = store
        self.artifacts = artifacts
        self.target = target
        self.worker_id = worker_id
        self.max_archive_bytes = max_archive_bytes

    def run_once(self, study_id: str | None = None) -> Job | None:
        job = self.store.claim(self.worker_id, study_id, targets={self.target.name})
        if job is None:
            return None
        return self.execute_claimed(job)

    def execute_claimed(self, job: Job) -> Job:
        try:
            result = self.execute(job)
        except Exception as exc:
            result = ExecutionResult("failed", None, {}, {}, f"{type(exc).__name__}: {exc}")
        finished = self.store.finish_job(job.id, self.worker_id, document(result))
        if finished.status == "succeeded" and finished.spec.get("check_entrypoint"):
            check_rec = self.target.run_check_script(
                finished,
                finished.spec["check_entrypoint"],
                self.store,
                self.artifacts,
                timeout_seconds=None,
            )
            finished = self.store.verify_job(finished.id, check_rec, self.worker_id)
        return finished

    def execute(self, job: Job) -> ExecutionResult:
        return self.target.execute_job(
            job,
            self.store,
            self.artifacts,
            max_archive_bytes=self.max_archive_bytes,
        )

    def verify_job(
        self,
        job_id: str,
        check_entrypoint: str,
        *,
        source_dir: Path | None = None,
        files: tuple[str, ...] = (),
        args: tuple[str, ...] = (),
        timeout_seconds: int | None = None,
        runner: str | None = None,
    ) -> Job:
        job = self.store.get_job(job_id)
        extra_files: dict[str, bytes] = {}
        if source_dir is not None:
            src_root = Path(source_dir).resolve()
            wanted = list(files)
            if check_entrypoint not in wanted:
                wanted.append(check_entrypoint)
            for name in wanted:
                rel = relative_path(name)
                candidate = src_root / rel
                if candidate.is_file():
                    if candidate.is_symlink() or not candidate.resolve().is_relative_to(src_root):
                        raise ValueError(f"Check file escapes source directory: {name}")
                    extra_files[name] = candidate.read_bytes()
        check_rec = self.target.run_check_script(
            job,
            check_entrypoint,
            self.store,
            self.artifacts,
            extra_files=extra_files,
            args=args,
            timeout_seconds=timeout_seconds,
            runner=runner,
        )
        return self.store.verify_job(job.id, check_rec, self.worker_id)


class SSHRemoteManager:
    """Session manager for all configured SSH targets."""

    def __init__(
        self,
        *,
        targets: dict[str, TargetConfig | dict[str, Any]],
        password_resolver: Callable[[str, TargetConfig], str | None] | None = None,
        transport_factory: Any | None = None,
        cancellation: Any | None = None,
    ):
        self._targets_cfg = {name: coerce_target_config(val) for name, val in (targets or {}).items()}
        self._password_resolver = password_resolver
        self._transport_factory = transport_factory
        self._cancellation = cancellation
        self._lock = threading.RLock()
        self._instances: dict[str, SSHRemoteTarget] = {}

    def target_names(self) -> list[str]:
        return [name for name, cfg in self._targets_cfg.items() if cfg.kind == "ssh"]

    def get_target(self, name: str) -> SSHRemoteTarget:
        with self._lock:
            if name in self._instances:
                return self._instances[name]
            cfg = self._targets_cfg.get(name)
            if cfg is None or cfg.kind != "ssh":
                raise ValueError(f"Unknown or non-SSH target: {name}")
            pwd = self._password_resolver(name, cfg) if callable(self._password_resolver) else cfg.password
            inst = SSHRemoteTarget(
                name,
                cfg,
                password=pwd,
                transport_factory=self._transport_factory,
                cancellation=self._cancellation,
            )
            self._instances[name] = inst
            return inst

    def execute(
        self,
        target_name: str,
        command: str,
        *,
        timeout: int | None = None,
        environment: dict[str, Any] | None = None,
    ) -> tuple[int, str]:
        return self.get_target(target_name).execute(command, timeout=timeout, environment=environment)

    def resolve_env_paths(self, target_name: str, env_spec: dict[str, Any] | None) -> dict[str, Any] | None:
        return self.get_target(target_name).resolve_env_paths(env_spec)

    def check_remote_file(self, target_name: str, remote_path: str) -> bool:
        return self.get_target(target_name).check_remote_file(remote_path)

    def list_dir(self, target_name: str, path: str = ".") -> str:
        return self.get_target(target_name).list_dir(path)

    def read_text_lines(self, target_name: str, file_path: str, offset: int = 0, limit: int = 250) -> str:
        return self.get_target(target_name).read_text_lines(file_path, offset=offset, limit=limit)

    def search_text(
        self,
        target_name: str,
        query: str,
        path: str = ".",
        limit: int = 12,
        case_sensitive: bool = False,
    ) -> dict[str, Any]:
        return self.get_target(target_name).search_text(
            query, path=path, limit=limit, case_sensitive=case_sensitive
        )

    def run_diagnostic(self, target_name: str, **kwargs) -> dict[str, Any]:
        return self.get_target(target_name).run_diagnostic(**kwargs)

    def tail_diagnostic(self, target_name: str, run_id: str, max_bytes: int = 1600) -> tuple[str, str]:
        return self.get_target(target_name).tail_diagnostic(run_id, max_bytes=max_bytes)

    def tail_job(self, target_name: str, job_id: str, max_bytes: int = 1600) -> tuple[str, str]:
        return self.get_target(target_name).tail_job(job_id, max_bytes=max_bytes)

    def probe_remote_dataset(self, target_name: str, remote_path: str) -> dict[str, Any]:
        return self.get_target(target_name).probe_remote_dataset(remote_path)

    def environment_card(self, target_name: str) -> dict[str, Any]:
        return self.get_target(target_name).environment_card()

    def worker(
        self,
        store: SqliteResearchStore,
        artifacts: ArtifactStore,
        target_name: str,
        worker_id: str,
        *,
        max_archive_bytes: int | None = None,
    ) -> SSHExperimentWorker:
        return SSHExperimentWorker(
            store,
            artifacts,
            self.get_target(target_name),
            worker_id,
            max_archive_bytes=max_archive_bytes,
        )

    def close_all(self) -> None:
        with self._lock:
            for inst in self._instances.values():
                inst.close()
            self._instances.clear()


class HybridWorkerPool:
    """Thread pool dispatching each claimed job to local or SSH workers by spec.target."""

    def __init__(
        self,
        store: SqliteResearchStore,
        artifacts: ArtifactStore,
        root: Path,
        *,
        local_workers: int = 2,
        python_executable: str | None = None,
        max_archive_bytes: int = 40_000_000,
        ssh_manager: SSHRemoteManager | None = None,
        default_target: str = "local",
        targets: dict[str, TargetConfig] | None = None,
    ):
        self.store = store
        self.artifacts = artifacts
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.python_executable = python_executable
        self.max_archive_bytes = int(max_archive_bytes)
        self.ssh_manager = ssh_manager
        self.default_target = default_target or "local"
        self.targets = dict(targets or {})

        ssh_cap = sum(
            max(1, int(cfg.max_parallel_workers))
            for cfg in self.targets.values()
            if cfg.kind == "ssh"
        )
        total_workers = max(1, int(local_workers) + ssh_cap)
        self._executor = ThreadPoolExecutor(max_workers=total_workers, thread_name_prefix="evo-hybrid")
        self._lock = threading.Lock()
        self._futures: list[Future[Job | None]] = []
        self._worker_seq = 0
        self._target_semaphores: dict[str, threading.Semaphore] = {}
        self._target_semaphores["local"] = threading.Semaphore(max(1, int(local_workers)))
        for tname, cfg in self.targets.items():
            self._target_semaphores[tname] = threading.Semaphore(max(1, int(cfg.max_parallel_workers)))

    def _next_worker_id(self) -> str:
        with self._lock:
            self._worker_seq += 1
            return f"hybrid-worker-{self._worker_seq}"

    def _run_one(self, study_id: str | None = None) -> Job | None:
        from ...system.experiments.worker import LocalPythonWorker

        wid = self._next_worker_id()
        # Only claim targets whose per-target concurrency slot is free, or block briefly inside sem.
        job = self.store.claim(wid, study_id)
        if job is None:
            return None
        target_name = str(job.spec.get("target") or self.default_target or "local").strip() or "local"
        tcfg = self.targets.get(target_name)
        sem = self._target_semaphores.get(target_name) or self._target_semaphores["local"]
        with sem:
            if target_name != "local":
                if tcfg is None:
                    res = ExecutionResult("failed", None, {}, {}, f"Execution target '{target_name}' is not configured")
                    return self.store.finish_job(job.id, wid, document(res))
                if tcfg.kind == "ssh":
                    if self.ssh_manager is None:
                        res = ExecutionResult("failed", None, {}, {}, f"SSH manager not configured for target '{target_name}'")
                        return self.store.finish_job(job.id, wid, document(res))
                    cap_bytes = min(self.max_archive_bytes, int(tcfg.max_archive_bytes))
                    worker = self.ssh_manager.worker(
                        self.store,
                        self.artifacts,
                        target_name,
                        wid,
                        max_archive_bytes=cap_bytes,
                    )
                    return worker.execute_claimed(job)
                if tcfg.kind != "local":
                    res = ExecutionResult(
                        "failed",
                        None,
                        {},
                        {},
                        f"Unsupported target kind '{tcfg.kind}' for target '{target_name}'",
                    )
                    return self.store.finish_job(job.id, wid, document(res))

            local_worker = LocalPythonWorker(
                self.store,
                self.artifacts,
                self.root,
                wid,
                python_executable=self.python_executable,
                max_archive_bytes=self.max_archive_bytes,
            )
            try:
                result = local_worker.execute(job)
            except Exception as exc:
                result = ExecutionResult("failed", None, {}, {}, f"{type(exc).__name__}: {exc}")
            finished = self.store.finish_job(job.id, wid, document(result))
            if finished.status == "succeeded" and finished.spec.get("check_entrypoint"):
                check_rec = local_worker.run_check_script(
                    finished,
                    finished.spec["check_entrypoint"],
                    timeout_seconds=None,
                )
                finished = self.store.verify_job(finished.id, check_rec, wid)
            return finished

    def submit_async(self, study_id: str | None = None) -> Future[Job | None]:
        fut = self._executor.submit(self._run_one, study_id)
        with self._lock:
            self._futures.append(fut)
        return fut

    def wait_all(self, timeout: float | None = None) -> list[Job]:
        with self._lock:
            pending = list(self._futures)
        if not pending:
            return []
        done, not_done = wait_futures(pending, timeout=timeout)
        results: list[Job] = []
        for fut in done:
            res = fut.result()
            if res is not None:
                results.append(res)
        with self._lock:
            self._futures = list(not_done)
        return results

    def drain(self, study_id: str | None = None, max_jobs: int = 32) -> list[Job]:
        completed: list[Job] = []
        lock = threading.Lock()
        remaining = [max(1, int(max_jobs))]

        def _slot() -> None:
            while True:
                with lock:
                    if remaining[0] <= 0:
                        return
                    remaining[0] -= 1
                job = self._run_one(study_id)
                if job is None:
                    return
                with lock:
                    completed.append(job)

        futs = [self._executor.submit(_slot) for _ in range(max(1, len(self._target_semaphores)))]
        for fut in futs:
            fut.result()
        return completed

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=False)
