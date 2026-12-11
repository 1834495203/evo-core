"""Strongly-typed EvoCoreOperator service and MCP server (zero untyped dicts)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
from threading import RLock
import time

from langchain_core.language_models.chat_models import BaseChatModel

from ..config import CoreConfig, OperatorPolicyConfig, ThinkingMode, load_config
from ..core.llm import build_chat_model
from ..domain.models import (
    AskResponse,
    ExperimentBrief,
    JobState,
    LogTail,
    NoteBrief,
    RunHandle,
    RunListItem,
    RunStatusReport,
    SteerKind,
    SteerReceipt,
    StudyStatus,
)
from ..prompts import PromptCatalog
from ..sandbox import build_backend
from ..storage.checkpoint import RunCheckpointStore
from ..storage.store import ResearchStore
from .qa import CompanionQAAgent


@dataclass(frozen=True)
class _CachedStoreEntry:
    key: str
    store: ResearchStore


@dataclass(frozen=True)
class _CachedModelEntry:
    key: str
    model: BaseChatModel


class EvoCoreOperator:
    """Reusable host-side operator service backing both MCP and Python callers."""

    def __init__(
        self,
        default_config: str | Path | None = None,
        *,
        policy: OperatorPolicyConfig | None = None,
    ) -> None:
        self.default_config = str(default_config) if default_config else None
        self._policy = policy or OperatorPolicyConfig()
        self._lock = RLock()
        self._stores: list[_CachedStoreEntry] = []
        self._qa_models: list[_CachedModelEntry] = []

    def close(self) -> None:
        with self._lock:
            self._stores.clear()
            self._qa_models.clear()

    def _find_or_open_store(self, sys_root: Path, cfg: CoreConfig) -> ResearchStore:
        key = str(sys_root)
        with self._lock:
            for item in self._stores:
                if item.key == key:
                    return item.store
            created = ResearchStore(
                sys_root,
                busy_timeout_seconds=cfg.runtime_policy.sqlite_busy_timeout_seconds,
                task_preview_chars=cfg.runtime_policy.study_event_preview_chars,
            )
            self._stores.append(_CachedStoreEntry(key=key, store=created))
            return created

    def _resolve_run_context(
        self,
        run_dir: str | Path,
        config_path: str | None = None,
    ) -> tuple[ResearchStore, RunCheckpointStore, str, Path, CoreConfig]:
        root = Path(run_dir).resolve()
        sys_root = root / "system" if (root / "system" / "research.sqlite3").is_file() else root
        if not (sys_root / "research.sqlite3").is_file():
            raise FileNotFoundError(f"No research.sqlite3 found under {root}")

        actual_run_dir = root if sys_root != root else root.parent
        ckpt = RunCheckpointStore(actual_run_dir)
        cfg = self._load_effective_config(ckpt, config_path)
        store = self._find_or_open_store(sys_root, cfg)

        summary = ckpt.load_summary()
        live = ckpt.load_live_snapshot()
        study_id = ""
        if summary is not None and summary.study_id:
            study_id = summary.study_id
        elif live is not None:
            study_id = live.study.id
        else:
            state = ckpt.load_state()
            if state is not None:
                study_id = state.runtime.study_id

        if not study_id:
            studies = store.list_studies()
            if not studies:
                raise ValueError(f"No studies found in {sys_root}")
            study_id = studies[0].id
        return store, ckpt, study_id, actual_run_dir, cfg

    def _resolve_config_path(self, ckpt: RunCheckpointStore, config_path: str | None) -> str | None:
        if config_path:
            return str(Path(config_path).resolve())
        launcher = ckpt.load_launcher()
        if launcher is not None and launcher.config_path:
            return launcher.config_path
        if self.default_config:
            return str(Path(self.default_config).resolve())
        default = Path.cwd() / "config.default.yaml"
        return str(default.resolve()) if default.is_file() else None

    def _load_effective_config(self, ckpt: RunCheckpointStore, config_path: str | None) -> CoreConfig:
        cfg_file = self._resolve_config_path(ckpt, config_path)
        return load_config(cfg_file) if cfg_file and Path(cfg_file).is_file() else CoreConfig()

    def _tail_job(self, actual_run_dir: Path, cfg: CoreConfig, job_id: str, *, max_bytes: int) -> LogTail:
        backend = build_backend(
            cfg.sandbox,
            workspace=Path(cfg.workspace).resolve(),
            executions_dir=actual_run_dir / "executions",
            experiment_policy=cfg.experiment_policy,
        )
        try:
            return backend.tail_job(job_id, max_bytes=max_bytes)
        finally:
            backend.close()

    def start_run(
        self,
        *,
        workspace: str,
        run_dir: str,
        prompt: str | None = None,
        prompt_file: str | None = None,
        config_path: str | None = None,
        rubric: str | None = None,
        model: str | None = None,
        max_calls: int | None = None,
        resume: bool = False,
    ) -> RunHandle:
        if not prompt and not prompt_file:
            raise ValueError("Provide either 'prompt' or 'prompt_file'.")
        cfg_file = str(Path(config_path or self.default_config or "config.default.yaml").resolve())
        ws = str(Path(workspace).resolve())
        rdir = Path(run_dir).resolve()
        rdir.mkdir(parents=True, exist_ok=True)

        cmd = [sys.executable, "-m", "evo_core", "run", "--config", cfg_file, "--workspace", ws, "--run-dir", str(rdir)]
        if prompt_file:
            cmd.extend(["--prompt-file", str(Path(prompt_file).resolve())])
        elif prompt:
            cmd.extend(["--prompt", prompt])
        if rubric:
            cmd.extend(["--rubric", rubric])
        if model:
            cmd.extend(["--model", model])
        if max_calls is not None:
            cmd.extend(["--max-calls", str(max_calls)])
        if resume:
            cmd.append("--resume")

        log_path = rdir / "mcp_run.log"
        with log_path.open("ab") as fh:
            if os.name == "nt":
                flags = int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)) | int(
                    getattr(subprocess, "DETACHED_PROCESS", 0)
                )
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(Path.cwd()),
                    stdin=subprocess.DEVNULL,
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    creationflags=flags,
                )
            else:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(Path.cwd()),
                    stdin=subprocess.DEVNULL,
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )

        handle = RunHandle(
            run_dir=str(rdir),
            workspace=ws,
            config_path=cfg_file,
            pid=int(proc.pid),
            log_file=str(log_path),
            started_at=time.time(),
            command=tuple(cmd),
        )
        RunCheckpointStore(rdir).save_launcher(handle)
        return handle

    def status(
        self,
        run_dir: str,
        *,
        include_tails: bool = True,
        max_tail_bytes: int | None = None,
        config_path: str | None = None,
    ) -> RunStatusReport:
        store, ckpt, study_id, actual_run_dir, cfg = self._resolve_run_context(run_dir, config_path)
        eff_tail_bytes = cfg.operator_policy.status_tail_max_bytes if max_tail_bytes is None else max_tail_bytes
        snap = store.snapshot(study_id)
        live = ckpt.load_live_snapshot()
        rt = (live.runtime if live is not None else None) or ckpt.load_summary()

        inp = rt.input_tokens if rt is not None else 0
        cached = rt.cached_input_tokens if rt is not None else 0
        hit_rate = round((cached / inp) * 100.0, 2) if inp > 0 else 0.0

        exps: list[ExperimentBrief] = []
        for exp in snap.experiments:
            tail = (
                self._tail_job(actual_run_dir, cfg, exp.id, max_bytes=eff_tail_bytes)
                if (include_tails and exp.status == JobState.RUNNING)
                else LogTail(job_id=exp.id)
            )
            exps.append(
                ExperimentBrief(
                    id=exp.id,
                    name=exp.spec.name,
                    status=exp.status,
                    checks_passed=exp.checks_passed,
                    stdout_tail=tail.stdout_tail,
                    stderr_tail=tail.stderr_tail,
                )
            )

        notes_cap = cfg.operator_policy.status_recent_notes_count
        preview_cap = cfg.operator_policy.status_note_preview_chars
        notes = tuple(
            NoteBrief(id=n.id, kind=n.kind, text=n.text[:preview_cap])
            for n in snap.notes[-notes_cap:]
        )

        return RunStatusReport(
            study_id=study_id,
            run_id=rt.run_id if rt is not None else "",
            status=rt.status if rt is not None else snap.study.status,
            model_calls=rt.model_calls if rt is not None else 0,
            tool_calls_total=rt.tool_calls_total if rt is not None else 0,
            input_tokens=inp,
            cached_input_tokens=cached,
            cache_hit_rate=hit_rate,
            elapsed_seconds=rt.elapsed_seconds if rt is not None else 0.0,
            experiments=tuple(exps),
            recent_notes=notes,
        )

    def tail_experiment(
        self,
        run_dir: str,
        job_id: str,
        *,
        max_bytes: int | None = None,
        config_path: str | None = None,
    ) -> LogTail:
        _, _, _, actual_run_dir, cfg = self._resolve_run_context(run_dir, config_path)
        eff_bytes = cfg.operator_policy.experiment_tail_max_bytes if max_bytes is None else max_bytes
        return self._tail_job(actual_run_dir, cfg, job_id, max_bytes=eff_bytes)

    def _resolve_qa_model(self, cfg: CoreConfig, cfg_file: str | None) -> BaseChatModel:
        model_name = cfg.effective_aux_model()
        cache_key = f"{cfg_file or 'default'}::{model_name}"
        with self._lock:
            for item in self._qa_models:
                if item.key == cache_key:
                    return item.model
            creds = cfg.resolved_api_credentials()
            created = build_chat_model(
                api_key=creds.api_key,
                base_url=creds.base_url,
                model=model_name,
                thinking=ThinkingMode.DISABLED,
                temperature=cfg.temperature,
                max_output_tokens=cfg.qa_policy.max_output_tokens,
                timeout=cfg.qa_policy.request_timeout_seconds,
                max_retries=cfg.max_retries,
            )
            self._qa_models.append(_CachedModelEntry(key=cache_key, model=created))
            return created

    def ask(
        self,
        run_dir: str,
        question: str,
        *,
        no_llm: bool = False,
        config_path: str | None = None,
    ) -> AskResponse:
        store, ckpt, study_id, _, cfg = self._resolve_run_context(run_dir, config_path)
        cfg_file = self._resolve_config_path(ckpt, config_path)
        qa_model = None if no_llm else self._resolve_qa_model(cfg, cfg_file)
        qa = CompanionQAAgent(
            repository=store,
            prompt_catalog=PromptCatalog(cfg.prompts_dir),
            policy=cfg.qa_policy,
            chat_model=qa_model,
        )
        return qa.answer(study_id, question, use_llm=not no_llm)

    def steer(self, run_dir: str, kind: SteerKind | str, text: str = "") -> SteerReceipt:
        steer_kind = kind if isinstance(kind, SteerKind) else SteerKind(kind)
        store, _, study_id, _, _ = self._resolve_run_context(run_dir)
        cmd = store.add_command(study_id, steer_kind, text)
        return SteerReceipt(
            study_id=study_id,
            command_id=cmd.id,
            kind=cmd.kind,
            text=cmd.text,
            status=cmd.status,
        )

    def list_runs(self, runs_root: str = "runs") -> tuple[RunListItem, ...]:
        root = Path(runs_root).resolve()
        if not root.is_dir():
            return ()
        items: list[RunListItem] = []
        for cand in sorted(root.iterdir()):
            if not cand.is_dir():
                continue
            rm = cand / "run_meta" if (cand / "run_meta").is_dir() else cand
            if not ((rm / "system" / "research.sqlite3").is_file() or (rm / "research.sqlite3").is_file()):
                continue
            ckpt = RunCheckpointStore(rm)
            live = ckpt.load_live_snapshot()
            rt = (live.runtime if live is not None else None) or ckpt.load_summary()
            exps = live.experiments if live is not None else ()
            items.append(
                RunListItem(
                    name=cand.name,
                    run_dir=str(rm),
                    run_id=rt.run_id if rt is not None else "",
                    status=rt.status if rt is not None else StudyStatus.UNKNOWN,
                    model_calls=rt.model_calls if rt is not None else 0,
                    experiments_total=len(exps),
                    experiments_running=sum(1 for e in exps if e.status == JobState.RUNNING),
                )
            )
        return tuple(items)


def create_mcp_server(default_config: str | None = None):
    from mcp.server.mcpserver import MCPServer

    operator = EvoCoreOperator(default_config=default_config)
    mcp = MCPServer("evocore-operator")

    @mcp.tool()
    def evocore_start_run(
        workspace: str,
        run_dir: str,
        prompt: str | None = None,
        prompt_file: str | None = None,
        config_path: str | None = None,
        rubric: str | None = None,
        model: str | None = None,
        max_calls: int | None = None,
        resume: bool = False,
    ) -> RunHandle:
        """Launch an autonomous EvoCore research run asynchronously in a detached process."""
        return operator.start_run(
            workspace=workspace,
            run_dir=run_dir,
            prompt=prompt,
            prompt_file=prompt_file,
            config_path=config_path,
            rubric=rubric,
            model=model,
            max_calls=max_calls,
            resume=resume,
        )

    @mcp.tool()
    def evocore_status(
        run_dir: str,
        include_tails: bool = True,
        max_tail_bytes: int = 1600,
        config_path: str | None = None,
    ) -> RunStatusReport:
        """Inspect live study status, cache metrics, experiments, and live stdout/stderr tails."""
        return operator.status(
            run_dir,
            include_tails=include_tails,
            max_tail_bytes=max_tail_bytes,
            config_path=config_path,
        )

    @mcp.tool()
    def evocore_tail_experiment(
        run_dir: str,
        job_id: str,
        max_bytes: int = 4000,
        config_path: str | None = None,
    ) -> LogTail:
        """Fetch live stdout/stderr tail for an experiment."""
        return operator.tail_experiment(
            run_dir,
            job_id,
            max_bytes=max_bytes,
            config_path=config_path,
        )

    @mcp.tool()
    def evocore_ask(
        run_dir: str,
        question: str,
        no_llm: bool = False,
        config_path: str | None = None,
    ) -> AskResponse:
        """Ask the read-only Companion Q&A Agent about progress, evidence, or results."""
        return operator.ask(
            run_dir,
            question,
            no_llm=no_llm,
            config_path=config_path,
        )

    @mcp.tool()
    def evocore_steer(
        run_dir: str,
        kind: SteerKind,
        text: str = "",
    ) -> SteerReceipt:
        """Send a suggestion, change_direction, pause, or resume command to a study."""
        return operator.steer(run_dir, kind, text)

    @mcp.tool()
    def evocore_list_runs(runs_root: str = "runs") -> tuple[RunListItem, ...]:
        """List EvoCore runs under a runs directory."""
        return operator.list_runs(runs_root)

    return mcp, operator


def serve(
    default_config: str | None = None,
    *,
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8770,
) -> None:
    mcp, operator = create_mcp_server(default_config=default_config)
    try:
        if transport == "streamable-http":
            mcp.run(transport="streamable-http", host=host, port=port)
        elif transport == "sse":
            mcp.run(transport="sse", host=host, port=port)
        else:
            mcp.run(transport="stdio")
    finally:
        operator.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run EvoCore Operator MCP Server.")
    parser.add_argument("--config", help="Optional default YAML config path")
    parser.add_argument("--transport", choices=["stdio", "streamable-http", "sse"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args(argv)
    serve(default_config=args.config, transport=args.transport, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
