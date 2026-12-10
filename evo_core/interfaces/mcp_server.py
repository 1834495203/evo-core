"""Thin, strongly-typed operator service and stdio MCP server for EvoCore."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import RLock
import time
from typing import Any

from ..config import CoreConfig, load_config
from ..core.llm import ChatClient
from ..domain.models import LogTail, SteerKind
from ..sandbox import build_backend
from ..storage.store import ResearchStore
from .qa import CompanionQAAgent


@dataclass(frozen=True)
class RunHandle:
    run_dir: str
    workspace: str
    config_path: str
    pid: int
    log_file: str
    started_at: float
    command: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ExperimentBrief:
    id: str
    name: str
    status: str
    checks_passed: bool | None
    stdout_tail: str = ""
    stderr_tail: str = ""


@dataclass(frozen=True)
class RunStatusReport:
    study_id: str
    run_id: str
    status: str
    model_calls: int
    tool_calls_total: int
    input_tokens: int
    cached_input_tokens: int
    cache_hit_rate: float
    elapsed_seconds: float
    experiments: list[ExperimentBrief] = field(default_factory=list)
    recent_notes: list[dict[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class SteerReceipt:
    study_id: str
    command_id: str
    kind: str
    text: str
    status: str


@dataclass(frozen=True)
class AskResponse:
    study_id: str
    as_of: str
    event_cursor: int
    mode: str
    answer: str


@dataclass(frozen=True)
class RunListItem:
    name: str
    run_dir: str
    run_id: str
    status: str
    model_calls: int
    experiments_total: int
    experiments_running: int


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


class EvoCoreOperator:
    """Reusable host-side operator service backing both MCP and Python callers."""

    def __init__(self, default_config: str | Path | None = None) -> None:
        self.default_config = str(default_config) if default_config else None
        self._lock = RLock()
        self._stores: dict[str, ResearchStore] = {}
        self._qa_clients: dict[str, ChatClient] = {}

    def close(self) -> None:
        with self._lock:
            self._stores.clear()
            self._qa_clients.clear()

    def _get_store(self, run_dir: str | Path) -> tuple[ResearchStore, str, Path]:
        root = Path(run_dir).resolve()
        sys_root = root / "system" if (root / "system" / "research.sqlite3").is_file() else root
        if not (sys_root / "research.sqlite3").is_file():
            raise FileNotFoundError(f"No research.sqlite3 found under {root}")
        key = str(sys_root)
        with self._lock:
            store = self._stores.get(key)
            if store is None:
                store = ResearchStore(sys_root)
                self._stores[key] = store

        actual_run_dir = root if sys_root != root else root.parent
        study_id = ""
        for fname in ("summary.json", "live_snapshot.json", "state.json"):
            data = _read_json(actual_run_dir / fname)
            study_id = str(data.get("study_id") or (data.get("study") or {}).get("id") or "")
            if study_id:
                break
        if not study_id:
            studies = store.list_studies()
            if not studies:
                raise ValueError(f"No studies found in {sys_root}")
            study_id = studies[0].id
        return store, study_id, actual_run_dir

    def _resolve_config_path(self, actual_run_dir: Path, config_path: str | None) -> str | None:
        if config_path:
            return str(Path(config_path).resolve())
        launcher = _read_json(actual_run_dir / "launcher.json")
        if launcher.get("config_path"):
            return str(launcher["config_path"])
        if self.default_config:
            return str(Path(self.default_config).resolve())
        default = Path.cwd() / "config.default.yaml"
        return str(default.resolve()) if default.is_file() else None

    def _tail_job(self, actual_run_dir: Path, job_id: str, *, max_bytes: int, config_path: str | None) -> LogTail:
        cfg_file = self._resolve_config_path(actual_run_dir, config_path)
        cfg = load_config(cfg_file) if cfg_file and Path(cfg_file).is_file() else CoreConfig()
        backend = build_backend(
            cfg.sandbox,
            workspace=Path(cfg.workspace).resolve(),
            executions_dir=actual_run_dir / "executions",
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
        popen_kwargs: dict[str, Any] = {"cwd": str(Path.cwd()), "stdin": subprocess.DEVNULL}
        if os.name == "nt":
            popen_kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "DETACHED_PROCESS", 0)
            )
        else:
            popen_kwargs["start_new_session"] = True

        with log_path.open("ab") as fh:
            proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, **popen_kwargs)

        handle = RunHandle(
            run_dir=str(rdir),
            workspace=ws,
            config_path=cfg_file,
            pid=int(proc.pid),
            log_file=str(log_path),
            started_at=time.time(),
            command=cmd,
        )
        (rdir / "launcher.json").write_text(json.dumps(asdict(handle), ensure_ascii=False, indent=2), encoding="utf-8")
        return handle

    def status(
        self,
        run_dir: str,
        *,
        include_tails: bool = True,
        max_tail_bytes: int = 1600,
        config_path: str | None = None,
    ) -> RunStatusReport:
        store, study_id, actual_run_dir = self._get_store(run_dir)
        snap = store.snapshot(study_id)
        live = _read_json(actual_run_dir / "live_snapshot.json")
        rt = live.get("runtime") or _read_json(actual_run_dir / "summary.json")

        inp = int(rt.get("input_tokens") or 0)
        cached = int(rt.get("cached_input_tokens") or 0)
        hit_rate = round((cached / inp) * 100.0, 2) if inp > 0 else 0.0

        exps: list[ExperimentBrief] = []
        for e in snap.get("experiments") or []:
            st = str(e.get("status") or "")
            tail = self._tail_job(actual_run_dir, e["id"], max_bytes=max_tail_bytes, config_path=config_path) if (include_tails and st == "running") else LogTail(e["id"])
            exps.append(
                ExperimentBrief(
                    id=e["id"],
                    name=str((e.get("spec") or {}).get("name") or ""),
                    status=st,
                    checks_passed=e.get("checks_passed"),
                    stdout_tail=tail.stdout_tail,
                    stderr_tail=tail.stderr_tail,
                )
            )

        notes = [
            {"id": n["id"], "kind": n["kind"], "text": str(n["text"])[:240]}
            for n in (snap.get("notes") or [])[-5:]
        ]
        return RunStatusReport(
            study_id=study_id,
            run_id=str(rt.get("run_id") or ""),
            status=str(rt.get("status") or snap["study"]["status"]),
            model_calls=int(rt.get("model_calls") or 0),
            tool_calls_total=int(rt.get("tool_calls_total") or 0),
            input_tokens=inp,
            cached_input_tokens=cached,
            cache_hit_rate=hit_rate,
            elapsed_seconds=float(rt.get("elapsed_seconds") or 0.0),
            experiments=exps,
            recent_notes=notes,
        )

    def tail_experiment(
        self, run_dir: str, job_id: str, *, max_bytes: int = 4000, config_path: str | None = None
    ) -> LogTail:
        _, _, actual_run_dir = self._get_store(run_dir)
        return self._tail_job(actual_run_dir, job_id, max_bytes=max_bytes, config_path=config_path)

    def ask(
        self, run_dir: str, question: str, *, no_llm: bool = False, config_path: str | None = None
    ) -> AskResponse:
        store, study_id, actual_run_dir = self._get_store(run_dir)
        llm_client: ChatClient | None = None
        model_name: str | None = None
        cfg_file = self._resolve_config_path(actual_run_dir, config_path)
        cfg = load_config(cfg_file) if cfg_file and Path(cfg_file).is_file() else CoreConfig()

        if not no_llm:
            model_name = cfg.effective_aux_model()
            cache_key = f"{cfg_file or 'default'}::{model_name}"
            with self._lock:
                llm_client = self._qa_clients.get(cache_key)
                if llm_client is None:
                    api_key, base_url = cfg.resolved_api_credentials()
                    llm_client = ChatClient(
                        api_key=api_key,
                        base_url=base_url,
                        default_model=model_name,
                        thinking="disabled",
                        timeout=60.0,
                    )
                    self._qa_clients[cache_key] = llm_client

        qa = CompanionQAAgent(store, llm_client=llm_client, model=model_name, prompts_dir=cfg.prompts_dir)
        ans = qa.answer(study_id, question, use_llm=not no_llm)
        return AskResponse(
            study_id=study_id,
            as_of=str(ans["as_of"]),
            event_cursor=int(ans["event_cursor"]),
            mode=str(ans["mode"]),
            answer=str(ans["answer"]),
        )

    def steer(self, run_dir: str, kind: SteerKind, text: str = "") -> SteerReceipt:
        store, study_id, _ = self._get_store(run_dir)
        cmd = store.add_command(study_id, kind, text)
        return SteerReceipt(study_id=study_id, command_id=cmd.id, kind=cmd.kind, text=cmd.text, status=cmd.status)

    def list_runs(self, runs_root: str = "runs") -> list[RunListItem]:
        root = Path(runs_root).resolve()
        if not root.is_dir():
            return []
        items: list[RunListItem] = []
        for cand in sorted(root.iterdir()):
            if not cand.is_dir():
                continue
            rm = cand / "run_meta" if (cand / "run_meta").is_dir() else cand
            if not ((rm / "system" / "research.sqlite3").is_file() or (rm / "research.sqlite3").is_file()):
                continue
            live = _read_json(rm / "live_snapshot.json")
            rt = live.get("runtime") or _read_json(rm / "summary.json")
            exps = live.get("experiments") or []
            items.append(
                RunListItem(
                    name=cand.name,
                    run_dir=str(rm),
                    run_id=str(rt.get("run_id") or ""),
                    status=str(rt.get("status") or "unknown"),
                    model_calls=int(rt.get("model_calls") or 0),
                    experiments_total=len(exps),
                    experiments_running=sum(1 for e in exps if e.get("status") == "running"),
                )
            )
        return items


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
    ) -> dict[str, Any]:
        """Launch an autonomous EvoCore research run asynchronously in a detached process."""
        return asdict(
            operator.start_run(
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
        )

    @mcp.tool()
    def evocore_status(
        run_dir: str,
        include_tails: bool = True,
        max_tail_bytes: int = 1600,
        config_path: str | None = None,
    ) -> dict[str, Any]:
        """Inspect live study status, cache metrics, experiments, and live stdout/stderr tails."""
        return asdict(
            operator.status(
                run_dir,
                include_tails=include_tails,
                max_tail_bytes=max_tail_bytes,
                config_path=config_path,
            )
        )

    @mcp.tool()
    def evocore_tail_experiment(
        run_dir: str,
        job_id: str,
        max_bytes: int = 4000,
        config_path: str | None = None,
    ) -> dict[str, Any]:
        """Fetch live stdout/stderr tail for an experiment."""
        return asdict(
            operator.tail_experiment(
                run_dir,
                job_id,
                max_bytes=max_bytes,
                config_path=config_path,
            )
        )

    @mcp.tool()
    def evocore_ask(
        run_dir: str,
        question: str,
        no_llm: bool = False,
        config_path: str | None = None,
    ) -> dict[str, Any]:
        """Ask the read-only Companion Q&A Agent about progress, evidence, or results."""
        return asdict(
            operator.ask(
                run_dir,
                question,
                no_llm=no_llm,
                config_path=config_path,
            )
        )

    @mcp.tool()
    def evocore_steer(
        run_dir: str,
        kind: SteerKind,
        text: str = "",
    ) -> dict[str, Any]:
        """Send a suggestion, change_direction, pause, or resume command to a study."""
        return asdict(operator.steer(run_dir, kind, text))

    @mcp.tool()
    def evocore_list_runs(runs_root: str = "runs") -> list[dict[str, Any]]:
        """List EvoCore runs under a runs directory."""
        return [asdict(item) for item in operator.list_runs(runs_root)]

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
