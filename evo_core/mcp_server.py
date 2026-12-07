"""Thin, strongly-typed operator service and stdio MCP server for EvoCore.

Exposes asynchronous run creation, live status (including remote SSH stdout/stderr tails),
warm read-only Companion Q&A, and mid-run steering without port binding or CLI cold starts.
"""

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
from typing import Any, Literal

from .application.targets import resolve_target, resolve_target_password
from .config import CoreConfig, TargetConfig, load_config
from .llm import ChatClient
from .system.bootstrap import ResearchSystem, build_system
from .system.interaction.qa import CompanionQAAgent

SteerKind = Literal["suggestion", "change_direction", "pause", "resume"]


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
class ExperimentTail:
    job_id: str
    target: str
    status: str
    stdout_tail: str
    stderr_tail: str


@dataclass(frozen=True)
class ExperimentBrief:
    id: str
    name: str
    status: str
    checks_passed: bool | None
    target: str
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


def _resolve_sys_root(run_dir: Path) -> tuple[Path, Path]:
    root = run_dir.resolve()
    if (root / "system" / "research.sqlite3").is_file():
        return root / "system", root
    if (root / "research.sqlite3").is_file():
        parent = root.parent if (root.parent / "state.json").is_file() else root
        return root, parent
    raise FileNotFoundError(f"No research.sqlite3 found under {root} or {root / 'system'}")


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _tail_local_file(path: Path, max_bytes: int) -> str:
    if not path.is_file():
        return ""
    try:
        with path.open("rb") as fh:
            fh.seek(max(0, path.stat().st_size - max_bytes))
            return fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


class EvoCoreOperator:
    """Reusable, strongly-typed operator service backing both MCP and Python callers."""

    def __init__(self, default_config: str | Path | None = None) -> None:
        self.default_config = str(default_config) if default_config else None
        self._lock = RLock()
        self._systems: dict[str, ResearchSystem] = {}
        self._ssh_managers: dict[str, Any] = {}
        self._qa_clients: dict[str, ChatClient] = {}

    def close(self) -> None:
        with self._lock:
            for mgr in self._ssh_managers.values():
                try:
                    mgr.close_all()
                except Exception:
                    pass
            self._ssh_managers.clear()
            self._systems.clear()
            self._qa_clients.clear()

    def _get_system(self, run_dir: str | Path) -> tuple[ResearchSystem, str, Path]:
        sys_root, actual_run_dir = _resolve_sys_root(Path(run_dir))
        key = str(sys_root)
        with self._lock:
            system = self._systems.get(key)
            if system is None:
                system = build_system(sys_root)
                self._systems[key] = system

        study_id = ""
        for fname in ("summary.json", "state.json", "live_snapshot.json"):
            data = _read_json_safe(actual_run_dir / fname)
            study_id = str(
                data.get("study_id")
                or (data.get("study") or {}).get("id")
                or ""
            )
            if study_id:
                break
        if not study_id:
            studies = system.store.list_studies()
            if not studies:
                raise ValueError(f"No studies found in {sys_root}")
            study_id = str(studies[0]["id"])
        return system, study_id, actual_run_dir

    def _resolve_config_path(self, actual_run_dir: Path, config_path: str | None) -> str | None:
        if config_path:
            return str(Path(config_path).resolve())
        launcher = _read_json_safe(actual_run_dir / "launcher.json")
        if launcher.get("config_path"):
            return str(launcher["config_path"])
        if self.default_config:
            return str(Path(self.default_config).resolve())
        cwd_default = Path.cwd() / "config.default.yaml"
        if cwd_default.is_file():
            return str(cwd_default.resolve())
        return None

    def _get_ssh_manager(self, cfg: CoreConfig, cfg_key: str) -> Any | None:
        if not any(t.kind == "ssh" for t in cfg.targets.values()):
            return None
        with self._lock:
            mgr = self._ssh_managers.get(cfg_key)
            if mgr is None:
                from .modules.ssh_remote import SSHRemoteManager

                mgr = SSHRemoteManager(
                    targets=cfg.targets,
                    password_resolver=lambda name, tcfg: resolve_target_password(cfg, name, tcfg),
                )
                self._ssh_managers[cfg_key] = mgr
            return mgr

    def _tail_job(
        self,
        system: ResearchSystem,
        actual_run_dir: Path,
        job_dict: dict[str, Any],
        *,
        max_bytes: int,
        config_path: str | None = None,
    ) -> tuple[str, str, str]:
        job_id = str(job_dict.get("id") or "")
        spec = job_dict.get("spec") or {}
        req_target = spec.get("target")
        cfg_file = self._resolve_config_path(actual_run_dir, config_path)
        target_name = str(req_target or "local")
        tcfg = TargetConfig(kind="local")

        if cfg_file and Path(cfg_file).is_file():
            try:
                cfg = load_config(cfg_file)
                target_name, tcfg = resolve_target(cfg, req_target)
                if tcfg.kind == "ssh":
                    mgr = self._get_ssh_manager(cfg, cfg_file)
                    if mgr is not None:
                        out_t, err_t = mgr.tail_job(target_name, job_id, max_bytes=max_bytes)
                        return target_name, out_t, err_t
            except Exception:
                pass

        # Fallback: local execution logs
        base = Path(system.root)
        for cand_base in (base / "experiments" / "executions", base / "executions"):
            cand_root = cand_base / job_id
            if cand_root.is_dir():
                return (
                    target_name,
                    _tail_local_file(cand_root / "stdout.log", max_bytes),
                    _tail_local_file(cand_root / "stderr.log", max_bytes),
                )
        return target_name, "", ""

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
        cfg_file = config_path or self.default_config or "config.default.yaml"
        resolved_cfg = str(Path(cfg_file).resolve())
        resolved_ws = str(Path(workspace).resolve())
        resolved_run_dir = Path(run_dir).resolve()
        resolved_run_dir.mkdir(parents=True, exist_ok=True)

        cmd: list[str] = [
            sys.executable,
            "-m",
            "evo_core",
            "run",
            "--config",
            resolved_cfg,
            "--workspace",
            resolved_ws,
            "--run-dir",
            str(resolved_run_dir),
        ]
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

        log_path = resolved_run_dir / "mcp_run.log"
        popen_kwargs: dict[str, Any] = {
            "cwd": str(Path.cwd()),
            "stdin": subprocess.DEVNULL,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "DETACHED_PROCESS", 0)
            )
        else:
            popen_kwargs["start_new_session"] = True

        with log_path.open("ab") as log_fh:
            proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, **popen_kwargs)

        handle = RunHandle(
            run_dir=str(resolved_run_dir),
            workspace=resolved_ws,
            config_path=resolved_cfg,
            pid=int(proc.pid),
            log_file=str(log_path),
            started_at=time.time(),
            command=cmd,
        )
        (resolved_run_dir / "launcher.json").write_text(
            json.dumps(asdict(handle), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return handle

    def status(
        self,
        run_dir: str,
        *,
        include_tails: bool = True,
        max_tail_bytes: int = 1600,
        config_path: str | None = None,
    ) -> RunStatusReport:
        system, study_id, actual_run_dir = self._get_system(run_dir)
        snap = system.queries.snapshot(study_id)
        live = _read_json_safe(actual_run_dir / "live_snapshot.json")
        runtime = live.get("runtime") or _read_json_safe(actual_run_dir / "summary.json")

        inp = int(runtime.get("input_tokens") or 0)
        cached = int(runtime.get("cached_input_tokens") or 0)
        hit_rate = round((cached / inp) * 100.0, 2) if inp > 0 else 0.0

        exp_briefs: list[ExperimentBrief] = []
        raw_jobs = snap.get("jobs") or snap.get("experiments") or live.get("experiments") or []
        for job in raw_jobs:
            jdict = dict(job)
            status = str(jdict.get("status") or "")
            spec = jdict.get("spec") or {}
            target_name = str(spec.get("target") or "default")
            out_t, err_t = "", ""
            if include_tails and status == "running":
                target_name, out_t, err_t = self._tail_job(
                    system,
                    actual_run_dir,
                    jdict,
                    max_bytes=max_tail_bytes,
                    config_path=config_path,
                )
            exp_briefs.append(
                ExperimentBrief(
                    id=str(jdict.get("id") or ""),
                    name=str(jdict.get("name") or jdict.get("display_name") or spec.get("name") or ""),
                    status=status,
                    checks_passed=jdict.get("checks_passed"),
                    target=target_name,
                    stdout_tail=out_t,
                    stderr_tail=err_t,
                )
            )

        notes = snap.get("records") or snap.get("notes") or live.get("notes") or []
        recent_notes = [
            {
                "id": str(n.get("id") or ""),
                "kind": str(n.get("kind") or ""),
                "text": str(n.get("text") or "")[:240],
            }
            for n in notes[-5:]
        ]

        return RunStatusReport(
            study_id=study_id,
            run_id=str(runtime.get("run_id") or ""),
            status=str(runtime.get("status") or (snap.get("study") or {}).get("status") or ""),
            model_calls=int(runtime.get("model_calls") or 0),
            tool_calls_total=int(runtime.get("tool_calls_total") or 0),
            input_tokens=inp,
            cached_input_tokens=cached,
            cache_hit_rate=hit_rate,
            elapsed_seconds=float(runtime.get("elapsed_seconds") or 0.0),
            experiments=exp_briefs,
            recent_notes=recent_notes,
        )

    def tail_experiment(
        self,
        run_dir: str,
        job_id: str,
        *,
        max_bytes: int = 4000,
        config_path: str | None = None,
    ) -> ExperimentTail:
        system, study_id, actual_run_dir = self._get_system(run_dir)
        snap = system.queries.snapshot(study_id)
        raw_jobs = snap.get("jobs") or snap.get("experiments") or []
        match = next(
            (dict(j) for j in raw_jobs if str(j.get("id")) == job_id),
            None,
        )
        if match is None:
            raise KeyError(f"Experiment '{job_id}' not found in study '{study_id}'.")
        target_name, out_t, err_t = self._tail_job(
            system,
            actual_run_dir,
            match,
            max_bytes=max_bytes,
            config_path=config_path,
        )
        return ExperimentTail(
            job_id=job_id,
            target=target_name,
            status=str(match.get("status") or ""),
            stdout_tail=out_t,
            stderr_tail=err_t,
        )

    def ask(
        self,
        run_dir: str,
        question: str,
        *,
        no_llm: bool = False,
        config_path: str | None = None,
    ) -> AskResponse:
        system, study_id, actual_run_dir = self._get_system(run_dir)
        launcher = _read_json_safe(actual_run_dir / "launcher.json")
        summary = _read_json_safe(actual_run_dir / "summary.json")
        ws_raw = launcher.get("workspace") or summary.get("workspace")
        ws_path = Path(ws_raw).resolve() if ws_raw else None

        llm_client: ChatClient | None = None
        model_name: str | None = None
        if not no_llm:
            cfg_file = self._resolve_config_path(actual_run_dir, config_path)
            cfg = load_config(cfg_file) if cfg_file else CoreConfig()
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

        qa = CompanionQAAgent(
            system.queries,
            system.events,
            system.artifacts,
            ws_path,
            llm_client=llm_client,
            model=model_name,
        )
        ans = qa.answer(study_id, question, use_llm=not no_llm)
        return AskResponse(
            study_id=study_id,
            as_of=str(ans.get("as_of") or ""),
            event_cursor=int(ans.get("event_cursor") or 0),
            mode=str(ans.get("mode") or ("deterministic" if no_llm else "llm")),
            answer=str(ans.get("answer") or ""),
        )

    def steer(self, run_dir: str, kind: SteerKind, text: str = "") -> SteerReceipt:
        system, study_id, _ = self._get_system(run_dir)
        cmd_id = system.inbox.send(study_id, kind, text or "")
        return SteerReceipt(
            study_id=study_id,
            command_id=str(cmd_id),
            kind=kind,
            text=text,
            status="pending",
        )

    def list_runs(self, runs_root: str = "runs") -> list[RunListItem]:
        root = Path(runs_root).resolve()
        if not root.is_dir():
            return []
        items: list[RunListItem] = []
        for candidate in sorted(root.iterdir()):
            if not candidate.is_dir():
                continue
            run_meta = candidate / "run_meta" if (candidate / "run_meta").is_dir() else candidate
            if not ((run_meta / "system" / "research.sqlite3").is_file() or (run_meta / "research.sqlite3").is_file()):
                continue
            live = _read_json_safe(run_meta / "live_snapshot.json")
            runtime = live.get("runtime") or _read_json_safe(run_meta / "summary.json")
            exps = live.get("experiments") or []
            items.append(
                RunListItem(
                    name=candidate.name,
                    run_dir=str(run_meta),
                    run_id=str(runtime.get("run_id") or ""),
                    status=str(runtime.get("status") or "unknown"),
                    model_calls=int(runtime.get("model_calls") or 0),
                    experiments_total=len(exps),
                    experiments_running=sum(1 for e in exps if e.get("status") == "running"),
                )
            )
        return items


async def serve(default_config: str | None = None) -> None:
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import TextContent, Tool

    operator = EvoCoreOperator(default_config=default_config)
    server = Server("evocore-operator")

    tool_defs = [
        Tool(
            name="evocore_start_run",
            description="Launch an autonomous EvoCore research run asynchronously in a detached process.",
            inputSchema={
                "type": "object",
                "properties": {
                    "workspace": {"type": "string"},
                    "run_dir": {"type": "string"},
                    "prompt": {"type": "string"},
                    "prompt_file": {"type": "string"},
                    "config_path": {"type": "string"},
                    "rubric": {"type": "string"},
                    "model": {"type": "string"},
                    "max_calls": {"type": "integer"},
                    "resume": {"type": "boolean"},
                },
                "required": ["workspace", "run_dir"],
            },
        ),
        Tool(
            name="evocore_status",
            description="Inspect live study status, token/cache metrics, experiments, and live stdout/stderr tails.",
            inputSchema={
                "type": "object",
                "properties": {
                    "run_dir": {"type": "string"},
                    "include_tails": {"type": "boolean", "default": True},
                    "max_tail_bytes": {"type": "integer", "default": 1600},
                    "config_path": {"type": "string"},
                },
                "required": ["run_dir"],
            },
        ),
        Tool(
            name="evocore_tail_experiment",
            description="Fetch live stdout/stderr tail for a local or remote SSH experiment.",
            inputSchema={
                "type": "object",
                "properties": {
                    "run_dir": {"type": "string"},
                    "job_id": {"type": "string"},
                    "max_bytes": {"type": "integer", "default": 4000},
                    "config_path": {"type": "string"},
                },
                "required": ["run_dir", "job_id"],
            },
        ),
        Tool(
            name="evocore_ask",
            description="Ask the non-blocking read-only Companion Q&A Agent about progress, evidence, or results.",
            inputSchema={
                "type": "object",
                "properties": {
                    "run_dir": {"type": "string"},
                    "question": {"type": "string"},
                    "no_llm": {"type": "boolean", "default": False},
                    "config_path": {"type": "string"},
                },
                "required": ["run_dir", "question"],
            },
        ),
        Tool(
            name="evocore_steer",
            description="Send a suggestion, change_direction, pause, or resume command to a running study.",
            inputSchema={
                "type": "object",
                "properties": {
                    "run_dir": {"type": "string"},
                    "kind": {"type": "string", "enum": ["suggestion", "change_direction", "pause", "resume"]},
                    "text": {"type": "string", "default": ""},
                },
                "required": ["run_dir", "kind"],
            },
        ),
        Tool(
            name="evocore_list_runs",
            description="List EvoCore research runs under a runs directory.",
            inputSchema={
                "type": "object",
                "properties": {
                    "runs_root": {"type": "string", "default": "runs"},
                },
            },
        ),
    ]

    @server.list_tools()
    async def list_tools():
        return tool_defs

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any] | None):
        args = dict(arguments or {})

        def _dispatch() -> Any:
            if name == "evocore_start_run":
                return asdict(operator.start_run(**args))
            if name == "evocore_status":
                return asdict(operator.status(**args))
            if name == "evocore_tail_experiment":
                return asdict(operator.tail_experiment(**args))
            if name == "evocore_ask":
                return asdict(operator.ask(**args))
            if name == "evocore_steer":
                return asdict(operator.steer(**args))
            if name == "evocore_list_runs":
                return [asdict(item) for item in operator.list_runs(**args)]
            raise ValueError(f"Unknown tool: {name}")

        payload = await asyncio.to_thread(_dispatch)
        return [TextContent(type="text", text=json.dumps(payload, ensure_ascii=False, indent=2))]

    try:
        async with stdio_server() as (reader, writer):
            await server.run(reader, writer, server.create_initialization_options())
    finally:
        operator.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run EvoCore Operator MCP Server over stdio.")
    parser.add_argument("--config", help="Optional default YAML config path")
    args = parser.parse_args(argv)
    asyncio.run(serve(default_config=args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
