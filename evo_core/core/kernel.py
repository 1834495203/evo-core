"""Minimal, strongly-typed autonomous research kernel."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any, Callable
from uuid import uuid4

from ..config import CoreConfig
from ..domain.models import RunResult
from ..domain.ports import ExecutionBackend, LLMClient
from ..interfaces.tools import build_tools
from ..prompts import load_prompt
from ..sandbox import build_backend
from ..storage.store import ResearchStore
from .compactor import ContextCompactor
from .llm import ChatClient
from .services import ExperimentService, LiteratureService, NotebookService, WorkspaceService


def _redact(text: str, secrets: list[str]) -> str:
    for s in secrets:
        if s and len(s) >= 4:
            text = text.replace(s, "[REDACTED]")
    return text


def _write_json(path: Path, payload: dict[str, Any], secrets: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = _redact(json.dumps(payload, ensure_ascii=False, indent=2, default=str), secrets)
    path.write_text(raw, encoding="utf-8")


class ResearchKernel:
    """Host control-plane loop: LLM reasoning + typed services + unified Sandbox backend."""

    def __init__(
        self,
        config: CoreConfig,
        *,
        llm_client: LLMClient | None = None,
        backend: ExecutionBackend | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.config = config
        self.workspace = Path(config.workspace).resolve()
        self.run_dir = Path(config.run_dir).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.on_event = on_event

        if llm_client is not None:
            self.llm: LLMClient = llm_client
        else:
            api_key, base_url = config.resolved_api_credentials()
            self.llm = ChatClient(
                api_key=api_key,
                base_url=base_url,
                default_model=config.model,
                thinking=config.thinking,
                reasoning_effort=config.reasoning_effort,
                temperature=config.temperature,
                max_output_tokens=config.max_output_tokens,
                timeout=config.request_timeout,
                max_retries=config.max_retries,
            )

        self.store = ResearchStore(self.run_dir / "system")
        self.backend = backend or build_backend(
            config.sandbox,
            workspace=self.workspace,
            executions_dir=self.run_dir / "executions",
        )
        self.compactor = ContextCompactor(config.compactor, self.store, prompts_dir=config.prompts_dir)

    def _emit(self, event: str, **payload: Any) -> None:
        if self.on_event:
            self.on_event({"event": event, "time": time.time(), **payload})

    def run(self, task_prompt: str, *, rubric: str | None = None, resume: bool = False) -> RunResult:
        state_file = self.run_dir / "state.json"
        secrets = self.config.secrets_to_redact(getattr(self.llm, "api_key", None))
        started_at = time.monotonic()

        if resume and state_file.is_file():
            saved = json.loads(state_file.read_text(encoding="utf-8"))
            run_id = saved["run_id"]
            study_id = saved["study_id"]
            messages: list[dict[str, Any]] = saved["messages"]
            model_calls = int(saved.get("model_calls", 0))
            tool_calls_total = int(saved.get("tool_calls_total", 0))
            in_tok = int(saved.get("input_tokens", 0))
            out_tok = int(saved.get("output_tokens", 0))
            cached_tok = int(saved.get("cached_input_tokens", 0))
        else:
            run_id = uuid4().hex[:10]
            study = self.store.create_study(task_prompt, study_id=f"study-{run_id}")
            study_id = study.id
            messages = [{"role": "user", "content": task_prompt}]
            model_calls = tool_calls_total = in_tok = out_tok = cached_tok = 0

        policy = self.config.sandbox.to_policy(self.workspace)
        ws_svc = WorkspaceService(self.workspace, check_python_syntax=self.config.check_python_syntax)
        exp_svc = ExperimentService(
            self.store,
            self.backend,
            policy,
            self.workspace,
            study_id,
            max_experiments=self.config.budget.max_experiments,
        )
        nb_svc = NotebookService(self.store, study_id)
        lit_svc = LiteratureService(self.store, study_id)
        tools = build_tools(
            store=self.store,
            workspace=ws_svc,
            experiments=exp_svc,
            notebook=nb_svc,
            literature=lit_svc,
            max_output_chars=self.config.max_output_chars,
        )
        tool_schemas = [t.openai_schema() for t in tools.values()]

        sys_prompt = load_prompt("single_agent", prompts_dir=self.config.prompts_dir)
        if rubric and rubric.strip():
            sys_prompt += f"\n\n# Research and Delivery Requirements\n{rubric.strip()}"

        self._emit("run_start", run_id=run_id, study_id=study_id, model=self.config.model, backend=self.backend.name)

        status = "completed"
        final_answer = ""
        error_msg: str | None = None

        try:
            while True:
                # 1. Budget checks
                if self.config.budget.max_calls is not None and model_calls >= self.config.budget.max_calls:
                    status = "budget_exhausted"
                    break
                if self.config.budget.max_wall_seconds is not None and (time.monotonic() - started_at) >= self.config.budget.max_wall_seconds:
                    status = "budget_exhausted"
                    break

                # 2. Consume steering commands
                paused = False
                for cmd in self.store.pop_pending_commands(study_id):
                    if cmd.kind == "pause":
                        paused = True
                    elif cmd.kind in {"suggestion", "change_direction"} and cmd.text:
                        messages.append({"role": "user", "content": f"[User {cmd.kind}]: {cmd.text}"})
                if paused:
                    status = "paused"
                    break

                # 3. Context compaction
                nb_md = nb_svc.render_markdown()
                messages, compacted = self.compactor.compact_if_needed(
                    messages,
                    task_prompt=task_prompt,
                    notebook_md=nb_md,
                    llm=self.llm,
                    aux_model=self.config.effective_aux_model(),
                )
                if compacted:
                    self._emit("context_compacted", call=model_calls)

                # 4. Call LLM
                header: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
                if nb_md:
                    header.append({"role": "system", "content": f"<research_notebook>\n{nb_md}\n</research_notebook>"})
                resp = self.llm.complete([*header, *messages], tools=tool_schemas)
                model_calls += 1
                in_tok += int(getattr(resp, "input_tokens", 0))
                out_tok += int(getattr(resp, "output_tokens", 0))
                cached_tok += int(getattr(resp, "cached_tokens", 0))

                assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.content or ""}
                if getattr(resp, "reasoning_content", ""):
                    assistant_msg["reasoning_content"] = resp.reasoning_content
                if resp.tool_calls:
                    assistant_msg["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": tc.arguments_raw},
                        }
                        for tc in resp.tool_calls
                    ]
                messages.append(assistant_msg)
                self._emit(
                    "model_end",
                    call=model_calls,
                    tools=[tc.name for tc in resp.tool_calls],
                    input_tokens=getattr(resp, "input_tokens", 0),
                    cached_tokens=getattr(resp, "cached_tokens", 0),
                    output_tokens=getattr(resp, "output_tokens", 0),
                )

                # 5. Finish if no tool calls
                if not resp.tool_calls:
                    final_answer = resp.content or ""
                    if final_answer.strip():
                        (self.workspace / "final_report.md").write_text(final_answer, encoding="utf-8")
                    break

                # 6. Execute tool calls
                for tc in resp.tool_calls:
                    tool_calls_total += 1
                    tool = tools.get(tc.name)
                    if tool is None:
                        output = json.dumps({"error": f"Unknown tool: {tc.name}"})
                    elif tc.parse_error:
                        output = json.dumps({"error": f"Invalid arguments: {tc.parse_error}"})
                    else:
                        try:
                            output = str(tool.handler(**tc.arguments))
                        except Exception as exc:
                            output = json.dumps({"error": f"{type(exc).__name__}: {exc}"})
                    output = self.compactor.offload_tool_output(tc.name, output)
                    messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": output})

                # 7. Persist live snapshot & checkpoint
                self._persist(
                    run_id, study_id, status="running", messages=messages,
                    model_calls=model_calls, tool_calls_total=tool_calls_total,
                    in_tok=in_tok, out_tok=out_tok, cached_tok=cached_tok,
                    elapsed=time.monotonic() - started_at, secrets=secrets,
                )
        except Exception as exc:
            status = "failed"
            error_msg = f"{type(exc).__name__}: {exc}"
        finally:
            self.store.update_study_status(study_id, status)
            elapsed = round(time.monotonic() - started_at, 2)
            self._persist(
                run_id, study_id, status=status, messages=messages,
                model_calls=model_calls, tool_calls_total=tool_calls_total,
                in_tok=in_tok, out_tok=out_tok, cached_tok=cached_tok,
                elapsed=elapsed, secrets=secrets, error=error_msg,
            )
            self.backend.close()

        result = RunResult(
            run_id=run_id,
            study_id=study_id,
            status=status,
            final_answer=final_answer,
            model_calls=model_calls,
            tool_calls_total=tool_calls_total,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_input_tokens=cached_tok,
            elapsed_seconds=round(time.monotonic() - started_at, 2),
            workspace=str(self.workspace),
            run_dir=str(self.run_dir),
            error=error_msg,
        )
        self._emit("run_end", **asdict(result))
        return result

    def _persist(
        self,
        run_id: str,
        study_id: str,
        *,
        status: str,
        messages: list[dict[str, Any]],
        model_calls: int,
        tool_calls_total: int,
        in_tok: int,
        out_tok: int,
        cached_tok: int,
        elapsed: float,
        secrets: list[str],
        error: str | None = None,
    ) -> None:
        runtime = {
            "run_id": run_id,
            "study_id": study_id,
            "status": status,
            "model_calls": model_calls,
            "tool_calls_total": tool_calls_total,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cached_input_tokens": cached_tok,
            "elapsed_seconds": round(elapsed, 2),
            "workspace": str(self.workspace),
            "run_dir": str(self.run_dir),
            "error": error,
        }
        snap = self.store.snapshot(study_id)
        snap["runtime"] = runtime
        _write_json(self.run_dir / "live_snapshot.json", snap, secrets)
        _write_json(self.run_dir / "summary.json", runtime, secrets)
        _write_json(self.run_dir / "state.json", {**runtime, "messages": messages}, secrets)
