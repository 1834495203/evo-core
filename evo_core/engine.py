"""Minimal ResearchKernel: ReAct loop + plugin hook orchestration + persistence."""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from .config import CoreConfig
from .llm import ChatClient, LLMResponse, redact_secret
from .prompts import assemble_system_prompt
from .protocol import HookContext, ResearchPlugin, RunState, ToolCallDecision, ToolDef, TurnDecision
from .sandbox import BackgroundProcessManager, WorkspaceSandbox
from .tools_core import build_core_tools


@dataclass
class RunResult:
    run_id: str
    status: str  # completed | stopped | paused | failed
    final_text: str
    model_calls: int
    tool_calls_total: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    elapsed_seconds: float
    workspace: Path
    run_dir: Path
    error: str | None = None
    acceptance: str = "pending"
    scientific_outcome: str = "unassessed"
    study_id: str | None = None


class ResearchKernel:
    """Minimal autonomous research execution loop driven by enabled ResearchPlugins."""

    def __init__(
        self,
        config: CoreConfig,
        plugins: list[ResearchPlugin] | None = None,
        *,
        llm_client: ChatClient | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.config = config
        self.modules = None
        self.workspace = Path(config.workspace).resolve()
        self.run_dir = Path(config.run_dir).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "requests").mkdir(parents=True, exist_ok=True)

        if llm_client is None:
            api_key, base_url = config.resolved_api_credentials()
            llm_client = ChatClient(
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
        self.llm = llm_client
        from .runtime.host import Host
        from .runtime.models import ObservedModels
        from .system.storage.artifacts import ArtifactStore
        from .modules.adapters import configure_host
        module_root = self.workspace / ".research_modules"
        self.host = Host(module_root, ArtifactStore(module_root / "host_artifacts"), emit=self._emit, workspace=self.workspace)
        configure_host(self.host, config)
        self.llm = ObservedModels(self.llm, self.host, self.run_dir)
        self.host.models = self.llm
        self.llm.trace = self._trace_model
        self.sandbox = WorkspaceSandbox(
            self.workspace,
            run_dir=self.run_dir,
            dangerous=config.dangerous_mode,
            max_output_chars=config.max_output_chars,
            science_python=config.science_python,
        )
        self.bg_manager = BackgroundProcessManager(self.sandbox)
        self.on_event = on_event
        self._emit_lock = threading.Lock()

        from .plugins import load_plugins

        all_plugins = plugins if plugins is not None else load_plugins(config)
        self.plugins: list[ResearchPlugin] = [
            p for p in all_plugins if p.enabled(config)
        ]

    def _secrets(self) -> list[str]:
        extra = getattr(self.llm, "api_key", None)
        getter = getattr(self.config, "secrets_to_redact", None)
        if callable(getter):
            return getter(extra)
        return [extra] if extra else []

    def _emit(self, kind: str, **details: Any) -> None:
        payload = {"time": round(time.time(), 3), "event": kind, **details}
        if "identity" not in payload and hasattr(self, "host"):
            from .runtime.host import CURRENT_CALL
            payload["identity"] = asdict(CURRENT_CALL.get() or self.host.identity)
        safe = json.loads(
            redact_secret(
                json.dumps(payload, ensure_ascii=False, default=str),
                self._secrets(),
            )
        )
        logged = safe
        line = json.dumps(logged, ensure_ascii=False)
        if len(line) > 65_536:
            logged = {
                k: (
                    {"_truncated": True, "approx_chars": len(json.dumps(v, ensure_ascii=False, default=str))}
                    if k in {"payload", "result"} and len(json.dumps(v, ensure_ascii=False, default=str)) > 4096
                    else v
                )
                for k, v in safe.items()
            }
            line = json.dumps(logged, ensure_ascii=False)
        with self._emit_lock:
            with (self.run_dir / "events.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        from .runtime.host import EXPORTING_TRACE
        if self.modules is not None and self.modules.has_capability("observability.trace") and not EXPORTING_TRACE.get():
            token = EXPORTING_TRACE.set(True)
            try:
                with self.llm.scope("host"):
                    self.modules.service("observability.trace").log_span(kind=kind, payload=safe)
            except Exception as exc:
                self._export_error("tracing", exc)
            finally:
                EXPORTING_TRACE.reset(token)
        if self.on_event is not None:
            try:
                self.on_event(safe)
            except Exception as exc:
                self._export_error("observer", exc)

    def _export_error(self, source, exc):
        with (self.run_dir / "export_errors.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"source": source, "error": redact_secret(str(exc), self._secrets()), "time": time.time()}) + "\n")

    def _trace_model(self, identity, sequence, messages, response, duration):
        from .runtime.host import EXPORTING_TRACE
        if self.modules is not None and self.modules.has_capability("observability.trace"):
            token = EXPORTING_TRACE.set(True)
            try:
                with self.llm.scope("host"):
                    tracer = self.modules.service("observability.trace")
                    if hasattr(tracer, "log_llm_call"):
                        tracer.log_llm_call(actor=identity.actor_id, call_num=sequence, request_messages=messages, response=response,
                                            duration_ms=duration, parent_span_id=identity.parent_call_id)
            except Exception as exc:
                self._export_error("tracing", exc)
            finally:
                EXPORTING_TRACE.reset(token)

    def _checkpoint_state(self, state: RunState) -> None:
        from .runtime.checkpoint import write_checkpoint

        state.metadata["model_calls_by_actor"] = self.llm.counts_snapshot()
        state.metadata["all_model_usage"] = self.llm.usage_snapshot()
        state.elapsed_seconds = round(time.time() - state.started_at, 2)
        write_checkpoint(self.run_dir / "state.json", asdict(state), self._secrets())

    def _save_state(self, state: RunState) -> None:
        from .runtime.checkpoint import write_checkpoint

        self._checkpoint_state(state)
        if self.modules is not None and self.modules.has_capability("conversation.context"):
            with self.llm.scope("host"):
                self.modules.service("conversation.context").save(session=state.run_id, role="researcher", messages=state.messages)
        summary = {
            "run_id": state.run_id,
            "status": state.status,
            "acceptance": state.acceptance,
            "scientific_outcome": state.scientific_outcome,
            "study_id": state.study_id,
            "workspace": str(self.workspace),
            "model": self.config.model,
            "model_calls": state.model_calls,
            "tool_calls_total": state.tool_calls_total,
            "input_tokens": state.input_tokens,
            "output_tokens": state.output_tokens,
            "cached_input_tokens": state.cached_input_tokens,
            "elapsed_seconds": state.elapsed_seconds,
            "revision_count": state.revision_count,
            "delivery_issues": state.metadata.get("delivery_issues", []),
            "enabled_plugins": [p.name for p in self.plugins],
            "todos": state.todos,
            "model_calls_by_actor": self.llm.counts_snapshot(),
            "total_model_calls": sum(self.llm.counts_snapshot().values()),
            "all_model_usage": self.llm.usage_snapshot(),
        }
        write_checkpoint(self.run_dir / "summary.json", summary, self._secrets())

    def _save_trace(self, call_num: int, req_msgs: list[dict[str, Any]], resp: LLMResponse) -> None:
        secret = self._secrets()
        req_path = self.run_dir / "requests" / f"{call_num:04d}-input.json"
        resp_path = self.run_dir / "requests" / f"{call_num:04d}-output.json"
        req_path.write_text(
            redact_secret(json.dumps(req_msgs, ensure_ascii=False, indent=2, default=str), secret),
            encoding="utf-8",
        )
        resp_payload = {
            "finish_reason": resp.finish_reason,
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
            "cached_tokens": resp.cached_tokens,
            "content": resp.content,
            "reasoning_chars": len(resp.reasoning_content),
            "tool_calls": [
                {"id": tc.id, "name": tc.name, "arguments": tc.arguments_raw, "parse_error": tc.parse_error}
                for tc in resp.tool_calls
            ],
        }
        resp_path.write_text(
            redact_secret(json.dumps(resp_payload, ensure_ascii=False, indent=2, default=str), secret),
            encoding="utf-8",
        )

    def _build_ctx(self) -> HookContext:
        return HookContext(
            config=self.config,
            workspace=self.workspace,
            run_dir=self.run_dir,
            sandbox=self.sandbox,
            bg_manager=self.bg_manager,
            llm_client=self.llm,
            emit_event=self._emit,
            host=self.host,
        )

    def _collect_tools(self, state: RunState, ctx: HookContext) -> dict[str, ToolDef]:
        tools_list: list[ToolDef] = list(build_core_tools(state, ctx))
        for plugin in self.plugins:
            tools_list.extend(plugin.tools(ctx))
        registry: dict[str, ToolDef] = {}
        for t in tools_list:
            from .modules.adapters import annotate_tool
            t = annotate_tool(t, ctx.module_registry)
            if t.name in registry:
                raise ValueError(f"Duplicate tool: {t.name}")
            registry[t.name] = t
        if ctx.module_registry is not None and "list_modules" not in registry:
            from .modules.tools import module_tools

            for t in module_tools(ctx):
                if t.name in registry: raise ValueError(f"Duplicate tool: {t.name}")
                registry[t.name] = annotate_tool(t, ctx.module_registry)
        ctx.tool_specs = registry
        if ctx.module_registry is not None:
            from .modules.adapters import bind_runtime_tools
            bind_runtime_tools(ctx.module_registry, registry, lambda name, args, actor: self.execute_tool_with_hooks(
                state, ctx, registry, name, args, actor=actor, return_result=True))
        return registry

    def execute_tool_with_hooks(
        self, state, ctx, tool_registry, tool_name, arguments, *, call_num=0,
        actor="main", run_after_hooks=True, fallback_tool=None, return_result=False, return_pair=False, parent_identity=None,
    ):
        from .runtime.dispatch import invoke_tool
        from .runtime.contracts import Result
        from .runtime.host import call_scope, CURRENT_CALL
        from dataclasses import replace
        from .modules.adapters import annotate_tool
        previous = ctx.actor
        ctx.actor = actor
        try:
            tool = tool_registry.get(tool_name) or fallback_tool
            if tool is None:
                result = Result.failure("tool_missing", tool_name)
                text = f"Unknown tool '{tool_name}'"
                if return_pair:
                    return result, text
                return result if return_result else text
            annotate_tool(tool, ctx.module_registry)
            with call_scope(replace(parent_identity or CURRENT_CALL.get() or self.host.identity, actor_id=actor)):
                result, text = invoke_tool(self.host, tool, arguments, lambda: self._execute_tool_with_hooks(
                    state, ctx, tool_registry, tool_name, arguments, call_num=call_num, actor=actor,
                    run_after_hooks=run_after_hooks, fallback_tool=fallback_tool))
            if result.error and result.error.code == "permission_denied":
                self._emit("tool_blocked", call=call_num, tool=tool_name, actor=actor, source="permissions", reason=result.error.message)
            if return_pair:
                return result, text
            return result if return_result else text
        finally:
            ctx.actor = previous

    def _execute_tool_with_hooks(
        self,
        state: RunState,
        ctx: HookContext,
        tool_registry: dict[str, ToolDef],
        tool_name: str,
        arguments: dict[str, Any],
        *,
        call_num: int = 0,
        actor: str = "main",
        run_after_hooks: bool = True,
        fallback_tool: ToolDef | None = None,
    ) -> str:
        """Execute a tool through unified before_tool_call and after_tool_call plugin hooks."""
        tool_def = tool_registry.get(tool_name) or fallback_tool
        if tool_def is None:
            return f"Unknown tool '{tool_name}'. Available: {', '.join(tool_registry)}"

        for plugin in self.plugins:
            decision: ToolCallDecision = plugin.before_tool_call(state, tool_name, arguments, ctx)
            if decision.action == "block":
                source = decision.source or plugin.name
                self._emit(
                    "tool_blocked",
                    call=call_num,
                    tool=tool_name,
                    actor=actor,
                    source=source,
                    reason=decision.feedback[:300],
                )
                return f"[TOOL BLOCKED by {source}] {decision.feedback}"
        if self.modules is not None:
            decision = self.modules.before_tool_call(state, tool_name, arguments, ctx)
            if getattr(decision, "action", "allow") == "block":
                source = getattr(decision, "source", "") or "module"
                self._emit(
                    "tool_blocked",
                    call=call_num,
                    tool=tool_name,
                    actor=actor,
                    source=source,
                    reason=decision.feedback[:300],
                )
                return f"[TOOL BLOCKED by {source}] {decision.feedback}"

        state.tool_calls_total += 1
        raw_result = None
        try:
            from .runtime.contracts import Result
            raw_result = tool_def.handler(**arguments)
            result = json.dumps(raw_result.wire(), ensure_ascii=False) if isinstance(raw_result, Result) else str(raw_result)
        except Exception as exc:
            result = f"[TOOL ERROR] {tool_name} raised {type(exc).__name__}: {exc}"

        self._emit(
            "tool_end",
            call=call_num,
            tool=tool_name,
            actor=actor,
            result_chars=len(result),
            ok=not result.startswith(("[TOOL ERROR]", "Tool call argument error", "Error:")),
        )
        if run_after_hooks:
            for plugin in self.plugins:
                plugin.after_tool_call(state, tool_name, arguments, result, ctx)
            if self.modules is not None:
                self.modules.after_tool_call(state, tool_name, arguments, result, ctx)
        return raw_result if isinstance(raw_result, Result) else result

    def _build_initial_state(self, task_prompt: str, rubric: str | None, resume: bool) -> RunState:
        state_file = self.run_dir / "state.json"
        if resume and state_file.is_file():
            raw = json.loads(state_file.read_text(encoding="utf-8"))
            state = RunState(**raw)
            state.status = "running"
            if state.acceptance in {"unverified_budget_stop", "rejected", "not_reviewed"}:
                state.acceptance = "pending"
            state.metadata.pop("budget_stop_requested", None)
            state.metadata.pop("budget_stop_reason", None)
            state.started_at = time.time() - float(state.elapsed_seconds or 0.0)
            state.add_notice("Resuming interrupted run from saved state. Continue from existing files.")
            return state
        return RunState(
            run_id=uuid.uuid4().hex[:10],
            task_prompt=task_prompt,
            rubric=rubric,
            messages=[{"role": "user", "content": task_prompt}],
            started_at=time.time(),
            status="running",
        )

    def _append_notices(self, state: RunState, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Attach ephemeral per-turn notices to the tail message, preserving static prefix cache."""
        if not state.pending_notices:
            return messages
        notices_block = "\n".join(f"[System Notice] {n}" for n in state.pending_notices)
        state.pending_notices.clear()
        updated = [dict(m) for m in messages]
        if updated and updated[-1].get("role") in {"user", "tool"}:
            tail_content = updated[-1].get("content", "")
            if isinstance(tail_content, list):
                updated[-1]["content"] = [*tail_content, {"type": "text", "text": notices_block}]
            else:
                updated[-1]["content"] = f"{tail_content}\n\n{notices_block}".strip()
        else:
            updated.append({"role": "user", "content": notices_block})
        return updated

    def _recover_tool_batch(self, state, researcher, receipts):
        turn = state.metadata.get("pending_tool_turn")
        if turn is None:
            return
        assistant_index = next((i for i in range(len(state.messages) - 1, -1, -1)
                                if state.messages[i]["role"] == "assistant"), None)
        if assistant_index is None:
            state.metadata.pop("pending_tool_turn")
            return
        assistant = state.messages[assistant_index]
        existing = {msg["tool_call_id"]: msg for msg in state.messages[assistant_index + 1:]
                    if msg["role"] == "tool" and "tool_call_id" in msg}
        restored = []
        for index, call in enumerate(assistant.get("tool_calls", [])):
            call_id, name = call["id"], call["function"]["name"]
            if call_id in existing:
                restored.append(existing[call_id])
                continue
            key = receipts.key(turn, index, call_id)
            record = receipts.get(key)
            if record:
                state.tool_calls_total = max(state.tool_calls_total, record.get("tool_calls_total", 0))
            if record is None:
                result = {"status": "not_started", "message": "This tool call was interrupted before it started."}
            elif "result" in record:
                result = record["result"]
            else:
                try:
                    recovered = researcher.recover_tool(record)
                except (OSError, RuntimeError, ValueError, KeyError) as exc:
                    recovered = {"status": "unconfirmed", "request_key": key, "message": str(exc)}
                result = recovered or {"status": "unconfirmed", "request_key": key,
                                       "message": "No durable result was found. Inspect existing state before retrying."}
                status = "recovered" if result.get("recovered") else "unconfirmed"
                receipts.complete(record, json.dumps(result, ensure_ascii=False), status=status)
            content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
            restored.append({"role": "tool", "tool_call_id": call_id, "name": name, "content": content})
            self._emit("tool_restored", tool=name, request_key=key,
                       status="not_started" if record is None else "reconciled")
        state.messages[assistant_index + 1:] = restored
        state.metadata.pop("pending_tool_turn")

    def run(
        self,
        task_prompt: str,
        *,
        rubric: str | None = None,
        resume: bool = False,
    ) -> RunResult:
        """Run until the researcher finishes or execution is stopped; no approval loop."""
        ctx = self._build_ctx()
        state = self._build_initial_state(task_prompt, rubric, resume)
        from dataclasses import replace
        self.host.identity = replace(self.host.identity, run_id=state.run_id, session_id=state.run_id)
        self.llm.seed_counts(state.metadata.get("model_calls_by_actor", {}), state.metadata.get("all_model_usage"))
        ctx.state = state
        for plugin in self.plugins:
            plugin.before_run(state, ctx)
        if ctx.module_registry is None and self.config.modules:
            from .modules.registry import build_modules

            ctx.module_registry = build_modules(
                self.workspace / ".research_modules",
                ctx.research_system,
                self.config.modules,
                host=self.host,
            )
        self.modules = ctx.module_registry
        if resume and len(state.messages) <= 1 and self.modules is not None and self.modules.has_capability("conversation.context"):
            with self.llm.scope("host"):
                saved_msgs = self.modules.service("conversation.context").load(session=state.run_id, role="researcher")
            if saved_msgs:
                state.messages = list(saved_msgs)

        tool_registry = self._collect_tools(state, ctx)
        ctx.execute_tool = lambda name, args, actor="subagent", fallback=None: self.execute_tool_with_hooks(
            state,
            ctx,
            tool_registry,
            name,
            args,
            call_num=state.model_calls,
            actor=actor,
            run_after_hooks=True,
            fallback_tool=fallback,
        )
        researcher = None
        receipts = None
        if ctx.study_id and ctx.research_system and self.modules:
            from .application.researcher import ResearcherTools, SINGLE_AGENT_PROMPT
            from .runtime.checkpoint import ToolReceipts

            researcher = ResearcherTools(ctx, self, tool_registry)
            receipts = ToolReceipts(self.run_dir, state.run_id, self._secrets())
            model_tools = {t.name: t for t in researcher.tools()}
            ctx.tool_specs = {**tool_registry, **model_tools}
            system_prompt = SINGLE_AGENT_PROMPT
            if rubric:
                system_prompt += "\n\nAdditional research and delivery requirements:\n" + rubric
        else:
            plugin_sections: list[str] = []
            model_tools = tool_registry
            for plugin in self.plugins:
                sec = plugin.system_prompt_section(state, ctx)
                if sec:
                    plugin_sections.append(sec)
            if self.modules is not None:
                plugin_sections.extend(self.modules.system_prompt_sections(state, ctx))
            system_prompt = assemble_system_prompt(plugin_sections, rubric=rubric)
        tool_schemas = [t.openai_schema() for t in model_tools.values() if self.host.policy.permits("main", t.permissions)]
        if researcher:
            state.metadata["tool_schema_tokens"] = int(len(json.dumps(tool_schemas, ensure_ascii=False)) / 3.5)
        self._emit(
            "run_start",
            run_id=state.run_id,
            study_id=state.study_id,
            model=self.config.model,
            plugins=[p.name for p in self.plugins],
            tools=[schema["function"]["name"] for schema in tool_schemas],
            system_prompt_chars=len(system_prompt),
        )

        final_text = ""
        error_msg: str | None = None
        last_call_sig: tuple[str, str] | None = None
        repeat_error_streak = 0

        try:
            if receipts and resume:
                self._recover_tool_batch(state, researcher, receipts)
            if researcher:
                self._save_state(state)
            while True:
                if state.metadata.get("budget_stop_requested"):
                    state.status = "stopped"
                    if state.acceptance == "pending":
                        state.acceptance = "unverified_budget_stop"
                    error_msg = state.metadata.get("budget_stop_reason", "Budget limit reached")
                    break

                # Build message view for this call: static system prompt + state messages + plugin hooks
                outgoing = [{"role": "system", "content": system_prompt}, *state.messages]
                for plugin in self.plugins:
                    outgoing = plugin.before_model_call(state, outgoing, ctx)
                if self.modules is not None:
                    outgoing = self.modules.before_model_call(state, outgoing, ctx)
                if researcher and not state.metadata.get("user_pause_requested") and not state.metadata.get("budget_stop_requested"):
                    researcher.before_model()
                outgoing = self._append_notices(state, outgoing)
                if researcher and not state.metadata.get("user_pause_requested") and not state.metadata.get("budget_stop_requested"):
                    wm = researcher.working_memory_message()
                    if wm is not None:
                        outgoing = [*outgoing, wm]

                if state.metadata.get("user_pause_requested"):
                    state.status = "paused"
                    error_msg = "Paused by user command"
                    break

                if state.metadata.get("budget_stop_requested"):
                    state.status = "stopped"
                    if state.acceptance == "pending":
                        state.acceptance = "unverified_budget_stop"
                    error_msg = state.metadata.get("budget_stop_reason", "Budget limit reached")
                    break

                state.model_calls += 1
                call_num = state.model_calls
                self._emit("model_start", call=call_num, msg_count=len(outgoing))
                t0 = time.perf_counter()
                resp = self.llm.complete(outgoing, tools=tool_schemas)
                duration_ms = round((time.perf_counter() - t0) * 1000, 2)
                state.input_tokens += resp.input_tokens
                state.output_tokens += resp.output_tokens
                state.cached_input_tokens += resp.cached_tokens
                self._save_trace(call_num, outgoing, resp)

                tool_names = [tc.name for tc in resp.tool_calls]
                self._emit(
                    "model_end",
                    call=call_num,
                    finish_reason=resp.finish_reason,
                    tools=tool_names,
                    input_tokens=resp.input_tokens,
                    output_tokens=resp.output_tokens,
                    cached_tokens=resp.cached_tokens,
                )

                # If model hit output token limit with broken tool JSON, recover cleanly
                if resp.finish_reason == "length" and any(tc.parse_error for tc in resp.tool_calls):
                    state.messages.append({"role": "assistant", "content": resp.content or "(truncated)"})
                    state.messages.append(
                        {
                            "role": "user",
                            "content": (
                                "[Recovery] Your previous response exceeded the output token limit "
                                "and truncated a tool call. Retry with shorter tool arguments."
                            ),
                        }
                    )
                    self._save_state(state)
                    continue

                assistant_msg = resp.raw_assistant_message or {
                    "role": "assistant",
                    "content": resp.content,
                    **({
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": tc.name, "arguments": tc.arguments_raw},
                            }
                            for tc in resp.tool_calls
                        ]
                    } if resp.tool_calls else {}),
                }
                state.messages.append(assistant_msg)

                if resp.tool_calls:
                    if receipts:
                        state.metadata["pending_tool_turn"] = call_num
                        self._checkpoint_state(state)
                    for index, tc in enumerate(resp.tool_calls):
                        record = None
                        if receipts:
                            ctx.tool_request_key = receipts.key(call_num, index, tc.id)
                            record = receipts.begin(
                                ctx.tool_request_key, turn=call_num, index=index, call_id=tc.id, name=tc.name,
                                arguments=tc.arguments if not tc.parse_error else tc.arguments_raw,
                                plan_version=state.metadata.get("model_plan_version"),
                            )
                        res_obj = None
                        if tc.parse_error:
                            state.tool_calls_total += 1
                            result = f"Tool call argument error for '{tc.name}': {tc.parse_error}"
                            self._emit(
                                "tool_end",
                                call=call_num,
                                tool=tc.name,
                                actor="main",
                                result_chars=len(result),
                                ok=False,
                            )
                        else:
                            res_obj, result = self.execute_tool_with_hooks(
                                state,
                                ctx,
                                model_tools,
                                tc.name,
                                tc.arguments,
                                call_num=call_num,
                                actor="main",
                                parent_identity=getattr(resp, "call_identity", None),
                                run_after_hooks=False,
                                return_pair=True,
                            )
                            tool_def = model_tools.get(tc.name)
                            if tool_def is not None and tool_def.wire_result and res_obj is not None:
                                result = json.dumps(res_obj.wire(), ensure_ascii=False)

                        if record:
                            record["tool_calls_total"] = state.tool_calls_total
                            receipts.complete(record, result)
                            ctx.tool_request_key = None
                        state.messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "name": tc.name,
                                "content": result,
                            }
                        )
                        blocked = result.startswith("[TOOL BLOCKED") or (
                            res_obj is not None and res_obj.error is not None and res_obj.error.code == "permission_denied"
                        )
                        if not blocked:
                            for plugin in self.plugins:
                                plugin.after_tool_call(state, tc.name, tc.arguments, result, ctx)
                            if self.modules is not None:
                                self.modules.after_tool_call(state, tc.name, tc.arguments, result, ctx)

                        # Loop-guard against stuck identical failing calls using structured Result first
                        sig = (tc.name, tc.arguments_raw)
                        err_code = res_obj.error.code if res_obj is not None and res_obj.error is not None else ""
                        failed = (res_obj is not None and res_obj.status == "failed") or (
                            "failed with exit code" in result
                            or result.startswith(("Error:", "[TOOL ERROR]", "[TOOL BLOCKED"))
                        )
                        if failed and sig == last_call_sig:
                            repeat_error_streak += 1
                            if err_code in {"permission_denied", "schema_invalid", "delegation_denied"} and repeat_error_streak >= 2:
                                state.add_notice(
                                    f"Tool '{tc.name}' failed repeatedly with non-retryable error '{err_code}'. "
                                    "Fix the arguments or use an allowed alternative rather than retrying identically."
                                )
                            elif repeat_error_streak >= 4:
                                state.add_notice(
                                    f"Tool '{tc.name}' failed identically {repeat_error_streak} times. "
                                    "Do not repeat the same call; diagnose the root cause or try a different approach."
                                )
                        elif failed:
                            last_call_sig = sig
                            repeat_error_streak = 1
                        else:
                            last_call_sig = None
                            repeat_error_streak = 0

                    state.metadata.pop("pending_tool_turn", None)
                    pending_images = state.metadata.pop("pending_images", None) or []
                    if pending_images:
                        content_parts: list[dict[str, Any]] = []
                        for img in pending_images:
                            content_parts.append({
                                "type": "text",
                                "text": f"[Image attachment: {img['path']} ({img['artifact_ref']})]",
                            })
                            content_parts.append({
                                "type": "image_url",
                                "image_url": {"url": img["data_url"]},
                            })
                        state.messages.append({"role": "user", "content": content_parts})
                    self._save_state(state)
                    if state.metadata.get("user_pause_requested"):
                        state.status = "paused"
                        error_msg = "Paused by user command"
                        break
                    continue

                # The researcher decides to finish. Local checks only record diagnostics;
                # they cannot require another model turn or approve scientific conclusions.
                final_text = resp.content or ""
                finish_issues: list[str] = []
                if researcher:
                    issue = researcher.finish(final_text)
                    if issue:
                        finish_issues.append(f"[delivery] {issue}")
                for plugin in self.plugins:
                    try:
                        decision: TurnDecision = plugin.after_agent_finish(state, final_text, ctx)
                        if decision.feedback:
                            finish_issues.append(f"[{decision.source or plugin.name}] {decision.feedback}")
                    except Exception as exc:
                        finish_issues.append(f"[{plugin.name}] Local finish check failed: {type(exc).__name__}: {exc}")
                if self.modules is not None:
                    for decision in self.modules.after_agent_finish(state, final_text, ctx):
                        if getattr(decision, "feedback", ""):
                            finish_issues.append(f"[{getattr(decision, 'source', 'module') or 'module'}] {decision.feedback}")
                state.metadata["delivery_issues"] = finish_issues
                state.metadata.pop("unresolved_acceptance_issues", None)
                self._emit("delivery_check", issues=finish_issues, scientific_review=False)
                state.status = "completed"
                state.acceptance = "not_reviewed"
                self._save_state(state)
                break

        except Exception as exc:
            error_msg = redact_secret(f"{type(exc).__name__}: {exc}", self._secrets())
            is_transient = any(
                tok in error_msg
                for tok in (
                    "APIConnectionError",
                    "APITimeoutError",
                    "RateLimitError",
                    "TransportError",
                    "Connection error",
                    "SSHException",
                    "Server connection dropped",
                )
            )
            if is_transient:
                state.status = "paused"
                state.metadata["pause_reason"] = error_msg
                self._save_state(state)
                self._emit("run_paused", reason=error_msg)
            else:
                state.status = "failed"
                self._save_state(state)
                self._emit("run_error", error=error_msg)
        finally:
            if state.status in {"stopped", "failed"}:
                self.host.cancellation.request()
            for plugin in self.plugins:
                try:
                    plugin.after_run(state, ctx)
                except Exception:
                    pass
            self.bg_manager.cleanup_all()
            self._save_state(state)
            self._emit(
                "run_end",
                status=state.status,
                acceptance=state.acceptance,
                scientific_outcome=state.scientific_outcome,
                model_calls=state.model_calls,
                tool_calls=state.tool_calls_total,
                elapsed_seconds=state.elapsed_seconds,
            )
            if self.modules is not None:
                if hasattr(self.modules, "_coding_application_service"):
                    try:
                        self.modules._coding_application_service.shutdown()
                    except Exception:
                        pass
                self.modules.close()

        return RunResult(
            run_id=state.run_id,
            status=state.status,
            final_text=final_text,
            model_calls=state.model_calls,
            tool_calls_total=state.tool_calls_total,
            input_tokens=state.input_tokens,
            output_tokens=state.output_tokens,
            cached_input_tokens=state.cached_input_tokens,
            elapsed_seconds=state.elapsed_seconds,
            workspace=self.workspace,
            run_dir=self.run_dir,
            error=error_msg,
            acceptance=state.acceptance,
            scientific_outcome=state.scientific_outcome,
            study_id=state.study_id,
        )
