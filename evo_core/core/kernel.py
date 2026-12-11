"""Pure constructor-injected ResearchKernel (zero internal service instantiation, zero magic literals, zero dicts)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import time
from uuid import uuid4

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ClearToolUsesEdit,
    ContextEditingMiddleware,
    ModelCallLimitMiddleware,
    ModelRequest,
    ModelResponse,
    ModelRetryMiddleware,
    Runtime,
    SummarizationMiddleware,
    ToolCallRequest,
    ToolErrorMiddleware,
    after_model,
    before_model,
    wrap_model_call,
    wrap_tool_call,
)
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from ..config import BudgetConfig, CompactorConfig, RetryPolicyConfig, RuntimePolicyConfig
from ..domain.events import (
    ContextCompactedEvent,
    KernelEventListener,
    ModelTurnCompletedEvent,
    NoopKernelEventListener,
    RunFinishedEvent,
    RunStartedEvent,
)
from ..domain.models import (
    PersistedRunState,
    RunResult,
    RuntimeSummary,
    SteerKind,
    StudyStatus,
    TokenUsage,
    ToolErrorPayload,
)
from ..domain.ports import CheckpointRepository, ExecutionBackend, ResearchRepository
from ..interfaces.tools import ResearchToolFactory
from ..prompts import PromptCatalog
from .compactor import ContextCompactor
from .llm import (
    extract_text,
    extract_token_usage,
    is_retryable_llm_error,
    lc_messages_to_serialized,
    serialized_to_lc_messages,
)
from .services import NotebookService


def _extract_ai_message(response: object) -> AIMessage | None:
    if isinstance(response, AIMessage):
        return response
    result = getattr(response, "result", None)
    if isinstance(result, AIMessage):
        return result
    if isinstance(result, list):
        for item in reversed(result):
            if isinstance(item, AIMessage):
                return item
    return None


def _format_tool_error(exc: Exception, _request: ToolCallRequest) -> str:
    return ToolErrorPayload(error=f"{type(exc).__name__}: {exc}").model_dump_json()


@dataclass
class _RunExecutionState:
    status: StudyStatus = StudyStatus.COMPLETED
    model_calls: int = 0
    tool_calls_total: int = 0
    usage: TokenUsage = TokenUsage()


class ResearchKernel:
    """Strongly-typed autonomous research orchestrator with strict Constructor Dependency Injection."""

    def __init__(
        self,
        *,
        chat_model: BaseChatModel,
        aux_chat_model: BaseChatModel,
        repository: ResearchRepository,
        checkpoint_store: CheckpointRepository,
        backend: ExecutionBackend,
        tool_factory: ResearchToolFactory,
        notebook_service: NotebookService,
        compactor: ContextCompactor,
        prompt_catalog: PromptCatalog,
        budget_config: BudgetConfig,
        compactor_config: CompactorConfig,
        retry_policy: RetryPolicyConfig,
        runtime_policy: RuntimePolicyConfig,
        max_retries: int,
        model_name: str,
        workspace_dir: Path,
        run_dir: Path,
        event_listener: KernelEventListener | None = None,
        callbacks: tuple[BaseCallbackHandler, ...] = (),
    ) -> None:
        self._chat_model = chat_model
        self._aux_chat_model = aux_chat_model
        self._repository = repository
        self._checkpoint_store = checkpoint_store
        self._backend = backend
        self._tool_factory = tool_factory
        self._notebook_service = notebook_service
        self._compactor = compactor
        self._prompt_catalog = prompt_catalog
        self._budget_config = budget_config
        self._compactor_config = compactor_config
        self._retry_policy = retry_policy
        self._runtime_policy = runtime_policy
        self._max_retries = max_retries
        self._model_name = model_name
        self._workspace_dir = workspace_dir
        self._run_dir = run_dir
        self._event_listener: KernelEventListener = event_listener or NoopKernelEventListener()
        self._callbacks = callbacks

    def _compute_recursion_limit(self) -> int:
        rp = self._runtime_policy
        if self._budget_config.max_calls is None:
            return rp.unbounded_recursion_limit
        scaled = (self._budget_config.max_calls + rp.recursion_call_padding) * rp.recursion_step_multiplier
        return max(rp.min_recursion_limit, scaled)

    def _build_middleware_stack(
        self,
        *,
        run_id: str,
        study_id: str,
        task_prompt: str,
        exec_state: _RunExecutionState,
        started_at: float,
    ) -> tuple[AgentMiddleware, ...]:
        middlewares: list[AgentMiddleware] = []

        if self._max_retries > 0:
            middlewares.append(
                ModelRetryMiddleware(
                    max_retries=self._max_retries,
                    retry_on=is_retryable_llm_error,
                    on_failure="error",
                    backoff_factor=self._retry_policy.backoff_factor,
                    initial_delay=self._retry_policy.initial_delay_seconds,
                    max_delay=self._retry_policy.max_delay_seconds,
                    jitter=self._retry_policy.jitter,
                )
            )

        if self._budget_config.max_calls is not None:
            remaining = max(0, self._budget_config.max_calls - exec_state.model_calls)
            middlewares.append(ModelCallLimitMiddleware(run_limit=remaining, exit_behavior="end"))

        middlewares.append(ToolErrorMiddleware(on_error=_format_tool_error))

        @before_model(can_jump_to=["end"], name="evocore_steer_and_walltime")
        def steer_and_wall_time(state: AgentState, runtime: Runtime) -> object:
            max_wall = self._budget_config.max_wall_seconds
            if max_wall is not None and (time.monotonic() - started_at) >= max_wall:
                exec_state.status = StudyStatus.BUDGET_EXHAUSTED
                return {"jump_to": "end"}

            paused = False
            steer_msgs: list[BaseMessage] = []
            for cmd in self._repository.pop_pending_commands(study_id):
                if cmd.kind == SteerKind.PAUSE:
                    paused = True
                elif cmd.kind in {SteerKind.SUGGESTION, SteerKind.CHANGE_DIRECTION} and cmd.text:
                    steer_msgs.append(HumanMessage(content=f"[User {cmd.kind.value}]: {cmd.text}"))
            if paused:
                exec_state.status = StudyStatus.PAUSED
                return {"jump_to": "end"}
            if steer_msgs:
                return {"messages": steer_msgs}
            return None

        middlewares.append(steer_and_wall_time)

        if self._compactor_config.enabled:
            summary_trigger = int(
                self._compactor_config.context_limit_tokens * self._compactor_config.trigger_ratio
            )
            clear_trigger = max(
                self._compactor_config.min_clear_trigger_tokens,
                int(summary_trigger * self._compactor_config.clear_tool_trigger_ratio),
            )
            middlewares.append(
                ContextEditingMiddleware(
                    edits=[
                        ClearToolUsesEdit(
                            trigger=clear_trigger,
                            keep=self._compactor_config.keep_recent_tools,
                            placeholder="[older tool output cleared; inspect via read_evidence if needed]",
                        )
                    ],
                    token_counter=self._compactor.count_tokens,
                )
            )

            def _archive_and_summarize(messages_to_summarize: list[BaseMessage]) -> str:
                self._event_listener.on_event(
                    ContextCompactedEvent(call_index=exec_state.model_calls, timestamp=time.time())
                )
                return self._compactor.archive_and_summarize(
                    messages_to_summarize,
                    task_prompt=task_prompt,
                    notebook_md=self._notebook_service.render_markdown(study_id),
                    summarizer_model=self._aux_chat_model,
                )

            middlewares.append(
                SummarizationMiddleware(
                    model=self._aux_chat_model,
                    trigger=("tokens", summary_trigger),
                    keep=("messages", self._compactor_config.keep_recent_messages),
                    token_counter=self._compactor.count_tokens,
                    summarizer=_archive_and_summarize,
                )
            )

        @wrap_model_call(name="evocore_ephemeral_notebook_and_usage")
        def ephemeral_notebook_and_usage(
            request: ModelRequest,
            handler: Callable[[ModelRequest], ModelResponse],
        ) -> ModelResponse:
            nb_md = self._notebook_service.render_markdown(study_id)
            if nb_md:
                tail_note = HumanMessage(content=f"<research_notebook>\n{nb_md}\n</research_notebook>")
                request = request.override(messages=[*request.messages, tail_note])

            response = handler(request)
            ai_msg = _extract_ai_message(response)
            exec_state.model_calls += 1

            turn_usage = extract_token_usage(ai_msg) if ai_msg is not None else TokenUsage()
            exec_state.usage = exec_state.usage.add(turn_usage)

            tool_names = tuple(
                str(tc.get("name") or "") for tc in (getattr(ai_msg, "tool_calls", None) or ())
            )
            self._event_listener.on_event(
                ModelTurnCompletedEvent(
                    call_index=exec_state.model_calls,
                    tool_names=tool_names,
                    usage=turn_usage,
                    timestamp=time.time(),
                )
            )
            return response

        middlewares.append(ephemeral_notebook_and_usage)

        @wrap_tool_call(name="evocore_artifact_offload")
        def artifact_offload(
            request: ToolCallRequest,
            handler: Callable[[ToolCallRequest], ToolMessage],
        ) -> ToolMessage:
            exec_state.tool_calls_total += 1
            tc_name = str(request.tool_call.get("name") or "unknown")
            res = handler(request)
            if isinstance(res, ToolMessage):
                raw_text = extract_text(res.content)
                offloaded = self._compactor.offload_tool_output(tc_name, raw_text)
                if offloaded != raw_text:
                    return ToolMessage(
                        content=offloaded,
                        tool_call_id=res.tool_call_id,
                        name=res.name or tc_name,
                    )
            return res

        middlewares.append(artifact_offload)

        @after_model(name="evocore_persist_snapshot")
        def persist_snapshot(state: AgentState, runtime: Runtime) -> None:
            self._save_checkpoint(
                run_id=run_id,
                study_id=study_id,
                status=StudyStatus.RUNNING,
                messages=state["messages"],
                exec_state=exec_state,
                elapsed=time.monotonic() - started_at,
                error=None,
            )
            return None

        middlewares.append(persist_snapshot)
        return tuple(middlewares)

    def _save_checkpoint(
        self,
        *,
        run_id: str,
        study_id: str,
        status: StudyStatus,
        messages: list[BaseMessage],
        exec_state: _RunExecutionState,
        elapsed: float,
        error: str | None,
    ) -> None:
        summary = RuntimeSummary(
            run_id=run_id,
            study_id=study_id,
            status=status,
            model_calls=exec_state.model_calls,
            tool_calls_total=exec_state.tool_calls_total,
            input_tokens=exec_state.usage.input_tokens,
            output_tokens=exec_state.usage.output_tokens,
            cached_input_tokens=exec_state.usage.cached_input_tokens,
            elapsed_seconds=round(elapsed, 2),
            workspace=str(self._workspace_dir),
            run_dir=str(self._run_dir),
            error=error,
        )
        persisted = PersistedRunState(
            runtime=summary,
            messages=lc_messages_to_serialized(messages),
        )
        snapshot = self._repository.snapshot(study_id, runtime=summary)
        self._checkpoint_store.save_checkpoint(persisted, snapshot)

    def run(self, task_prompt: str, *, rubric: str | None = None, resume: bool = False) -> RunResult:
        started_at = time.monotonic()
        saved = self._checkpoint_store.load_state() if resume else None

        if saved is not None:
            run_id = saved.runtime.run_id
            study_id = saved.runtime.study_id
            initial_lc_messages = serialized_to_lc_messages(saved.messages)
            exec_state = _RunExecutionState(
                model_calls=saved.runtime.model_calls,
                tool_calls_total=saved.runtime.tool_calls_total,
                usage=TokenUsage(
                    input_tokens=saved.runtime.input_tokens,
                    output_tokens=saved.runtime.output_tokens,
                    cached_input_tokens=saved.runtime.cached_input_tokens,
                ),
            )
        else:
            run_id = uuid4().hex[:10]
            study = self._repository.create_study(task_prompt, study_id=f"study-{run_id}")
            study_id = study.id
            initial_lc_messages = [HumanMessage(content=task_prompt)]
            exec_state = _RunExecutionState()

        lc_tools = self._tool_factory.create_tools(study_id)
        sys_prompt = self._prompt_catalog.assemble_system_prompt(
            base_prompt_name="single_agent",
            rubric=rubric,
        )
        middleware_stack = self._build_middleware_stack(
            run_id=run_id,
            study_id=study_id,
            task_prompt=task_prompt,
            exec_state=exec_state,
            started_at=started_at,
        )

        agent = create_agent(
            model=self._chat_model,
            tools=list(lc_tools),
            system_prompt=sys_prompt,
            middleware=middleware_stack,
            name="evocore_researcher",
        )

        self._event_listener.on_event(
            RunStartedEvent(
                run_id=run_id,
                study_id=study_id,
                model=self._model_name,
                backend=self._backend.name,
                timestamp=time.time(),
            )
        )

        status = StudyStatus.COMPLETED
        final_answer = ""
        error_msg: str | None = None
        final_messages: list[BaseMessage] = list(initial_lc_messages)

        run_cfg = RunnableConfig(
            recursion_limit=self._compute_recursion_limit(),
            callbacks=list(self._callbacks),
        )

        try:
            final_state = agent.invoke({"messages": initial_lc_messages}, config=run_cfg)
            final_messages = list(final_state["messages"])
            status = exec_state.status

            if (
                status == StudyStatus.COMPLETED
                and self._budget_config.max_calls is not None
                and exec_state.model_calls >= self._budget_config.max_calls
                and final_messages
                and "call limit" in extract_text(final_messages[-1].content).lower()
            ):
                status = StudyStatus.BUDGET_EXHAUSTED

            if status == StudyStatus.COMPLETED and final_messages:
                last_msg = final_messages[-1]
                if isinstance(last_msg, AIMessage) and not last_msg.tool_calls:
                    final_answer = extract_text(last_msg.content)
                    if final_answer.strip():
                        report_path = self._workspace_dir / self._runtime_policy.final_report_filename
                        report_path.write_text(final_answer, encoding="utf-8")
        except Exception as exc:
            status = StudyStatus.FAILED
            error_msg = f"{type(exc).__name__}: {exc}"
        finally:
            self._repository.update_study_status(study_id, status)
            elapsed = round(time.monotonic() - started_at, 2)
            self._save_checkpoint(
                run_id=run_id,
                study_id=study_id,
                status=status,
                messages=final_messages,
                exec_state=exec_state,
                elapsed=elapsed,
                error=error_msg,
            )
            if status != StudyStatus.PAUSED:
                self._backend.close()

        result = RunResult(
            run_id=run_id,
            study_id=study_id,
            status=status,
            final_answer=final_answer,
            model_calls=exec_state.model_calls,
            tool_calls_total=exec_state.tool_calls_total,
            input_tokens=exec_state.usage.input_tokens,
            output_tokens=exec_state.usage.output_tokens,
            cached_input_tokens=exec_state.usage.cached_input_tokens,
            elapsed_seconds=round(time.monotonic() - started_at, 2),
            workspace=str(self._workspace_dir),
            run_dir=str(self._run_dir),
            error=error_msg,
        )
        self._event_listener.on_event(RunFinishedEvent(result=result, timestamp=time.time()))
        return result
