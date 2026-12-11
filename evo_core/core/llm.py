"""Strongly-typed LangChain-backed LLM gateway (zero untyped message dicts)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import json
import random
import time

import httpx
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool, StructuredTool
from langchain_openai import ChatOpenAI
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    RateLimitError,
)
from pydantic import BaseModel, ConfigDict, Field, create_model

from ..config import ReasoningEffort, RetryPolicyConfig, ThinkingMode
from ..domain.models import (
    CompletionRequest,
    LLMResponse,
    MessageRole,
    SerializedMessage,
    SerializedToolCall,
    TokenUsage,
    ToolDeclaration,
    ToolParameterProperty,
)

RETRYABLE_HTTP_STATUSES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


def redact_secret(text: str, secret: str | Iterable[str] | None) -> str:
    if not secret or not text:
        return text
    secrets = [secret] if isinstance(secret, str) else [str(s) for s in secret if s]
    out = text
    for item in sorted(set(secrets), key=len, reverse=True):
        if item:
            out = out.replace(item, "[REDACTED_API_KEY]")
    return out


def extract_text(content: object) -> str:
    """Normalize LangChain message content to a plain UTF-8 string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif hasattr(item, "get"):
                txt = getattr(item, "get")("text")
                if isinstance(txt, str):
                    parts.append(txt)
        return "".join(parts)
    return "" if content is None else str(content)


def extract_token_usage(msg: BaseMessage) -> TokenUsage:
    """Extract strongly-typed TokenUsage from a LangChain AIMessage."""
    in_tok = 0
    out_tok = 0
    cached_tok = 0

    usage_meta = getattr(msg, "usage_metadata", None)
    if usage_meta is not None and hasattr(usage_meta, "get"):
        in_tok = int(usage_meta.get("input_tokens") or 0)
        out_tok = int(usage_meta.get("output_tokens") or 0)
        details = usage_meta.get("input_token_details")
        if details is not None and hasattr(details, "get"):
            cached_tok = int(details.get("cache_read") or details.get("cached_tokens") or 0)

    if in_tok == 0 and out_tok == 0:
        resp_meta = getattr(msg, "response_metadata", None)
        if resp_meta is not None and hasattr(resp_meta, "get"):
            tok_usage = resp_meta.get("token_usage") or resp_meta.get("usage")
            if tok_usage is not None and hasattr(tok_usage, "get"):
                in_tok = int(tok_usage.get("prompt_tokens") or tok_usage.get("input_tokens") or 0)
                out_tok = int(tok_usage.get("completion_tokens") or tok_usage.get("output_tokens") or 0)
                p_details = tok_usage.get("prompt_tokens_details")
                if p_details is not None and hasattr(p_details, "get") and cached_tok == 0:
                    cached_tok = int(p_details.get("cached_tokens") or 0)

    return TokenUsage(
        input_tokens=in_tok,
        output_tokens=out_tok,
        cached_input_tokens=cached_tok,
    )


def estimate_message_tokens(
    messages: Sequence[BaseMessage | SerializedMessage],
    *,
    chars_per_token: float = 3.5,
) -> int:
    """Deterministic character-based token estimate controlled by CompactorConfig."""
    total_chars = 0
    for msg in messages:
        if isinstance(msg, SerializedMessage):
            total_chars += len(msg.content) + len(msg.reasoning_content)
            for tc in msg.tool_calls:
                total_chars += len(tc.name) + len(tc.arguments_json)
        else:
            total_chars += len(extract_text(msg.content))
            for tc in getattr(msg, "tool_calls", None) or ():
                total_chars += len(str(tc.get("name") or "")) + len(json.dumps(tc.get("args") or {}, ensure_ascii=False))
    return max(1, int(total_chars / chars_per_token))


def repair_serialized_messages(
    messages: Sequence[SerializedMessage],
    *,
    preserve_reasoning: bool = False,
) -> tuple[SerializedMessage, ...]:
    """Close dangling tool calls and drop orphan tool messages using typed SerializedMessage objects."""
    repaired: list[SerializedMessage] = []
    pending: list[tuple[str, str]] = []

    def _close_pending() -> None:
        for tc_id, tc_name in pending:
            repaired.append(
                SerializedMessage(
                    role=MessageRole.TOOL,
                    tool_call_id=tc_id,
                    name=tc_name,
                    content=(
                        "Tool execution was interrupted before completing. "
                        "Inspect current files/state before retrying."
                    ),
                )
            )
        pending.clear()

    for idx, msg in enumerate(messages):
        if msg.role == MessageRole.TOOL:
            matched_idx = next((i for i, (pid, _) in enumerate(pending) if pid == msg.tool_call_id), -1)
            if matched_idx >= 0:
                repaired.append(msg)
                pending.pop(matched_idx)
            continue

        if pending:
            _close_pending()

        if msg.role == MessageRole.ASSISTANT:
            clean_tcs: list[SerializedToolCall] = []
            for j, tc in enumerate(msg.tool_calls):
                if not tc.name.strip():
                    continue
                tc_id = tc.id.strip() or f"call_repair_{idx}_{j}"
                clean_tcs.append(
                    SerializedToolCall(
                        id=tc_id,
                        name=tc.name,
                        arguments_json=tc.arguments_json or "{}",
                    )
                )
                pending.append((tc_id, tc.name))
            repaired.append(
                SerializedMessage(
                    role=MessageRole.ASSISTANT,
                    content=msg.content,
                    reasoning_content=msg.reasoning_content if preserve_reasoning else "",
                    tool_calls=tuple(clean_tcs),
                )
            )
        else:
            repaired.append(msg)

    if pending:
        _close_pending()
    return tuple(repaired)


def serialized_to_lc_messages(
    messages: Sequence[SerializedMessage],
    *,
    preserve_reasoning: bool = False,
) -> list[BaseMessage]:
    """Convert typed SerializedMessage sequence into LangChain BaseMessage objects."""
    cleaned = repair_serialized_messages(messages, preserve_reasoning=preserve_reasoning)
    out: list[BaseMessage] = []
    for msg in cleaned:
        if msg.role == MessageRole.SYSTEM:
            out.append(SystemMessage(content=msg.content))
        elif msg.role == MessageRole.USER:
            out.append(HumanMessage(content=msg.content))
        elif msg.role == MessageRole.ASSISTANT:
            lc_calls = []
            for tc in msg.tool_calls:
                try:
                    parsed = json.loads(tc.arguments_json) if tc.arguments_json.strip() else {}
                except json.JSONDecodeError:
                    parsed = {}
                if not isinstance(parsed, dict):
                    parsed = {}
                lc_calls.append({"id": tc.id, "name": tc.name, "args": parsed, "type": "tool_call"})
            if preserve_reasoning and msg.reasoning_content:
                out.append(
                    AIMessage(
                        content=msg.content,
                        tool_calls=lc_calls,
                        additional_kwargs={"reasoning_content": msg.reasoning_content},
                    )
                )
            else:
                out.append(AIMessage(content=msg.content, tool_calls=lc_calls))
        elif msg.role == MessageRole.TOOL:
            out.append(
                ToolMessage(
                    content=msg.content,
                    tool_call_id=msg.tool_call_id,
                    name=msg.name,
                )
            )
    return out


def lc_messages_to_serialized(messages: Sequence[BaseMessage]) -> tuple[SerializedMessage, ...]:
    """Convert LangChain BaseMessage sequence into immutable SerializedMessage records."""
    out: list[SerializedMessage] = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            out.append(SerializedMessage(role=MessageRole.SYSTEM, content=extract_text(msg.content)))
        elif isinstance(msg, HumanMessage):
            out.append(SerializedMessage(role=MessageRole.USER, content=extract_text(msg.content)))
        elif isinstance(msg, AIMessage):
            reasoning = ""
            if hasattr(msg, "additional_kwargs") and hasattr(msg.additional_kwargs, "get"):
                reasoning = str(msg.additional_kwargs.get("reasoning_content") or "")
            calls = tuple(
                SerializedToolCall(
                    id=str(tc.get("id") or ""),
                    name=str(tc.get("name") or ""),
                    arguments_json=json.dumps(tc.get("args") or {}, ensure_ascii=False),
                )
                for tc in (msg.tool_calls or ())
            )
            out.append(
                SerializedMessage(
                    role=MessageRole.ASSISTANT,
                    content=extract_text(msg.content),
                    reasoning_content=reasoning,
                    tool_calls=calls,
                )
            )
        elif isinstance(msg, ToolMessage):
            out.append(
                SerializedMessage(
                    role=MessageRole.TOOL,
                    content=extract_text(msg.content),
                    tool_call_id=str(msg.tool_call_id or ""),
                    name=str(msg.name or ""),
                )
            )
    return tuple(out)


def _python_type_for_json_type(prop: ToolParameterProperty) -> type:
    if prop.json_type == "integer":
        return int
    if prop.json_type == "number":
        return float
    if prop.json_type == "boolean":
        return bool
    if prop.json_type == "array":
        return list[str]
    return str


def tool_declaration_to_langchain_tool(decl: ToolDeclaration) -> StructuredTool:
    """Convert a strongly-typed ToolDeclaration into a LangChain StructuredTool schema."""
    required_set = set(decl.required)
    field_defs = {}
    for prop in decl.properties:
        py_type = _python_type_for_json_type(prop)
        if prop.name in required_set:
            field_defs[prop.name] = (py_type, Field(description=prop.description))
        else:
            field_defs[prop.name] = (py_type | None, Field(default=None, description=prop.description))
    schema_cls: type[BaseModel] = create_model(f"_{decl.name}_Schema", **field_defs)
    return StructuredTool.from_function(
        func=lambda **_kw: "",
        name=decl.name,
        description=decl.description,
        args_schema=schema_cls,
    )


def langchain_tool_to_declaration(tool: BaseTool) -> ToolDeclaration:
    """Extract a strongly-typed ToolDeclaration from a LangChain BaseTool."""
    props: list[ToolParameterProperty] = []
    req: list[str] = []
    schema_cls = getattr(tool, "args_schema", None)
    if isinstance(schema_cls, type) and issubclass(schema_cls, BaseModel):
        for fname, finfo in schema_cls.model_fields.items():
            ann = str(finfo.annotation or "str")
            if "int" in ann:
                jtype = "integer"
            elif "float" in ann:
                jtype = "number"
            elif "bool" in ann:
                jtype = "boolean"
            elif "list" in ann:
                jtype = "array"
            else:
                jtype = "string"
            props.append(
                ToolParameterProperty(
                    name=fname,
                    json_type=jtype,
                    description=finfo.description or "",
                    items_type="string" if jtype == "array" else None,
                )
            )
            if finfo.is_required():
                req.append(fname)
    return ToolDeclaration(
        name=tool.name,
        description=tool.description,
        properties=tuple(props),
        required=tuple(req),
    )


def is_retryable_llm_error(exc: Exception) -> bool:
    if "WinError 10013" in str(exc) or "10013" in repr(getattr(exc, "__cause__", "")):
        return False
    if isinstance(exc, (APIConnectionError, APITimeoutError, RateLimitError, httpx.TransportError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in RETRYABLE_HTTP_STATUSES
    return False


def build_chat_model(
    *,
    api_key: str,
    base_url: str,
    model: str,
    thinking: ThinkingMode | str = ThinkingMode.ENABLED,
    reasoning_effort: ReasoningEffort | str = ReasoningEffort.MEDIUM,
    temperature: float = 0.2,
    max_output_tokens: int = 24_000,
    timeout: float = 180.0,
    max_retries: int = 4,
) -> ChatOpenAI:
    """Construct a configured LangChain ChatOpenAI instance."""
    thinking_val = thinking.value if isinstance(thinking, ThinkingMode) else str(thinking)
    effort_val = reasoning_effort.value if isinstance(reasoning_effort, ReasoningEffort) else str(reasoning_effort)
    is_ds = "deepseek" in model.lower() or "api.deepseek.com" in base_url.lower()

    if is_ds and thinking_val in {"enabled", "disabled"}:
        if thinking_val == "enabled":
            return ChatOpenAI(
                api_key=api_key,
                base_url=base_url,
                model=model,
                max_tokens=max_output_tokens,
                timeout=timeout,
                max_retries=max_retries,
                reasoning_effort=effort_val if effort_val else None,
                extra_body={"thinking": {"type": "enabled"}},
            )
        return ChatOpenAI(
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=temperature,
            max_tokens=max_output_tokens,
            timeout=timeout,
            max_retries=max_retries,
            extra_body={"thinking": {"type": "disabled"}},
        )

    return ChatOpenAI(
        api_key=api_key,
        base_url=base_url,
        model=model,
        temperature=temperature,
        max_tokens=max_output_tokens,
        timeout=timeout,
        max_retries=max_retries,
    )


class LLMClientAdapterChatModel(BaseChatModel):
    """Adapts a strongly-typed EvoCore LLMClient into a LangChain BaseChatModel."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    llm_client: object
    bound_tools: tuple[ToolDeclaration, ...] = Field(default=())
    model_name: str = "adapted-llm"

    @property
    def _llm_type(self) -> str:
        return "evocore-llm-client-adapter"

    def bind_tools(
        self,
        tools: Sequence[BaseTool | object],
        *,
        tool_choice: str | None = None,
        **kwargs: object,
    ) -> LLMClientAdapterChatModel:
        decls = tuple(
            langchain_tool_to_declaration(t)
            for t in tools
            if isinstance(t, BaseTool)
        )
        return self.model_copy(update={"bound_tools": decls})

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> ChatResult:
        serialized = lc_messages_to_serialized(messages)
        req = CompletionRequest(messages=serialized, tools=self.bound_tools)
        complete_fn = getattr(self.llm_client, "complete")
        resp: LLMResponse = complete_fn(req)

        lc_tool_calls = []
        invalid_tool_calls = []
        for tc in resp.tool_calls:
            if tc.parse_error:
                invalid_tool_calls.append(
                    {
                        "id": tc.id,
                        "name": tc.name,
                        "args": tc.arguments_json,
                        "error": tc.parse_error,
                        "type": "invalid_tool_call",
                    }
                )
            else:
                parsed_args = json.loads(tc.arguments_json) if tc.arguments_json.strip() else {}
                lc_tool_calls.append(
                    {
                        "id": tc.id,
                        "name": tc.name,
                        "args": parsed_args,
                        "type": "tool_call",
                    }
                )

        extra_kwargs = {"reasoning_content": resp.reasoning_content} if resp.reasoning_content else {}
        ai_msg = AIMessage(
            content=resp.content,
            tool_calls=lc_tool_calls,
            invalid_tool_calls=invalid_tool_calls,
            additional_kwargs=extra_kwargs,
            usage_metadata={
                "input_tokens": resp.usage.input_tokens,
                "output_tokens": resp.usage.output_tokens,
                "total_tokens": resp.usage.input_tokens + resp.usage.output_tokens,
                "input_token_details": {"cache_read": resp.usage.cached_input_tokens},
            },
        )
        return ChatResult(generations=[ChatGeneration(message=ai_msg)])


class ChatClient:
    """Strongly-typed LangChain ChatOpenAI gateway governed by RetryPolicyConfig."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        default_model: str,
        thinking: ThinkingMode | str = ThinkingMode.ENABLED,
        reasoning_effort: ReasoningEffort | str = ReasoningEffort.MEDIUM,
        temperature: float = 0.2,
        max_output_tokens: int = 24_000,
        timeout: float = 180.0,
        max_retries: int = 4,
        retry_policy: RetryPolicyConfig | None = None,
    ) -> None:
        self._api_key = api_key
        self.base_url = base_url
        self.default_model = default_model
        self.thinking = ThinkingMode(thinking) if not isinstance(thinking, ThinkingMode) else thinking
        self.reasoning_effort = (
            ReasoningEffort(reasoning_effort)
            if not isinstance(reasoning_effort, ReasoningEffort)
            else reasoning_effort
        )
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_policy = retry_policy or RetryPolicyConfig()
        self.chat_model: ChatOpenAI = build_chat_model(
            api_key=api_key,
            base_url=base_url,
            model=default_model,
            thinking=self.thinking,
            reasoning_effort=self.reasoning_effort,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            timeout=timeout,
            max_retries=max_retries,
        )

    @property
    def api_key(self) -> str | None:
        return self._api_key

    def _is_deepseek_model(self, model: str) -> bool:
        return "deepseek" in model.lower() or "api.deepseek.com" in self.base_url.lower()

    def for_model(
        self,
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        thinking_override: ThinkingMode | str | None = None,
        internal_retries: int | None = None,
    ) -> ChatOpenAI:
        target_model = model or self.default_model
        eff_thinking = (
            self.thinking
            if thinking_override is None
            else (
                thinking_override
                if isinstance(thinking_override, ThinkingMode)
                else ThinkingMode(thinking_override)
            )
        )
        eff_max = max_tokens or self.max_output_tokens
        eff_temp = self.temperature if temperature is None else temperature
        eff_retries = self.max_retries if internal_retries is None else internal_retries
        if (
            target_model == self.default_model
            and eff_thinking == self.thinking
            and eff_max == self.max_output_tokens
            and eff_temp == self.temperature
            and eff_retries == self.max_retries
        ):
            return self.chat_model
        return build_chat_model(
            api_key=self._api_key,
            base_url=self.base_url,
            model=target_model,
            thinking=eff_thinking,
            reasoning_effort=self.reasoning_effort,
            temperature=eff_temp,
            max_output_tokens=eff_max,
            timeout=self.timeout,
            max_retries=eff_retries,
        )

    def complete(self, request: CompletionRequest) -> LLMResponse:
        target_model = request.model or self.default_model
        thinking_mode = (
            ThinkingMode(request.thinking_override)
            if request.thinking_override is not None
            else self.thinking
        )
        preserve_reasoning = self._is_deepseek_model(target_model) and thinking_mode == ThinkingMode.ENABLED

        lc_messages = serialized_to_lc_messages(request.messages, preserve_reasoning=preserve_reasoning)
        base_llm = self.for_model(
            model=target_model,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            thinking_override=thinking_mode,
            internal_retries=0,
        )
        runnable = (
            base_llm.bind_tools([tool_declaration_to_langchain_tool(t) for t in request.tools])
            if request.tools
            else base_llm
        )

        rp = self.retry_policy
        last_exc: Exception | None = None
        network_errors = (APIConnectionError, APITimeoutError, httpx.TransportError)
        max_attempts = max(self.max_retries, rp.network_min_attempts) if self.max_retries > 0 else 0
        for attempt in range(max_attempts + 1):
            try:
                ai_msg = runnable.invoke(lc_messages)
                return self._parse_ai_message(ai_msg, preserve_reasoning=preserve_reasoning)
            except Exception as exc:
                last_exc = exc
                is_net_err = isinstance(exc, network_errors)
                limit = max_attempts if is_net_err else self.max_retries
                if attempt >= limit or not is_retryable_llm_error(exc):
                    msg = redact_secret(str(exc), self._api_key)
                    raise RuntimeError(f"LLM request failed ({type(exc).__name__}): {msg}") from exc
                mult = rp.network_backoff_multiplier if is_net_err else rp.initial_delay_seconds
                base_delay = (rp.backoff_factor ** attempt) * mult
                jitter_val = random.uniform(rp.jitter_min_seconds, rp.jitter_max_seconds) if rp.jitter else 0.0
                cap_delay = rp.network_max_delay_seconds if is_net_err else rp.max_delay_seconds
                time.sleep(min(cap_delay, base_delay + jitter_val))

        raise RuntimeError(f"LLM request failed: {redact_secret(str(last_exc), self._api_key)}")

    @staticmethod
    def _parse_ai_message(msg: AIMessage, *, preserve_reasoning: bool) -> LLMResponse:
        content = extract_text(msg.content)
        reasoning = ""
        if preserve_reasoning and hasattr(msg, "additional_kwargs") and hasattr(msg.additional_kwargs, "get"):
            reasoning = str(msg.additional_kwargs.get("reasoning_content") or "")

        calls: list[SerializedToolCall] = []
        for idx, tc in enumerate(msg.tool_calls or ()):
            tc_id = str(tc.get("id") or f"call_{int(time.time() * 1000)}_{idx}")
            name = str(tc.get("name") or "")
            args_json = json.dumps(tc.get("args") or {}, ensure_ascii=False)
            calls.append(SerializedToolCall(id=tc_id, name=name, arguments_json=args_json))

        for idx, itc in enumerate(getattr(msg, "invalid_tool_calls", None) or ()):
            tc_id = str(itc.get("id") or f"call_invalid_{int(time.time() * 1000)}_{idx}")
            name = str(itc.get("name") or "")
            args_raw = str(itc.get("args") or "{}")
            err = str(itc.get("error") or "Invalid tool arguments")
            calls.append(
                SerializedToolCall(
                    id=tc_id,
                    name=name,
                    arguments_json=args_raw,
                    parse_error=err,
                )
            )

        finish_reason = "stop"
        if hasattr(msg, "response_metadata") and hasattr(msg.response_metadata, "get"):
            finish_reason = str(msg.response_metadata.get("finish_reason") or "stop")

        return LLMResponse(
            content=content,
            reasoning_content=reasoning,
            tool_calls=tuple(calls),
            finish_reason=finish_reason,
            usage=extract_token_usage(msg),
        )
