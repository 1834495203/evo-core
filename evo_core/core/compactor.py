"""Strongly-typed ContextCompactor governed exclusively by CompactorConfig (zero magic numbers or dicts)."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import TypeAdapter

from ..config import CompactorConfig
from ..domain.models import SerializedMessage
from ..domain.ports import ResearchRepository
from ..prompts import PromptCatalog
from .llm import estimate_message_tokens, extract_text, lc_messages_to_serialized

_MESSAGES_ADAPTER = TypeAdapter(tuple[SerializedMessage, ...])


class ContextCompactor:
    """Archives oversized tool outputs and summarizes older turns using injected collaborators."""

    def __init__(
        self,
        *,
        config: CompactorConfig,
        repository: ResearchRepository,
        prompt_catalog: PromptCatalog,
    ) -> None:
        self._config = config
        self._repository = repository
        self._prompt_catalog = prompt_catalog

    @property
    def config(self) -> CompactorConfig:
        return self._config

    def count_tokens(self, messages: Sequence[BaseMessage | SerializedMessage]) -> int:
        return estimate_message_tokens(messages, chars_per_token=self._config.chars_per_token_estimate)

    def offload_tool_output(self, tool_name: str, content: str) -> str:
        if not self._config.enabled or len(content) <= self._config.max_tool_result_chars:
            return content
        sha = self._repository.put_artifact(content)
        half = max(
            self._config.offload_preview_min_chars,
            self._config.max_tool_result_chars // self._config.offload_preview_divisor,
        )
        return (
            f"{content[:half]}\n\n... [archived {len(content)} chars from {tool_name}; "
            f"read pages via read_evidence(reference='artifact:{sha}')] ...\n\n{content[-half:]}"
        )

    def _safe_split_index(self, messages: Sequence[BaseMessage]) -> int:
        n = len(messages)
        keep = self._config.keep_recent_messages
        if n <= keep + 2:
            return 1
        idx = max(1, n - keep)
        while idx > 1 and isinstance(messages[idx], ToolMessage):
            idx -= 1
        return idx

    def archive_and_summarize(
        self,
        messages: Sequence[BaseMessage],
        *,
        task_prompt: str,
        notebook_md: str,
        summarizer_model: BaseChatModel,
    ) -> str:
        """Archive messages into CAS and invoke summarizer_model using externalized prompt template."""
        serialized_tuple = lc_messages_to_serialized(messages)
        serialized_json = _MESSAGES_ADAPTER.dump_json(serialized_tuple).decode("utf-8")
        archive_sha = self._repository.put_artifact(serialized_json)

        cap = min(self._config.transcript_archive_cap_chars, self._config.context_limit_tokens * 2)
        trimmed_json = (
            serialized_json[: cap // 2] + "\n[Middle archived]\n" + serialized_json[-cap // 2 :]
            if len(serialized_json) > cap
            else serialized_json
        )

        summary_prompt = self._prompt_catalog.load("compactor_working_summary")
        user_payload = (
            f"Research task: {task_prompt}\n"
            f"Current notebook:\n{notebook_md or '(empty)'}\n"
            f"Archive: artifact:{archive_sha}\nTurns:\n{trimmed_json}"
        )
        try:
            ai_msg = summarizer_model.invoke(
                [
                    SystemMessage(content=summary_prompt),
                    HumanMessage(content=user_payload),
                ]
            )
            summary_text = extract_text(ai_msg.content).strip()[: self._config.summary_max_chars]
        except Exception:
            summary_text = f"Earlier turns archived at artifact:{archive_sha}."

        return f"Research handoff from earlier turns:\n{summary_text}\nFull archive: artifact:{archive_sha}"

    def compact_messages_if_needed(
        self,
        messages: Sequence[BaseMessage],
        *,
        task_prompt: str,
        notebook_md: str,
        summarizer_model: BaseChatModel,
        last_input_tokens: int = 0,
    ) -> tuple[list[BaseMessage], bool]:
        msg_list = list(messages)
        if not self._config.enabled:
            return msg_list, False
        threshold = int(self._config.context_limit_tokens * self._config.trigger_ratio)
        current_tokens = max(last_input_tokens, self.count_tokens(msg_list))
        if current_tokens < threshold:
            return msg_list, False

        split = self._safe_split_index(msg_list)
        if split <= 2:
            return msg_list, False

        handoff_text = self.archive_and_summarize(
            msg_list[1:split],
            task_prompt=task_prompt,
            notebook_md=notebook_md,
            summarizer_model=summarizer_model,
        )
        return [msg_list[0], HumanMessage(content=handoff_text), *msg_list[split:]], True
