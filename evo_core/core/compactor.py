"""Context compactor: archives oversized tool outputs and summarizes old turns at 80% window."""

from __future__ import annotations

import json
from typing import Any

from ..config import CompactorConfig
from ..domain.ports import LLMClient
from ..prompts import load_prompt
from ..storage.store import ResearchStore


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    total_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)
    return max(1, int(total_chars / 3.5))


def _safe_split_index(messages: list[dict[str, Any]], keep_recent: int) -> int:
    n = len(messages)
    if n <= keep_recent + 2:
        return 1
    idx = max(1, n - keep_recent)
    while idx > 1 and messages[idx].get("role") == "tool":
        idx -= 1
    return idx


class ContextCompactor:
    """Keeps conversation history within the model's context window without losing archived evidence."""

    def __init__(
        self,
        config: CompactorConfig,
        store: ResearchStore,
        *,
        prompts_dir: str | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.prompts_dir = prompts_dir

    def offload_tool_output(self, tool_name: str, content: str) -> str:
        if not self.config.enabled or len(content) <= self.config.max_tool_result_chars:
            return content
        sha = self.store.put_artifact(content)
        half = max(500, self.config.max_tool_result_chars // 3)
        return (
            f"{content[:half]}\n\n... [archived {len(content)} chars from {tool_name}; "
            f"read pages via read_evidence(reference='artifact:{sha}')] ...\n\n{content[-half:]}"
        )

    def compact_if_needed(
        self,
        messages: list[dict[str, Any]],
        *,
        task_prompt: str,
        notebook_md: str,
        llm: LLMClient,
        aux_model: str,
    ) -> tuple[list[dict[str, Any]], bool]:
        if not self.config.enabled:
            return messages, False
        threshold = int(self.config.context_limit_tokens * self.config.trigger_ratio)
        if estimate_tokens(messages) < threshold:
            return messages, False

        split = _safe_split_index(messages, self.config.keep_recent_messages)
        if split <= 2:
            return messages, False

        older = messages[1:split]
        serialized = json.dumps(older, ensure_ascii=False)
        archive_sha = self.store.put_artifact(serialized)
        cap = min(120_000, self.config.context_limit_tokens * 2)
        if len(serialized) > cap:
            serialized = serialized[: cap // 2] + "\n[Middle archived]\n" + serialized[-cap // 2 :]

        summary_prompt = load_prompt("compactor_working_summary", prompts_dir=self.prompts_dir)
        summary_text = ""
        try:
            resp = llm.complete(
                [
                    {"role": "system", "content": summary_prompt},
                    {
                        "role": "user",
                        "content": (
                            f"Research task: {task_prompt}\n"
                            f"Current notebook:\n{notebook_md or '(empty)'}\n"
                            f"Archive: artifact:{archive_sha}\nTurns:\n{serialized}"
                        ),
                    },
                ],
                model=aux_model,
                max_tokens=1600,
                thinking_override="disabled",
            )
            summary_text = (resp.content or "").strip()[:7000]
        except Exception:
            summary_text = f"Earlier turns archived at artifact:{archive_sha}."

        handoff = {
            "role": "user",
            "content": f"Research handoff from earlier turns:\n{summary_text}\nFull archive: artifact:{archive_sha}",
        }
        return [messages[0], handoff, *messages[split:]], True
