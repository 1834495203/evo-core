"""Read-only Companion Q&A service returning strongly-typed AskResponse (zero untyped dicts)."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from ..config import QaPolicyConfig
from ..core.llm import extract_text
from ..domain.models import AskMode, AskResponse, StudySnapshot
from ..domain.ports import ResearchRepository
from ..prompts import PromptCatalog


class CompanionQAAgent:
    """Constructor-injected read-only Q&A agent grounded strictly in StudySnapshot."""

    def __init__(
        self,
        *,
        repository: ResearchRepository,
        prompt_catalog: PromptCatalog,
        policy: QaPolicyConfig,
        chat_model: BaseChatModel | None = None,
    ) -> None:
        self._repository = repository
        self._prompt_catalog = prompt_catalog
        self._policy = policy
        self._chat_model = chat_model

    def _structured_summary(self, snap: StudySnapshot) -> str:
        lines = [
            f"Study {snap.study.id} (as_of={snap.as_of}, status={snap.study.status.value}, cursor={snap.event_cursor})",
            f"Experiments: {len(snap.experiments)} | Notes: {len(snap.notes)} | Papers: {len(snap.papers)}",
        ]
        for exp in snap.experiments[-self._policy.summary_recent_experiments :]:
            metrics_str = ", ".join(f"{m.name}={m.value}" for m in exp.metrics) or "none"
            lines.append(
                f"  - {exp.id} ({exp.spec.name}) [{exp.status.value} | checks={exp.checks_passed}] "
                f"metrics=[{metrics_str}]"
            )
        for note in snap.notes[-self._policy.summary_recent_notes :]:
            preview = note.text[: self._policy.note_preview_chars]
            lines.append(f"  - [{note.id} | {note.kind.value} | {note.status.value}] {preview}")
        return "\n".join(lines)

    def answer(self, study_id: str, question: str, *, use_llm: bool = True) -> AskResponse:
        snap = self._repository.snapshot(study_id)
        if not use_llm or self._chat_model is None:
            return AskResponse(
                study_id=study_id,
                as_of=snap.as_of,
                event_cursor=snap.event_cursor,
                mode=AskMode.DETERMINISTIC,
                answer=self._structured_summary(snap),
            )

        sys_prompt = self._prompt_catalog.load("companion_qa")
        snapshot_json = snap.model_dump_json()[: self._policy.snapshot_max_chars]
        user_payload = f"Snapshot:\n{snapshot_json}\n\nUser question: {question}"

        ai_msg = self._chat_model.invoke(
            [SystemMessage(content=sys_prompt), HumanMessage(content=user_payload)]
        )
        text = extract_text(ai_msg.content).strip() or self._structured_summary(snap)
        return AskResponse(
            study_id=study_id,
            as_of=snap.as_of,
            event_cursor=snap.event_cursor,
            mode=AskMode.LLM,
            answer=text,
        )
