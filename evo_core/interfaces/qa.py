"""Read-only Companion Q&A Agent grounded strictly in ResearchStore snapshots."""

from __future__ import annotations

import json
from typing import Any

from ..domain.ports import LLMClient
from ..prompts import load_prompt
from ..storage.store import ResearchStore


class CompanionQAAgent:
    """Answers user questions from durable snapshots without interrupting the main run."""

    def __init__(
        self,
        store: ResearchStore,
        *,
        llm_client: LLMClient | None = None,
        model: str | None = None,
        prompts_dir: str | None = None,
    ) -> None:
        self.store = store
        self.llm_client = llm_client
        self.model = model
        self.prompts_dir = prompts_dir

    @staticmethod
    def _structured_summary(snap: dict[str, Any]) -> str:
        study = snap["study"]
        exps = snap.get("experiments") or []
        notes = snap.get("notes") or []
        lines = [
            f"Study {study['id']} (as_of={snap['as_of']}, status={study['status']}, cursor={snap['event_cursor']})",
            f"Experiments: {len(exps)} | Notes: {len(notes)} | Papers: {len(snap.get('papers') or [])}",
        ]
        for exp in exps[-6:]:
            spec = exp.get("spec") or {}
            lines.append(
                f"  - {exp['id']} ({spec.get('name', '')}) [{exp['status']} | checks={exp.get('checks_passed')}] "
                f"metrics={exp.get('metrics') or {}}"
            )
        for note in notes[-5:]:
            lines.append(f"  - [{note['id']} | {note['kind']} | {note['status']}] {note['text'][:180]}")
        return "\n".join(lines)

    def answer(self, study_id: str, question: str, *, use_llm: bool = True) -> dict[str, Any]:
        snap = self.store.snapshot(study_id)
        if not use_llm or self.llm_client is None:
            return {
                "study_id": study_id,
                "as_of": snap["as_of"],
                "event_cursor": snap["event_cursor"],
                "mode": "deterministic",
                "answer": self._structured_summary(snap),
            }

        sys_prompt = load_prompt("companion_qa", prompts_dir=self.prompts_dir)
        resp = self.llm_client.complete(
            [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": (
                        f"Snapshot:\n{json.dumps(snap, ensure_ascii=False)[:40000]}\n\n"
                        f"User question: {question}"
                    ),
                },
            ],
            model=self.model,
            max_tokens=1500,
            thinking_override="disabled",
        )
        return {
            "study_id": study_id,
            "as_of": snap["as_of"],
            "event_cursor": snap["event_cursor"],
            "mode": "llm",
            "answer": (resp.content or "").strip() or self._structured_summary(snap),
        }
