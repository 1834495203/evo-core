"""Evidence-linked notes; an observation is distinct from an execution result."""

from __future__ import annotations

from typing import Any

from ..domain import ResearchRecord
from ..storage.sqlite import SqliteResearchStore


class ResearchNotebook:
    def __init__(self, store: SqliteResearchStore, artifacts=None):
        self.store, self.artifacts = store, artifacts

    def record(self, study_id: str, kind: str, text: str, refs: tuple[str, ...] = (),
               details: dict[str, Any] | None = None, *, expected_revision: int | None = None,
               plan_version: int | None = None) -> ResearchRecord:
        if kind not in {"source", "search", "review", "summary", "protocol", "stage", "report", "question", "reproduction", "observation", "hypothesis", "method", "decision", "limitation", "document"}:
            raise ValueError("Unknown research record kind")
        if not text.strip():
            raise ValueError("A research record needs an explicit statement")
        details = dict(details or {})
        refs = self.store.resolve_experiment_refs(study_id, refs)
        current_plan = self.store.get(study_id).plan_version
        if plan_version is not None and (type(plan_version) is not int or not 1 <= plan_version <= current_plan):
            raise ValueError("Invalid originating plan version")
        details["plan_version"] = current_plan if plan_version is None else plan_version
        if self.artifacts is not None:
            details["text_hash"] = self.artifacts.put(text.encode("utf-8"))
        if kind in {"review", "summary"} and not refs:
            raise ValueError("Reviews and summaries must cite their underlying records or experiments")
        if kind == "review":
            source_ids = {n["id"] for n in self.store.snapshot(study_id)["records"] if n["kind"] == "source"}
            if not source_ids.intersection(refs):
                raise ValueError("A literature review must cite at least one read source")
        if kind == "decision":
            choice = str(details.get("choice") or "").strip()
            if not choice:
                details["choice"] = "continue"
            elif choice not in {"continue", "pivot", "park", "report"}:
                raise ValueError("A decision choice must be one of: continue, pivot, park, report")
            if not str(details.get("next_action", "")).strip():
                details["next_action"] = text.strip()[:160]
        if kind == "observation":
            if not refs:
                details.setdefault("evidence_status", "document" if details.get("document_ref") else "unlinked")
            else:
                snapshot = self.store.snapshot(study_id)
                known_jobs = {job["id"]: job for job in snapshot["jobs"]}
                known_records = {
                    n["id"] for n in snapshot["records"]
                    if n["kind"] in {
                        "source", "observation", "hypothesis", "method",
                        "reproduction", "document", "summary", "review", "decision",
                    }
                }
                for ref in refs:
                    if ref in known_jobs:
                        if known_jobs[ref]["status"] not in {"succeeded", "failed"}:
                            raise ValueError("A queued or running experiment is not an observed result")
                    elif ref in known_records or ref.startswith(("diag_", "artifact:")):
                        continue
                    else:
                        raise ValueError("An observation needs a result, diagnostic, artifact, read source, or prior note")
        record = ResearchRecord(self.store.next_id("note"), study_id, kind, text, refs, details)
        self.store.append(record, expected_revision=expected_revision)
        return record

    def source(
        self,
        study_id: str,
        title: str,
        url: str,
        excerpt: str,
        locator: str,
        *,
        reading_depth: str = "abstract_only",
        saved_path: str = "",
        content: str = "",
        module_ref: dict | None = None,
    ) -> ResearchRecord:
        if not url.startswith(("https://", "http://")) or not excerpt.strip() or not locator.strip():
            raise ValueError("A source needs its URL, actually read excerpt and locator")
        return self.record(
            study_id,
            "source",
            title,
            details={
                "url": url,
                "excerpt": excerpt,
                "locator": locator,
                "reading_depth": reading_depth,
                "saved_path": saved_path,
                "content_hash": self.artifacts.put((content or excerpt).encode("utf-8")) if self.artifacts else "",
                "plan_version": self.store.get(study_id).plan_version,
                "module_ref": module_ref,
            },
        )
