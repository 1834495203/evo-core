"""Living research notebook over the durable study store.

Supports mutable, versioned research notes across four natural categories
(goal, hypothesis, experiment, literature) alongside system evidence records
(source, search, report, document, protocol).
"""

from __future__ import annotations

import re
from typing import Any

from ..domain import ResearchRecord, checks_passed, now
from ..storage.sqlite import SqliteResearchStore
from .evidence_contract import pending_interpretations

NOTE_KINDS: tuple[str, ...] = ("goal", "hypothesis", "experiment", "literature")
SYSTEM_RECORD_KINDS: tuple[str, ...] = ("source", "search", "report", "document", "protocol")
NOTE_STATUSES: tuple[str, ...] = (
    "active",
    "supported",
    "refuted",
    "inconclusive",
    "superseded",
    "archived",
)

_KIND_ALIASES: dict[str, str] = {
    # goal
    "goal": "goal",
    "goals": "goal",
    "plan": "goal",
    "plans": "goal",
    "todo": "goal",
    "todos": "goal",
    "focus": "goal",
    "decision": "goal",
    "decisions": "goal",
    "question": "goal",
    "direction": "goal",
    "stage": "goal",
    "method": "goal",
    "methodology": "goal",
    # hypothesis
    "hypothesis": "hypothesis",
    "hypotheses": "hypothesis",
    "claim": "hypothesis",
    "idea": "hypothesis",
    "theory": "hypothesis",
    # experiment
    "experiment": "experiment",
    "experiments": "experiment",
    "observation": "experiment",
    "observations": "experiment",
    "finding": "experiment",
    "findings": "experiment",
    "result": "experiment",
    "results": "experiment",
    "conclusion": "experiment",
    "limitation": "experiment",
    "limitations": "experiment",
    "reproduction": "experiment",
    "note": "experiment",
    "notes": "experiment",
    "draft": "experiment",
    "analysis": "experiment",
    "summary": "experiment",
    # literature
    "literature": "literature",
    "lit": "literature",
    "review": "literature",
    "lit_review": "literature",
    "literature_review": "literature",
    "paper": "literature",
    "papers": "literature",
    "reading": "literature",
    "citation": "literature",
}

_STATUS_ALIASES: dict[str, str] = {
    "active": "active",
    "open": "active",
    "in_progress": "active",
    "testing": "active",
    "pending": "active",
    "supported": "supported",
    "confirmed": "supported",
    "verified": "supported",
    "refuted": "refuted",
    "rejected": "refuted",
    "falsified": "refuted",
    "inconclusive": "inconclusive",
    "unclear": "inconclusive",
    "superseded": "superseded",
    "replaced": "superseded",
    "obsolete": "superseded",
    "archived": "archived",
    "done": "archived",
    "completed": "archived",
    "closed": "archived",
    "resolved": "archived",
}


def normalize_note_kind(raw: str | None, *, default: str = "experiment") -> str:
    cleaned = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not cleaned:
        return default
    return _KIND_ALIASES.get(cleaned, default)


def normalize_note_status(raw: str | None, *, default: str = "active") -> str:
    cleaned = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not cleaned:
        return default
    return _STATUS_ALIASES.get(cleaned, default)


class ResearchNotebook:
    def __init__(self, store: SqliteResearchStore, artifacts=None):
        self.store, self.artifacts = store, artifacts

    def _auto_extract_refs(self, study_id: str, text: str, snapshot: dict[str, Any]) -> list[str]:
        """Extract valid study-local job, note, paper, diagnostic, and artifact IDs from text."""
        if not text:
            return []
        found: list[str] = []
        known_jobs = {j["id"] for j in snapshot["jobs"]}
        known_records = {r["id"] for r in snapshot["records"]}

        for token in re.findall(r"\bexp_[a-f0-9]+\b", text):
            if token in known_jobs:
                found.append(token)
            elif len(token) >= 12:
                matches = [jid for jid in known_jobs if jid.startswith(token)]
                if len(matches) == 1:
                    found.append(matches[0])

        for job in snapshot["jobs"]:
            name = str((job.get("spec") or {}).get("name") or "").strip()
            if len(name) >= 3 and re.search(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", text, flags=re.IGNORECASE):
                found.append(job["id"])

        for token in re.findall(r"\bnote-\d+\b", text):
            if token in known_records:
                found.append(token)

        paper_tokens = re.findall(r"\b(?:paper:)?(paper-\d+)\b", text)
        if paper_tokens:
            resolved_papers = self.store.resolve_experiment_refs(study_id, [f"paper:{p}" for p in paper_tokens])
            for rid in resolved_papers:
                if rid in known_records:
                    found.append(rid)

        for token in re.findall(r"\bdiag_[a-f0-9]{12}\b", text):
            diag_path = self.store.path.parent / "engineering" / token / "record.json"
            if diag_path.is_file():
                found.append(token)

        for token in re.findall(r"artifact:[a-f0-9]{64}", text):
            digest_hex = token.removeprefix("artifact:")
            if (self.store.path.parent / "artifacts" / digest_hex).is_file():
                found.append(token)

        return list(dict.fromkeys(found))

    def upsert(
        self,
        study_id: str,
        *,
        note_id: str = "",
        kind: str = "",
        text: str = "",
        title: str = "",
        status: str = "",
        refs: tuple[str, ...] | list[str] | None = None,
        document_ref: str = "",
        details: dict[str, Any] | None = None,
        expected_revision: int | None = None,
        plan_version: int | None = None,
    ) -> ResearchRecord:
        """Create a new living note or update an existing note in place (versioning the prior revision)."""
        clean_id = str(note_id or "").strip()
        existing: ResearchRecord | None = None
        if clean_id:
            try:
                existing = self.store.get_record(study_id, clean_id)
            except KeyError as exc:
                raise ValueError(f"Unknown note_id: {clean_id}") from exc
            if existing.kind in SYSTEM_RECORD_KINDS:
                raise ValueError(f"Record {clean_id} ({existing.kind}) is a system record and cannot be edited as a note")

        final_kind = normalize_note_kind(kind, default=existing.kind if existing else "experiment")
        final_text = text.strip() if text and text.strip() else (existing.text if existing else "")
        if not final_text:
            raise ValueError("A note requires non-empty text")

        current_plan = self.store.get(study_id).plan_version
        if plan_version is not None and (type(plan_version) is not int or not 1 <= plan_version <= current_plan):
            raise ValueError("Invalid originating plan version")

        snapshot = self.store.snapshot(study_id)
        explicit_refs: tuple[str, ...] = ()
        if refs is not None:
            explicit_refs = self.store.resolve_experiment_refs(study_id, refs)
        elif existing is not None:
            explicit_refs = existing.refs

        auto_refs = self._auto_extract_refs(study_id, final_text, snapshot)
        merged_refs = tuple(dict.fromkeys([*explicit_refs, *(r for r in auto_refs if r != clean_id)]))

        merged_details: dict[str, Any] = dict(existing.details) if existing else {}
        if details:
            merged_details.update(details)
        merged_details["plan_version"] = current_plan if plan_version is None else plan_version
        if title and title.strip():
            merged_details["title"] = title.strip()[:140]
        elif "title" not in merged_details:
            merged_details["title"] = ""

        if status:
            merged_details["status"] = normalize_note_status(status, default=merged_details.get("status", "active"))
        else:
            merged_details.setdefault("status", "active")

        if document_ref:
            merged_details["document_ref"] = document_ref

        if self.artifacts is not None:
            merged_details["text_hash"] = self.artifacts.put(final_text.encode("utf-8"))

        ts = now()
        if existing is not None:
            merged_details["version"] = int(existing.details.get("version") or 1) + 1
            merged_details["updated_at"] = ts
            updated = ResearchRecord(
                id=existing.id,
                study_id=study_id,
                kind=final_kind,
                text=final_text,
                refs=merged_refs,
                details=merged_details,
                created_at=existing.created_at,
            )
            self.store.update_record(updated, expected_revision=expected_revision)
            return updated

        merged_details["version"] = 1
        merged_details["updated_at"] = ts
        record = ResearchRecord(
            id=self.store.next_id("note"),
            study_id=study_id,
            kind=final_kind,
            text=final_text,
            refs=merged_refs,
            details=merged_details,
            created_at=ts,
        )
        self.store.append(record, expected_revision=expected_revision)
        return record

    def history(self, study_id: str, note_id: str) -> list[dict[str, Any]]:
        """Return prior revisions of a note in chronological order."""
        return self.store.record_history(study_id, note_id)

    def record(
        self,
        study_id: str,
        kind: str,
        text: str,
        refs: tuple[str, ...] = (),
        details: dict[str, Any] | None = None,
        *,
        expected_revision: int | None = None,
        plan_version: int | None = None,
    ) -> ResearchRecord:
        """Internal record entry point for system records (source, search, report, document, protocol) and notes."""
        raw_kind = str(kind or "").strip().lower()
        if raw_kind not in SYSTEM_RECORD_KINDS:
            return self.upsert(
                study_id,
                kind=raw_kind,
                text=text,
                refs=refs,
                details=details,
                expected_revision=expected_revision,
                plan_version=plan_version,
            )
        if not text.strip():
            raise ValueError("A research record needs an explicit statement")
        rec_details = dict(details or {})
        resolved_refs = self.store.resolve_experiment_refs(study_id, refs)
        current_plan = self.store.get(study_id).plan_version
        if plan_version is not None and (type(plan_version) is not int or not 1 <= plan_version <= current_plan):
            raise ValueError("Invalid originating plan version")
        rec_details["plan_version"] = current_plan if plan_version is None else plan_version
        if self.artifacts is not None:
            rec_details["text_hash"] = self.artifacts.put(text.encode("utf-8"))
        record = ResearchRecord(self.store.next_id("note"), study_id, raw_kind, text, resolved_refs, rec_details)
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

    @staticmethod
    def render_context(snapshot: dict[str, Any], *, max_chars: int = 4500) -> str:
        """Render the active living research notebook as a compact working-memory block."""
        records = snapshot.get("records") or []
        jobs = snapshot.get("jobs") or []
        study = snapshot.get("study") or {}

        notes = [
            r for r in records
            if r.get("kind") in NOTE_KINDS
            and not (r.get("details") or {}).get("reading_receipt")
            and (r.get("details") or {}).get("status", "active") != "archived"
        ]
        uninterpreted = pending_interpretations(snapshot)
        unchecked = [j["id"] for j in jobs if j.get("status") == "succeeded" and not j.get("checks")]

        if not notes and not uninterpreted and not unchecked:
            return ""

        job_names = {j["id"]: (j.get("spec") or {}).get("name") or j["id"] for j in jobs}

        def fmt_note(rec: dict[str, Any], text_cap: int = 240) -> str:
            d = rec.get("details") or {}
            status = d.get("status") or "active"
            version = int(d.get("version") or 1)
            title = str(d.get("title") or "").strip()
            body = " ".join(str(rec.get("text") or "").split())
            if len(body) > text_cap:
                body = body[: text_cap - 1].rstrip() + "…"
            header = f"[{rec['id']} | {status} | v{version}]"
            if title:
                header += f" **{title}**:"
            refs = list(rec.get("refs") or ())[:4]
            ref_str = ""
            if refs:
                labels = [job_names.get(r, r) for r in refs]
                ref_str = f" (refs: {', '.join(labels)})"
            return f"- {header} {body}{ref_str}"

        sections: list[tuple[str, list[dict[str, Any]], int, int]] = [
            ("Goals & Plan", [n for n in notes if n["kind"] == "goal"], 6, 260),
            ("Hypotheses", [n for n in notes if n["kind"] == "hypothesis"], 8, 240),
            ("Experiments", [n for n in notes if n["kind"] == "experiment"], 8, 220),
            ("Literature", [n for n in notes if n["kind"] == "literature"], 6, 220),
        ]

        lines: list[str] = [
            f"<research_notebook phase={study.get('phase', 'intake')!r} outcome={study.get('scientific_outcome', 'unassessed')!r}>"
        ]
        budget = max_chars - 300
        used = len(lines[0])

        for heading, items, cap_items, text_cap in sections:
            if not items:
                continue
            # Prioritize active notes first, then most recently updated
            active_items = [n for n in items if (n.get("details") or {}).get("status", "active") == "active"]
            other_items = [n for n in items if (n.get("details") or {}).get("status", "active") != "active"]
            selected = (active_items[-cap_items:] + other_items[-max(0, cap_items - len(active_items)):])[-cap_items:]
            block = [f"## {heading}"]
            for rec in selected:
                line = fmt_note(rec, text_cap=text_cap)
                if used + len(line) + 2 > budget:
                    break
                block.append(line)
                used += len(line) + 1
            if len(block) > 1:
                lines.extend(block)

        if uninterpreted:
            labels = [f"{jid} ({job_names[jid]})" if job_names.get(jid) and job_names[jid] != jid else jid for jid in uninterpreted[-8:]]
            lines.append(f"## Uninterpreted Experiments ({len(uninterpreted)})")
            lines.append("- " + ", ".join(labels))
        if unchecked:
            labels = [f"{jid} ({job_names[jid]})" if job_names.get(jid) and job_names[jid] != jid else jid for jid in unchecked[-8:]]
            lines.append(f"## Unchecked Successful Runs ({len(unchecked)})")
            lines.append("- " + ", ".join(labels))

        lines.append("</research_notebook>")
        return "\n".join(lines)
