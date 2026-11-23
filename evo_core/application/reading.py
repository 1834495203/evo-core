"""Durable reading coverage and linked notes over the study ledger."""


def document_reference(record):
    details = record["details"]
    if details.get("reading_receipt"):
        return details["document_ref"]
    paper = details.get("module_ref") or {}
    if record["kind"] == "source" and paper.get("kind") == "paper" and paper.get("id"):
        return f"paper:{paper['id']}"
    return None


class ReadingIndex:
    def __init__(self, ctx):
        self.ctx = ctx
        self.system = ctx.research_system

    def records_for(self, records, reference):
        return [r for r in records if document_reference(r) == reference and r["details"].get("read_span")]

    def validate_attachment(self, reference, records):
        if reference.startswith("artifact:"):
            self.system.artifacts.read(reference.removeprefix("artifact:"))
        elif reference.startswith("paper:"):
            if not any(document_reference(r) == reference for r in records):
                library = self.ctx.module_registry.service("literature.library")
                library.get(paper_id=reference.removeprefix("paper:"))
        else:
            raise ValueError("Attach the note to an artifact: or paper: reference from this study")

    @staticmethod
    def ranges(receipts):
        spans = [r["details"]["read_span"] for r in receipts]
        intervals = []
        for s in spans:
            if isinstance(s.get("spans"), list):
                for item in s["spans"]:
                    if isinstance(item, (list, tuple)) and len(item) == 2:
                        intervals.append((int(item[0]), int(item[1])))
            elif "start" in s and "end" in s:
                intervals.append((int(s["start"]), int(s["end"])))
        ranges = []
        for start, end in sorted(intervals):
            if end <= start:
                continue
            if ranges and start <= ranges[-1][1]:
                ranges[-1][1] = max(ranges[-1][1], end)
            else:
                ranges.append([start, end])
        return ranges

    def covers(self, records, reference, start, end):
        return any(a <= start and end <= b for a, b in self.ranges(self.records_for(records, reference)))

    def overview(self, records, reference, *, total_chars=None):
        receipts = self.records_for(records, reference)
        ids = {r["id"] for r in receipts}
        notes = [r for r in records if not document_reference(r) and (
            reference == r["details"].get("document_ref") or ids.intersection(r["refs"]))]
        note_index = [{"id": r["id"], "kind": r["kind"], "preview": r["text"][:260]} for r in notes]
        registry = self.ctx.module_registry
        if registry is not None and registry.has_capability("notes.store"):
            from .services import notes_service

            for note in reversed(notes_service(registry).search(query=reference)):
                details = note["details"]
                if (details.get("document_ref") == reference and details.get("project_memory")
                        and details.get("study_id") != self.ctx.study_id):
                    note_index.append({"id": f"memory:{note['id']}", "kind": note["kind"],
                                       "preview": note["text"][:260]})
        spans = [r["details"]["read_span"] for r in receipts]
        if total_chars is None:
            total_chars = next((s["total_chars"] for s in reversed(spans) if s.get("total_chars") is not None), None)
        ranges = self.ranges(receipts)
        covered_chars = sum(b - a for a, b in ranges)
        coverage = round(covered_chars / total_chars, 4) if total_chars else None
        first_gap = ranges[0][1] if ranges and ranges[0][0] == 0 else 0
        if not receipts:
            status = "unread"
        elif ranges and total_chars is not None and first_gap >= total_chars:
            status = "available_text_read"
        elif ranges:
            status = "partially_read"
        else:
            status = "selected_passages_read"
        paper = next((r for r in reversed(records) if r["kind"] == "source" and document_reference(r) == reference), None)
        return {
            "document_ref": reference, "reading_status": status, "total_chars": total_chars,
            "covered_chars": covered_chars, "coverage": coverage,
            **({"title": paper["text"][:200]} if paper else {}),
            "reading_depth": receipts[-1]["details"].get("reading_depth") if receipts else None,
            "read_ranges": ranges[:8], "read_range_count": len(ranges),
            "next_unread_offset": None if status == "available_text_read" else first_gap,
            "reading_count": len(receipts), "note_count": len(note_index),
            "recent_readings": [{"id": r["id"], "locator": r["details"].get("locator", "")[:120]}
                                for r in receipts[-4:]],
            "notes": note_index[-5:],
        }

    def read_artifact(self, records, reference, offset, max_chars, view):
        overview = self.overview(records, reference)
        start = max(0, offset or 0)
        if (view != "content" and offset is None and (overview["reading_count"] or overview["note_count"])):
            return overview
        content = self.system.artifacts.read(reference.removeprefix("artifact:")).decode("utf-8", errors="replace")
        total = len(content)
        end = min(total, start + max_chars)
        overview = self.overview(records, reference, total_chars=total)
        if view == "overview" or (view == "auto" and self.covers(records, reference, start, end)):
            return overview
        page = content[start:end]
        result = {**overview, "reference": reference, "content": page,
                  "next_offset": end if end < total else None}
        if not page:
            return result
        span = {"start": start, "end": end, "total_chars": total}
        receipt = next((r for r in self.records_for(records, reference) if r["details"]["read_span"] == span), None)
        if receipt:
            return {**result, "reading_id": receipt["id"], "previously_read": True}
        saved = self.system.notebook.record(self.ctx.study_id, "document", "Archived text passage",
                                            details={"reading_receipt": True, "document_ref": reference,
                                                     "read_span": span, "locator": f"chars {start}–{end}"})
        records = [*records, {"id": saved.id, "kind": saved.kind, "text": saved.text,
                             "details": saved.details, "refs": saved.refs}]
        return {**result, **self.overview(records, reference, total_chars=total), "reading_id": saved.id}
