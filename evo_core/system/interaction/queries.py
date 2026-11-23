"""The observer receives this read interface, not the controller or harness."""

from __future__ import annotations

from ..domain import checks_passed
from ..ports import SnapshotReader
from ..research.evidence_contract import pending_interpretations


class ResearchQueries:
    def __init__(self, reader: SnapshotReader):
        self._reader = reader

    def snapshot(self, study_id: str) -> dict:
        return self._reader.snapshot(study_id)

    def records(self, study_id: str, *, kind: str = "", offset: int = 0, limit: int = 20) -> dict:
        snapshot = self.snapshot(study_id)
        records = [r for r in snapshot["records"] if not kind or r["kind"] == kind]
        start, cap = max(0, offset), max(1, min(100, limit))
        return {"total": len(records), "records": records[start:start+cap], "event_cursor": snapshot["event_cursor"]}

    def progress(self, study_id: str, *, coding_tasks: list[dict] | None = None) -> dict:
        snapshot = self.snapshot(study_id)
        records = snapshot["records"]
        jobs = snapshot["jobs"]
        coding = list(coding_tasks or ())
        sources_count = sum(1 for r in records if r.get("kind") == "source")
        goals_count = sum(1 for r in records if r.get("kind") == "goal")
        hypotheses_count = sum(1 for r in records if r.get("kind") == "hypothesis")
        experiment_notes_count = sum(1 for r in records if r.get("kind") == "experiment")
        literature_notes_count = sum(1 for r in records if r.get("kind") == "literature")
        reports_count = sum(1 for r in records if r.get("kind") == "report")
        notes_count = goals_count + hypotheses_count + experiment_notes_count + literature_notes_count
        exp_by_status = {
            status: sum(1 for j in jobs if j.get("status") == status)
            for status in ("queued", "running", "succeeded", "failed", "superseded")
        }
        coding_by_status = {
            status: sum(1 for c in coding if c.get("status") == status)
            for status in ("queued", "running", "completed", "failed", "cancelled", "interrupted")
        }
        checked_experiments = sum(1 for j in jobs if checks_passed(j) is True)
        if reports_count > 0:
            inferred_stage = "reporting"
        elif checked_experiments > 0 or experiment_notes_count > 0:
            inferred_stage = "analyzing"
        elif jobs:
            inferred_stage = "experimenting"
        elif sources_count > 0 or notes_count > 0:
            inferred_stage = "planning"
        else:
            inferred_stage = "intake"
        return {
            "as_of": snapshot["as_of"], "event_cursor": snapshot["event_cursor"],
            "study": snapshot["study"],
            "experiment_budget": snapshot.get("experiment_budget"),
            "stage_summary": {
                "inferred_stage": inferred_stage,
                "sources_count": sources_count,
                "notes_count": notes_count,
                "goals_count": goals_count,
                "hypotheses_count": hypotheses_count,
                "experiment_notes_count": experiment_notes_count,
                "literature_notes_count": literature_notes_count,
                "decisions_count": goals_count,
                "reports_count": reports_count,
                "experiments_by_status": exp_by_status,
                "coding_tasks_by_status": coding_by_status,
                "checked_experiments": checked_experiments,
            },
            "evidence_obligations": {
                "uninterpreted_experiments": pending_interpretations(snapshot),
                "unchecked_experiments": [j["id"] for j in jobs
                                          if j["status"] == "succeeded" and not j.get("checks")],
            },
            "experiments": [
                {
                    "id": j["id"],
                    "name": j["spec"].get("name", ""),
                    "display_name": j["spec"].get("name") or j["spec"]["purpose"] or j["id"],
                    "purpose": j["spec"]["purpose"],
                    "parent_id": j["spec"].get("parent_id", ""),
                    "code_submission_id": j["spec"].get("code_submission_id", ""),
                    "status": j["status"],
                    "checks_passed": checks_passed(j),
                    "checks": j.get("checks", []),
                    "notes": [r["text"] for r in records if j["id"] in r.get("refs", ())],
                    "plan_version": j["plan_version"],
                    "result": j["result"],
                }
                for j in jobs
            ],
            "coding_tasks": coding,
            "recent_notes": records[-10:], "commands": snapshot["commands"],
        }
