"""Deterministic evidence obligations; never require a positive scientific result."""

from __future__ import annotations

from collections.abc import Iterable
import re

from ..domain import checks_passed


def resolve_cited_experiment_ids(report: str, job_ids: Iterable[str],
                                 job_names: dict[str, str] | None = None) -> tuple[set[str], set[str]]:
    known = set(job_ids)
    resolved: set[str] = set()
    unknown: set[str] = set()
    name_spans = []
    for job_id, name in (job_names or {}).items():
        if name:
            mentions = list(re.finditer(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", report, flags=re.IGNORECASE))
            if mentions:
                resolved.add(job_id)
                name_spans.extend(m.span() for m in mentions)
    tokens = {m.group() for m in re.finditer(r"\bexp_[a-f0-9]+\b", report)
              if not any(start <= m.start() and m.end() <= end for start, end in name_spans)}
    for token in tokens:
        if token in known:
            resolved.add(token)
        elif len(token) >= 12:
            matches = [jid for jid in known if jid.startswith(token)]
            if len(matches) == 1:
                resolved.add(matches[0])
            else:
                unknown.add(token)
        else:
            unknown.add(token)
    return resolved, unknown


_INTERPRETING_KINDS = frozenset({"experiment", "goal", "hypothesis", "literature"})


def pending_interpretations(snapshot: dict) -> list[str]:
    interpreted = {
        ref
        for note in snapshot["records"]
        if note["kind"] in _INTERPRETING_KINDS
        and (note.get("details") or {}).get("status", "active") != "archived"
        for ref in note["refs"]
    }
    return [j["id"] for j in snapshot["jobs"]
            if j["status"] in {"succeeded", "failed"} and j["id"] not in interpreted]


def cited_source_ids(snapshot: dict, report: str) -> set[str]:
    return {r["id"] for r in snapshot["records"] if r["kind"] == "source" and (
        re.search(r"(?<![\w-])" + re.escape(r["id"]) + r"(?![\w-])", report)
        or (r["details"].get("url") and r["details"]["url"] in report)
    )}


def delivery_issues(
    snapshot: dict,
    report: str,
    *,
    allow_literature: bool = False,
    require_verification: bool = False,
) -> list[str]:
    jobs = {j["id"]: j for j in snapshot["jobs"]}
    issues = []
    if not jobs:
        if allow_literature and cited_source_ids(snapshot, report):
            return issues
        honest_no_execution = (snapshot["study"]["scientific_outcome"] == "inconclusive"
                               and any(n["kind"] in _INTERPRETING_KINDS for n in snapshot["records"]))
        if not honest_no_execution:
            issues.append("No registered experiment evidence. Shell-generated result files do not satisfy the harness contract. "
                          "Submit experiments, or explicitly record an inconclusive outcome and the execution limitation.")
        return issues
    cited, unknown = resolve_cited_experiment_ids(
        report, jobs.keys(), {key: job["spec"].get("name", "") for key, job in jobs.items()})
    if unknown:
        issues.append(f"Report cites unknown experiment IDs: {sorted(unknown)}.")
    if report and not cited and any(j["status"] == "succeeded" for j in jobs.values()):
        issues.append("Report must cite the ledger experiment names or IDs underlying its experimental results.")
    if require_verification:
        outcome = (snapshot.get("study") or {}).get("scientific_outcome")
        documented_failures = {
            ref
            for rec in snapshot.get("records") or ()
            if rec.get("kind") in _INTERPRETING_KINDS
            and (rec.get("details") or {}).get("status", "active") != "archived"
            for ref in (rec.get("refs") or ())
        }
        for key in sorted(cited & jobs.keys()):
            job = jobs[key]
            if job["status"] != "succeeded":
                continue
            passed = checks_passed(job)
            if passed is None:
                issues.append(f"Cited experiment {key} has not been independently checked. Use verify_experiment.")
            elif passed is False and (outcome == "supported" or key not in documented_failures):
                issues.append(
                    f"Cited experiment {key} failed verification (checks_passed=False). "
                    "Checkers should validate measurement integrity rather than scientific hypothesis truth; "
                    "fix the measurement/checker and re-verify with verify_experiment, or record the failure in notebook."
                )
    return issues
