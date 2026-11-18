"""Small model-facing interface over the existing research services."""

import json
import re
from dataclasses import replace

from .reading import ReadingIndex, document_reference
from .run_feedback import experiment_failure
from .text_search import search_text

from .experiment_request import ExperimentRequest
from .projections import project_note
from .services import notes_service
from ..plugins.memory import MemoryPlugin
from ..protocol import ToolDef
from ..system.domain import checks_passed
from ..system.research.evidence_contract import cited_source_ids, resolve_cited_experiment_ids
from ..system.research.tools import archive_tools


RESEARCHER_PROMPT = """You are EvoCore, an autonomous researcher. Choose the next scientific action
from the question and available evidence. You can read literature, design an experiment,
revisit earlier findings, or finish whenever you have a justified answer.

For an experiment, specify the question, the comparison, the controls and metrics, and
what outcome would change your interpretation. The harness arranges implementation,
tests, execution and result checks. If a frozen version is ready for review, use
read_evidence to inspect its files and decide whether it implements the design.
While work is running you can continue research or wait_for_evidence for an actionable event.
Use record_note for your hypotheses, decisions and limitations. Save reusable findings
as project memory with evidence references. Prior notes are background, not fresh measurements.

Report the sources actually read, cite identifiers returned by the evidence tools, and
distinguish hypotheses, measurements, interpretations and uncertainty. Mention limitations
including unavailable evidence. Write the report as your final answer; the harness archives it."""

SINGLE_AGENT_PROMPT = """You are EvoCore. Use the user's research question and available evidence to
choose your next action. You can read literature, inspect and change workspace files, run a trial,
reuse earlier evidence, or finish. Follow the topic's scope and explain any material change.

When running an experiment, favor a small comparison that can produce useful evidence quickly.
Use only the files needed for that run. You can deliver a pilot, inspect its result, change the
design, and submit another experiment. Use actual environment evidence before ruling out a
dependency or dataset. Use run_diagnostic for environment probes, setup, tests, debugging,
or non-measurement analysis. Diagnostic output is engineering history and uses no experiment slot.
Use run_experiment for a scientific question with an explicit comparison and planned metrics.
The harness freezes the code and inputs, runs them, and saves the result.
Write measurements to outputs/metrics.json. Supply an independent checker when you need a checked
result. Use verify_experiment to check a completed run without repeating it. A checker can be a
pytest file or a script writing outputs/checks.json with named checks and boolean passed values.

Use read_paper with focus_query when you need passages about a specific scientific question. The harness
saves a reading receipt with the passage's source ID and locator. When a reading changes your understanding
or your next action, write a short record_note before moving on. Include what you learned, what it changes
or leaves unresolved, and the source ID in refs. A reading receipt records the excerpt; your note records your
interpretation. Skip notes on irrelevant pages. Before rereading, check the notes and reading locators already saved.
Batch a useful note with your next action when practical.
Every returned document_ref has a reading overview with saved notes and coverage. On reopening it,
use the overview first, then read an unread range or request view=content when you need to verify text.
Attach notes directly with record_note(document_ref=...). Cite a source ID when a note relies on a paper passage.
Use search_text to locate a claim or code passage before opening a long workspace document. It returns a pinned
artifact reference and read_offset; pass both to read_evidence so your reading receipt and notes refer to that exact snapshot.
For workspace text you want to annotate, open it with read_evidence(reference="workspace:<path>").

Cite the papers you actually read and the experiment identifiers returned by the harness. Explain uncertainty
and limits. Finish with your report in the final answer when the evidence supports it. Read long archived
content in pages with read_evidence."""


class ResearcherTools:
    def __init__(self, ctx, kernel, registry):
        self.ctx = ctx
        self.kernel = kernel
        self.registry = registry
        self.system = ctx.research_system
        self.single = ctx.config.researcher_tools == "single"
        if self.single:
            from .engineering import EngineeringRuns
            from ..plugins.harness import _resolve_science_python
            self.engineering = EngineeringRuns(ctx, _resolve_science_python(ctx))
            self.reading = ReadingIndex(ctx)
        self.experiment = ExperimentRequest(ctx, self.call) if "prepare_coding_submission" in registry and (
            "submit_experiment" in registry and self.system.modules.has_capability("experiment.execution")
        ) else None
        self.project_notes = notes_service(ctx.module_registry) if ctx.module_registry.has_capability("notes.store") else None
        self.legacy_memory = next((p for p in kernel.plugins if isinstance(p, MemoryPlugin)), None)
        self.previous_experiment_status = ""
        self.initial_context_pending = True
        self.last_progress_archive = ""

    def search_workspace_text(self, query, path=".", reference="", limit=12, case_sensitive=False):
        """Search text and return immutable references for workspace matches."""
        return search_text(self.ctx, query, path, reference, limit, case_sensitive)

    def run_experiment(self, name, purpose, comparison, metrics, entrypoint, files=None, check_entrypoint=None, data_version="",
                       datasets=None, input_jobs=None, args=None, seed=0, wait=True):
        if not purpose.strip() or not comparison.strip() or not metrics or any(not metric.strip() for metric in metrics):
            raise ValueError("Declare a scientific question, comparison and at least one planned metric. "
                             "Use run_diagnostic for environment probes, tests, or debugging.")
        options = {"check_entrypoint": check_entrypoint, "datasets": datasets, "input_jobs": input_jobs, "args": args}
        result = self.call(
            "submit_experiment", name=name, purpose=purpose,
            protocol=json.dumps({"comparison": comparison, "metrics": metrics}, ensure_ascii=False), entrypoint=entrypoint,
            files=files or [entrypoint],
            data_version=data_version or ("registered-inputs" if datasets else "synthetic-v1"),
            seed=seed, wait=wait, request_key=self.ctx.tool_request_key or "",
            **{key: value for key, value in options.items() if value is not None},
        )
        job = self.system.harness.get(result["job_id"]) if result.get("status") == "failed" else None
        return self.experiment_brief(result, job)

    def recover_tool(self, record):
        """Reconcile an interrupted call using durable evidence, without launching it again."""
        key = record["request_key"]
        if record["tool"] == "run_experiment":
            jobs = self.system.harness.list_jobs(self.ctx.study_id)
            job = next((item for item in jobs if item["request_key"] == key), None)
            if job:
                result = job.get("result") or {}
                return self.experiment_brief({
                    "job_id": job["id"], "name": job["spec"].get("name", ""), "status": job["status"],
                    "checks_passed": checks_passed(job), "metrics": result.get("metrics", {}),
                    "error": result.get("error", ""),
                }, job) | {"recovered": True, "request_key": key}
        if record["tool"] == "run_diagnostic":
            run_id = self.engineering.run_id(key)
            try:
                diagnostic = self.engineering.read(run_id)
            except FileNotFoundError:
                pass
            else:
                status = diagnostic["status"]
                result = {k: diagnostic[k] for k in ("kind", "purpose", "returncode", "logs", "outputs")
                          if k in diagnostic}
                if status in {"failed", "timed_out"}:
                    result["failure"] = diagnostic.get("failure") or self.engineering.failure(diagnostic)
                return result | {"id": run_id, "reference": f"diagnostic:{run_id}", "recovered": True,
                                 "status": "unconfirmed" if status == "running" else status}
        return None

    def wait_for_experiments(self, experiments=None, wait_seconds=120):
        diag_refs = [
            ref.removeprefix("diagnostic:")
            for ref in (experiments or ())
            if ref.startswith(("diag_", "diagnostic:"))
        ]
        exp_refs = [
            ref for ref in (experiments or ())
            if not ref.startswith(("diag_", "diagnostic:"))
        ]
        if diag_refs and not exp_refs:
            return self.engineering.wait_for(diag_refs, timeout_seconds=wait_seconds)
        if not experiments:
            running_diags = [d["id"] for d in self.engineering.recent(4) if d.get("status") == "running"]
            has_pending_exps = any(
                j["status"] in {"queued", "running"} or (j["status"] == "succeeded" and j["spec"].get("check_entrypoint") and not j.get("checks"))
                for j in self.snapshot()["jobs"]
            )
            if running_diags and not has_pending_exps:
                return self.engineering.wait_for(running_diags, timeout_seconds=wait_seconds)
        options = {"experiments": exp_refs} if exp_refs else {}
        results = self.call("poll_experiments", wait_seconds=wait_seconds, **options)
        briefs = [self.experiment_brief(result, self.system.harness.get(result["job_id"])
                                       if result.get("status") == "failed" else None) for result in results]
        if diag_refs:
            briefs.extend(self.engineering.wait_for(diag_refs, timeout_seconds=wait_seconds))
        return briefs

    def experiment_brief(self, result, job=None):
        brief = {key: result[key] for key in ("job_id", "name", "status", "checks_passed", "error") if key in result}
        metrics = result.get("metrics") or {}
        if metrics:
            brief["metrics"] = {key: value for key, value in list(metrics.items())[:12]
                                if type(value) in {int, float, bool}}
            brief["metric_keys"] = list(metrics)[:30]
            brief["metrics_file"] = "outputs/metrics.json"
        if job is not None:
            status = job.get("status") if isinstance(job, dict) else job.status
            if status == "failed":
                brief["failure"] = experiment_failure(job, self.system.artifacts)
        return brief

    def call(self, name, /, **kwargs):
        actor = self.ctx.actor
        raw = self.kernel.execute_tool_with_hooks(self.ctx.state, self.ctx, self.registry, name, kwargs,
                                                  actor=actor, call_num=self.ctx.state.model_calls)
        if not isinstance(raw, str) or raw.startswith(("[TOOL", "Unknown tool", "Error:")):
            raise RuntimeError(str(raw))
        return json.loads(raw)

    def snapshot(self):
        return self.system.queries.snapshot(self.ctx.study_id)

    def find_papers(self, query, limit=5):
        candidates = self.call("find_papers", query=query, limit=max(1, min(8, limit)))
        return [{**{key: item[key] for key in ("candidate_id", "title", "url", "year", "doi") if key in item},
                 "abstract_preview": str(item.get("abstract") or "")[:170]} for item in candidates]

    def read_paper(self, reference, offset=None, max_chars=12000, focus_query="", view="auto"):
        if self.single:
            reference = reference.removeprefix("paper:")
            max_chars = min(max(1, max_chars), 2400)
            if reference.startswith(("note-", "https://", "http://")):
                for record in reversed(self.snapshot()["records"]):
                    if record["kind"] != "source":
                        continue
                    meta = record["details"]
                    paper_id = (meta.get("module_ref") or {}).get("id")
                    if paper_id and (record["id"] == reference or meta.get("url") == reference):
                        reference = paper_id
                        break
        if reference.startswith(("https://", "http://")):
            paper = self.call("add_paper", title=reference, abstract="", notes="", url=reference)
            reference = paper["id"]
        elif ":" in reference and "admit_paper" in self.registry:
            paper = self.call("admit_paper", candidate_id=reference, notes="")
            reference = paper["id"]
        document_ref = f"paper:{reference}"
        if self.single:
            records = self.snapshot()["records"]
            self.reading.validate_attachment(document_ref, records)
            overview = self.reading.overview(records, document_ref)
            if view == "overview":
                return overview
            if view == "auto":
                if focus_query.strip():
                    for rec in reversed(self.reading.records_for(records, document_ref)):
                        if rec["details"]["read_span"].get("focus_query") == focus_query.strip():
                            repeated = {"source_id": rec["id"], "previously_read": True}
                            self.track_reading(repeated)
                            return {**overview, **repeated}
                elif offset is None and (overview["reading_count"] or overview["note_count"]):
                    return overview
                elif offset is not None:
                    end = max(0, offset) + max_chars
                    if overview["total_chars"] is not None:
                        end = min(end, overview["total_chars"])
                    if self.reading.covers(records, document_ref, max(0, offset), end):
                        return overview
        result = self.call("read_library_paper", paper_id=reference, offset=max(0, offset or 0), limit=min(16000, max_chars),
                           focus_query=focus_query)
        if self.single:
            if result.get("source_id"):
                self.track_reading(result)
            return {**result, "document_ref": document_ref,
                    "reading": self.reading.overview(self.snapshot()["records"], document_ref)}
        for record in reversed(self.snapshot()["records"]):
            module_ref = record["details"].get("module_ref") or {}
            if record["kind"] == "source" and module_ref.get("id") == reference:
                result["source_id"] = record["id"]
                break
        return result

    def track_reading(self, result):
        state = self.ctx.state
        source_id = result["source_id"]
        if source_id in state.metadata.get("noted_readings", []):
            result["previously_read"] = True
            return
        pending = state.metadata.setdefault("readings_without_notes", [])
        repeated = source_id in pending
        if not repeated:
            pending.append(source_id)
            del pending[:-100]
        if repeated:
            result["previously_read"] = True
        last_notice = state.metadata.get("last_reading_note_notice", -12)
        if (repeated or len(pending) >= 8) and state.model_calls - last_notice >= 12:
            state.metadata["last_reading_note_notice"] = state.model_calls
            state.add_notice(
                "[Reading progress] Source passages saved without an observation or review: "
                + ", ".join(pending[-4:])
                + ". If they matter to your question, record the finding and its implication in record_note "
                "with the relevant refs. Use saved findings to decide your next action."
            )

    def record_note(self, kind, text, refs=None, scope="study", choice="", next_action="", outcome="", document_ref=""):
        kind_aliases = {
            "note": "observation",
            "notes": "observation",
            "finding": "observation",
            "draft": "observation",
            "lit_review": "review",
            "literature_review": "review",
            "plan": "method",
        }
        kind = kind_aliases.get(str(kind or "").strip().lower(), str(kind or "").strip().lower())
        if scope not in {"study", "project"}:
            raise ValueError("scope must be study or project")
        if outcome and outcome not in {"supported", "refuted", "inconclusive", "unassessed"}:
            raise ValueError("Unknown scientific outcome")
        refs_list = list(refs or ())
        if scope == "project" and not refs_list and document_ref:
            snapshot_hint = self.snapshot()
            for r in reversed(snapshot_hint["records"]):
                if (
                    r["details"].get("document_ref") == document_ref
                    or document_reference(r) == document_ref
                ) and (r["kind"] == "source" or r["details"].get("reading_receipt")):
                    refs_list.append(r["id"])
                    break
        if scope == "project" and (self.project_notes is None or not refs_list):
            raise ValueError("Project memory requires a configured notebook and evidence references")
        memory_evidence = None
        if scope == "project":
            snapshot = self.snapshot()
            resolved = self.system.store.resolve_experiment_refs(self.ctx.study_id, refs_list)
            memory_evidence = [
                {"id": r["id"], "title": r["text"], "url": r["details"].get("url"),
                 "reading_depth": r["details"].get("reading_depth"), "locator": r["details"].get("locator")}
                for r in snapshot["records"] if r["kind"] == "source" and r["id"] in resolved
            ]
            memory_evidence.extend(
                {"id": r["id"], "document_ref": r["details"]["document_ref"],
                 "locator": r["details"].get("locator")}
                for r in snapshot["records"] if r["id"] in resolved and r["details"].get("reading_receipt")
            )
            memory_evidence.extend(
                {"id": j["id"], "name": j["spec"].get("name"), "status": j["status"],
                 "checks_passed": checks_passed(j), "data_version": j["spec"].get("data_version"),
                 "metrics": (j["result"] or {}).get("metrics", {}), "error": (j["result"] or {}).get("error", "")}
                for j in snapshot["jobs"] if j["id"] in resolved and (j["checks"] or j["status"] == "failed")
            )
            if self.single:
                for ref in resolved:
                    if re.fullmatch(r"diag_[a-f0-9]{12}", ref):
                        try:
                            diag = self.engineering.read(ref)
                        except (FileNotFoundError, ValueError):
                            continue
                        memory_evidence.append({
                            "id": ref, "kind": diag.get("kind"), "status": diag.get("status"),
                            "purpose": diag.get("purpose", ""),
                        })
                    elif ref.startswith("artifact:"):
                        memory_evidence.append({"id": ref, "kind": "artifact"})
            if not memory_evidence:
                valid_sources = [r["id"] for r in snapshot["records"] if r["kind"] == "source"][-3:]
                valid_jobs = [j["id"] for j in snapshot["jobs"] if j["checks"] or j["status"] == "failed"][-3:]
                raise ValueError(
                    "Project memory must reference a read source, archived passage, diagnostic, checked experiment, or recorded failure. "
                    f"Available recent refs: sources={valid_sources}, jobs={valid_jobs}"
                )
        details = {"scope": scope}
        if document_ref:
            if not self.single:
                raise ValueError("Document attachments are available in single-agent mode")
            self.reading.validate_attachment(document_ref, self.snapshot()["records"])
            details["document_ref"] = document_ref
        if kind == "decision":
            details.update(choice=choice, next_action=next_action)
        record = self.system.notebook.record(self.ctx.study_id, kind, text, tuple(refs_list), details)
        if self.single and kind in {"review", "observation", "decision", "hypothesis", "limitation"}:
            pending = self.ctx.state.metadata.get("readings_without_notes", [])
            noted = self.ctx.state.metadata.get("noted_readings", [])
            self.ctx.state.metadata["noted_readings"] = list(dict.fromkeys([
                *noted, *(rid for rid in pending if rid in record.refs),
            ]))[-100:]
            self.ctx.state.metadata["readings_without_notes"] = [rid for rid in pending if rid not in record.refs]
        warning = project_note(self.ctx, record, memory_evidence=memory_evidence) if scope == "project" else None
        if outcome:
            study = self.system.store.get(self.ctx.study_id)
            self.system.store.revise(replace(study, scientific_outcome=outcome), "study.outcome_updated")
            self.ctx.state.scientific_outcome = outcome
        result = {"record_id": record.id, "kind": kind, "refs": record.refs}
        if document_ref:
            result["document_ref"] = document_ref
        if scope == "project":
            result["project_ref"] = f"memory:{self.ctx.state.run_id}-{record.id}"
        if warning:
            result["projection_warning"] = warning
        return result

    def project_memory(self, query=""):
        # Existing manually saved project notes and legacy observation files remain readable.
        rows = self.project_notes.search() if self.project_notes else []
        records = [{**r, "reference": f"memory:{r['id']}"} for r in rows
                   if r["details"].get("project_memory") or (
                       r["details"].get("scope") == "project" and not r["details"].get("ledger_record_id"))]
        if self.legacy_memory:
            records.extend({
                "reference": f"observation:{r['id']}", "kind": "observation",
                "text": r.get("detail") or r.get("summary", ""), "details": r,
            } for r in self.legacy_memory.load_observations(self.ctx) if r.get("id"))
        if not query.strip():
            return records

        def terms(value):
            words = re.findall(r"[a-z0-9]{3,}", value.casefold())
            for phrase in re.findall(r"[\u3400-\u9fff]+", value):
                words.extend(phrase[i:i + 2] for i in range(len(phrase) - 1))
            return set(words)

        wanted = terms(query)
        ranked = [(len(wanted & terms(r["text"])), r) for r in records]
        return [r for score, r in sorted(ranked, key=lambda item: item[0], reverse=True) if score]

    def read_evidence(self, reference="", query="", scope="study", file_path="", limit=8, offset=None, max_chars=2000,
                      view="auto"):
        limit = max(1, min(limit, 20))
        max_chars = max(1, min(max_chars, 2400))
        reference = str(reference or "").strip()
        if self.single:
            if re.fullmatch(r"diag_[a-f0-9]{12}", reference):
                reference = f"diagnostic:{reference}"
            elif re.fullmatch(r"paper-\d+", reference):
                reference = f"paper:{reference}"
            elif re.fullmatch(r"[a-f0-9]{64}", reference):
                reference = f"artifact:{reference}"
        if self.single and reference.startswith("workspace:"):
            path = self.ctx.sandbox.resolve_path(reference.removeprefix("workspace:"))
            if not path.is_file() or path.stat().st_size > 40_000_000:
                raise ValueError("Choose a workspace text file no larger than 40 MB")
            reference = "artifact:" + self.system.artifacts.put(path.read_bytes())
        if self.single and reference.startswith("artifact:"):
            return self.reading.read_artifact(self.snapshot()["records"], reference, offset, max_chars, view)
        if self.single and reference.startswith("paper:"):
            return self.read_paper(reference, offset=offset, max_chars=max_chars, view=view)
        if self.single and reference.startswith("diagnostic:"):
            return self.engineering.read(reference.removeprefix("diagnostic:"), file_path, max(0, offset or 0), max_chars)
        snapshot = self.snapshot()
        current = self.experiment.summary() if self.experiment else {"status": "idle"}
        if reference.startswith(("memory:", "observation:")):
            for record in self.project_memory():
                if record["reference"] == reference:
                    return record
            raise ValueError("Unknown project memory reference")
        if reference and reference == current.get("id"):
            if file_path:
                return self.call("inspect_code_submission", submission_id=current["submission_id"], file_path=file_path)
            if current.get("submission_id") and current["status"] == "review":
                return {**current, "submission": self.call("inspect_code_submission",
                                                            submission_id=current["submission_id"])}
            return current
        if reference:
            if any(r["id"] == reference for r in snapshot["records"]):
                item = next(r for r in snapshot["records"] if r["id"] == reference)
                if self.single:
                    page = self.call("read_research_document", record_id=reference, offset=max(0, offset or 0),
                                     max_chars=max_chars)
                    return {**page, "kind": item["kind"], "refs": item["refs"],
                            "document_ref": item["details"].get("document_ref") or document_reference(item),
                            **({"read_span": item["details"]["read_span"]} if item["details"].get("read_span") else {})}
                return {**item, **self.call("read_research_document", record_id=reference)}
            result = self.call("inspect_experiment", job_id=reference, file_path=file_path)
            if self.single and file_path:
                content = result["content"]
                artifact = "artifact:" + self.system.artifacts.put(content.encode("utf-8"))
                return {**{k: v for k, v in result.items() if k != "content"},
                        **self.reading.read_artifact(snapshot["records"], artifact, offset, max_chars, view)}
            if self.single:
                job = next((j for j in snapshot["jobs"] if j["id"] == result.get("job_id")), None)
                return {**self.experiment_brief(result, job), "artifact_files": result.get("artifact_files", [])[:25],
                        "manifest_files": result.get("manifest_files", [])[:25],
                        "stderr_tail": result.get("stderr_tail", "")[-750:],
                        "purpose": result.get("purpose", ""),
                        "protocol": job["spec"].get("protocol", "")[:1500] if job else ""}
            return result
        if scope == "project":
            return {"memories": self.project_memory(query)[:limit]}
        records = [r for r in snapshot["records"] if r["kind"] != "search" and not r["details"].get("reading_receipt") and
                   query.casefold() in r["text"].casefold()][-limit:]
        if self.single:
            jobs = snapshot["jobs"]
            return {"notes": [{"id": r["id"], "kind": r["kind"], "text": r["text"][:280], "refs": r["refs"]}
                              for r in records], "experiment_budget": snapshot["experiment_budget"],
                    "diagnostics": self.engineering.recent(min(limit, 4)),
                    "results": [self.experiment_brief({
                        "job_id": j["id"], "name": j["spec"].get("name"), "status": j["status"],
                        "metrics": (j.get("result") or {}).get("metrics", {}), "checks_passed": checks_passed(j),
                    }, j) for j in jobs[-limit:]]}
        return {"notes": [{"id": r["id"], "kind": r["kind"], "text": r["text"][:800], "refs": r["refs"]}
                          for r in records], "experiment": current,
                "results": [{"id": j["id"], "name": j["spec"].get("name"), "status": j["status"],
                             "metrics": (j.get("result") or {}).get("metrics", {})} for j in snapshot["jobs"][-limit:]]}

    def before_model(self):
        if self.experiment:
            active = self.experiment.advance()
            if active["status"] != self.previous_experiment_status and active["status"] != "idle":
                self.previous_experiment_status = active["status"]
                self.ctx.state.add_notice("[Experiment status] " + json.dumps(active, ensure_ascii=False))
        initial = self.initial_context_pending
        if initial:
            self.initial_context_pending = False
            if self.experiment or self.single:
                environment = self.ctx.state.metadata.get("execution_environment_summary")
                if environment:
                    self.ctx.state.add_notice(
                        f"[Worker environment discovery] {environment}. Package discovery is not an import test. "
                        "Unlisted packages have unknown status."
                    )
            matches = self.project_memory(self.ctx.state.task_prompt)[:4]
            if matches:
                summaries = [{"reference": r["reference"], "summary": r["text"][:280]} for r in matches]
                self.ctx.state.add_notice("[Related project memory] " + json.dumps(summaries, ensure_ascii=False))
            if not self.single:
                snap = self.snapshot()
                if snap["records"] or snap["jobs"]:
                    self.ctx.state.add_notice("[Saved study evidence] " + json.dumps(self.read_evidence(limit=4),
                                                                                   ensure_ascii=False))
        if self.single:
            archive = (self.ctx.state.metadata.get("working_summary") or {}).get("archive", "")
            if initial or archive != self.last_progress_archive:
                self.last_progress_archive = archive
                self.ctx.state.add_notice("[Study progress index] " + json.dumps(self.progress_index(self.snapshot()),
                                                                                ensure_ascii=False))

    def progress_index(self, snapshot):
        from ..runtime.checkpoint import write_checkpoint

        jobs = snapshot["jobs"]
        checked = next((j for j in reversed(jobs) if checks_passed(j) is True), None)
        latest = next((j for j in reversed(jobs) if j["status"] == "succeeded"), None)
        failure = next((j for j in reversed(jobs) if j["status"] == "failed"), None)

        def job_index(job):
            if not job:
                return None
            item = {"id": job["id"], "name": job["spec"].get("name", ""), "status": job["status"],
                    "checks_passed": checks_passed(job), "error": (job.get("result") or {}).get("error", "")[:300]}
            if job["status"] == "failed":
                item["failure"] = experiment_failure(job, self.system.artifacts)
            return item

        notes = [r for r in snapshot["records"] if r["kind"] in
                 {"question", "hypothesis", "decision", "observation", "limitation", "review"}]
        records = snapshot["records"]
        reading_refs = list(dict.fromkeys(
            ref for r in reversed(records) if (ref := document_reference(r) or r["details"].get("document_ref"))
        ))[:4]
        recent_readings = []
        for ref in reading_refs:
            overview = self.reading.overview(records, ref)
            recent_readings.append({k: overview[k] for k in ("document_ref", "reading_status", "note_count",
                                                              "next_unread_offset", "recent_readings")})
        index = {
            "question": snapshot["study"]["direction"][:500],
            "experiment_budget": snapshot["experiment_budget"],
            "latest_successful_run": job_index(latest),
            "latest_checked_result": job_index(checked),
            "last_failure": job_index(failure),
            "pending_experiments": [job_index(j) for j in jobs if j["status"] in {"queued", "running"}][-4:],
            "recent_diagnostics": self.engineering.recent(2),
            "recent_readings": recent_readings,
            "recent_notes": [{"id": r["id"], "kind": r["kind"], "preview": r["text"][:180], "refs": r["refs"][:4]}
                             for r in notes[-4:]],
        }
        write_checkpoint(self.ctx.run_dir / "progress_index.json", index, getattr(self.ctx.llm_client, "api_key", None))
        return index

    def finish(self, text):
        if not text.strip():
            return "The researcher did not provide a report."
        snapshot = self.snapshot()
        jobs = {j["id"]: j["spec"].get("name", "") for j in snapshot["jobs"]}
        cited, _ = resolve_cited_experiment_ids(text, jobs, jobs)
        ref_ids = sorted(cited | cited_source_ids(snapshot, text))
        reports = {t.name: t.handler for t in archive_tools(self.ctx, allow_literature=True)}
        try:
            reports["archive_research_report"](text, ref_ids)
            reports["export_research_bundle"]()
        except (ValueError, OSError, RuntimeError) as exc:
            return str(exc)
        return ""

    def tools(self):
        string = {"type": "string"}
        integer = {"type": "integer"}
        strings = {"type": "array", "items": string}
        tools = []

        def add(name, description, handler, permissions, properties, required=()):
            def respond(**args):
                return json.dumps(handler(**args), ensure_ascii=False)
            tools.append(ToolDef(name, description, {"type": "object", "properties": properties,
                                                     "required": list(required), "additionalProperties": False},
                                 respond, permissions))

        if "find_papers" in self.registry:
            if self.single:
                add("find_papers", "Find paper candidates with short previews. Pass a candidate ID to read_paper.",
                    self.find_papers, ("literature.read",), {"query": string, "limit": integer}, ("query",))
            else:
                tools.append(self.registry["find_papers"])
        if "read_library_paper" in self.registry:
            add("read_paper", "Open a paper, its reading progress, and linked notes. Use focus_query to find relevant "
                "passages. Use view=overview to inspect without reading, or view=content to explicitly reread.",
                self.read_paper, ("literature.read", "literature.write"),
                {"reference": string, "offset": integer, "max_chars": integer, "focus_query": string,
                 "view": {"enum": ["auto", "overview", "content"]}}, ("reference",))
        add("record_note", "Record a question, hypothesis, method, literature review, observation, decision, or limitation. "
            "Use document_ref to attach directly to a paper or archived text. Use kind=document for a standalone document note. "
            "For useful readings, record the finding and its implication, and pass source IDs in refs. Use kind=review for a literature review. "
            "Project scope saves a reusable note with evidence references. Decisions require choice and next_action.",
            self.record_note, ("notes.write",), {"kind": string, "text": string, "refs": strings,
            "scope": {"enum": ["study", "project"]}, "document_ref": string,
            "choice": {"enum": ["continue", "pivot", "park", "report"]},
            "next_action": string, "outcome": {"enum": ["supported", "refuted", "inconclusive", "unassessed"]}},
            ("kind", "text"))
        add("read_evidence", "Read evidence by reference. For artifact:, paper: or workspace: texts, the overview "
            "shows prior reading and linked notes. Use view=content for the original page. With no reference, "
            "browse study evidence or search project memory with scope=project.",
            self.read_evidence, ("notes.read", "experiment.read"), {"reference": string, "query": string,
            "scope": {"enum": ["study", "project"]}, "file_path": string, "limit": integer,
            "offset": integer, "max_chars": integer, "view": {"enum": ["auto", "overview", "content"]}})
        if self.experiment:
            add("start_experiment", "Propose one experiment. Describe the hypothesis, comparison, controls, "
                "metrics and interpretation. Supply registered dataset references or relative workspace paths "
                "and their version for real data. A base_experiment can seed a follow-up from frozen code.",
                self.experiment.start, ("code.request", "experiment.submit"),
                {"name": string, "design": string, "datasets": strings, "data_version": string, "seed": integer,
                 "base_experiment": string, "entrypoint": string, "checker": string}, ("name", "design"))
            add("review_implementation", "Approve or reject a tested frozen implementation after checking the scientific design.",
                self.experiment.review, ("code.approve",), {"experiment_id": string, "approved": {"type": "boolean"},
                "rationale": string}, ("experiment_id", "approved", "rationale"))
            add("wait_for_evidence", "Wait for the pending experiment to need review, produce checked evidence, or report a blocker.",
                self.experiment.wait, ("code.read", "experiment.read"), {"timeout_seconds": integer})
        if self.single:
            add("search_text", "Find literal text in workspace files or an archived artifact. Results include a pinned artifact reference, "
                "line, match offset and a nearby read offset. Pass the reference and read_offset to read_evidence, then attach useful notes "
                "with record_note(document_ref=...).",
                self.search_workspace_text, ("workspace.read",),
                {"query": string, "path": string, "reference": string, "limit": integer,
                 "case_sensitive": {"type": "boolean"}}, ("query",))
            tools.extend(self.registry[name] for name in ("ls", "read_file", "write_file", "edit_file"))
            add("run_diagnostic", "Run Python for environment probes, setup, tests or debugging. "
                "Logs and outputs are recorded apart from the scientific experiment ledger. "
                "Pass wait=false for long setup/analysis tasks to run in the background and poll with read_evidence.",
                self.engineering.run, ("diagnostic.run", "workspace.read"),
                {"purpose": string, "entrypoint": string, "files": strings, "args": strings, "timeout_seconds": integer,
                 "kind": {"enum": ["environment", "setup", "test", "debug", "analysis"]}, "wait": {"type": "boolean"}},
                ("purpose", "entrypoint"))
            if "submit_experiment" in self.registry and self.system.modules.has_capability("experiment.execution"):
                add("run_experiment", "Freeze and run a workspace Python experiment. Include only its source dependencies "
                    "in files. Optionally attach a checker, registered inputs, or outputs from previous formal runs. "
                    "Use wait=false to continue research while it runs.",
                    self.run_experiment, ("experiment.submit",),
                    {"name": string, "purpose": string, "comparison": string, "metrics": strings,
                     "entrypoint": string, "files": strings,
                     "check_entrypoint": string, "data_version": string, "datasets": strings, "input_jobs": strings,
                     "args": strings, "seed": integer, "wait": {"type": "boolean"}},
                    ("name", "purpose", "comparison", "metrics", "entrypoint"))
                add("wait_for_evidence", "Wait for results of queued experiments with a bounded timeout.",
                    self.wait_for_experiments, ("experiment.read",),
                    {"experiments": strings, "wait_seconds": integer})
                tools.append(self.registry["verify_experiment"])
        return tools
