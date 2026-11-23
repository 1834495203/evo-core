"""Single-agent researcher interface over the EvoCore research services."""

import json
import re
from dataclasses import replace

from .reading import ReadingIndex, document_reference
from .run_feedback import experiment_failure
from .text_search import search_text
from .projections import project_note
from .services import notes_service
from ..plugins.memory import MemoryPlugin
from ..protocol import ToolDef
from ..system.domain import checks_passed
from ..system.research.evidence_contract import cited_source_ids, pending_interpretations, resolve_cited_experiment_ids
from ..system.research.notebook import NOTE_KINDS
from ..system.research.tools import archive_tools


SINGLE_AGENT_PROMPT = """You are EvoCore. Use the user's research question and available evidence to
choose your next action. You can read literature, inspect and change workspace files, run a trial,
reuse earlier evidence, or finish. Follow the topic's scope and explain any material change.

When running an experiment, favor a small comparison that can produce useful evidence quickly.
Use only the files needed for that run. You can deliver a pilot, inspect its result, change the
design, and submit another experiment (passing parent_id to link follow-up runs). Use actual
environment evidence before ruling out a dependency or dataset.
Use `execute` (with purpose=environment/setup/test/debug/analysis) for quick shell checks, package
installation, unit tests, data inspection, or workspace cleanup. Use `run_diagnostic` (passing
inline `code` or a workspace `entrypoint`) for isolated Python probes, setup, tests, debugging, or
non-measurement analysis; note that `run_diagnostic` runs in an isolated temporary directory containing
only `entrypoint` and paths explicitly listed in `files` (directories/globs supported), and edits to
non-`outputs/` relative paths do not sync back to the local workspace.
For background diagnostics or async experiments (`wait=false`), inspect live progress/output anytime
with `read_evidence` (e.g. `reference="diagnostic:..."` or the experiment ID) or wait with
`wait_for_evidence`.
Use `run_experiment` for a scientific question with an explicit comparison and planned metrics.
You can set `parent_id`, `metrics_path`, `check_runner`, `module`, `target`, and
`command` (for C++/Rust/shell builds or custom launchers), and pass directories or globs in `files`.
When multiple execution targets are configured in your environment summary, route shell commands,
diagnostics, datasets, and experiments with `target=<name>`. When `view_image` is available, use it to
inspect generated plots or visual artifacts directly.
The harness freezes the code and inputs, runs them with no forced timeout, and saves the result.
Write measurements to outputs/metrics.json (or your declared `metrics_path`). Note that when
finished artifacts are synced back into your workspace under `results/<job_id>/`, the leading
`outputs/` prefix is stripped (e.g., `results/<job_id>/metrics.json`, `results/<job_id>/stdout.log`).
For large datasets or static binary assets (e.g., >2 MB files, pretrained weights, reference stats, or shared asset directories), register them with `register_experiment_dataset` and pass `datasets=[...]` to `run_experiment`.
When heavy dependencies or package version conflicts arise (e.g., conflicting JAX/PyTorch/simulator stacks), create an isolated venv/conda environment with `execute`, register it via `register_environment` (inspect existing ones with `list_environments`), and reuse it across `execute`, `run_diagnostic`, and `run_experiment` via `env_name=<name>` instead of repeatedly mutating the base environment.
If a requested benchmark, simulator, or dataset cannot run and you must fall back to a substitute, first record the fallback in `notebook(kind='goal')` and explicitly assess whether the substitute still preserves the necessary conditions of the research question (e.g., task complexity, multimodality, or physical constraints); if a core premise is lost, state that scope limitation honestly rather than over-generalizing.
Every succeeded experiment cited in your final report MUST have a verification receipt: supply
`check_entrypoint` when calling `run_experiment`, or run `verify_experiment` on the completed job.
A checker (pytest file or script writing `outputs/checks.json` with named boolean checks) MUST verify **measurement integrity only** (e.g., non-empty metrics, no NaN/Inf, protocol/data alignment, script ran without silent degeneration) — NEVER assert that a scientific hypothesis is true or that a proposed method outperforms a baseline inside a checker. A falsified hypothesis or negative result is valid scientific evidence and should pass integrity checks (`checks_passed=True`), with the hypothesis verdict recorded in `metrics.json` and `notebook(kind='hypothesis', status='refuted'|'supported'|'inconclusive')`.

Use `notebook` as your living research working memory across four categories: `goal` (research objectives, plans, pivots), `hypothesis` (claims and falsification criteria), `experiment` (interpretations, findings, limitations, flaws), and `literature` (paper synthesis).
Long conversations are compacted automatically, and older tool outputs and reasoning are archived; only what you keep in `notebook` stays pinned in your `<research_notebook>` working memory on every turn.
Pass `note_id` to revise an existing note in place (prior revisions are versioned automatically) and update `status` (`active`, `supported`, `refuted`, `inconclusive`, `superseded`, `archived`) as your understanding evolves. IDs mentioned in note text (such as `exp_...`, experiment names, or `paper-...`) are linked automatically.
Use `read_paper` with `focus_query` when you need passages about a specific scientific question. The harness saves a reading receipt with the passage's source ID and locator. When a reading or experiment changes your understanding or next action, update `notebook` before moving on; skip notes on irrelevant pages. Before rereading, check the reading overview and existing notes.
Every returned `document_ref` has a reading overview with saved notes and coverage. On reopening it, use the overview first, then read an unread range or request `view=content` when you need to verify text.
Attach notes to a paper or archived text with `notebook(document_ref=...)`.
Use `search_text` to locate a claim or code passage before opening a long workspace document. It returns a pinned artifact reference and `read_offset`; pass both to `read_evidence` so your reading receipt and notes refer to that exact snapshot.
For workspace text you want to annotate, open it with `read_evidence(reference="workspace:<path>")`.

Cite the papers you actually read and the experiment identifiers returned by the harness. Explain uncertainty
and limits. Finish with your report in the final answer when the evidence supports it. Read long archived
content in pages with read_evidence."""


def _summarize_metrics(metrics, max_chars=2400):
    if not isinstance(metrics, dict) or not metrics:
        return {}, False
    if len(json.dumps(metrics, ensure_ascii=False)) <= max_chars:
        return metrics, False

    flattened = {}
    for key, value in metrics.items():
        if type(value) in {int, float, bool} or (isinstance(value, str) and len(value) <= 120):
            flattened[str(key)] = value
            if len(flattened) >= 24:
                return flattened, True

    def walk(prefix, obj):
        if len(flattened) >= 24:
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                path = f"{prefix}.{k}" if prefix else str(k)
                walk(path, v)
                if len(flattened) >= 24:
                    return
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                walk(f"{prefix}[{idx}]", item)
                if len(flattened) >= 24:
                    return
        elif type(obj) in {int, float, bool} or (isinstance(obj, str) and len(obj) <= 120):
            if prefix not in flattened:
                flattened[prefix] = obj

    for key, value in metrics.items():
        if isinstance(value, (dict, list)):
            walk(str(key), value)
            if len(flattened) >= 24:
                break
    return flattened, True


class ResearcherTools:
    def __init__(self, ctx, kernel, registry):
        self.ctx = ctx
        self.kernel = kernel
        self.registry = registry
        self.system = ctx.research_system
        from .engineering import EngineeringRuns
        from ..plugins.harness import _resolve_science_python

        self.engineering = EngineeringRuns(ctx, _resolve_science_python(ctx))
        self.reading = ReadingIndex(ctx)
        self.project_notes = notes_service(ctx.module_registry) if ctx.module_registry.has_capability("notes.store") else None
        self.legacy_memory = next((p for p in kernel.plugins if isinstance(p, MemoryPlugin)), None)
        self.initial_context_pending = True
        self.last_progress_archive = ""

    def search_workspace_text(self, query, path=".", reference="", limit=12, case_sensitive=False, target="local"):
        """Search text and return immutable references for workspace matches."""
        return search_text(self.ctx, query, path, reference, limit, case_sensitive, target=target)

    def run_experiment(
        self,
        name,
        purpose,
        comparison,
        metrics,
        entrypoint="",
        files=None,
        check_entrypoint=None,
        data_version="",
        datasets=None,
        input_jobs=None,
        args=None,
        seed=0,
        wait=True,
        parent_id=None,
        base_experiment=None,
        metrics_path=None,
        check_runner=None,
        module=None,
        target=None,
        command=None,
        env_name=None,
    ):
        if not purpose.strip() or not comparison.strip() or not metrics or any(not metric.strip() for metric in metrics):
            raise ValueError(
                "Declare a scientific question, comparison and at least one planned metric. "
                "Use run_diagnostic or execute for environment probes, tests, or debugging."
            )
        if not str(entrypoint or "").strip() and not command:
            raise ValueError("Provide entrypoint or command")
        eff_parent = parent_id or base_experiment
        eff_files = files if files is not None else ([entrypoint] if str(entrypoint or "").strip() else None)
        options = {
            "files": eff_files,
            "check_entrypoint": check_entrypoint,
            "datasets": datasets,
            "input_jobs": input_jobs,
            "args": args,
            "parent_id": eff_parent,
            "metrics_path": metrics_path,
            "check_runner": check_runner,
            "module": module,
            "target": target,
            "command": command,
            "env_name": env_name,
        }
        result = self.call(
            "submit_experiment",
            name=name,
            purpose=purpose,
            protocol=json.dumps({"comparison": comparison, "metrics": metrics}, ensure_ascii=False),
            entrypoint=entrypoint,
            data_version=data_version or ("registered-inputs" if datasets else "synthetic-v1"),
            seed=seed,
            wait=wait,
            request_key=self.ctx.tool_request_key or "",
            **{key: value for key, value in options.items() if value is not None},
        )
        job = self.system.harness.get(result["job_id"])
        return self.experiment_brief(result, job)

    def view_image(self, path: str, max_dim: int = 1280):
        import base64

        mime_map = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".gif": "image/gif",
        }
        raw_path = str(path or "").strip()
        if not raw_path:
            raise ValueError("Provide a non-empty workspace image path or artifact:<sha256> reference")

        if raw_path.startswith("artifact:"):
            digest_id = raw_path.removeprefix("artifact:").strip()
            raw_bytes = self.system.artifacts.read(digest_id)
            if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
                mime = "image/png"
            elif raw_bytes.startswith(b"\xff\xd8\xff"):
                mime = "image/jpeg"
            elif raw_bytes.startswith(b"RIFF") and raw_bytes[8:12] == b"WEBP":
                mime = "image/webp"
            elif raw_bytes.startswith((b"GIF87a", b"GIF89a")):
                mime = "image/gif"
            else:
                raise ValueError(f"Artifact {raw_path} is not a recognized PNG/JPEG/WEBP/GIF image")
            display_path = raw_path
        else:
            resolved = self.ctx.sandbox.resolve_path(raw_path)
            if not resolved.is_file():
                raise ValueError(f"Image file not found: {raw_path}")
            ext = resolved.suffix.lower()
            if ext not in mime_map:
                raise ValueError(
                    f"Unsupported image format '{ext}'. Supported: {', '.join(sorted(mime_map))}"
                )
            raw_bytes = resolved.read_bytes()
            mime = mime_map[ext]
            display_path = self.ctx.sandbox.rel_path(resolved)

        if len(raw_bytes) > 32 * 1024 * 1024:
            raise ValueError("Image exceeds 32 MB maximum size")

        encoded_bytes = raw_bytes
        width = height = None
        cap_dim = max(64, min(4096, int(max_dim or 1280)))
        try:
            import io
            from PIL import Image

            with Image.open(io.BytesIO(raw_bytes)) as img:
                width, height = img.size
                if max(img.size) > cap_dim:
                    resized = img.copy()
                    resized.thumbnail((cap_dim, cap_dim))
                    buf = io.BytesIO()
                    fmt = "JPEG" if mime == "image/jpeg" else "PNG"
                    if fmt == "JPEG" and resized.mode not in ("RGB", "L"):
                        resized = resized.convert("RGB")
                    resized.save(buf, format=fmt)
                    encoded_bytes = buf.getvalue()
                    width, height = resized.size
                    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
        except ImportError:
            if len(encoded_bytes) > 8 * 1024 * 1024:
                raise ValueError(
                    "Image exceeds 8 MB without Pillow installed for resizing; install `evo-core[vision]` or resize locally."
                )

        blob_hash = self.system.artifacts.put(encoded_bytes)
        artifact_ref = f"artifact:{blob_hash}"
        data_url = f"data:{mime};base64,{base64.b64encode(encoded_bytes).decode('ascii')}"
        if self.ctx.state is not None:
            pending = self.ctx.state.metadata.setdefault("pending_images", [])
            pending.append({
                "path": display_path,
                "artifact_ref": artifact_ref,
                "data_url": data_url,
                "mime_type": mime,
                "bytes": len(encoded_bytes),
            })
        receipt = {
            "status": "attached",
            "path": display_path,
            "artifact_ref": artifact_ref,
            "mime_type": mime,
            "bytes": len(encoded_bytes),
            "note": "Image attached for visual inspection in your next message.",
        }
        if width is not None and height is not None:
            receipt["width"] = width
            receipt["height"] = height
        return receipt

    def verify_experiment(
        self,
        job_id,
        check_entrypoint="",
        files=None,
        args=None,
        check_runner=None,
        runner=None,
        checker=None,
    ):
        eff_entry = str(check_entrypoint or checker or "").strip()
        eff_runner = check_runner or runner
        if not eff_entry:
            job = self.system.harness.resolve(job_id, study_id=self.ctx.study_id)
            spec = job.spec if isinstance(job.spec, dict) else {}
            eff_entry = str(spec.get("check_entrypoint") or "").strip()
        if not eff_entry:
            raise ValueError("Provide check_entrypoint (no default checker was configured on this experiment).")
        options = {
            "files": files,
            "args": args,
            "check_runner": eff_runner,
        }
        result = self.call(
            "verify_experiment",
            job_id=job_id,
            check_entrypoint=eff_entry,
            **{k: v for k, v in options.items() if v is not None},
        )
        checks_list = result.get("checks") or []
        latest = checks_list[-1] if checks_list and isinstance(checks_list[-1], dict) else {}
        check_items = latest.get("checks") if isinstance(latest.get("checks"), list) else []
        passed_count = sum(1 for c in check_items if isinstance(c, dict) and c.get("passed") is True)
        failed_checks = [c for c in check_items if isinstance(c, dict) and c.get("passed") is not True]
        canonical_id = result.get("job_id", job_id)
        receipt = {
            "job_id": canonical_id,
            "name": result.get("name", ""),
            "status": result.get("status", ""),
            "checks_passed": result.get("checks_passed"),
            "entrypoint": latest.get("entrypoint", eff_entry),
            "runner": latest.get("runner", eff_runner or "auto"),
            "passed_count": passed_count,
            "failed_count": len(failed_checks),
            "failed_checks": failed_checks[:20],
            "checks": check_items[:30],
            "errors": list(latest.get("errors") or [])[:10],
            "results_dir": result.get("results_dir") or f"results/{canonical_id}",
        }
        if not result.get("checks_passed"):
            if latest.get("returncode") is not None:
                receipt["returncode"] = latest.get("returncode")
            if latest.get("stderr"):
                receipt["stderr_tail"] = str(latest["stderr"])[-800:]
            if latest.get("stdout"):
                receipt["stdout_tail"] = str(latest["stdout"])[-500:]
            if not receipt["errors"] and not receipt["failed_checks"]:
                detail = str(latest.get("error") or "").strip()
                if not detail and latest.get("returncode") not in (None, 0):
                    detail = f"Checker exited with code {latest.get('returncode')}."
                if not detail:
                    detail = "Checker returned checks_passed=False with no failed_checks details; inspect stderr_tail/stdout_tail."
                receipt["errors"] = [detail]
        return receipt

    def recover_tool(self, record):
        """Reconcile an interrupted call using durable evidence, without launching it again."""
        key = record["request_key"]
        if record["tool"] == "run_experiment":
            jobs = self.system.harness.list_jobs(self.ctx.study_id)
            job = next((item for item in jobs if item["request_key"] == key), None)
            if job:
                result = job.get("result") or {}
                return self.experiment_brief({
                    "job_id": job["id"],
                    "name": job["spec"].get("name", ""),
                    "status": job["status"],
                    "checks_passed": checks_passed(job),
                    "metrics": result.get("metrics", {}),
                    "error": result.get("error", ""),
                }, job) | {"recovered": True, "request_key": key}
        if record["tool"] == "run_diagnostic":
            run_id = self.engineering.run_id(key)
            try:
                diagnostic = self.engineering.read(run_id, _wait_running=False)
            except FileNotFoundError:
                pass
            else:
                status = diagnostic["status"]
                result = {
                    k: diagnostic[k]
                    for k in ("kind", "purpose", "returncode", "logs", "outputs")
                    if k in diagnostic
                }
                if status in {"failed", "timed_out"}:
                    result["failure"] = diagnostic.get("failure") or self.engineering.failure(diagnostic)
                return result | {
                    "id": run_id,
                    "reference": f"diagnostic:{run_id}",
                    "recovered": True,
                    "status": "unconfirmed" if status == "running" else status,
                }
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
        briefs = [self.experiment_brief(result, self.system.harness.get(result["job_id"])) for result in results]
        if diag_refs:
            briefs.extend(self.engineering.wait_for(diag_refs, timeout_seconds=wait_seconds))
        return briefs

    def experiment_brief(self, result, job=None):
        brief = {key: result[key] for key in ("job_id", "name", "status", "checks_passed", "error") if key in result}
        job_get = (
            (lambda k, d=None: job.get(k, d))
            if isinstance(job, dict)
            else (lambda k, d=None: getattr(job, k, d) if job is not None else d)
        )
        job_id = brief.get("job_id") or job_get("id", "")
        if job_id and "job_id" not in brief:
            brief["job_id"] = job_id
        spec = (job_get("spec") or {}) if job is not None else {}
        res_obj = (job_get("result") or {}) if job is not None else {}
        metrics = result.get("metrics") or res_obj.get("metrics") or {}
        metrics_path = spec.get("metrics_path") or "outputs/metrics.json"
        short_metrics = metrics_path[len("outputs/"):] if metrics_path.startswith("outputs/") else metrics_path
        results_dir = result.get("results_dir") or (f"results/{job_id}" if job_id else "")

        if job_id and brief.get("status") in {"succeeded", "failed"} and results_dir:
            brief["results_dir"] = results_dir
        if metrics:
            summarized, truncated = _summarize_metrics(metrics)
            brief["metrics"] = summarized
            if truncated:
                brief["metrics_truncated"] = True
            brief["metric_keys"] = list(metrics)[:30]
            if results_dir:
                brief["metrics_file"] = f"{results_dir}/{short_metrics}"

        artifacts = res_obj.get("artifacts") or {}
        if artifacts and results_dir:
            brief["artifact_files"] = [
                f"{results_dir}/{a[len('outputs/'):] if a.startswith('outputs/') else a}"
                for a in sorted(artifacts)
            ][:20]
        brief["target"] = spec.get("target") or "local"
        remote_artifacts = res_obj.get("remote_artifacts") or {}
        if remote_artifacts:
            brief["remote_artifacts"] = {
                k: (
                    {fk: fv for fk, fv in v.items() if fk in {"target", "remote_path", "size_bytes", "sha256"}}
                    if isinstance(v, dict) else v
                )
                for k, v in list(remote_artifacts.items())[:20]
            }
        if spec.get("parent_id"):
            brief["parent_id"] = spec["parent_id"]
        if brief.get("status") == "running" and job is not None:
            out_t = str(result.get("stdout_tail") or "")
            err_t = str(result.get("stderr_tail") or "")
            if not out_t and not err_t:
                from .targets import live_job_tails
                out_t, err_t = live_job_tails(self.ctx, job)
            if out_t:
                brief["stdout_tail"] = out_t
            if err_t:
                brief["stderr_tail"] = err_t
        if brief.get("status") == "succeeded" and brief.get("checks_passed") is None:
            brief["verification_hint"] = (
                "Succeeded without checks. Call verify_experiment(job_id=..., check_entrypoint=...) "
                "before citing in final report."
            )
        if job is not None:
            status = job_get("status")
            if status == "failed":
                brief["failure"] = experiment_failure(job, self.system.artifacts, source_root=self.ctx.workspace)
        return brief

    def call(self, name, /, **kwargs):
        actor = self.ctx.actor
        raw = self.kernel.execute_tool_with_hooks(
            self.ctx.state, self.ctx, self.registry, name, kwargs,
            actor=actor, call_num=self.ctx.state.model_calls,
        )
        if not isinstance(raw, str) or raw.startswith(("[TOOL", "Unknown tool", "Error:")):
            raise RuntimeError(str(raw))
        return json.loads(raw)

    def snapshot(self):
        return self.system.queries.snapshot(self.ctx.study_id)

    def find_papers(self, query, limit=5):
        candidates = self.call("find_papers", query=query, limit=max(1, min(8, limit)))
        return [
            {
                **{key: item[key] for key in ("candidate_id", "title", "url", "year", "doi") if key in item},
                "abstract_preview": str(item.get("abstract") or "")[:170],
            }
            for item in candidates
        ]

    def read_paper(self, reference, offset=None, max_chars=8000, focus_query="", section="", view="auto"):
        reference = str(reference or "").strip().removeprefix("paper:")
        arxiv_match = re.fullmatch(r"(?:arxiv:)?(\d{4}\.\d{4,5}(?:v\d+)?)", reference, flags=re.IGNORECASE)
        if arxiv_match:
            reference = f"https://arxiv.org/abs/{arxiv_match.group(1)}"
        max_chars = min(max(1, max_chars), 8000)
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
        records = self.snapshot()["records"]
        self.reading.validate_attachment(document_ref, records)
        overview = self.reading.overview(records, document_ref)
        if view == "overview":
            return overview
        req_offset = max(0, int(offset or 0))
        if view == "auto" and not section.strip():
            if focus_query.strip():
                for rec in reversed(self.reading.records_for(records, document_ref)):
                    rspan = rec["details"]["read_span"]
                    if rspan.get("focus_query") == focus_query.strip() and int(rspan.get("offset", 0) or 0) == req_offset:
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
        lib_view = view if view in {"outline", "tables", "equations"} else "content"
        result = self.call(
            "read_library_paper",
            paper_id=reference,
            offset=req_offset,
            limit=min(16000, max_chars),
            focus_query=focus_query,
            section=section,
            view=lib_view,
        )
        if result.get("source_id"):
            self.track_reading(result)
        return {
            **result,
            "document_ref": document_ref,
            "reading": self.reading.overview(self.snapshot()["records"], document_ref),
        }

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
                "[Reading progress] Source passages saved without a literature note: "
                + ", ".join(pending[-4:])
                + ". If they matter to your question, record or update your synthesis in notebook(kind='literature', ...) "
                "so it stays in your active working memory."
            )

    def notebook(
        self,
        text="",
        kind="",
        note_id="",
        title="",
        status="",
        refs=None,
        document_ref="",
        scope="study",
        outcome="",
    ):
        if scope not in {"study", "project"}:
            raise ValueError("scope must be study or project")
        if outcome and outcome not in {"supported", "refuted", "inconclusive", "unassessed"}:
            raise ValueError("Unknown scientific outcome")
        refs_list = list(refs) if refs is not None else None
        if scope == "project" and not refs_list and document_ref:
            snapshot_hint = self.snapshot()
            for r in reversed(snapshot_hint["records"]):
                if (
                    r["details"].get("document_ref") == document_ref
                    or document_reference(r) == document_ref
                ) and (r["kind"] == "source" or r["details"].get("reading_receipt")):
                    refs_list = [r["id"]]
                    break
        if document_ref:
            self.reading.validate_attachment(document_ref, self.snapshot()["records"])

        record = self.system.notebook.upsert(
            self.ctx.study_id,
            note_id=note_id,
            kind=kind,
            text=text,
            title=title,
            status=status,
            refs=refs_list,
            document_ref=document_ref,
            details={"scope": scope},
        )

        memory_evidence = None
        if scope == "project":
            if self.project_notes is None or not record.refs:
                raise ValueError("Project memory requires a configured notebook and evidence references")
            snapshot = self.snapshot()
            resolved = record.refs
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
            for ref in resolved:
                if re.fullmatch(r"diag_[a-f0-9]{12}", ref):
                    try:
                        diag = self.engineering.read(ref, _wait_running=False)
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

        pending = self.ctx.state.metadata.get("readings_without_notes", [])
        noted = self.ctx.state.metadata.get("noted_readings", [])
        if pending and record.refs:
            self.ctx.state.metadata["noted_readings"] = list(dict.fromkeys([
                *noted, *(rid for rid in pending if rid in record.refs),
            ]))[-100:]
            self.ctx.state.metadata["readings_without_notes"] = [rid for rid in pending if rid not in record.refs]

        warning = project_note(self.ctx, record, memory_evidence=memory_evidence) if scope == "project" else None
        if outcome:
            study = self.system.store.get(self.ctx.study_id)
            self.system.store.revise(replace(study, scientific_outcome=outcome), "study.outcome_updated")
            self.ctx.state.scientific_outcome = outcome

        result = {
            "note_id": record.id,
            "record_id": record.id,
            "kind": record.kind,
            "title": record.details.get("title", ""),
            "status": record.details.get("status", "active"),
            "version": int(record.details.get("version") or 1),
            "updated": bool(str(note_id or "").strip()),
            "refs": list(record.refs),
        }
        if document_ref:
            result["document_ref"] = document_ref
        if scope == "project":
            result["project_ref"] = f"memory:{self.ctx.state.run_id}-{record.id}"
        if warning:
            result["projection_warning"] = warning
        return result

    def project_memory(self, query=""):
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

    def read_evidence(self, reference="", query="", scope="study", file_path="", limit=8, offset=None, max_chars=4000,
                      view="auto"):
        limit = max(1, min(limit, 20))
        max_chars = max(1, min(max_chars, 8000))
        reference = str(reference or "").strip()
        if re.fullmatch(r"diag_[a-f0-9]{12}", reference):
            reference = f"diagnostic:{reference}"
        elif re.fullmatch(r"paper-\d+", reference):
            reference = f"paper:{reference}"
        elif re.fullmatch(r"[a-f0-9]{64}", reference):
            reference = f"artifact:{reference}"
        if reference.startswith("workspace:"):
            path = self.ctx.sandbox.resolve_path(reference.removeprefix("workspace:"))
            if not path.is_file() or path.stat().st_size > 40_000_000:
                raise ValueError("Choose a workspace text file no larger than 40 MB")
            reference = "artifact:" + self.system.artifacts.put(path.read_bytes())
        if reference.startswith("artifact:"):
            return self.reading.read_artifact(self.snapshot()["records"], reference, offset, max_chars, view)
        if reference.startswith("paper:"):
            return self.read_paper(reference, offset=offset, max_chars=max_chars, view=view)
        if reference.startswith("diagnostic:"):
            return self.engineering.read(reference.removeprefix("diagnostic:"), file_path, max(0, offset or 0), max_chars)
        snapshot = self.snapshot()
        if reference.startswith(("memory:", "observation:")):
            for record in self.project_memory():
                if record["reference"] == reference:
                    return record
            raise ValueError("Unknown project memory reference")
        if reference:
            if any(r["id"] == reference for r in snapshot["records"]):
                item = next(r for r in snapshot["records"] if r["id"] == reference)
                page = self.call("read_research_document", record_id=reference, offset=max(0, offset or 0),
                                 max_chars=max_chars)
                revisions = self.system.notebook.history(self.ctx.study_id, reference) if item["kind"] in NOTE_KINDS else []
                return {**page, "kind": item["kind"], "refs": item["refs"],
                        "title": item["details"].get("title", ""),
                        "status": item["details"].get("status", "active"),
                        "version": int(item["details"].get("version") or 1),
                        "updated_at": item["details"].get("updated_at", item.get("created_at", "")),
                        **({"revisions": [{"version": rev["version"], "updated_at": rev["updated_at"],
                                           "status": (rev["record"].get("details") or {}).get("status", ""),
                                           "preview": str(rev["record"].get("text") or "")[:200]}
                                          for rev in revisions[-5:]]} if revisions else {}),
                        "document_ref": item["details"].get("document_ref") or document_reference(item),
                        **({"read_span": item["details"]["read_span"]} if item["details"].get("read_span") else {})}
            result = self.call("inspect_experiment", job_id=reference, file_path=file_path)
            if file_path:
                content = result["content"]
                artifact = "artifact:" + self.system.artifacts.put(content.encode("utf-8"))
                return {**{k: v for k, v in result.items() if k != "content"},
                        **self.reading.read_artifact(snapshot["records"], artifact, offset, max_chars, view)}
            job = next((j for j in snapshot["jobs"] if j["id"] == result.get("job_id")), None)
            extra_tails = {"stdout_tail": result["stdout_tail"][-1600:]} if result.get("stdout_tail") else {}
            return {
                **self.experiment_brief(result, job),
                **extra_tails,
                "artifact_files": result.get("artifact_files", [])[:25],
                "manifest_files": result.get("manifest_files", [])[:25],
                "stderr_tail": result.get("stderr_tail", "")[-750:],
                "purpose": result.get("purpose", ""),
                "protocol": job["spec"].get("protocol", "")[:1500] if job else "",
            }
        if scope == "project":
            return {"memories": self.project_memory(query)[:limit]}
        records = [r for r in snapshot["records"] if r["kind"] != "search" and not r["details"].get("reading_receipt") and
                   query.casefold() in r["text"].casefold()][-limit:]
        jobs = snapshot["jobs"]
        return {
            "notes": [{"id": r["id"], "kind": r["kind"],
                       "title": (r.get("details") or {}).get("title", ""),
                       "status": (r.get("details") or {}).get("status", "active"),
                       "version": int((r.get("details") or {}).get("version") or 1),
                       "text": r["text"][:280], "refs": r["refs"]}
                      for r in records],
            "experiment_budget": snapshot["experiment_budget"],
            "diagnostics": self.engineering.recent(min(limit, 4)),
            "results": [self.experiment_brief({
                "job_id": j["id"], "name": j["spec"].get("name"), "status": j["status"],
                "metrics": (j.get("result") or {}).get("metrics", {}), "checks_passed": checks_passed(j),
            }, j) for j in jobs[-limit:]],
        }

    def before_model(self):
        initial = self.initial_context_pending
        if initial:
            self.initial_context_pending = False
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
        archive = (self.ctx.state.metadata.get("working_summary") or {}).get("archive", "")
        if initial or archive != self.last_progress_archive:
            self.last_progress_archive = archive
            self.ctx.state.add_notice("[Study progress index] " + json.dumps(self.progress_index(self.snapshot()),
                                                                            ensure_ascii=False))

    def working_memory_message(self) -> dict | None:
        """Return an ephemeral pinned working-memory block containing the living research notebook."""
        rendered = self.system.notebook.render_context(self.snapshot())
        if not rendered:
            return None
        return {"role": "user", "content": rendered}

    def progress_index(self, snapshot):
        from ..runtime.checkpoint import write_checkpoint

        jobs = snapshot["jobs"]
        checked = next((j for j in reversed(jobs) if checks_passed(j) is True), None)
        latest = next((j for j in reversed(jobs) if j["status"] == "succeeded"), None)
        failure = next((j for j in reversed(jobs) if j["status"] == "failed"), None)

        def job_index(job):
            if not job:
                return None
            res = job.get("result") or {}
            item = {
                "id": job["id"],
                "name": job["spec"].get("name", ""),
                "status": job["status"],
                "checks_passed": checks_passed(job),
                "error": res.get("error", "")[:300],
            }
            metrics_summary, _ = _summarize_metrics(res.get("metrics") or {}, max_chars=600)
            if metrics_summary:
                item["metrics"] = metrics_summary
            if job["status"] == "failed":
                item["failure"] = experiment_failure(job, self.system.artifacts, source_root=self.ctx.workspace)
            return item

        notes = [r for r in snapshot["records"]
                 if r["kind"] in NOTE_KINDS and (r.get("details") or {}).get("status", "active") != "archived"]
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
            "phase": snapshot["study"].get("phase", "intake"),
            "experiment_budget": snapshot["experiment_budget"],
            "latest_successful_run": job_index(latest),
            "latest_checked_result": job_index(checked),
            "last_failure": job_index(failure),
            "unchecked_successful_runs": [j["id"] for j in jobs if j["status"] == "succeeded" and not j.get("checks")],
            "uninterpreted_experiments": pending_interpretations(snapshot),
            "pending_experiments": [job_index(j) for j in jobs if j["status"] in {"queued", "running"}][-4:],
            "recent_diagnostics": self.engineering.recent(2),
            "recent_readings": recent_readings,
            "recent_notes": [{"id": r["id"], "kind": r["kind"],
                              "title": (r.get("details") or {}).get("title", ""),
                              "status": (r.get("details") or {}).get("status", "active"),
                              "version": int((r.get("details") or {}).get("version") or 1),
                              "preview": r["text"][:180], "refs": r["refs"][:4]}
                             for r in notes[-6:]],
        }
        write_checkpoint(self.ctx.run_dir / "progress_index.json", index, getattr(self.ctx.llm_client, "api_key", None))
        return index

    def finish(self, text):
        if not text.strip():
            return "The researcher did not provide a report."
        snapshot = self.snapshot()
        jobs = {j["id"]: j["spec"].get("name", "") for j in snapshot["jobs"]}
        report_path = self.ctx.workspace / "final_report.md"
        report_text = text
        if report_path.is_file():
            existing = report_path.read_text(encoding="utf-8")
            from ..system.research.evidence_contract import delivery_issues
            require_verification = bool(getattr(self.ctx.config.plugins.harness, "require_verification", False))
            if (
                existing.strip()
                and delivery_issues(snapshot, text, allow_literature=True, require_verification=require_verification)
                and not delivery_issues(snapshot, existing, allow_literature=True, require_verification=require_verification)
            ):
                report_text = existing
        cited, _ = resolve_cited_experiment_ids(report_text, jobs, jobs)
        ref_ids = sorted(cited | cited_source_ids(snapshot, report_text))
        reports = {t.name: t.handler for t in archive_tools(self.ctx, allow_literature=True)}
        try:
            reports["archive_research_report"](report_text, ref_ids)
            reports["export_research_bundle"]()
        except (ValueError, OSError, RuntimeError) as exc:
            try:
                if not report_path.is_file() or len(report_text.strip()) >= len(report_path.read_text(encoding="utf-8").strip()):
                    report_path.write_text(report_text, encoding="utf-8")
                reports["export_research_bundle"]()
            except Exception:
                pass
            return str(exc)
        return ""

    def tools(self):
        string = {"type": "string"}
        integer = {"type": "integer"}
        boolean = {"type": "boolean"}
        strings = {"type": "array", "items": string}
        tools = []

        def add(name, description, handler, permissions, properties, required=()):
            def respond(**args):
                return json.dumps(handler(**args), ensure_ascii=False)
            tools.append(ToolDef(name, description, {"type": "object", "properties": properties,
                                                     "required": list(required), "additionalProperties": False},
                                 respond, permissions))

        if "find_papers" in self.registry:
            add("find_papers", "Find paper candidates with short previews. Pass a candidate ID to read_paper.",
                self.find_papers, ("literature.read",), {"query": string, "limit": integer}, ("query",))
        if "read_library_paper" in self.registry:
            add("read_paper", "Open a paper, its reading progress, and linked notes. Use view=outline for structure/tables/equations index, "
                "view=tables or view=equations for extracted tables/formulas, section='...' for a specific section, "
                "focus_query for relevant passages (paginated via offset/next_offset), view=overview without reading, or view=content to reread.",
                self.read_paper, ("literature.read", "literature.write"),
                {"reference": string, "offset": integer, "max_chars": integer, "focus_query": string,
                 "section": string, "view": {"enum": ["auto", "overview", "content", "outline", "tables", "equations"]}}, ("reference",))
        for lit_extra in ("search_semantic_scholar", "search_github", "fetch_webpage"):
            if lit_extra in self.registry:
                tools.append(self.registry[lit_extra])
        add("notebook", "Create or update a living research note (goal, hypothesis, experiment, or literature). "
            "Pass note_id to revise an existing note or update its status in place (prior revisions are versioned automatically). "
            "Active notes stay pinned in your <research_notebook> working memory across context compaction. "
            "Experiment/paper/note IDs mentioned in text are linked automatically. "
            "Use document_ref to attach directly to a paper: or artifact: reference, and scope='project' for reusable cross-study notes.",
            self.notebook, ("notes.write",), {
                "kind": {"type": "string", "enum": ["goal", "hypothesis", "experiment", "literature"]},
                "text": string,
                "note_id": string,
                "title": string,
                "status": {"type": "string", "enum": ["active", "supported", "refuted", "inconclusive", "superseded", "archived"]},
                "refs": strings,
                "document_ref": string,
                "scope": {"enum": ["study", "project"]},
                "outcome": {"enum": ["supported", "refuted", "inconclusive", "unassessed"]},
            }, ())
        add("read_evidence", "Read evidence by reference. For artifact:, paper: or workspace: texts, the overview "
            "shows prior reading and linked notes. Use view=content for the original page. With no reference, "
            "browse study evidence or search project memory with scope=project.",
            self.read_evidence, ("notes.read", "experiment.read"), {"reference": string, "query": string,
            "scope": {"enum": ["study", "project"]}, "file_path": string, "limit": integer,
            "offset": integer, "max_chars": integer, "view": {"enum": ["auto", "overview", "content"]}})
        add("search_text", "Find literal text in workspace files (target='local' or a remote target) or an archived artifact. Results include a pinned artifact reference, "
            "line, match offset and a nearby read offset. Pass the reference and read_offset to read_evidence, then attach useful notes "
            "with notebook(document_ref=...).",
            self.search_workspace_text, ("workspace.read",),
            {"query": string, "path": string, "reference": string, "limit": integer,
             "case_sensitive": boolean, "target": string}, ("query",))
        tools.extend(self.registry[name] for name in ("ls", "read_file", "write_file", "edit_file", "execute", "read_skill") if name in self.registry)
        if bool(getattr(getattr(self.ctx, "config", None), "vision", False)):
            add(
                "view_image",
                "Inspect a PNG/JPEG/WEBP/GIF image in the workspace or archived artifacts (artifact:<sha256>) visually.",
                self.view_image,
                ("workspace.read",),
                {"path": string, "max_dim": integer},
                ("path",),
            )
        add("run_diagnostic", "Run Python for environment probes, setup, tests, debugging, or non-measurement analysis with no forced execution timeout. "
            "Runs in an isolated temporary directory containing only `entrypoint` and paths declared in `files` (directories/globs supported); "
            "relative changes outside `outputs/` do not sync back to the local workspace. "
            "Pass wait=false and inspect live output with read_evidence(reference='diagnostic:...') or wait with wait_for_evidence(experiments=['diagnostic:...']).",
            self.engineering.run, ("diagnostic.run", "workspace.read"),
            {"purpose": string, "entrypoint": string, "code": string, "files": strings, "args": strings,
             "kind": {"enum": ["environment", "setup", "test", "debug", "analysis"]},
             "wait": boolean, "target": string, "env_name": string},
            ("purpose",))
        if "submit_experiment" in self.registry and self.system.modules.has_capability("experiment.execution"):
            add("run_experiment", "Freeze and run a workspace experiment (Python or non-Python `command`) with no forced execution timeout. Include only its source dependencies "
                "or directories/globs in `files`. Optionally attach a checker (`check_entrypoint`), `parent_id`, `metrics_path`, "
                "`check_runner`, `module`, registered `datasets`, `input_jobs`, `target`, `command`, or `env_name`. "
                "Use wait=false and call read_evidence or wait_for_evidence to monitor running progress.",
                self.run_experiment, ("experiment.submit",),
                {"name": string, "purpose": string, "comparison": string, "metrics": strings,
                 "entrypoint": string, "files": strings, "check_entrypoint": string,
                 "check_runner": {"enum": ["auto", "pytest", "checks_json"]},
                 "data_version": string, "datasets": strings, "input_jobs": strings,
                 "args": strings, "seed": integer, "wait": boolean,
                 "parent_id": string, "base_experiment": string,
                 "metrics_path": string, "module": boolean, "target": string, "command": strings,
                 "env_name": string},
                ("name", "purpose", "comparison", "metrics"))
            add("wait_for_evidence", "Wait for results of queued experiments or background diagnostics.",
                self.wait_for_experiments, ("experiment.read",),
                {"experiments": strings, "wait_seconds": integer})
            add("verify_experiment", "Run an independent integrity checker (pytest or checks_json) against the frozen archive of a finished experiment. "
                "Checks should validate measurement/engineering integrity (non-empty valid metrics, no NaN/Inf, protocol alignment), NOT assert that a scientific hypothesis holds.",
                self.verify_experiment, ("experiment.verify",),
                {"job_id": string, "check_entrypoint": string, "checker": string,
                 "check_runner": {"enum": ["auto", "pytest", "checks_json"]},
                 "runner": {"enum": ["auto", "pytest", "checks_json"]},
                 "files": strings, "args": strings},
                ("job_id",))
            for extra_name in ("register_experiment_dataset", "list_experiment_datasets", "register_environment", "list_environments"):
                if extra_name in self.registry:
                    tools.append(self.registry[extra_name])
        return tools
