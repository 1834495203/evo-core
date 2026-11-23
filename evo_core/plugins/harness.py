"""Pluggable ResearchHarnessPlugin bridging ResearchSystem into ResearchKernel."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
from uuid import uuid4

from ..llm import redact_secret
from ..protocol import BasePlugin, HookContext, RunState, ToolCallDecision, ToolDef, TurnDecision
from ..system.bootstrap import ResearchSystem, build_system
from ..system.domain import Job, checks_passed
from ..system.research.evidence_contract import delivery_issues
from ..system.research.instructions import HARNESS_INSTRUCTIONS
from ..system.research.tools import archive_tools


def _rel_posix(raw: str) -> str:
    return raw.strip().lstrip("/").replace("\\", "/")


def _resolve_science_python(ctx: HookContext) -> str:
    sci_dir = getattr(ctx.sandbox, "science_python_dir", None)
    if sci_dir:
        for name in ("python.exe", "python3", "python"):
            cand = Path(sci_dir) / name
            if cand.is_file():
                return str(cand)
    return sys.executable


class ResearchHarnessPlugin(BasePlugin):
    """Unifies externalized experiment harness, parallel execution, research ledger, and user steering."""

    name = "harness"

    def __init__(self) -> None:
        self._pool: Any = None
        self._futures: dict[str, Any] = {}
        self._py_exe: str = sys.executable

    def enabled(self, cfg: Any) -> bool:
        return bool(cfg.plugins.harness.enabled)

    def system_prompt_section(self, state: RunState, ctx: HookContext) -> str | None:
        return (
            "# Research Harness & Evidence Ledger\n" + HARNESS_INSTRUCTIONS + "\n"
            "Persist documents when useful with record_research_document; query_research_records/read_research_document recover history. archive_research_report stores a report.\n"
            "Project modules: find_papers returns candidates; add_paper explicitly admits paper cards; read_library_paper retrieves full text on demand (supports focus_query). "
            "Use write_long_term_note/search_long_term_notes/read_long_term_note for cross-run tasks, goals, ideas and experiment notes (`refs` link IDs), or annotate_experiment to attach notes directly to an experiment.\n"
            "Formal experiments, literature notes, observations, hypotheses, and decisions are tracked externally:\n"
            "- Use `record_research_note` for sources, reproductions, observations, hypotheses, methods, decisions, and limitations.\n"
            "- Optional: use set_research_focus to record a free-form focus label and next action.\n"
            "- Use `submit_experiment` (with `outputs/metrics.json` or custom `metrics_path`) to run frozen, reproducible experiments (`wait=false` allows parallel execution, then collect via `poll_experiments`).\n"
            "- Use verify_experiment with pytest tests or a check script. Auto mode runs test_*.py / *_test.py through pytest and generates checks.json; other scripts must write outputs/checks.json. Choose check_runner explicitly when needed.\n"
            "- Write your own experiment descriptions, interpretations, flaws, or exclusion notes via annotate_experiment and record_research_note.\n"
            "- With harness enabled, ALL reportable measurements (including calibration, pilots, baselines and sweeps) "
            "MUST use submit_experiment."
            "\n- Scripts may keep their own JSON result path: supply metrics_path to submit_experiment."
            "\n- For real or large datasets (>2 MB or binary assets outside code snapshots), register them via register_experiment_dataset (or pass workspace paths/names to submit_experiment(datasets=[...])): "
            "Harness separates data from the 40 MB code snapshot, pins data_version + SHA-256 checksums, and mounts files into the experiment workspace."
            "\n- To feed completed experiment outputs into a downstream analysis/plotting experiment, pass input_jobs=[exp_id, ...] to submit_experiment: Harness mounts their archived files read-only under inputs/<job_id>/ and results/<job_id>/ without altering the source manifest."
            "\n- Give experiments a concise, descriptive `name` (Chinese is supported), unique within this study. "
            "Use names instead of copying exp_ IDs in poll_experiments, input_jobs, parent_id, verify_experiment, "
            "and annotate_experiment. IDs remain available for exact provenance; unknown names are errors."
            + (
                f"\n- Execution environment: {state.metadata['execution_environment_summary']}"
                if getattr(state, "metadata", None) and state.metadata.get("execution_environment_summary")
                else ""
            )
        )

    def before_run(self, state: RunState, ctx: HookContext) -> None:
        hcfg = ctx.config.plugins.harness
        system = build_system(
            ctx.run_dir / "system",
            experiments_between_reviews=hcfg.experiments_between_reviews,
            mlflow_tracking_uri=hcfg.mlflow_tracking_uri,
            module_specs=ctx.config.modules,
            module_root=ctx.workspace / ".research_modules",
            host=ctx.host,
        )
        if state.study_id:
            try:
                existing = system.store.get(state.study_id)
                system.store.revise(replace(existing, status="running", acceptance="pending"), "study.resumed")
            except KeyError:
                state.study_id = None
        if not state.study_id:
            study_id = f"study-{state.run_id}"
            study = system.controller.create(state.task_prompt, max_experiments=hcfg.max_experiments, study_id=study_id)
            state.study_id = study.id

        ctx.research_system = system
        ctx.module_registry = system.modules
        ctx.study_id = state.study_id
        from ..application.projections import projections
        projections(ctx).replay(ctx)
        from ..application.targets import configured_targets, format_environment_summary, get_ssh_manager

        self._py_exe = _resolve_science_python(ctx)
        if system.modules is not None and system.modules.has_capability("experiment.execution"):
            try:
                env_info = system.harness.environment_info(python_executable=self._py_exe)
            except Exception:
                env_info = {"executable": self._py_exe, "packages": {}}
            state.metadata["execution_environment_summary"] = format_environment_summary(ctx, env_info)

        ssh_mgr = get_ssh_manager(ctx)
        _, configured_t = configured_targets(ctx)
        for tname, tcfg in configured_t.items():
            if tcfg.kind != "ssh":
                continue
            for ds_name, rpath in (tcfg.datasets or {}).items():
                try:
                    probed = ssh_mgr.probe_remote_dataset(tname, rpath) if ssh_mgr is not None else {}
                    system.datasets.register_remote(
                        probed.get("remote_path") or rpath,
                        target=tname,
                        name=ds_name,
                        sha256_hex=probed.get("sha256", ""),
                        size_bytes=int(probed.get("size_bytes", 0)),
                        file_count=int(probed.get("file_count", 1)),
                    )
                except Exception:
                    try:
                        system.datasets.register_remote(rpath, target=tname, name=ds_name)
                    except Exception:
                        pass

        self._pool = system.worker_pool(
            max_workers=hcfg.max_parallel_workers,
            executor=hcfg.executor,
            python_executable=self._py_exe,
            max_archive_bytes=getattr(hcfg, "max_archive_bytes", 40_000_000),
        )
        self._sync_execution_control(state, ctx)
        self._futures.clear()
        self._write_live_snapshot(state, ctx)

    def _sync_job_artifacts(self, job: Job | dict[str, Any], state: RunState, ctx: HookContext) -> str:
        system: ResearchSystem = ctx.research_system
        job_id = job["id"] if isinstance(job, dict) else job.id
        status = job["status"] if isinstance(job, dict) else job.status
        passed = checks_passed(job)
        result = (job.get("result") if isinstance(job, dict) else job.result) or {}

        results_dir = ctx.workspace / "results" / job_id
        if status in {"succeeded", "failed"}:
            artifacts = result.get("artifacts") or {}
            if artifacts:
                results_dir.mkdir(parents=True, exist_ok=True)
                for rel_name, blob_hash in artifacts.items():
                    short = rel_name[len("outputs/"):] if rel_name.startswith("outputs/") else rel_name
                    target = (results_dir / short).resolve()
                    try:
                        target.relative_to(results_dir.resolve())
                    except ValueError:
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        target.write_bytes(system.artifacts.read(blob_hash))
                    except Exception:
                        pass

        sig_map = dict(state.metadata.get("logged_job_sigs") or {})
        sig = f"{status}:{passed}"
        if status in {"succeeded", "failed"} and sig_map.get(job_id) != sig:
            sig_map[job_id] = sig
            state.metadata["logged_job_sigs"] = sig_map
            try:
                system.tracker.log_job(job=job)
            except Exception as exc:
                ctx.emit_event("tracking_error", source="experiment", error=str(exc))

        return ctx.sandbox.rel_path(results_dir) if results_dir.exists() else ""

    def _write_live_snapshot(self, state: RunState, ctx: HookContext) -> None:
        system: ResearchSystem | None = ctx.research_system
        study_id = ctx.study_id
        if system is None or not study_id:
            return
        try:
            if system.modules.is_native_capability("experiment.execution"):
                system.harness.list_jobs(study_id)
            progress = system.queries.progress(study_id)
        except Exception as exc:
            ctx.emit_event("snapshot_refresh_error", study_id=study_id, error=str(exc))
            return
        payload = {
            **progress,
            "runtime": {
                "run_id": state.run_id,
                "status": state.status,
                "acceptance": state.acceptance,
                "scientific_outcome": state.scientific_outcome,
                "model_calls": state.model_calls,
                "subagent_model_calls": int(state.metadata.get("subagent_model_calls") or 0),
                "tool_calls_total": state.tool_calls_total,
                "input_tokens": state.input_tokens,
                "output_tokens": state.output_tokens,
                "cached_input_tokens": state.cached_input_tokens,
                "elapsed_seconds": round(time.time() - state.started_at, 2) if state.started_at else 0.0,
                "revision_count": state.revision_count,
                "todos": state.todos,
            },
        }
        secret = getattr(ctx.llm_client, "api_key", None)
        secrets = ctx.config.secrets_to_redact(secret) if hasattr(ctx.config, "secrets_to_redact") else secret
        text = redact_secret(json.dumps(payload, ensure_ascii=False, indent=2, default=str), secrets)
        snap_file = ctx.run_dir / "live_snapshot.json"
        temporary = ctx.run_dir / f".live-{uuid4().hex[:8]}.tmp"
        try:
            temporary.write_text(text, encoding="utf-8")
            for attempt in range(5):
                try:
                    os.replace(temporary, snap_file)
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.02 * (attempt + 1))
        finally:
            temporary.unlink(missing_ok=True)

    def _format_job_summary(self, job: Job | dict[str, Any], results_rel: str) -> dict[str, Any]:
        passed = checks_passed(job)
        if isinstance(job, dict):
            res = job.get("result") or {}
            spec = job.get("spec") or {}
            spec_get = (lambda k, d="": spec.get(k, d)) if isinstance(spec, dict) else (lambda k, d="": getattr(spec, k, d))
            status = job["status"]
            checks = job.get("checks", [])
            compact_checks = [
                {k: v for k, v in c.items() if k != "source_manifest"}
                if isinstance(c, dict) else c
                for c in checks
            ]
            summary = {
                "job_id": job["id"],
                "name": spec.get("name", ""),
                "purpose": spec.get("purpose", ""),
                "parent_id": spec.get("parent_id", ""),
                "input_jobs": list(spec.get("input_jobs") or ()),
                "data_assets": [
                    {k: a[k] for k in ("id", "name", "version", "mount_path", "sha256", "size_bytes", "file_count") if k in a}
                    for a in (spec.get("data_assets") or ())
                ],
                "status": status,
                "checks_passed": passed,
                "checks": compact_checks,
                "plan_version": job.get("plan_version"),
                "error": res.get("error", ""),
                "results_dir": results_rel,
                "metrics": res.get("metrics", {}),
            }
        else:
            res = job.result or {}
            status = job.status
            checks = job.checks
            compact_checks = [
                {k: v for k, v in c.items() if k != "source_manifest"}
                if isinstance(c, dict) else c
                for c in checks
            ]
            spec_get = (lambda k, d="": job.spec.get(k, d)) if isinstance(job.spec, dict) else (lambda k, d="": getattr(job.spec, k, d))
            res_get = (lambda k, d="": res.get(k, d)) if isinstance(res, dict) else (lambda k, d="": getattr(res, k, d))
            summary = {
                "job_id": job.id,
                "name": spec_get("name", ""),
                "purpose": spec_get("purpose", ""),
                "parent_id": spec_get("parent_id", ""),
                "input_jobs": list(spec_get("input_jobs", ()) or ()),
                "data_assets": [
                    {k: a[k] for k in ("id", "name", "version", "mount_path", "sha256", "size_bytes", "file_count") if k in a}
                    for a in (spec_get("data_assets", ()) or ())
                ],
                "status": status,
                "checks_passed": passed,
                "checks": compact_checks,
                "plan_version": job.plan_version,
                "error": res_get("error", ""),
                "results_dir": results_rel,
                "metrics": res_get("metrics", {}),
            }
        if spec_get("env_name", ""):
            summary["env_name"] = spec_get("env_name", "")
        summary["display_name"] = summary["name"] or summary["purpose"] or summary["job_id"]
        if status == "succeeded" and not checks:
            summary["verification_hint"] = (
                "Experiment succeeded with no check receipt yet. Call verify_experiment(job_id=..., check_entrypoint=...) "
                "or pass check_entrypoint in submit_experiment to record checks before citing this experiment in final_report.md."
            )
        return summary

    def tools(self, ctx: HookContext) -> list[ToolDef]:
        def _require_system() -> tuple[ResearchSystem, str]:
            if ctx.research_system is None or not ctx.study_id:
                raise RuntimeError("ResearchHarnessPlugin is not initialized for this run.")
            return ctx.research_system, ctx.study_id

        def resolve_experiment(reference):
            system, study_id = _require_system()
            resolver = getattr(system.harness, "resolve", None)
            job = resolver(reference, study_id=study_id) if callable(resolver) else system.harness.get(reference)
            if job.study_id != study_id:
                raise ValueError("Experiment belongs to another study")
            return job

        def record_research_note(
            kind: str,
            text: str,
            refs: list[str] | None = None,
            choice: str = "",
            next_action: str = "",
            url: str = "",
            excerpt: str = "",
            locator: str = "",
        ) -> str:
            system, study_id = _require_system()
            ref_tuple = tuple(str(r) for r in (refs or []))
            if kind == "decision":
                rec = system.controller.decide(study_id, choice, text, ref_tuple, next_action)
            elif kind == "source":
                if url and url.startswith(("http://", "https://")):
                    rec = system.notebook.source(
                        study_id,
                        text,
                        url,
                        excerpt or text,
                        locator or "cited source",
                    )
                else:
                    study = system.store.get(study_id)
                    rec = system.notebook.record(
                        study_id,
                        "source",
                        text,
                        ref_tuple,
                        details={"url": url, "excerpt": excerpt or text, "locator": locator or "note", "plan_version": study.plan_version},
                    )
            else:
                rec = system.notebook.record(study_id, kind, text, ref_tuple)

            if system.modules is not None and system.modules.has_capability("notes.store"):
                from ..application.projections import project_note
                project_note(ctx, rec)

            if isinstance(ctx.state, RunState):
                self._write_live_snapshot(ctx.state, ctx)
            return json.dumps(
                {"record_id": rec.id, "kind": rec.kind, "refs": list(rec.refs)},
                ensure_ascii=False,
            )

        def set_research_focus(phase: str, next_action: str, scientific_outcome: str = "") -> str:
            system, study_id = _require_system()
            if scientific_outcome and scientific_outcome not in {"unassessed", "supported", "refuted", "inconclusive"}:
                raise ValueError("Unknown scientific outcome")
            study = system.controller.focus(study_id, phase, next_action)
            system.notebook.record(study_id, "stage", next_action, details={"phase": phase})
            study = system.store.get(study_id)
            if scientific_outcome:
                if scientific_outcome not in {"unassessed", "supported", "refuted", "inconclusive"}:
                    raise ValueError("scientific_outcome must be unassessed, supported, refuted, or inconclusive")
                study = system.store.revise(
                    replace(study, scientific_outcome=scientific_outcome),
                    "study.outcome_updated",
                )
                if isinstance(ctx.state, RunState):
                    ctx.state.scientific_outcome = scientific_outcome
            if isinstance(ctx.state, RunState):
                self._write_live_snapshot(ctx.state, ctx)
            return json.dumps(
                {
                    "study_id": study.id,
                    "phase": study.phase,
                    "plan_version": study.plan_version,
                    "next_action": study.next_action,
                    "scientific_outcome": study.scientific_outcome,
                },
                ensure_ascii=False,
            )

        def submit_experiment(
            purpose: str,
            entrypoint: str = "",
            protocol: str = "",
            data_version: str = "",
            files: list[str] | None = None,
            args: list[str] | None = None,
            seed: int | None = None,
            check_entrypoint: str | None = None,
            parent_id: str | None = None,
            request_key: str = "",
            wait: bool = True,
            metrics_path: str | None = None,
            module: bool | None = None,
            check_runner: str | None = None,
            input_jobs: list[str] | None = None,
            datasets: list[str] | None = None,
            name: str | None = None,
            target: str | None = None,
            command: list[str] | None = None,
            env_name: str | None = None,
        ) -> str:
            from ..application.execution import ResearchExecution
            spec, job = ResearchExecution(ctx).submit(
                purpose=purpose,
                entrypoint=entrypoint,
                protocol=protocol,
                data_version=data_version,
                files=files,
                args=args,
                seed=seed,
                timeout_seconds=None,
                check_entrypoint=check_entrypoint,
                parent_id=parent_id,
                request_key=request_key,
                wait=wait,
                metrics_path=metrics_path,
                module=module,
                check_runner=check_runner,
                input_jobs=input_jobs,
                datasets=datasets,
                name=name,
                target=target,
                command=command,
                env_name=env_name,
            )
            system, study_id = _require_system()
            if isinstance(ctx.state, RunState):
                ctx.state.metadata["last_submission_call"] = ctx.state.metadata.get("tool_batch_id", ctx.state.model_calls)

            if self._pool is None:
                self._pool = system.worker_pool(
                    max_workers=ctx.config.plugins.harness.max_parallel_workers,
                    executor=ctx.config.plugins.harness.executor,
                    python_executable=self._py_exe,
                    max_archive_bytes=getattr(ctx.config.plugins.harness, "max_archive_bytes", 40_000_000),
                )
            fut = self._pool.submit_async(study_id)
            self._futures[job.id] = fut

            if wait:
                def ready(job):
                    return job.status in {"succeeded", "failed", "superseded"} and not (
                        job.status == "succeeded" and spec.check_entrypoint and not job.checks)
                while True:
                    cur = system.harness.get(job.id)
                    if ready(cur):
                        job = cur
                        break
                    if fut.done():
                        fut.result()  # Surface a worker crash even with no execution timeout.
                        job = system.harness.get(job.id)
                        if ready(job):
                            break
                    self._consume_commands(ctx.state, ctx)
                    if ctx.state.metadata.get("user_pause_requested"):
                        job = system.harness.get(job.id)
                        break
                    time.sleep(0.05)

            results_rel = ""
            if isinstance(ctx.state, RunState):
                results_rel = self._sync_job_artifacts(job, ctx.state, ctx)
                self._write_live_snapshot(ctx.state, ctx)

            return json.dumps(self._format_job_summary(job, results_rel), ensure_ascii=False, indent=2)

        def poll_experiments(experiments: list[str] | None = None, wait_seconds: int = 5) -> str:
            system, study_id = _require_system()
            target_ids = {resolve_experiment(ref).id for ref in experiments} if experiments else None
            deadline = time.monotonic() + max(0, min(1800, int(wait_seconds)))

            while True:
                all_jobs = system.harness.list_jobs(study_id) if hasattr(system.harness, "list_jobs") else system.queries.snapshot(study_id)["jobs"]
                relevant = [
                    j for j in all_jobs
                    if target_ids is None or j["id"] in target_ids
                ]
                pending = [j for j in relevant if j["status"] in {"queued", "running"} or (
                    j["status"] == "succeeded" and j["spec"].get("check_entrypoint") and not j.get("checks"))]
                if not pending or time.monotonic() >= deadline:
                    break
                time.sleep(0.05)

            all_jobs = system.harness.list_jobs(study_id) if hasattr(system.harness, "list_jobs") else system.queries.snapshot(study_id)["jobs"]
            items = []
            jobs_to_show = [
                j for j in all_jobs
                if target_ids is None or j["id"] in target_ids
            ]
            if target_ids is None:
                jobs_to_show = jobs_to_show[-15:]
            for j in jobs_to_show:
                rel = ""
                if isinstance(ctx.state, RunState):
                    rel = self._sync_job_artifacts(j, ctx.state, ctx)
                item = self._format_job_summary(j, rel)
                if system.modules.has_capability("notes.store"):
                    from ..application.services import notes_service
                    item["notes"] = [n for n in notes_service(system.modules).search()
                                     if j["id"] in n["details"].get("refs", [])]
                items.append(item)
            if isinstance(ctx.state, RunState):
                self._write_live_snapshot(ctx.state, ctx)
            return json.dumps(items, ensure_ascii=False, indent=2)

        def verify_experiment(
            job_id: str,
            check_entrypoint: str,
            files: list[str] | None = None,
            args: list[str] | None = None,
            check_runner: str | None = None,
        ) -> str:
            system, study_id = _require_system()
            job_id = resolve_experiment(job_id).id
            clean_check = _rel_posix(check_entrypoint)
            clean_files = tuple(_rel_posix(f) for f in (files or []) if _rel_posix(f))
            if hasattr(system.harness, "verify"):
                updated = system.harness.verify(
                    job_id,
                    clean_check,
                    source_dir=ctx.workspace,
                    files=clean_files,
                    args=tuple(str(a) for a in (args or [])),
                    timeout_seconds=None,
                    python_executable=self._py_exe,
                    runner=check_runner,
                )
            else:
                worker = system.worker("checker", python_executable=self._py_exe)
                updated = worker.verify_job(
                    job_id,
                    clean_check,
                    source_dir=ctx.workspace,
                    files=clean_files,
                    args=tuple(str(a) for a in (args or [])),
                    timeout_seconds=None,
                    runner=check_runner,
                )
            rel = ""
            if isinstance(ctx.state, RunState):
                rel = self._sync_job_artifacts(updated, ctx.state, ctx)
                self._write_live_snapshot(ctx.state, ctx)
            return json.dumps(self._format_job_summary(updated, rel), ensure_ascii=False, indent=2)

        def inspect_experiment(job_id: str, file_path: str = "") -> str:
            system, study_id = _require_system()
            job = resolve_experiment(job_id)
            manifest = dict(job.manifest or {})
            res_obj = job.result
            res_get = (
                (lambda k, d="": res_obj.get(k, d))
                if isinstance(res_obj, dict)
                else (lambda k, d="": getattr(res_obj, k, d) if res_obj is not None else d)
            )
            spec_obj = job.spec
            spec_get = (
                (lambda k, d="": spec_obj.get(k, d))
                if isinstance(spec_obj, dict)
                else (lambda k, d="": getattr(spec_obj, k, d))
            )
            artifacts = dict(res_get("artifacts", {}) or {})
            if file_path:
                rel = _rel_posix(file_path)
                candidates = [rel]
                for prefix in (f"results/{job.id}/", f"inputs/{job.id}/"):
                    if rel.startswith(prefix):
                        candidates.append(rel[len(prefix):])
                for cand in list(candidates):
                    if not cand.startswith("outputs/"):
                        candidates.append(f"outputs/{cand}")
                    else:
                        candidates.append(cand.removeprefix("outputs/"))
                for cand in dict.fromkeys(candidates):
                    if cand in manifest:
                        data = system.artifacts.read(manifest[cand])
                        return json.dumps({
                            "job_id": job.id,
                            "name": spec_get("name", ""),
                            "file_path": cand,
                            "source": "manifest",
                            "content": data.decode("utf-8", errors="replace"),
                        }, ensure_ascii=False, indent=2)
                    if cand in artifacts:
                        data = system.artifacts.read(artifacts[cand])
                        return json.dumps({
                            "job_id": job.id,
                            "name": spec_get("name", ""),
                            "file_path": cand,
                            "source": "artifact",
                            "content": data.decode("utf-8", errors="replace"),
                        }, ensure_ascii=False, indent=2)
                raise FileNotFoundError(
                    f"File '{rel}' not found in experiment {job.id}. "
                    f"Manifest files: {sorted(manifest)}; artifacts: {sorted(artifacts)}"
                )

            stdout_tail = ""
            stderr_tail = ""
            for key, setter in (("stdout.log", "stdout"), ("stderr.log", "stderr")):
                if artifacts.get(key):
                    try:
                        text = system.artifacts.read(artifacts[key]).decode("utf-8", errors="replace")[-8000:]
                        if setter == "stdout":
                            stdout_tail = text
                        else:
                            stderr_tail = text
                    except Exception:
                        pass
            if job.status == "running" and not stdout_tail and not stderr_tail:
                from ..application.targets import live_job_tails
                stdout_tail, stderr_tail = live_job_tails(ctx, job)

            notes = [r for r in system.store.snapshot(study_id)["records"] if job.id in r.get("refs", ())]
            if system.modules.has_capability("notes.store"):
                from ..application.services import notes_service
                for n in notes_service(system.modules).search():
                    if job.id in (n.get("details") or {}).get("refs", []):
                        notes.append({"id": n["id"], "kind": n.get("kind", "note"), "text": n.get("text", "")})

            payload = {
                "job_id": job.id,
                "name": spec_get("name", ""),
                "purpose": spec_get("purpose", ""),
                "status": job.status,
                "checks_passed": checks_passed(job),
                "checks": list(job.checks or ()),
                "plan_version": job.plan_version,
                "code_submission_id": spec_get("code_submission_id", ""),
                "parent_id": spec_get("parent_id", ""),
                "input_jobs": list(spec_get("input_jobs", ()) or ()),
                "data_assets": [
                    {k: a[k] for k in ("id", "name", "version", "mount_path", "sha256", "size_bytes", "file_count") if k in a}
                    for a in (spec_get("data_assets", ()) or ())
                ],
                "entrypoint": spec_get("entrypoint", ""),
                "args": list(spec_get("args", ()) or ()),
                "manifest_files": sorted(manifest),
                "artifact_files": sorted(artifacts),
                "metrics": res_get("metrics", {}) or {},
                "summary": res_get("summary", ""),
                "error": res_get("error", ""),
                "notes": notes,
                "stdout_tail": stdout_tail,
                "stderr_tail": stderr_tail,
            }
            return json.dumps(payload, ensure_ascii=False, indent=2)

        def register_experiment_dataset(
            path: str,
            name: str = "",
            version: str = "",
            mount_path: str = "",
            target: str | None = None,
        ) -> str:
            from ..application.targets import get_ssh_manager, resolve_target

            system, _ = _require_system()
            target_name, tcfg = resolve_target(ctx, target)
            if tcfg.kind == "ssh":
                ssh_mgr = get_ssh_manager(ctx)
                if ssh_mgr is None:
                    raise ValueError(f"SSH target '{target_name}' could not be initialized")
                probed = ssh_mgr.probe_remote_dataset(target_name, path)
                record = system.datasets.register_remote(
                    probed["remote_path"],
                    target=target_name,
                    name=name,
                    version=version,
                    mount_path=mount_path,
                    sha256_hex=probed["sha256"],
                    size_bytes=probed["size_bytes"],
                    file_count=probed["file_count"],
                )
                keys = ("id", "name", "version", "kind", "target", "location", "remote_path", "mount_path", "sha256", "size_bytes", "file_count")
                return json.dumps({k: record[k] for k in keys if k in record}, ensure_ascii=False, indent=2)

            rel = _rel_posix(path)
            ws_root = ctx.workspace.resolve()
            cand = (ws_root / rel).resolve()
            if not (cand.is_relative_to(ws_root) and cand.exists()):
                raise ValueError(f"Dataset path not found in workspace: {path}")
            candidate = cand
            eff_mount = _rel_posix(mount_path) if mount_path else (
                rel if (rel == "data" or rel.startswith("data/")) else f"data/{candidate.name}"
            )
            record = system.datasets.register(candidate, name=name, version=version, mount_path=eff_mount)
            out = {k: record[k] for k in ("id", "name", "version", "kind", "mount_path", "sha256", "size_bytes", "file_count")}
            out["target"] = record.get("target", "local")
            out["location"] = record.get("location", "local")
            return json.dumps(out, ensure_ascii=False, indent=2)

        def list_experiment_datasets() -> str:
            system, _ = _require_system()
            items = []
            for r in system.datasets.list():
                item = {k: r[k] for k in ("id", "name", "version", "kind", "mount_path", "sha256", "size_bytes", "file_count")}
                item["target"] = r.get("target", "local")
                item["location"] = r.get("location", "local")
                if r.get("remote_path"):
                    item["remote_path"] = r["remote_path"]
                items.append(item)
            return json.dumps(items, ensure_ascii=False, indent=2)

        def register_environment(
            name: str,
            python: str = "",
            env: dict[str, str] | None = None,
            path_prepend: list[str] | None = None,
            activate_script: str = "",
            description: str = "",
            target: str | None = None,
            is_default: bool = False,
        ) -> str:
            from ..application.targets import get_ssh_manager, resolve_target
            from ..system.storage.environments import resolve_env_paths

            system, _ = _require_system()
            if system.environments is None:
                raise RuntimeError("EnvironmentStore is not initialized")
            target_name, tcfg = resolve_target(ctx, target)
            raw_spec = {
                "python": python,
                "path_prepend": list(path_prepend or ()),
                "activate_script": activate_script,
            }
            if tcfg.kind == "ssh":
                ssh_mgr = get_ssh_manager(ctx)
                if ssh_mgr is None:
                    raise ValueError(f"SSH target '{target_name}' could not be initialized")
                resolved = ssh_mgr.resolve_env_paths(target_name, raw_spec)
                if resolved["python"] and not ssh_mgr.check_remote_file(target_name, resolved["python"]):
                    raise ValueError(f"Remote Python executable not found on '{target_name}': {resolved['python']}")
                if resolved["activate_script"] and not ssh_mgr.check_remote_file(target_name, resolved["activate_script"]):
                    raise ValueError(f"Remote activate script not found on '{target_name}': {resolved['activate_script']}")
            else:
                resolved = resolve_env_paths(raw_spec, str(ctx.workspace), posix=(os.name != "nt"))
                if resolved["python"] and not Path(resolved["python"]).is_file():
                    raise ValueError(f"Python executable not found: {resolved['python']}")
                if resolved["activate_script"] and not Path(resolved["activate_script"]).is_file():
                    raise ValueError(f"Activate script not found: {resolved['activate_script']}")

            rec = system.environments.register(
                name,
                target=target_name,
                python=resolved["python"],
                env=env,
                path_prepend=resolved["path_prepend"],
                activate_script=resolved["activate_script"],
                description=description,
                is_default=is_default,
            )
            return json.dumps(rec, ensure_ascii=False, indent=2)

        def list_environments(target: str | None = None) -> str:
            system, _ = _require_system()
            if system.environments is None:
                return "[]"
            return json.dumps(system.environments.list(target=target), ensure_ascii=False, indent=2)

        def get_research_status() -> str:
            system, study_id = _require_system()
            progress = system.queries.progress(study_id)
            return json.dumps(progress, ensure_ascii=False, indent=2, default=str)

        from ..modules.tools import module_tools
        return module_tools(ctx) + archive_tools(ctx) + [
            ToolDef(
                name="record_research_note",
                description=(
                    "Record an evidence-linked research note into the durable ledger "
                    "(source, question, reproduction, observation, hypothesis, method, decision, limitation)."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "kind": {
                            "type": "string",
                            "enum": ["source", "question", "reproduction", "observation", "hypothesis", "method", "decision", "limitation"],
                        },
                        "text": {"type": "string", "description": "Explicit scientific statement or finding."},
                        "refs": {"type": "array", "items": {"type": "string"}, "description": "Experiment names/IDs or note IDs."},
                        "choice": {"type": "string", "description": "For decision: continue | pivot | park | report."},
                        "next_action": {"type": "string", "description": "For decision: concrete next action."},
                        "url": {"type": "string", "description": "For source: paper/code URL."},
                        "excerpt": {"type": "string", "description": "For source: read passage excerpt."},
                        "locator": {"type": "string", "description": "For source: page/section locator."},
                    },
                    "required": ["kind", "text"],
                },
                handler=record_research_note,
            ),
            ToolDef(
                name="set_research_focus",
                description="Optionally describe current focus and next action; labels impose no execution order.",
                parameters={
                    "type": "object",
                    "properties": {
                        "phase": {
                            "type": "string",
                            "description": "Optional free-form focus label; does not control execution.",
                        },
                        "next_action": {"type": "string"},
                        "scientific_outcome": {
                            "type": "string",
                            "enum": ["unassessed", "supported", "refuted", "inconclusive"],
                        },
                    },
                    "required": ["phase", "next_action"],
                },
                handler=set_research_focus,
            ),
            ToolDef(
                name="submit_experiment",
                description=(
                    "Freeze workspace source files and execute a reproducible experiment in the external harness. "
                    "The entrypoint writes non-empty JSON at metrics_path (default outputs/metrics.json)."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "purpose": {"type": "string"},
                        "entrypoint": {"type": "string", "description": "Relative entrypoint inside workspace."},
                        "files": {"type": "array", "items": {"type": "string"}, "description": "Source/data files, directories, or globs to freeze."},
                        "protocol": {"type": "string", "description": "Evaluation protocol version/identifier."},
                        "data_version": {"type": "string", "description": "Dataset/generator version identifier."},
                        "args": {"type": "array", "items": {"type": "string"}},
                        "seed": {"type": "integer"},
                        "check_entrypoint": {"type": "string", "description": "Optional pytest test file or checks.json verification script."},
                        "check_runner": {"type": "string", "enum": ["auto", "pytest", "checks_json"]},
                        "parent_id": {"type": "string"},
                        "request_key": {"type": "string", "description": "Optional idempotency key."},
                        "wait": {"type": "boolean", "description": "Wait for completion (true) or launch asynchronously for parallel runs (false)."},
                        "metrics_path": {"type": "string", "description": "JSON output under outputs/ or results/; allows existing scripts without rewriting their result path."},
                        "module": {"type": "boolean", "description": "Run the .py entrypoint as python -m (for package-relative imports)."},
                        "name": {"type": "string", "description": "Your descriptive experiment name, unique within this study; use it to query results and reference this experiment. Chinese names are supported."},
                        "input_jobs": {"type": "array", "items": {"type": "string"}, "description": "Completed experiment names or IDs whose archived outputs/results should be mounted into inputs/<job_id>/ and results/<job_id>/."},
                        "datasets": {"type": "array", "items": {"type": "string"}, "description": "Registered dataset names/IDs or workspace data file/dir paths to mount with SHA-256 verification without hitting the 40 MB code snapshot cap."},
                        "target": {"type": "string", "description": "Optional execution target name (default: configured default_target, e.g. 'local' or an SSH target name)."},
                        "command": {"type": "array", "items": {"type": "string"}, "description": "Optional explicit command argv (e.g. ['bash', 'run.sh'] or ['{python}', '-m', 'pkg']) for non-Python or custom launches."},
                        "env_name": {"type": "string", "description": "Optional registered environment name (or 'none' to bypass default)."},
                    },
                    "required": ["purpose", "protocol", "data_version"],
                },
                handler=submit_experiment,
            ),
            ToolDef(
                name="poll_experiments",
                description="Wait for and collect status, metrics, and materialized results/ dirs of submitted harness experiments.",
                parameters={
                    "type": "object",
                    "properties": {
                        "experiments": {"type": "array", "items": {"type": "string"}, "description": "Experiment names or IDs; omit to list recent experiments."},
                        "wait_seconds": {"type": "integer", "description": "Seconds to wait for running jobs (default 5)."},
                    },
                },
                handler=poll_experiments,
            ),
            ToolDef(
                name="verify_experiment",
                description=(
                    "Run an independent checker script (must write outputs/checks.json with {checks:[{name,passed}]}) "
                    "against the frozen archive of a finished experiment."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "job_id": {"type": "string", "description": "Experiment name or ID in the current study."},
                        "check_entrypoint": {"type": "string"},
                        "check_runner": {"type": "string", "enum": ["auto", "pytest", "checks_json"]},
                        "files": {"type": "array", "items": {"type": "string"}},
                        "args": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["job_id", "check_entrypoint"],
                },
                handler=verify_experiment,
            ),
            ToolDef(
                name="inspect_experiment",
                description="Inspect an experiment's frozen source code, results, logs, linked code_submission_id, parent_id, and notes. Pass file_path to read a specific source or artifact file from the frozen snapshot.",
                parameters={
                    "type": "object",
                    "properties": {
                        "job_id": {"type": "string", "description": "Experiment name or ID in the current study."},
                        "file_path": {"type": "string", "description": "Optional frozen manifest or artifact relative path to read."},
                    },
                    "required": ["job_id"],
                },
                handler=inspect_experiment,
            ),
            ToolDef(
                name="register_experiment_dataset",
                description="Register a real dataset or static asset file/directory (e.g., >2 MB datasets, pretrained weights, reference statistics, or binary assets) with version and SHA-256 checksum so formal experiments mount it cleanly outside the 40 MB code snapshot limit.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative path under workspace (for local) or remote path (when target is an SSH target)."},
                        "name": {"type": "string", "description": "Optional short dataset name for reuse in submit_experiment(datasets=[...])."},
                        "version": {"type": "string", "description": "Optional dataset version label."},
                        "mount_path": {"type": "string", "description": "Optional relative mount path inside the experiment workspace (defaults to data/<filename>)."},
                        "target": {"type": "string", "description": "Optional execution target name (if an SSH target, path is probed remotely without downloading locally)."},
                    },
                    "required": ["path"],
                },
                handler=register_experiment_dataset,
            ),
            ToolDef(
                name="list_experiment_datasets",
                description="List all registered checksummed dataset assets and their mount paths.",
                parameters={"type": "object", "properties": {}},
                handler=list_experiment_datasets,
            ),
            ToolDef(
                name="register_environment",
                description=(
                    "Register a Python virtual environment or non-Python toolchain environment in the harness "
                    "so execute, run_diagnostic, and run_experiment can select it via env_name (or use it as target default)."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Short unique environment name (e.g. 'humanoid_venv', 'rust_chain')."},
                        "python": {"type": "string", "description": "Optional Python executable path (relative to workspace/scratch or absolute). Leave empty for non-Python environments."},
                        "env": {"type": "object", "additionalProperties": {"type": "string"}, "description": "Optional environment variables (e.g. {'MUJOCO_GL': 'egl', 'LD_LIBRARY_PATH': '...'})."},
                        "path_prepend": {"type": "array", "items": {"type": "string"}, "description": "Optional bin directories to prepend to PATH."},
                        "activate_script": {"type": "string", "description": "Optional shell script to source before executing commands (e.g. '.evo_env.sh')."},
                        "description": {"type": "string", "description": "Optional human-readable description of packages/toolchains in this environment."},
                        "target": {"type": "string", "description": "Target name ('local' or an SSH target like 'gpu1'; defaults to configured default_target)."},
                        "is_default": {"type": "boolean", "description": "Set true to make this the default environment for the target when env_name is omitted."},
                    },
                    "required": ["name"],
                },
                handler=register_environment,
            ),
            ToolDef(
                name="list_environments",
                description="List all registered Python and non-Python execution environments.",
                parameters={
                    "type": "object",
                    "properties": {
                        "target": {"type": "string", "description": "Optional target filter."},
                    },
                },
                handler=list_environments,
            ),
            ToolDef(
                name="get_research_status",
                description="Inspect structured study state, experiments, Coder queue tasks, notes, pending user messages, and literature triggers.",
                parameters={"type": "object", "properties": {}},
                handler=get_research_status,
            ),
        ]

    def _sync_execution_control(self, state, ctx):
        if ctx.research_system is None or not ctx.study_id: return
        system = ctx.research_system
        if system.modules.is_native_capability("experiment.execution"):
            system.harness.control(ctx.study_id)

    def _consume_commands(self, state: RunState, ctx: HookContext) -> None:
        if ctx.research_system is None or not ctx.study_id:
            return
        for command in ctx.research_system.inbox.apply_pending(ctx.study_id):
            if command["status"] == "rejected":
                continue
            if command["kind"] in {"suggestion", "change_direction"}:
                state.add_notice(f"[User {command['kind']}] {command['text']}")
        study = ctx.research_system.store.get(ctx.study_id)
        self._sync_execution_control(state, ctx)
        state.metadata["user_pause_requested"] = study.status == "paused"

    def before_tool_call(self, state: RunState, tool_name: str, arguments: dict[str, Any],
                         ctx: HookContext) -> ToolCallDecision:
        if ctx.research_system is None or not ctx.study_id:
            return ToolCallDecision()
        self._consume_commands(state, ctx)
        study = ctx.research_system.store.get(ctx.study_id)
        readonly = {"ls", "read_file", "get_research_status", "poll_experiments", "inspect_experiment",
                    "poll_coding_tasks", "wait_for_coding_tasks", "check_process", "list_processes",
                    "query_research_records", "read_research_document", "list_papers", "read_library_paper",
                    "search_long_term_notes", "read_long_term_note", "list_modules"}
        tool_spec = ctx.tool_specs.get(tool_name)
        if tool_spec and tool_spec.permissions and all(p.endswith(".read") or p == "tasks.cancel" for p in tool_spec.permissions):
            readonly.add(tool_name)
        reason = ""
        if tool_name not in readonly and (study.status != "running" or
                state.metadata.get("model_plan_version", study.plan_version) != study.plan_version):
            reason = "User paused or changed the plan. Refresh research status and replan before further execution."
        elif tool_name == "run_in_background":
            reason = "Raw background execution is disabled while harness is enabled. Submit formal work with submit_experiment."
        elif tool_name == "execute":
            purpose = arguments.get("purpose") or "debug"
            if purpose not in {"environment", "setup", "test", "debug", "analysis"}:
                reason = "Declare purpose=environment/setup/test/debug/analysis. Measurements, pilots, calibration and sweeps must use run_experiment / submit_experiment."
            elif purpose == "analysis" and arguments.get("experiment_ids"):
                refs = ctx.research_system.store.resolve_experiment_refs(ctx.study_id, arguments.get("experiment_ids") or [])
                jobs = {j["id"]: j for j in ctx.research_system.queries.snapshot(ctx.study_id)["jobs"]}
                if not refs or any(ref not in jobs or jobs[ref]["status"] not in {"succeeded", "failed"} for ref in refs):
                    reason = "Provided experiment_ids must refer to completed ledger experiments."
        return ToolCallDecision(action="block", source=self.name, feedback=reason) if reason else ToolCallDecision()

    def before_model_call(
        self,
        state: RunState,
        messages: list[dict[str, Any]],
        ctx: HookContext,
    ) -> list[dict[str, Any]]:
        system: ResearchSystem | None = ctx.research_system
        study_id = ctx.study_id
        if system is None or not study_id:
            return messages

        from ..application.projections import projections
        projections(ctx).replay(ctx)

        handled = system.inbox.apply_pending(study_id)
        for cmd in handled:
            kind = cmd.get("kind")
            if kind == "suggestion":
                state.add_notice(f"[User Suggestion ({cmd['id']})] {cmd['text']}")
            elif kind == "change_direction":
                state.add_notice(
                    f"[User Direction Change (plan_version={cmd.get('applied_plan_version')})] "
                    f"New direction: {cmd['text']}. Queued experiments from the old plan were superseded; "
                    "Choose your next action for the updated direction."
                )
            elif kind == "pause":
                state.metadata["user_pause_requested"] = True
            elif kind == "resume":
                state.metadata.pop("user_pause_requested", None)

        self._sync_execution_control(state, ctx)
        snap = system.queries.snapshot(study_id)
        state.metadata["model_plan_version"] = snap["study"]["plan_version"]
        if snap["study"]["status"] == "paused":
            state.metadata["user_pause_requested"] = True
        elif snap["study"]["status"] == "running":
            state.metadata.pop("user_pause_requested", None)

        for job in snap["jobs"]:
            if job["status"] in {"succeeded", "failed"}:
                self._sync_job_artifacts(job, state, ctx)

        self._write_live_snapshot(state, ctx)
        return messages

    def after_tool_call(
        self,
        state: RunState,
        tool_name: str,
        arguments: dict[str, Any],
        result: str,
        ctx: HookContext,
    ) -> None:
        system: ResearchSystem | None = ctx.research_system
        study_id = ctx.study_id
        if system is None or not study_id:
            return

        if tool_name in {"write_file", "edit_file"} and not result.startswith(("Error:", "[TOOL")):
            rel = _rel_posix(str(arguments.get("file_path") or ""))
            if rel.endswith(".py"):
                try:
                    target = ctx.sandbox.resolve_path(rel)
                    new_hash = (
                        hashlib.sha256(target.read_bytes()).hexdigest()
                        if target.is_file()
                        else ""
                    )
                except Exception:
                    new_hash = ""
                if new_hash:
                    snap = system.queries.snapshot(study_id)
                    stale_jobs = [
                        j["id"]
                        for j in snap["jobs"]
                        if j["status"] == "succeeded"
                        and j.get("manifest", {}).get(rel)
                        and j["manifest"][rel] != new_hash
                    ]
                    if stale_jobs:
                        lineage = state.metadata.setdefault("file_lineage", [])
                        lineage.append(
                            {
                                "file": rel,
                                "sha256": new_hash,
                                "stale_jobs": stale_jobs,
                                "call": state.model_calls,
                            }
                        )
                        del lineage[:-200]
                        try:
                            with system.store.connection(write=True) as db:
                                system.store.event(
                                    db,
                                    study_id,
                                    "workspace.file_modified",
                                    {"file": rel, "sha256": new_hash, "stale_jobs": stale_jobs},
                                    "harness",
                                )
                        except Exception:
                            pass

        self._write_live_snapshot(state, ctx)

    def after_agent_finish(
        self,
        state: RunState,
        final_text: str,
        ctx: HookContext,
    ) -> TurnDecision:
        system: ResearchSystem | None = ctx.research_system
        study_id = ctx.study_id
        if system is None or not study_id:
            return TurnDecision(action="accept")

        if self._pool is not None:
            self._pool.wait_all(timeout=5.0)

        snap = system.queries.snapshot(study_id)
        for job in snap["jobs"]:
            if job["status"] in {"succeeded", "failed"}:
                self._sync_job_artifacts(job, state, ctx)

        in_flight = [j["id"] for j in snap["jobs"] if j["status"] in {"queued", "running"}]
        if in_flight and not state.metadata.get("budget_stop_requested"):
            return TurnDecision(
                action="revise",
                source=self.name,
                feedback=f"Experiments {in_flight} are still queued or running in the harness. Results are incomplete at delivery time.",
            )

        system.reports.export(study_id, system.root / "reports" / f"{study_id}.md")
        report_path = ctx.workspace / "final_report.md"
        report = report_path.read_text(encoding="utf-8") if report_path.is_file() else ""
        require_verification = bool(getattr(ctx.config.plugins.harness, "require_verification", False))
        issues = delivery_issues(snap, report, allow_literature=True, require_verification=require_verification)
        if issues:
            return TurnDecision(action="revise", source=self.name, feedback="\n".join(issues))
        self._write_live_snapshot(state, ctx)
        return TurnDecision(action="accept")

    def after_run(self, state: RunState, ctx: HookContext) -> None:
        if self._pool is not None:
            try:
                self._pool.shutdown()
            except Exception:
                pass
        try:
            from ..application.targets import close_ssh_manager
            close_ssh_manager(ctx)
        except Exception:
            pass
        system: ResearchSystem | None = ctx.research_system
        study_id = ctx.study_id
        if system is not None and study_id:
            try:
                study = system.store.get(study_id)
                updated_status = state.status if state.status in {"completed", "stopped", "paused", "failed"} else study.status
                system.store.revise(
                    replace(
                        study,
                        status=updated_status,
                        acceptance=state.acceptance,
                        scientific_outcome=state.scientific_outcome,
                    ),
                    "study.finalized",
                )
            except Exception:
                pass
            self._sync_execution_control(state, ctx)
            self._write_live_snapshot(state, ctx)
