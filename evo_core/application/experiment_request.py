"""Advance one researcher-requested experiment through the existing services."""

import json
import os
import time
from uuid import uuid4

from .coding import coding_service
from ..system.storage.artifacts import relative_path


class ExperimentRequest:
    active = {"coding", "review", "approved", "running"}

    def __init__(self, ctx, call):
        self.ctx = ctx
        self.call = call
        self.path = ctx.run_dir / "experiment_request.json"
        self.current = {}
        if self.path.is_file():
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            if saved["study_id"] == ctx.study_id and saved["run_id"] == ctx.state.run_id:
                self.current = saved
        self.coding = coding_service(ctx.module_registry, ctx.workspace)

    def save(self, **updates):
        updated = {**self.current, **updates}
        temporary = self.path.with_name(f".{uuid4().hex[:10]}.tmp")
        try:
            temporary.write_text(json.dumps(updated, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)
        self.current = updated

    def summary(self):
        keys = ("id", "name", "status", "design", "error", "submission_id", "test", "result")
        return {k: self.current[k] for k in keys if k in self.current} or {"status": "idle"}

    def start(self, name, design, data_version="synthetic-v1", datasets=None, base_experiment="",
              entrypoint="experiment.py", checker="check_experiment.py", seed=0):
        if self.current.get("status") in self.active:
            raise ValueError("An experiment is active. Review it, wait for evidence, or continue other research.")
        if not name.strip() or not design.strip() or not data_version.strip():
            raise ValueError("Name, design and data version must be nonempty")
        system = self.ctx.research_system
        study = system.store.get(self.ctx.study_id)
        source_paths = (self.ctx.workspace, self.ctx.workspace / "researcher")
        assets = [system.datasets.resolve_or_register(ref, search_roots=source_paths, version=data_version)
                  for ref in datasets or ()]
        entrypoint, checker = relative_path(entrypoint).as_posix(), relative_path(checker).as_posix()
        req_id = uuid4().hex[:12]
        run = {"purpose": design, "protocol": name, "data_version": data_version, "entrypoint": entrypoint,
               "check_entrypoint": checker, "check_runner": "checks_json", "seed": seed,
               "name": name, "data_assets": assets}
        if base_experiment:
            from .execution import ResearchExecution
            run["parent_id"] = ResearchExecution(self.ctx).resolve(base_experiment).id
        instruction = (
            f"Implement this scientific design: {design}\n"
            f"Data version: {data_version}. Seed: {seed}. Available dataset mount paths: "
            f"{[asset['mount_path'] for asset in assets]}. For registered data, the harness mounts it at test/run time.\n"
            f"Python entry point: {entrypoint}. Write reportable metrics to outputs/metrics.json. "
            f"Write an independent checker at {checker} that checks actual experiment outputs and writes "
            'outputs/checks.json with {"checks":[{"name":"...","passed":true_or_false}]}. '
            "Also write quick pytest unit tests (test_*.py) for implementation invariants. "
            "Keep source and tests in the task workspace. Report any scientific deviation or blocker. "
            "The harness freezes and tests the files and runs the formal experiment."
        )
        self.current = {}
        self.save(id=req_id, study_id=study.id, run_id=self.ctx.state.run_id,
                  plan_version=study.plan_version, name=name, design=design,
                  status="coding", run=run, instruction=instruction, base_experiment=base_experiment)
        return self.advance()

    def review(self, experiment_id, approved, rationale):
        req = self.current
        if req.get("id") != experiment_id or req.get("status") != "review":
            raise ValueError("This experiment is not awaiting review")
        if not rationale.strip():
            raise ValueError("Give a brief review rationale")
        self.call("review_code_submission", submission_id=req["submission_id"], approved=approved, notes=rationale)
        self.save(status="approved" if approved else "rejected", rationale=rationale)
        return self.advance()

    def advance(self):
        req = self.current
        if req.get("status") not in self.active:
            return self.summary()
        study = self.ctx.research_system.store.get(self.ctx.study_id)
        if req["plan_version"] != study.plan_version:
            self.save(status="superseded")
            if req.get("coding_run_id"):
                self.coding.cancel(req["coding_run_id"])
            return self.summary()
        if study.status != "running" or self.coding._budget_reached(self.ctx):
            return self.summary()
        try:
            if req["status"] == "coding":
                self.advance_coding(req)
            elif req["status"] == "approved":
                run = req["run"]
                result = self.call("submit_experiment", purpose=run["purpose"], protocol=run["protocol"],
                                   data_version=run["data_version"], entrypoint=run["entrypoint"],
                                   code_submission=req["submission_id"], request_key=req["id"], wait=False)
                self.save(status="running", job_id=result["job_id"], result=result)
            elif req["status"] == "running":
                job = self.ctx.research_system.harness.get(req["job_id"])
                if job.status == "succeeded" and job.checks:
                    result = self.call("inspect_experiment", job_id=req["job_id"])
                    self.save(status="completed" if result["checks_passed"] else "failed", result=result)
                elif job.status in {"failed", "superseded"}:
                    result = self.call("inspect_experiment", job_id=req["job_id"])
                    self.save(status=job.status, result=result)
        except (ValueError, KeyError, RuntimeError, OSError) as exc:
            study = self.ctx.research_system.store.get(self.ctx.study_id)
            if study.status == "running" and study.plan_version == req["plan_version"]:
                self.save(status="failed", error=str(exc))
        return self.summary()

    def advance_coding(self, req):
        if not req.get("task_id"):
            task = self.call("create_coding_task", text=req["instruction"], name=f"experiment-{req['id']}",
                             base_experiment=req["base_experiment"])
            self.save(task_id=task["id"])
            req = self.current
        runs = self.coding.tracker.list_runs(study_id=self.ctx.study_id, target_ids=[req["task_id"]])
        last = runs[-1] if runs else None
        if last is None or (last["status"] in {"interrupted", "cancelled"} and
                            last["coding_run_id"] not in req.get("resumed_runs", [])):
            # Resume the existing task directory. Bound retries for interrupted workers.
            resumed = req.get("resumed_runs", [])
            if last and len(resumed) >= 1:
                self.save(status="failed", error=last["error"] or "Coder was interrupted again")
                return
            result = self.call("implement_coding_task", task_id=req["task_id"], wait=False)
            self.save(coding_run_id=result["id"], resumed_runs=[last["coding_run_id"]] if last else [])
            return
        if last["status"] in {"queued", "running"}:
            return
        if last["status"] != "completed":
            self.save(status="failed", error=last["error"] or f"Coder {last['status']}")
            return
        submission_id = req.get("submission_id")
        if not submission_id:
            submission = self.call("prepare_coding_submission", task_id=req["task_id"], run=req["run"])
            submission_id = submission["id"]
            self.save(submission_id=submission_id)
        receipt = self.call("test_code_submission", submission_id=submission_id)
        test = {"passed": receipt.get("passed"), "tests_run": receipt.get("tests_run"),
                "output": str(receipt.get("output") or "")[-1800:]}
        self.save(status="review" if test["passed"] else "failed", test=test,
                  error="" if test["passed"] else "Frozen implementation did not pass its tests")

    def wait(self, timeout_seconds=1800):
        deadline = time.monotonic() + min(3600, max(1, timeout_seconds))
        system = self.ctx.research_system
        while True:
            snapshot = system.store.snapshot(self.ctx.study_id)
            if (snapshot["study"]["status"] != "running" or any(
                    c["status"] == "pending" for c in snapshot.get("commands", []))
                    or self.coding._budget_reached(self.ctx)):
                return {**self.summary(), "wake_reason": "interrupted"}
            result = self.advance()
            if result["status"] not in {"coding", "approved", "running"}:
                return result
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return {**result, "wake_reason": "timeout"}
            if result["status"] == "coding":
                self.coding.wait(task_ids=[self.current["task_id"]], timeout_seconds=min(remaining, 2),
                                 study_id=self.ctx.study_id, ctx=self.ctx)
            else:
                time.sleep(min(remaining, 1))
