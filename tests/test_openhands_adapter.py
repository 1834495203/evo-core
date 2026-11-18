"""Persistent coding workspaces and reviewed publication, without external model calls."""
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from evo_core.config import CoreConfig
from evo_core.harness_server import HarnessSession
from evo_core.modules import openhands, openhands_worker
from evo_core.system.domain import ExperimentSpec


def config(root):
    return CoreConfig(workspace=str(root / "ws"), run_dir=str(root / "meta"),
        api_key="test-api-key", base_url="https://example.test/v1", modules={"coding": {
            "factory": "evo_core.modules.openhands:coding_factory",
            "options": {"python_executable": sys.executable, "state_root": str(root / "oh"), "require_review": True}}})


def test_partial_workspace_and_conversation_survive_restart(tmp_path):
    cfg = config(tmp_path)
    first = HarnessSession(cfg, "Persistent coding")
    task = first.invoke("create_coding_task", {"text": "Write a package"}).data
    provider = first.ctx.module_registry.get("coding")
    root, tree, meta = provider.session(task["id"], Path(cfg.workspace))
    (tree / "partial.py").write_text("value = 42")
    first.close()
    second = HarnessSession(cfg, "Persistent coding")
    try:
        provider = second.ctx.module_registry.get("coding")
        next_root, next_tree, restored = provider.session(task["id"], Path(cfg.workspace))
        assert next_root == root and next_tree == tree
        assert restored["conversation_id"] == meta["conversation_id"]
        assert (next_tree / "partial.py").read_text() == "value = 42"
        assert not (Path(cfg.workspace) / "partial.py").exists()
    finally:
        second.close()


def test_scanned_files_are_frozen_without_overwriting_researcher_workspace(tmp_path):
    cfg = config(tmp_path)
    cfg = CoreConfig(
        workspace=cfg.workspace,
        run_dir=cfg.run_dir,
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        science_python=str(Path(sys.executable).parent),
        modules=cfg.modules,
    )
    session = HarnessSession(cfg, "Freeze actual files")
    try:
        task = session.invoke("create_coding_task", {"text": "Implement", "name": "freeze-demo"}).data
        assert task["id"] == "task-1"
        provider = session.ctx.module_registry.get("coding")
        _, tree, _ = provider.session("freeze-demo", Path(cfg.workspace))
        assert tree == Path(cfg.workspace) / "coder" / "freeze-demo"
        (tree / "run.py").write_text("import json\nfrom pathlib import Path\nPath('outputs').mkdir(exist_ok=True)\nPath('outputs/metrics.json').write_text(json.dumps({'v': 42}))\n")
        (tree / "helper.sh").write_text("echo 42\n")  # arbitrary non-whitelisted extension allowed!
        (tree / "test_run.py").write_text("def test_ok(): assert True\n")
        result = session.invoke("prepare_coding_submission", {"task_id": "freeze-demo", "name": "sub-freeze", "test_paths": ["test_run.py"], "run": {
            "purpose": "pilot", "entrypoint": "run.py", "protocol": "p", "data_version": "d"}})
        assert result.status == "completed", result.error
        submission = result.data
        assert submission["id"] == "sub-1"
        assert submission["details"]["approved"] is False
        assert set(submission["details"]["files"]) == {"run.py", "helper.sh", "test_run.py"}
        # Coder submission does NOT pollute Researcher's root/researcher workspace.
        assert not (Path(cfg.workspace) / "helper.sh").exists()
        with pytest.raises(ValueError, match="approval"):
            provider.authorize("sub-freeze", ExperimentSpec("pilot", str(tree), ("run.py", "helper.sh", "test_run.py"), "run.py", "p", "d"))
        assert session.invoke("test_code_submission", {"submission_id": "sub-freeze"}).data["passed"]
        # Modifying Researcher's space does not block Coder's submission or official execution.
        (Path(cfg.workspace) / "researcher" / "run.py").write_text("print('researcher draft')")
        session.invoke("review_code_submission", {"submission_id": "sub-freeze", "approved": True, "notes": "self checked"})
        exp = session.invoke("submit_experiment", {"purpose": "pilot", "entrypoint": "run.py", "protocol": "p", "data_version": "d", "code_submission": "sub-freeze", "name": "pilot-run"})
        assert exp.status == "completed", exp.error
        assert exp.data["metrics"] == {"v": 42}
    finally:
        session.close()


def test_failed_sdk_keeps_edits_and_sdk_calls_are_counted(tmp_path, monkeypatch):
    cfg = config(tmp_path); session = HarnessSession(cfg, "Observe external SDK")
    fail = True
    class Process:
        def __init__(self, *args, **kwargs):
            self.returncode = None
            process = self
            class Input(io.BytesIO):
                def close(self):
                    req = json.loads(self.getvalue())
                    (Path(req["workspace"]) / "partial.py").write_text("value = 42")
                    events = [{"kind": "model", "log": {"usage_summary": {
                        "prompt_tokens": 123, "completion_tokens": 7, "cache_read_tokens": 10}, "latency_sec": 0.1}},
                        {"kind": "error", "error": "simulated provider interruption"} if fail else
                        {"kind": "result", "status": "finished", "message": "Completed partial.py"}]
                    Path(req["events_path"]).write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")
                    process.returncode = 1 if fail else 0
                    super().close()
            self.stdin = Input()
        def poll(self):
            return self.returncode
    monkeypatch.setattr(openhands.subprocess, "Popen", Process)
    try:
        task = session.invoke("create_coding_task", {"text": "Implement"}).data
        failed = session.invoke("implement_coding_task", {"task_id": task["id"], "wait": True})
        assert failed.status == "failed" and "Partial edits retained" in failed.error.message
        provider = session.ctx.module_registry.get("coding")
        _, tree, meta = provider.session(task["id"], Path(cfg.workspace))
        assert (tree / "partial.py").exists()
        fail = False
        resumed = session.invoke("implement_coding_task", {"task_id": task["id"], "instruction": "Continue", "wait": True})
        assert resumed.status == "completed", resumed.error
        assert resumed.data["conversation_id"] == meta["conversation_id"]
        assert resumed.data["changed_files"] == ["partial.py"]
        assert session.kernel.llm.counts_snapshot()["subagent:coder"] == 2
        assert session.kernel.llm.usage_snapshot()["input_tokens"] == 246
        assert not session.ctx.research_system.queries.snapshot(session.ctx.study_id)["jobs"]
    finally:
        session.close()


@pytest.mark.parametrize("name", ["../outside.py", ".research_modules/approval.json", "outputs/metrics.json"])
def test_publication_rejects_non_source_paths(tmp_path, name):
    with pytest.raises(ValueError):
        openhands.source_path(tmp_path, name)


def test_worker_extract_final_message_handles_message_event_and_finish_action():
    # Round 2 ended with an agent MessageEvent (no FinishTool call)
    msg_event = SimpleNamespace(
        source="agent",
        llm_message=SimpleNamespace(content=[SimpleNamespace(text="Updated src/detectors.py; tests deferred.")]),
    )
    user_event = SimpleNamespace(
        source="user",
        llm_message=SimpleNamespace(content=[SimpleNamespace(text="Ignore user prompt")]),
    )
    assert openhands_worker.extract_final_message([user_event, msg_event]) == "Updated src/detectors.py; tests deferred."

    # FinishAction overrides earlier narration MessageEvent in the same turn
    finish_event = SimpleNamespace(
        tool_name="finish",
        action=SimpleNamespace(message="Completed split modules and unit tests."),
    )
    assert openhands_worker.extract_final_message([msg_event, finish_event]) == "Completed split modules and unit tests."

    # Error detail extraction surfaces MaxIterationsReached cleanly
    err_event = SimpleNamespace(code="MaxIterationsReached", detail="Agent reached maximum iterations limit (80).")
    assert openhands_worker.extract_error_detail([msg_event, err_event]) == (
        "MaxIterationsReached: Agent reached maximum iterations limit (80)."
    )


def test_openhands_request_passes_boundaries_and_condenser_options(tmp_path, monkeypatch):
    cfg = CoreConfig(
        workspace=str(tmp_path / "ws"),
        run_dir=str(tmp_path / "meta"),
        api_key="test-api-key",
        base_url="https://example.test/v1",
        modules={
            "coding": {
                "factory": "evo_core.modules.openhands:coding_factory",
                "options": {
                    "python_executable": sys.executable,
                    "state_root": str(tmp_path / "oh"),
                    "require_review": True,
                    "max_iterations": 80,
                    "condenser_max_size": 180,
                },
            }
        },
    )
    captured = {}

    class Process:
        def __init__(self, *args, **kwargs):
            self.returncode = None
            process = self

            class Input(io.BytesIO):
                def close(self):
                    req = json.loads(self.getvalue())
                    captured.update(req)
                    Path(req["events_path"]).write_text(
                        json.dumps({"kind": "result", "status": "finished", "message": "Done via MessageEvent"}),
                        encoding="utf-8",
                    )
                    process.returncode = 0
                    super().close()

            self.stdin = Input()

        def poll(self):
            return self.returncode

    monkeypatch.setattr(openhands.subprocess, "Popen", Process)
    session = HarnessSession(cfg, "Verify request options")
    try:
        task = session.invoke("create_coding_task", {"text": "Split module"}).data
        res = session.invoke("implement_coding_task", {"task_id": task["id"], "instruction": "Edit files", "wait": True})
        assert res.status == "completed", res.error
        assert res.data["output"] == "Done via MessageEvent"
        assert captured["max_iterations"] == 80
        assert captured["condenser_max_size"] == 180
        assert "You have terminal, file editor" in captured["prompt"]
        assert "do NOT register as official Harness" in captured["prompt"]
    finally:
        session.close()


def test_agents_md_excluded_and_divided_workspaces_isolate_researcher_and_coder(tmp_path):
    cfg = config(tmp_path)
    cfg = CoreConfig(
        workspace=cfg.workspace,
        run_dir=cfg.run_dir,
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        science_python=str(Path(sys.executable).parent),
        modules=cfg.modules,
    )
    session = HarnessSession(cfg, "Divided workspaces & naming")
    try:
        ws = Path(cfg.workspace)
        (ws / "AGENTS.md").write_text("workspace agents guide v1", encoding="utf-8")
        provider = session.ctx.module_registry.get("coding")

        t1 = session.invoke("create_coding_task", {"text": "Task 1", "name": "task-one"}).data
        _, tree1, _ = provider.session("task-one", ws)
        (tree1 / "run.py").write_text("import json\nfrom pathlib import Path\nPath('outputs').mkdir(exist_ok=True)\nPath('outputs/metrics.json').write_text(json.dumps({'x': 1}))\n", encoding="utf-8")
        (tree1 / "AGENTS.md").write_text("stale coder copy", encoding="utf-8")
        (ws / "AGENTS.md").write_text("workspace agents guide v2", encoding="utf-8")

        sub1 = provider.prepare(
            "task-one",
            {"purpose": "t1", "entrypoint": "run.py", "protocol": "p", "data_version": "d"},
            name="sub-one",
            ctx=session.ctx,
        )
        assert "AGENTS.md" not in sub1["details"]["files"]
        assert (ws / "AGENTS.md").read_text(encoding="utf-8") == "workspace agents guide v2"

        # Named short references work across notes, documents, and submissions.
        doc = session.invoke("record_research_document", {"kind": "question", "text": "Ref question", "name": "q-1"}).data
        assert doc["name"] == "q-1"
        assert session.invoke("read_research_document", {"record_id": "q-1"}).data["content"] == "Ref question"
        note = session.invoke("write_long_term_note", {"kind": "hypothesis", "text": "H1", "name": "hyp-one"}).data
        assert session.invoke("read_long_term_note", {"record_id": "hyp-one"}).data["text"] == "H1"
    finally:
        session.close()


def test_single_coder_fifo_queue_and_cancel_and_status_projection(tmp_path, monkeypatch):
    import threading
    import time

    cfg = config(tmp_path)
    session = HarnessSession(cfg, "Queue FIFO test")
    order = []
    overlap = []
    active_lock = threading.Lock()
    active_count = 0
    first_started = threading.Event()
    release_first = threading.Event()

    class Process:
        def __init__(self, command, **kwargs):
            self.returncode = None
            process = self

            class Input(io.BytesIO):
                def close(self):
                    nonlocal active_count
                    req = json.loads(self.getvalue().decode("utf-8"))
                    prompt_txt = req["prompt"]
                    label = "T1" if "Task-1" in prompt_txt else ("T2" if "Task-2" in prompt_txt else "T3")
                    with active_lock:
                        active_count += 1
                        if active_count > 1:
                            overlap.append(label)
                        order.append(("start", label))
                    if label == "T1":
                        first_started.set()
                        release_first.wait(timeout=5.0)
                    else:
                        time.sleep(0.05)
                    Path(req["events_path"]).write_text(
                        json.dumps({"kind": "result", "status": "finished", "message": f"Output for {label}"}) + "\n",
                        encoding="utf-8",
                    )
                    with active_lock:
                        active_count -= 1
                        order.append(("end", label))
                    process.returncode = 0
                    super().close()

            self.stdin = Input()

        def poll(self):
            return self.returncode

    monkeypatch.setattr(openhands.subprocess, "Popen", Process)
    try:
        t1 = session.invoke("create_coding_task", {"text": "Task-1"}).data
        t2 = session.invoke("create_coding_task", {"text": "Task-2"}).data
        t3 = session.invoke("create_coding_task", {"text": "Task-3"}).data

        r1 = session.invoke("implement_coding_task", {"task_id": t1["id"], "instruction": "Run 1"})
        assert r1.status == "completed", r1.error
        assert r1.data["details"]["status"] == "queued"
        assert first_started.wait(timeout=3.0)

        r2 = session.invoke("implement_coding_task", {"task_id": t2["id"], "instruction": "Run 2"})
        r3 = session.invoke("implement_coding_task", {"task_id": t3["id"], "instruction": "Run 3"})
        assert r2.data["details"]["status"] == "queued"
        assert r3.data["details"]["status"] == "queued"

        cancelled = session.invoke("cancel_coding_task", {"task_id": t3["id"]}).data
        assert cancelled["status"] == "cancelled"

        status_mid = session.invoke("get_research_status", {}).data
        assert len(status_mid["coding_tasks"]) == 3
        snap = json.loads((Path(cfg.run_dir) / "live_snapshot.json").read_text(encoding="utf-8"))
        assert len(snap["coding_tasks"]) == 3

        release_first.set()
        polled = session.invoke("poll_coding_tasks", {"wait_seconds": 5}).data
        while any(item["status"] in ("queued", "running") for item in polled["coding_tasks"]):
            polled = session.invoke("poll_coding_tasks", {"wait_seconds": 5}).data

        assert not overlap
        assert order == [("start", "T1"), ("end", "T1"), ("start", "T2"), ("end", "T2")]
        by_task = {item["task_id"]: item for item in polled["coding_tasks"]}
        assert by_task[t1["id"]]["status"] == "completed"
        assert by_task[t1["id"]]["output"] == "Output for T1"
        assert by_task[t2["id"]]["status"] == "completed"
        assert by_task[t2["id"]]["output"] == "Output for T2"
        assert by_task[t3["id"]]["status"] == "cancelled"
    finally:
        release_first.set()
        session.close()


def test_create_coding_task_from_base_experiment_and_inspect_experiment(tmp_path):
    cfg = config(tmp_path)
    cfg = CoreConfig(
        workspace=cfg.workspace,
        run_dir=cfg.run_dir,
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        science_python=str(Path(sys.executable).parent),
        modules=cfg.modules,
    )
    session = HarnessSession(cfg, "Experiment lineage & inspection")
    try:
        ws = Path(cfg.workspace)
        run_code = (
            "import json\nfrom pathlib import Path\n"
            "Path('outputs').mkdir(exist_ok=True)\n"
            "Path('outputs/metrics.json').write_text(json.dumps({'score': 10}))\n"
            "print('FROZEN_RUN_OK')\n"
        )
        t0 = session.invoke("create_coding_task", {"text": "v1 experiment"}).data
        provider = session.ctx.module_registry.get("coding")
        _, tree0, _ = provider.session(t0["id"], ws)
        (tree0 / "run.py").write_text(run_code, encoding="utf-8")
        (tree0 / "test_run.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
        sub = session.invoke(
            "prepare_coding_submission",
            {
                "task_id": t0["id"],
                "run": {"purpose": "baseline", "entrypoint": "run.py", "protocol": "p1", "data_version": "d1"},
                "test_paths": ["test_run.py"],
            },
        ).data
        assert session.invoke("test_code_submission", {"submission_id": sub["id"]}).data["passed"]
        session.invoke("review_code_submission", {"submission_id": sub["id"], "approved": True, "notes": "ok"})
        exp1 = session.invoke(
            "submit_experiment",
            {"purpose": "baseline", "entrypoint": "run.py", "protocol": "p1", "data_version": "d1",
             "code_submission_id": sub["id"], "name": "baseline_v1"},
        ).data
        assert exp1["status"] == "succeeded"
        assert exp1["code_submission_id"] == sub["id"]
        session.invoke("annotate_experiment", {"job_id": exp1["job_id"], "note": "Keep this seed"}).data

        # Mutate live workspace after exp1 so workspace no longer matches exp1's frozen code.
        (ws / "run.py").write_text("print('DIVERGED_999')\n", encoding="utf-8")

        inspected_res = session.invoke("inspect_experiment", {"job_id": "baseline_v1"})
        assert inspected_res.status == "completed", inspected_res.error
        inspected = inspected_res.data
        assert inspected["code_submission_id"] == sub["id"]
        assert inspected["metrics"] == {"score": 10}
        assert "FROZEN_RUN_OK" in inspected["stdout_tail"]
        assert any("Keep this seed" in n["text"] for n in inspected["notes"])

        frozen_src = session.invoke("inspect_experiment", {"job_id": exp1["job_id"], "file_path": "run.py"}).data
        assert "FROZEN_RUN_OK" in frozen_src["content"]
        assert "DIVERGED_999" not in frozen_src["content"]

        # Create a new coding task seeded from exp1; Coder receives exp1's frozen run.py + .base_experiment/!
        child_task = session.invoke(
            "create_coding_task",
            {"text": "Iterate from baseline_v1", "base_experiment": "baseline_v1"},
        ).data
        assert child_task["details"]["base_experiment"] == exp1["job_id"]
        _, child_tree, _ = provider.session(child_task["id"], ws)
        assert "FROZEN_RUN_OK" in (child_tree / "run.py").read_text(encoding="utf-8")
        assert json.loads((child_tree / ".base_experiment/metrics.json").read_text(encoding="utf-8")) == {"score": 10}
    finally:
        session.close()


def test_live_step_plan_wait_tool_and_unrestricted_workspace_inspection(tmp_path, monkeypatch):
    import threading
    import time
    from evo_core.application.services import prompt_sections

    cfg = config(tmp_path)
    session = HarnessSession(cfg, "Live steps, wait tool & unrestricted inspection")
    plan_emitted = threading.Event()
    finish_task = threading.Event()
    captured_prompt = {}

    class Process:
        def __init__(self, command, **kwargs):
            self.returncode = None
            process = self

            class Input(io.BytesIO):
                def close(self):
                    req = json.loads(self.getvalue().decode("utf-8"))
                    captured_prompt["text"] = req["prompt"]
                    tree = Path(req["workspace"])
                    (tree / ".refs").mkdir(parents=True, exist_ok=True)
                    (tree / ".refs/cache.npy").write_bytes(b"\x93NUMPY\xff\x00test")
                    (tree / "trace.log").write_bytes(b"step 1 ok\n")
                    events_file = Path(req["events_path"])
                    process._events_file = events_file
                    events_file.write_text(
                        json.dumps({
                            "kind": "event",
                            "event": {
                                "kind": "ActionEvent",
                                "tool_name": "task_tracker",
                                "action": {
                                    "command": "plan",
                                    "task_list": [
                                        {"title": "Fetch dataset", "status": "done"},
                                        {"title": "Benchmark index", "status": "in_progress"},
                                    ],
                                },
                            },
                        }) + "\n" + json.dumps({
                            "kind": "event",
                            "event": {
                                "kind": "ActionEvent",
                                "tool_name": "terminal",
                                "action": {"command": "python bench.py"},
                            },
                        }) + "\n",
                        encoding="utf-8",
                    )
                    plan_emitted.set()
                    super().close()

            self.stdin = Input()

        def poll(self):
            if self.returncode is None and finish_task.is_set():
                with self._events_file.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({
                        "kind": "result",
                        "status": "finished",
                        "message": "Completed plan and benchmark.",
                    }) + "\n")
                self.returncode = 0
            return self.returncode

    monkeypatch.setattr(openhands.subprocess, "Popen", Process)
    try:
        researcher_prompts = "\n".join(prompt_sections(session.ctx.module_registry))
        assert "Coder cannot" not in researcher_prompts
        assert "No installation or network access" not in researcher_prompts

        task = session.invoke("create_coding_task", {"text": "Fetch data and run benchmark"}).data
        session.invoke("implement_coding_task", {"task_id": task["id"]})
        assert plan_emitted.wait(timeout=3.0)

        # Give collect() a brief moment to ingest events_path while worker is still running.
        steps_seen = []
        for _ in range(30):
            polled = session.invoke("poll_coding_tasks", {"task_ids": [task["id"]], "wait_seconds": 0}).data
            row = polled["coding_tasks"][0]
            if row["steps"]:
                steps_seen = row["steps"]
                break
            time.sleep(0.05)

        assert steps_seen == [
            {"title": "Fetch dataset", "status": "done"},
            {"title": "Benchmark index", "status": "in_progress"},
        ]
        assert row["current_step"] == "Benchmark index"
        assert any(a["tool"] == "terminal" for a in row["recent_actions"])

        # inspect_coding_workspace must list all extensions and dot-dirs like .refs/ without restriction.
        ws_view = session.invoke("inspect_coding_workspace", {"task_id": task["id"]}).data
        assert ".refs/cache.npy" in ws_view["files"]
        assert "trace.log" in ws_view["files"]
        log_view = session.invoke("inspect_coding_workspace", {"task_id": task["id"], "file_path": "trace.log"}).data
        assert log_view["content"] == "step 1 ok\n"
        bin_view = session.invoke("inspect_coding_workspace", {"task_id": task["id"], "file_path": ".refs/cache.npy"}).data
        assert bin_view["binary"] is True
        assert bin_view["size"] > 0

        # wait_for_coding_tasks wakes immediately when the running task finishes.
        timer = threading.Timer(0.15, finish_task.set)
        timer.start()
        waited = session.invoke("wait_for_coding_tasks", {"task_ids": [task["id"]], "timeout_seconds": 10, "wake_on": "any"}).data
        assert waited["timed_out"] is False
        assert waited["interrupted"] is False
        assert len(waited["completed_during_wait"]) == 1
        assert waited["completed_during_wait"][0]["output"] == "Completed plan and benchmark."
        assert "TaskTrackerTool" in captured_prompt["text"]
    finally:
        finish_task.set()
        session.close()
