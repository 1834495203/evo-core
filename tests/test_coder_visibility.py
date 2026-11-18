"""Researcher visibility of live Coder facts, without a paid model call."""
import io
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import threading
import time

import pytest

from evo_core.application.coding import coding_service
from evo_core.application.coding_activity import CodingActivityLog
from evo_core.config import CoreConfig
from evo_core.harness_server import HarnessSession
from evo_core.modules import openhands
from evo_core.modules.coding_observer import WorkspaceObserver, sdk_activity
from evo_core.modules.openhands_worker import stream_terminal


def config(root):
    return CoreConfig(workspace=str(root / "ws"), run_dir=str(root / "meta"),
        api_key="test-key", base_url="https://example.test/v1", modules={"coding": {
            "factory": "evo_core.modules.openhands:coding_factory",
            "options": {"python_executable": sys.executable, "state_root": str(root / "oh")}}})


def test_full_event_paging_survives_restart_and_respects_study(tmp_path):
    path = tmp_path / "activity.sqlite3"
    log = CodingActivityLog(path)
    text = "query file ready\n" + "x" * 25000 + "\n516000000 bytes verified"
    item = {"kind": "event", "event": {"kind": "ObservationEvent", "tool_name": "terminal",
        "observation": {"exit_code": 0, "content": [{"type": "text", "text": text}]},
        "reasoning_content": "PRIVATE", "llm_message": {"thinking_blocks": ["PRIVATE"]}}}
    event = sdk_activity(item, "sdk:1")
    inserted = log.append("run-1", "task-1", "sift", "study-1", [event])
    event_id = inserted[0]["event_id"]
    assert text[-22:] in inserted[0]["output"]
    assert log.append("run-1", "task-1", "sift", "study-1", [event]) == []
    log.append("run-2", "task-2", "other", "study-2", [event])

    restored = CodingActivityLog(path)
    page = restored.page(study_id="study-1", after_cursor=0, limit=1)
    assert len(page["events"]) == 1 and not page["has_more"]
    assert restored.page(study_id="study-1", after_cursor=page["next_cursor"])["events"] == []
    with pytest.raises(ValueError, match="this study"):
        restored.detail(event_id, study_id="study-2")
    content, offset = "", 0
    while True:
        part = restored.detail(event_id, study_id="study-1", offset=offset, max_chars=513)
        content += part["content"]
        offset = part["next_offset"]
        if offset is None:
            break
    assert json.loads(content)["observation"]["content"][0]["text"] == text
    assert "PRIVATE" not in content


def test_workspace_observer_sees_hidden_binary_growth_without_reading_it(tmp_path, monkeypatch):
    hidden = tmp_path / ".refs/raw"
    hidden.mkdir(parents=True)
    file = hidden / "sift_base.fvecs"
    file.write_bytes(b"x" * 64)
    observer = WorkspaceObserver(tmp_path)
    file.write_bytes(b"x" * 4096)
    monkeypatch.setattr(Path, "read_bytes", lambda self: pytest.fail("Metadata sampling must not read data files"))
    event = observer.sample("attempt")
    change = event["details"]["file_changes"][0]
    assert change["path"] == ".refs/raw/sift_base.fvecs"
    assert change["previous_size_bytes"] == 64 and change["size_bytes"] == 4096
    assert change["bytes_per_second"] > 0
    file.unlink()
    assert observer.sample("attempt")["details"]["file_changes"][0]["change"] == "deleted"


def test_terminal_output_arrives_while_command_is_still_running():
    terminal = SimpleNamespace(read_screen=lambda: screen[0])
    delegate = SimpleNamespace(_session=SimpleNamespace(terminal=terminal))
    screen, records, output_seen = ["prompt> "], [], threading.Event()

    def emit(kind, **data):
        records.append({"kind": kind, **data})
        output_seen.set()

    with stream_terminal(delegate, "python download.py", emit, interval=0.01):
        screen[0] += "downloaded 516000000 bytes\n"
        assert output_seen.wait(2), "Output must be visible before the terminal tool returns"
    assert records[0]["kind"] == "terminal_output"
    assert records[0]["text"] == "downloaded 516000000 bytes\n"


@pytest.mark.parametrize("native", [False, True])
def test_researcher_reads_results_growth_and_errors_before_task_finishes(tmp_path, monkeypatch, native):
    cfg = config(tmp_path)
    if native:
        cfg.modules["coding"].update(contract="native", factory="evo_core.modules.native:openhands_factory")
    session = HarnessSession(cfg, "Observe live Coder")
    ready, finished = threading.Event(), threading.Event()
    captured = {}

    class Process:
        def __init__(self, *args, **kwargs):
            self.returncode = None
            process = self

            class Input(io.BytesIO):
                def close(self):
                    req = json.loads(self.getvalue())
                    captured.update(req)
                    tree = Path(req["workspace"])
                    (tree / ".refs/raw").mkdir(parents=True)
                    (tree / ".refs/raw/sift_base.fvecs").write_bytes(b"x" * 64)
                    action = {"kind": "event", "event": {"kind": "ActionEvent", "tool_name": "terminal",
                              "action": {"command": "cd '" + "long/" * 70 + "'; python acquire_sift.py"}}}
                    plan = {"kind": "event", "event": {"kind": "ActionEvent", "tool_name": "task_tracker",
                            "action": {"task_list": [{"title": "Network probe", "status": "in_progress"}]}}}
                    Path(req["events_path"]).write_text(json.dumps(plan) + "\n" + json.dumps(action) + "\n", encoding="utf-8")
                    ready.set()
                    super().close()

            self.stdin = Input()

        def poll(self):
            if self.returncode is None and finished.is_set():
                append({"kind": "result", "status": "finished", "message": "finished"})
                self.returncode = 0
            return self.returncode

    def append(item):
        with Path(captured["events_path"]).open("a", encoding="utf-8") as file:
            file.write(json.dumps(item) + "\n")

    def invoke(name, args):
        result = session.invoke(name, args)
        assert result.status == "completed", result.error
        return result.data

    monkeypatch.setattr(openhands.subprocess, "Popen", Process)
    try:
        task = invoke("create_coding_task", {"text": "Fetch SIFT", "name": "sift"})
        invoke("implement_coding_task", {"task_id": task["id"], "wait": False})
        assert ready.wait(3)
        first = invoke("wait_for_coding_tasks", {"task_ids": ["sift"], "wake_on": "activity",
            "after_cursor": 0, "min_progress_seconds": 0, "timeout_seconds": 5})
        assert first["wake_reason"] == "activity" and first["coding_tasks"][0]["status"] == "running"
        page = invoke("read_coding_events", {"task_ids": ["sift"]})
        actions = [e for e in page["events"] if e.get("tool") == "terminal"]
        assert "python acquire_sift.py" in actions[0]["command"]
        full = invoke("read_coding_event", {"event_id": actions[0]["event_id"]})
        assert json.loads(full["content"])["action"]["command"].endswith("python acquire_sift.py")

        text = "base ready\n" + "x" * 18000 + "\nquery ready"
        append({"kind": "event", "event": {"kind": "ObservationEvent", "tool_name": "terminal",
               "observation": {"exit_code": 0, "content": [{"type": "text", "text": text}]}}})
        result = invoke("wait_for_coding_tasks", {"task_ids": ["sift"], "wake_on": "progress",
            "after_cursor": first["activity_cursor"], "min_progress_seconds": 0, "timeout_seconds": 5})
        row = result["coding_tasks"][0]
        assert row["status"] == "running" and row["current_step"] == "Network probe"
        assert row["last_tool_result"]["type"] == "tool_result"
        assert "query ready" in row["last_tool_result"]["output"]
        assert row["last_progress_at"]

        data = Path(captured["workspace"]) / ".refs/raw/sift_base.fvecs"
        data.write_bytes(b"x" * 4096)
        grown = invoke("wait_for_coding_tasks", {"task_ids": ["sift"], "wake_on": "progress",
            "after_cursor": result["activity_cursor"], "min_progress_seconds": 0, "timeout_seconds": 8})
        changes = [c for e in grown["activity"]["events"] for c in e.get("file_changes", [])]
        assert any(c["size_bytes"] == 4096 for c in changes)
        assert grown["coding_tasks"][0]["status"] == "running"
        assert grown["coding_tasks"][0]["workspace_files"][0]["size_bytes"] == 4096
        service = coding_service(session.ctx.module_registry, session.ctx.workspace)
        snapshot = service.activity_snapshot(session.ctx.study_id)
        assert snapshot["tasks"][0]["largest_observed_files"][0]["size_bytes"] == 4096
        assert service.activity_snapshot(session.ctx.study_id, snapshot["latest_cursor"]) is None
        harness = next(plugin for plugin in session.kernel.plugins if plugin.name == "harness")
        session.ctx.state.pending_notices.clear()
        harness.before_model_call(session.ctx.state, [], session.ctx)
        notices = "\n".join(session.ctx.state.pending_notices)
        assert "[Observed Coder activity" in notices
        assert '"size_bytes": 4096' in notices
        session.ctx.state.pending_notices.clear()
        harness.before_model_call(session.ctx.state, [], session.ctx)
        assert not any("[Observed Coder activity" in notice for notice in session.ctx.state.pending_notices)

        append({"kind": "event", "event": {"kind": "ObservationEvent", "tool_name": "terminal",
               "observation": {"exit_code": 1, "content": [{"type": "text", "text": "download failed"}]}}})
        failed = invoke("wait_for_coding_tasks", {"task_ids": ["sift"], "wake_on": "progress",
            "after_cursor": grown["activity_cursor"], "min_progress_seconds": 60, "timeout_seconds": 5})
        assert failed["wake_reason"] == "error" and failed["waited_seconds"] < 4
        assert "download failed" in failed["coding_tasks"][0]["last_tool_result"]["output"]
        assert invoke("read_coding_events", {"after_cursor": 0, "limit": 1})["has_more"]
        finished.set()
        done = invoke("wait_for_coding_tasks", {"task_ids": ["sift"], "wake_on": "all", "timeout_seconds": 5})
        assert done["completed_during_wait"][0]["output"] == "finished"
    finally:
        finished.set()
        session.close()


@pytest.mark.parametrize("limit", ["calls", "time"])
def test_long_wait_checks_budget_without_another_researcher_model_call(tmp_path, monkeypatch, limit):
    cfg = config(tmp_path)
    session = HarnessSession(cfg, "Live wait budget")
    try:
        service = coding_service(session.ctx.module_registry, session.ctx.workspace)
        service.tracker.create_run("run-1", "task-1", study_id=session.ctx.study_id, task_name="budget")
        service.tracker.mark_running("run-1")
        if limit == "calls":
            session.ctx.config.plugins.budget.max_calls = 2
            monkeypatch.setattr(session.ctx.llm_client, "counts_snapshot", lambda: {"main": 0, "coder": 2})
        else:
            session.ctx.config.plugins.budget.max_wall_seconds = 1
            session.ctx.state.started_at = time.time() - 5
        result = session.invoke("wait_for_coding_tasks", {"task_ids": ["budget"], "wake_on": "all", "timeout_seconds": 60})
        assert result.status == "completed", result.error
        assert result.data["interrupted"] and result.data["waited_seconds"] < 1
        assert session.ctx.state.metadata["budget_stop_requested"]
        assert session.ctx.host.cancellation.requested()
    finally:
        session.close()
