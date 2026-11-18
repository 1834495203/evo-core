"""Exercise real SDK terminal streaming + durable activity without model/API calls.

Run using .module_envs/openhands/Scripts/python.exe (or its Unix equivalent).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shlex
import sys
import threading
import time
from types import SimpleNamespace
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evo_core.application.coding_activity import CodingActivityLog
from evo_core.modules.coding_observer import WorkspaceObserver, sdk_activity
from evo_core.modules.openhands_worker import observed_terminal_tool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True)
    args = parser.parse_args()
    root = Path(args.run_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    store = CodingActivityLog(root / "activity.sqlite3")
    observer = WorkspaceObserver(root / "workspace")
    workspace = root / "workspace"
    workspace.mkdir(exist_ok=True)
    attempt = uuid4().hex
    counter, lock = [0], threading.Lock()
    streamed_before_finish = threading.Event()

    def append(item):
        with lock:
            counter[0] += 1
            event = sdk_activity(item, f"{attempt}:{counter[0]}")
            if event:
                store.append(attempt, "task-visibility", "sdk-terminal", "study-visibility", [event])

    def emit(kind, **data):
        append({"kind": kind, **data})
        if kind == "terminal_output" and "visibility-live-start" in data.get("text", ""):
            streamed_before_finish.set()

    from openhands.sdk import Tool
    from openhands.sdk.tool import ToolExecutor, register_tool
    from openhands.sdk.tool.registry import resolve_tool
    from openhands.tools.terminal import TerminalTool
    from openhands.tools.terminal.definition import TerminalAction

    register_tool(TerminalTool.name, observed_terminal_tool(TerminalTool, ToolExecutor, emit))
    state = SimpleNamespace(workspace=SimpleNamespace(working_dir=str(workspace)),
                            env_observation_persistence_dir=str(root / "observations"))
    tool = resolve_tool(Tool(name=TerminalTool.name), state)[0]
    assert tool.name == TerminalTool.name, "Persisted terminal tool names must remain unchanged"
    program = ("from pathlib import Path; import time; p=Path('.refs/visibility.bin'); "
               "p.parent.mkdir(exist_ok=True); print('visibility-live-start',flush=True); "
               "p.write_bytes(b'x'*64); time.sleep(2); p.write_bytes(b'x'*4096); "
               "print('visibility-file-grown',flush=True); time.sleep(2); "
               "print('visibility-live-finish',flush=True)")
    command = (f'& "{sys.executable}" -u -c "{program}"' if os.name == "nt"
               else shlex.join([sys.executable, "-u", "-c", program]))
    action = TerminalAction(command=command, timeout=20)
    append({"kind": "event", "event": {"kind": "ActionEvent", "tool_name": tool.name,
            "action": action.model_dump(mode="json")}})
    output_live, growth_live = False, False
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(tool.executor, action)
            while not future.done():
                output_live |= streamed_before_finish.is_set()
                change = observer.sample(attempt)
                if change:
                    store.append(attempt, "task-visibility", "sdk-terminal", "study-visibility", [change])
                    growth_live |= any(c.get("size_bytes") == 4096 for c in change["details"]["file_changes"])
                time.sleep(0.05)
            result = future.result()
        append({"kind": "event", "event": {"kind": "ObservationEvent", "tool_name": tool.name,
                "observation": result.model_dump(mode="json")}})
        text = "\n".join(getattr(c, "text", "") for c in result.content)
        assert result.exit_code == 0, text
        assert "visibility-live-finish" in text, text
        assert output_live, "No terminal output reached the observer before command completion"
        assert growth_live, "File growth was not observed before command completion"
        assert not result.is_error
        report = {"passed": True, "model_calls": 0, "terminal_tool": tool.name,
                  "output_visible_before_tool_return": output_live,
                  "file_growth_visible_before_tool_return": growth_live,
                  "exit_code": result.exit_code,
                  "activity_cursor": store.latest(study_id="study-visibility")}
    finally:
        tool.executor.close()
    report["terminal_closed"] = True
    (root / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
