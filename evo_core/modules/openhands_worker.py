"""Isolated dependency worker using the real OpenHands SDK agent loop."""
import json
import os
from pathlib import Path
import sys
import subprocess
import threading
import uuid
from contextlib import contextmanager


@contextmanager
def stream_terminal(delegate, command, emit, interval=1.0):
    """Sample non-destructive SDK terminal screens while a tool call blocks."""
    stopped = threading.Event()
    previous = {}

    def sample(initial=False):
        sessions = [getattr(delegate, "_session", None)]
        pool_lock = getattr(delegate, "_sessions_lock", None)
        if pool_lock is not None:
            with pool_lock:
                sessions.extend(list(getattr(delegate, "_sessions", {}).values()))
        for session in sessions:
            terminal = getattr(session, "terminal", None)
            if terminal is None:
                continue
            try:
                screen = terminal.read_screen()
            except Exception:
                # Full tool observations remain available if screen streaming is unsupported.
                continue
            if not isinstance(screen, str):
                continue
            old = previous.get(id(terminal), "")
            previous[id(terminal)] = screen
            if initial or screen == old:
                continue
            reset = not screen.startswith(old)
            delta = screen if reset else screen[len(old):]
            for offset in range(0, len(delta), 16000):
                emit("terminal_output", command=command, text=delta[offset:offset + 16000],
                     screen_reset=reset and offset == 0)

    sample(initial=True)

    def watch():
        while not stopped.wait(interval):
            sample()

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        yield
    finally:
        stopped.set()
        watcher.join(timeout=2)
        sample()


def observed_terminal_tool(terminal_tool, executor_type, emit):
    """Wrap the pinned SDK tool while preserving its name and execution contract."""
    class ObservedTerminalExecutor(executor_type):
        def __init__(self, delegate):
            self.delegate = delegate

        def __call__(self, action, conversation=None):
            with stream_terminal(self.delegate, action.command, emit):
                return self.delegate(action, conversation)

        def __getattr__(self, name):
            return getattr(self.delegate, name)

        def close(self):
            # The Windows SDK closes stdout before terminating PowerShell. Its
            # reader can still own that pipe lock, so stop our shell first.
            session = getattr(self.delegate, "_session", None)
            terminal = getattr(session, "terminal", None)
            process = getattr(terminal, "process", None)
            if os.name == "nt" and process is not None and process.poll() is None:
                stop_children = getattr(terminal, "_terminate_child_processes", None)
                if stop_children:
                    stop_children()
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            self.delegate.close()

        def interrupt(self):
            return self.delegate.interrupt()

    class ObservedTerminalTool(terminal_tool):
        @classmethod
        def create(cls, conv_state, **params):
            return [tool.set_executor(ObservedTerminalExecutor(tool.executor))
                    for tool in terminal_tool.create(conv_state, **params)]

    return ObservedTerminalTool


def _message_text(llm_message) -> str:
    """Extract plain text from an OpenHands Message or dict-like message object."""
    if llm_message is None:
        return ""
    content = llm_message.get("content") if isinstance(llm_message, dict) else getattr(llm_message, "content", None)
    if isinstance(content, str):
        return content.strip()
    if not content:
        return ""
    parts: list[str] = []
    for item in content:
        text = item.get("text") if isinstance(item, dict) else getattr(item, "text", None)
        if isinstance(text, str) and text.strip():
            parts.append(text.strip())
    return "\n".join(parts).strip()


def extract_final_message(events) -> str:
    """Return the final summary from either FinishTool or a final agent MessageEvent."""
    last_finish = ""
    last_agent_msg = ""
    for event in events:
        tool_name = event.get("tool_name") if isinstance(event, dict) else getattr(event, "tool_name", "")
        if tool_name == "finish":
            action = event.get("action") if isinstance(event, dict) else getattr(event, "action", None)
            msg = action.get("message", "") if isinstance(action, dict) else getattr(action, "message", "")
            if isinstance(msg, str) and msg.strip():
                last_finish = msg.strip()
            continue
        source = event.get("source") if isinstance(event, dict) else getattr(event, "source", None)
        if source == "agent":
            llm_msg = event.get("llm_message") if isinstance(event, dict) else getattr(event, "llm_message", None)
            text = _message_text(llm_msg)
            if text:
                last_agent_msg = text
    return last_finish or last_agent_msg


def extract_error_detail(events) -> str:
    """Return the last ConversationErrorEvent detail emitted in the current turn."""
    detail = ""
    for event in events:
        code = event.get("code") if isinstance(event, dict) else getattr(event, "code", None)
        msg = event.get("detail") if isinstance(event, dict) else getattr(event, "detail", None)
        if code and isinstance(msg, str) and msg.strip():
            detail = f"{code}: {msg.strip()}"
    return detail

# The adapter filename is openhands.py; direct script execution must not shadow
# the external openhands namespace package with its own sibling.
sys.path[:] = [p for p in sys.path if Path(p).resolve() != Path(__file__).resolve().parent]
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("OPENHANDS_SUPPRESS_BANNER", "1")


def main():
    request = json.loads(sys.stdin.read())
    sci_dir = request.get("science_python")
    if sci_dir and Path(sci_dir).is_dir():
        os.environ["PATH"] = str(sci_dir) + os.pathsep + os.environ.get("PATH", "")
        os.environ["VIRTUAL_ENV"] = str(Path(sci_dir).parent)

    from openhands.sdk import Agent, Conversation, LLM, Tool
    from openhands.sdk.context.condenser import LLMSummarizingCondenser
    from openhands.sdk.tool import ToolExecutor, register_tool
    from openhands.tools.file_editor import FileEditorTool
    from openhands.tools.file_editor.definition import FileEditorObservation
    from openhands.tools.glob import GlobTool
    from openhands.tools.grep import GrepTool
    from openhands.tools.task_tracker import TaskTrackerTool
    from openhands.tools.terminal import TerminalTool

    root = Path(request["workspace"]).resolve()
    read_only_dirs = [Path(d).resolve() for d in (request.get("read_only_dirs") or ()) if str(d).strip()]
    events_path = Path(request["events_path"])
    lock = threading.Lock()
    def emit(kind, **data):
        # Credentials are only received on stdin; never emit the request/config.
        line = json.dumps({"kind": kind, **data}, ensure_ascii=False, default=str)
        line = line.replace(request["llm"]["api_key"], "[REDACTED]")
        with lock, events_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    class ScopedExecutor(ToolExecutor):
        def __init__(self, delegate):
            self.delegate = delegate
        def __call__(self, action, conversation=None):
            target = Path(action.path).resolve()
            if target.is_symlink():
                return FileEditorObservation.from_text(text="Symlink path access is denied.",
                    command=action.command, path=action.path, is_error=True)
            in_writable = target.is_relative_to(root)
            in_readonly = any(target.is_relative_to(d) for d in read_only_dirs)
            if action.command == "view":
                if not (in_writable or in_readonly):
                    return FileEditorObservation.from_text(text="Path outside coding and researcher workspaces is denied.",
                        command=action.command, path=action.path, is_error=True)
            elif not in_writable:
                return FileEditorObservation.from_text(
                    text="Write denied: Coder can only edit inside its own coding workspace (researcher/ is read-only).",
                    command=action.command, path=action.path, is_error=True)
            if action.command == "create":
                # The SDK editor writes files but expects the parent directory to
                # exist. This bridge supplies that filesystem operation without
                # granting the coding agent a general execution tool.
                try:
                    target.parent.mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    return FileEditorObservation.from_text(text=str(exc), command=action.command,
                        path=str(target), is_error=True)
            return self.delegate(action.model_copy(update={"path": str(target)}), conversation)

    class EvoFileEditorTool(FileEditorTool):
        @classmethod
        def create(cls, conv_state):
            tools = super().create(conv_state)
            return [tool.set_executor(ScopedExecutor(tool.executor)) for tool in tools]

    register_tool(EvoFileEditorTool.name, EvoFileEditorTool)

    register_tool(TerminalTool.name, observed_terminal_tool(TerminalTool, ToolExecutor, emit))
    llm = LLM(**request["llm"], log_completions=True,
              log_completions_folder=str(events_path.parent / "completion_logs"))
    condenser_llm = llm.model_copy(update={"usage_id": "coder_context"})
    condenser_max_size = max(20, int(request.get("condenser_max_size") or 180))
    condenser_keep_first = min(int(request.get("condenser_keep_first") or 2), max(0, condenser_max_size // 2 - 2))
    agent = Agent(llm=llm,
        tools=[
            Tool(name=TerminalTool.name),
            Tool(name=EvoFileEditorTool.name),
            Tool(name=GlobTool.name),
            Tool(name=GrepTool.name),
            Tool(name=TaskTrackerTool.name),
        ],
        include_default_tools=["FinishTool"], critic=None,
        condenser=LLMSummarizingCondenser(llm=condenser_llm, max_size=condenser_max_size, keep_first=condenser_keep_first))

    def completion_log(filename, data):
        emit("model", filename=filename, log=json.loads(data))
    def callback(event):
        data = event.model_dump(mode="json", exclude_none=True)
        # Keep public actions, observations, messages and errors; hidden reasoning is not required for progress.
        data.pop("reasoning_content", None)
        data.pop("thinking_blocks", None)
        emit("event", event=data)

    conversation = Conversation(agent=agent, workspace=str(root), callbacks=[callback],
        persistence_dir=request["persistence_dir"], conversation_id=uuid.UUID(request["conversation_id"]),
        max_iteration_per_run=request.get("max_iterations") or sys.maxsize,
        max_budget_per_run=None, visualizer=None, delete_on_close=False)
    # The SDK restores its agent/config. Attach telemetry to the actual resumed LLM objects.
    conversation.agent.llm.telemetry.set_log_completions_callback(completion_log)
    if conversation.agent.condenser:
        conversation.agent.condenser.llm.telemetry.set_log_completions_callback(completion_log)
    stopped = threading.Event()
    def watch_cancel():
        while not stopped.wait(0.25):
            if Path(request["cancel_path"]).exists():
                conversation.pause()
                return
    watcher = threading.Thread(target=watch_cancel, daemon=True)
    watcher.start()
    try:
        start_index = len(conversation.state.events)
        conversation.send_message(request["prompt"])
        conversation.run()
        state = str(getattr(conversation.state.execution_status, "value", conversation.state.execution_status))
        turn_events = list(conversation.state.events)[start_index:]
        last = extract_final_message(turn_events)
        error_detail = extract_error_detail(turn_events)
        payload = {"status": state, "message": last, "conversation_id": request["conversation_id"]}
        if error_detail:
            payload["error"] = error_detail
        emit("result", **payload)
    except Exception as exc:
        emit("error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        stopped.set()
        watcher.join(timeout=1)
        conversation.close()


if __name__ == "__main__":
    main()
