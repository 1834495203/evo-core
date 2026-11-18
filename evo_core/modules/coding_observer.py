"""Translate public SDK events and cheap workspace metadata into Coder activity."""
import os
from pathlib import Path
import time

from ..application.coding_activity import preview, public_details, utc_now

SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__",
             ".research_modules", ".bg_processes", ".pytest_tmp", ".test_tmp"}


def sdk_activity(item, key):
    kind = item.get("kind")
    event = public_details(item.get("event") or {})
    tool = event.get("tool_name", "")
    summary = {"tool": tool}
    if kind == "terminal_output":
        event_type = "terminal_output"
        event = public_details(item)
        summary.update(command=preview(item.get("command"), 1000),
                       output=preview(item.get("text")))
    elif kind in {"result", "error"}:
        event_type = "error" if kind == "error" else "finished"
        event = public_details(item)
        summary.update(status=item.get("status", ""), output=preview(item.get("message") or item.get("error")))
    elif event.get("kind") == "ActionEvent":
        event_type = "tool_action"
        action = event.get("action") or {}
        for name in ("command", "path", "file_path", "pattern"):
            if name in action:
                summary[name] = preview(action[name], 1000)
    elif event.get("kind") == "ObservationEvent":
        event_type = "tool_result"
        obs = event.get("observation") or {}
        text = "\n".join(c.get("text", "") for c in obs.get("content", []) if isinstance(c, dict))
        summary.update(output=preview(text or obs.get("output", "")),
                       is_error=bool(obs.get("is_error")), exit_code=obs.get("exit_code"),
                       timeout=bool(obs.get("timeout")))
        if summary["is_error"] or summary["timeout"] or summary["exit_code"] not in (None, 0):
            event_type = "tool_error"
        if obs.get("path"):
            summary["path"] = obs["path"]
    elif event.get("kind") == "MessageEvent" and event.get("source") == "agent":
        event_type = "message"
        msg = event.get("llm_message") or {}
        content = msg.get("content") or []
        text = content if isinstance(content, str) else "\n".join(
            c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text")
        summary["output"] = preview(text)
        event = {"kind": "MessageEvent", "source": "agent", "text": text}
    elif event.get("kind") in {"ConversationErrorEvent", "AgentErrorEvent"}:
        event_type = "error"
        summary.update(is_error=True, output=preview(event.get("detail") or event.get("message")))
    else:
        return None
    return {"key": key, "type": event_type,
            "timestamp": event.get("timestamp") or utc_now(), "summary": summary, "details": event}


class WorkspaceObserver:
    """Observe growth without reading/hashing large downloads or following symlinks."""
    def __init__(self, root):
        self.root = Path(root)
        self.previous = self._snapshot()
        self.sample_time = time.monotonic()
        self.sequence = 0
        self.initial = True

    def _snapshot(self):
        result = {}
        for directory, dirs, files in os.walk(self.root):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not (Path(directory) / d).is_symlink()]
            for name in files:
                path = Path(directory) / name
                try:
                    if path.is_symlink():
                        continue
                    stat = path.stat()
                except OSError:
                    continue
                result[path.relative_to(self.root).as_posix()] = (stat.st_size, stat.st_mtime_ns)
        return result

    def sample(self, key_prefix):
        current, now = self._snapshot(), time.monotonic()
        changes = []
        for path, (size, mtime) in current.items():
            old = self.previous.get(path)
            if old == (size, mtime) and not self.initial:
                continue
            delta = size - (old[0] if old else 0)
            changes.append({"path": path, "change": "present" if old == (size, mtime) else "modified" if old else "created",
                            "size_bytes": size, "previous_size_bytes": old[0] if old else None,
                            "modified_at_ns": mtime,
                            "delta_bytes": delta,
                            "bytes_per_second": round(delta / max(0.001, now - self.sample_time), 1)})
        changes.extend({"path": path, "change": "deleted", "previous_size_bytes": old[0]}
                       for path, old in self.previous.items() if path not in current)
        self.previous, self.sample_time = current, now
        self.initial = False
        if not changes:
            return None
        self.sequence += 1
        return {"key": f"{key_prefix}:workspace:{self.sequence}", "type": "workspace_change",
                "summary": {"file_changes": changes[:8], "file_change_count": len(changes)},
                "details": {"worktree": str(self.root), "file_changes": changes}}
