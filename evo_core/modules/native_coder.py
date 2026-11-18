"""Small native file-editing Coder; SDK adapters can replace the same contract."""
from pathlib import Path
import json
from hashlib import sha256
import os
import re
import shutil
import subprocess

from .local import LocalCoding
from ..application.contracts import canonical_run
from ..runtime.contracts import validate_payload
from ..sandbox import discover_science_python_dir
from ..system.storage.artifacts import relative_path
from ..system.storage.datasets import prepare_submission_files

_EXCLUDED = {"results", "outputs", "venv", ".venv", "__pycache__", ".git", ".research_modules",
             "coder", "researcher", "AGENTS.md", "research_request.md", "literature_notes.md", "coder_handoff.json"}
_INSPECT_SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules"}


def _task_dir_name(task_record: dict) -> str:
    raw = str((task_record.get("details") or {}).get("name") or task_record["id"]).strip()
    safe = "".join(ch if (ch.isalnum() or ch in "-_.") else "-" for ch in raw).strip("-.")
    return safe[:60] or task_record["id"]


def files(root):
    import os
    result = {}
    if not Path(root).exists():
        return result
    for directory, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in _EXCLUDED and not (Path(directory) / d).is_symlink()]
        for name in names:
            target = Path(directory) / name
            if name.startswith(".") or name in _EXCLUDED or target.is_symlink(): continue
            result[target.relative_to(root).as_posix()] = sha256(target.read_bytes()).hexdigest()
    return result


def workspace_files(root):
    result = {}
    for directory, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in _INSPECT_SKIP_DIRS and not (Path(directory) / d).is_symlink()]
        for name in names:
            target = Path(directory) / name
            if target.is_symlink():
                continue
            raw = target.read_bytes()
            result[target.relative_to(root).as_posix()] = {"sha256": sha256(raw).hexdigest(), "size": len(raw)}
    return result


class NativeModelCoding(LocalCoding):
    def __init__(self, root, context):
        super().__init__(root)
        self.context = context
        self.workspace = Path(context.config["workspace"])

    def session(self, task_id):
        task_record = self.task_record(task_id)
        canonical_id = task_record["id"]
        key = "sessions/" + sha256(canonical_id.encode()).hexdigest()[:24]
        coder_root = self.workspace / "coder"
        coder_root.mkdir(parents=True, exist_ok=True)
        (self.workspace / "researcher").mkdir(parents=True, exist_ok=True)
        try:
            metadata = self.context.storage.get(key + "/state.json")
            tree = Path(metadata.get("tree") or self.context.storage.path(key + "/files"))
            tree.mkdir(parents=True, exist_ok=True)
        except FileNotFoundError:
            folder = _task_dir_name(task_record)
            tree = coder_root / folder
            sess_root = self.context.storage.path("sessions")
            claimed = set()
            if sess_root.exists():
                for sf in sess_root.glob("*/state.json"):
                    try:
                        claimed.add(str(Path(json.loads(sf.read_text(encoding="utf-8")).get("tree", "")).resolve()))
                    except Exception:
                        pass
            if str(tree.resolve()) in claimed:
                tree = coder_root / f"{folder}-{canonical_id}"
            tree.mkdir(parents=True, exist_ok=True)
            seed_dir_raw = (task_record.get("details") or {}).get("seed_dir", "")
            seed_dir = Path(seed_dir_raw).resolve() if seed_dir_raw else None
            if seed_dir is not None and (seed_dir / "source").is_dir():
                src_root = seed_dir / "source"
                baseline = files(src_root)
                for name in baseline:
                    destination = tree / name; destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes((src_root / name).read_bytes())
                ctx_src = seed_dir / "context"
                if ctx_src.is_dir():
                    ctx_dst = tree / ".base_experiment"
                    ctx_dst.mkdir(parents=True, exist_ok=True)
                    for item in ctx_src.rglob("*"):
                        if item.is_file():
                            rel = item.relative_to(ctx_src)
                            (ctx_dst / rel).parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(item, ctx_dst / rel)
            else:
                baseline = files(self.workspace)
                for name in baseline:
                    destination = tree / name; destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes((self.workspace / name).read_bytes())
            metadata = {"baseline": baseline, "published": {}, "messages": [], "task_id": canonical_id, "tree": str(tree)}
            self.context.storage.put(key + "/state.json", metadata)
        return key, tree, metadata

    @staticmethod
    def source(tree, name):
        target = tree / relative_path(name)
        if not target.resolve().is_relative_to(tree.resolve()) or target.is_symlink(): raise ValueError("File escapes coding workspace")
        if any(p.startswith(".") or p in _EXCLUDED for p in Path(name).parts):
            raise ValueError("Not an editable source file")
        return target

    @staticmethod
    def workspace_file(tree, name):
        target = tree / relative_path(name)
        if not target.resolve().is_relative_to(tree.resolve()) or target.is_symlink():
            raise ValueError("File escapes coding workspace")
        return target

    def implement(self, task_id, instruction="", *, ctx=None):
        from ..application.coding import report_coding_progress
        from .coding_observer import WorkspaceObserver, sdk_activity
        from uuid import uuid4
        key, tree, state = self.session(task_id)
        observer = WorkspaceObserver(tree)
        attempt = uuid4().hex
        event_number = 0
        canonical_id = state.get("task_id") or self.task_record(task_id)["id"]
        researcher_dir = (self.workspace / "researcher").resolve()
        messages = state["messages"] or [{"role": "system", "content":
            f"Work in your isolated writable coding workspace ({tree}). Researcher's directory ({researcher_dir}) "
            "is read-only via `list_researcher_files` / `read_researcher_file`. "
            "First call `update_plan` to record a concise 3-6 step high-level plan "
            "of what you will do (no need for fine-grained detail), and update statuses as you go. "
            "You have file (any suffix), glob, grep, plan, researcher read-only inspection, and terminal (`run_command`) tools: "
            "you may run Python, pytest, git clone, environment setup, or diagnostics, and return pure conversational "
            "findings without changing files when only analysis/reading is requested. Store cloned external repos or "
            "temporary venvs under dot-directories like `.refs/` or `.venv/`. Do NOT treat terminal "
            "runs as official Harness scientific evidence. Before finishing any code change, you MUST self-review "
            "your code (check syntax, imports, edge cases, and tests) and report your self-review findings. Keep source modules small and focused."}]
        messages.append({"role": "user", "content": self.task_record(canonical_id)["text"] + "\n" + instruction})
        properties = {"file_path": {"type": "string"}, "content": {"type": "string"}}
        step_schema = {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "status": {"type": "string", "enum": ["todo", "in_progress", "done"]},
                "notes": {"type": "string"},
            },
            "required": ["title", "status"],
            "additionalProperties": False,
        }
        schemas = {
            "update_plan": {"type": "object", "properties": {"steps": {"type": "array", "items": step_schema}}, "required": ["steps"], "additionalProperties": False},
            "read_file": {"type": "object", "properties": {"file_path": properties["file_path"]}, "required": ["file_path"], "additionalProperties": False},
            "write_file": {"type": "object", "properties": properties, "required": ["file_path", "content"], "additionalProperties": False},
            "list_files": {"type": "object", "properties": {}, "additionalProperties": False},
            "list_researcher_files": {"type": "object", "properties": {}, "additionalProperties": False},
            "read_researcher_file": {"type": "object", "properties": {"file_path": properties["file_path"]}, "required": ["file_path"], "additionalProperties": False},
            "glob_files": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"], "additionalProperties": False},
            "grep_files": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"], "additionalProperties": False},
            "run_command": {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}}, "required": ["command"], "additionalProperties": False},
        }
        tools = [{"type": "function", "function": {"name": name, "description": name.replace("_", " "), "parameters": schema}}
                 for name, schema in schemas.items()]
        sci_dir = discover_science_python_dir(self.context.config.get("science_python"))
        cmd_env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        if sci_dir and sci_dir.is_dir():
            cmd_env["PATH"] = str(sci_dir) + os.pathsep + cmd_env.get("PATH", "")
            cmd_env["VIRTUAL_ENV"] = str(sci_dir.parent)
        steps: list[dict] = list(state.get("steps") or ())
        recent_actions: list[dict] = []
        try:
            limit = self.context.config.get("max_iterations", 80)
            from itertools import count
            for _ in range(limit) if limit is not None else count():
                self.context.cancellation.check()
                model = self.context.config.get("model") or (self.context.config.get("model_settings") or {}).get("model")
                response = self.context.models.complete(messages, tools=tools, **({"model": model} if model else {}))
                messages.append(response.raw_assistant_message or {"role": "assistant", "content": response.content,
                    **({"tool_calls": [{"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments_raw}}
                                       for tc in response.tool_calls]} if response.tool_calls else {})})
                if not response.tool_calls:
                    return {**self.changes(task_id, ctx), "output": response.content, "steps": steps, "submissions": []}
                for tc in response.tool_calls:
                    event_number += 1
                    action = {"kind": "event", "event": {"kind": "ActionEvent", "tool_name": tc.name,
                              "action": dict(tc.arguments)}}
                    report_coding_progress({"worktree": str(tree), "events": [
                        sdk_activity(action, f"{attempt}:action:{event_number}")]})
                    exit_code = None
                    try:
                        if tc.parse_error: raise ValueError(tc.parse_error)
                        validate_payload(schemas[tc.name], tc.arguments)
                        if tc.name == "update_plan":
                            steps = [
                                {"title": str(s["title"]), "status": str(s["status"]), **({"notes": str(s["notes"])} if s.get("notes") else {})}
                                for s in tc.arguments["steps"]
                            ]
                            state["steps"] = steps
                            recent_actions.append({"tool": "update_plan", "summary": f"Updated plan ({len(steps)} steps)"})
                            output = json.dumps({"ok": True, "steps": steps}, ensure_ascii=False)
                        elif tc.name == "list_files":
                            output = json.dumps(list(workspace_files(tree)))
                            recent_actions.append({"tool": "list_files", "summary": "Listed workspace files"})
                        elif tc.name == "list_researcher_files":
                            output = json.dumps(list(workspace_files(researcher_dir)))
                            recent_actions.append({"tool": "list_researcher_files", "summary": "Listed researcher files (read-only)"})
                        elif tc.name == "read_researcher_file":
                            target = self.workspace_file(researcher_dir, tc.arguments["file_path"])
                            output = target.read_bytes().decode("utf-8", errors="replace")
                            recent_actions.append({"tool": "read_researcher_file", "summary": tc.arguments["file_path"][:120]})
                        elif tc.name == "glob_files":
                            matches = sorted(p.relative_to(tree).as_posix() for p in tree.glob(tc.arguments["pattern"]) if p.is_file())[:100]
                            output = json.dumps(matches)
                            recent_actions.append({"tool": "glob_files", "summary": tc.arguments["pattern"][:120]})
                        elif tc.name == "grep_files":
                            rx = re.compile(tc.arguments["pattern"])
                            hits = []
                            for rel_name in files(tree):
                                txt = (tree / rel_name).read_text(encoding="utf-8", errors="replace")
                                for idx, line in enumerate(txt.splitlines(), 1):
                                    if rx.search(line):
                                        hits.append(f"{rel_name}:{idx}: {line[:200]}")
                                        if len(hits) >= 80:
                                            break
                                if len(hits) >= 80:
                                    break
                            output = "\n".join(hits) or "(no matches)"
                            recent_actions.append({"tool": "grep_files", "summary": tc.arguments["pattern"][:120]})
                        elif tc.name == "run_command":
                            proc = subprocess.run(
                                tc.arguments["command"], shell=True, cwd=tree, env=cmd_env,
                                capture_output=True, text=True, encoding="utf-8", errors="replace",
                                timeout=max(1, min(300, int(tc.arguments.get("timeout") or 120))), check=False,
                            )
                            output = f"[exit={proc.returncode}]\n{(proc.stdout or '') + (proc.stderr or '')}"
                            exit_code = proc.returncode
                            recent_actions.append({"tool": "run_command", "summary": tc.arguments["command"][:160]})
                        else:
                            target = self.source(tree, tc.arguments["file_path"])
                            if tc.name == "read_file":
                                raw = target.read_bytes()
                                try:
                                    output = raw.decode("utf-8")
                                except UnicodeDecodeError:
                                    output = f"<binary file {tc.arguments['file_path']}: {len(raw)} bytes, sha256={sha256(raw).hexdigest()[:12]}>"
                            else:
                                target.parent.mkdir(parents=True, exist_ok=True)
                                target.write_bytes(tc.arguments["content"].encode("utf-8")); output = "Written"
                            recent_actions.append({"tool": tc.name, "summary": tc.arguments["file_path"][:120]})
                    except Exception as exc: output = f"Tool error: {exc}"
                    observation = {"kind": "event", "event": {"kind": "ObservationEvent", "tool_name": tc.name,
                        "observation": {"content": [{"type": "text", "text": output}],
                                        "exit_code": exit_code, "is_error": output.startswith("Tool error:")}}}
                    events = [sdk_activity(observation, f"{attempt}:result:{event_number}")]
                    change = observer.sample(attempt)
                    if change:
                        events.append(change)
                    report_coding_progress({
                        "steps": steps,
                        "current_step": next((s["title"] for s in steps if s.get("status") == "in_progress"), ""),
                        "recent_actions": recent_actions[-6:],
                        "events": events,
                    })
                    messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": output[:12000]})
            raise RuntimeError("Coder iteration limit reached; partial workspace retained")
        finally:
            state["messages"] = messages
            self.context.storage.put(key + "/state.json", state)

    def changes(self, task_id, ctx=None, file_path=""):
        _, tree, state = self.session(task_id)
        if file_path:
            target = self.workspace_file(tree, file_path)
            raw = target.read_bytes()
            digest = sha256(raw).hexdigest()
            try:
                return {"file_path": file_path, "content": raw.decode("utf-8"), "size": len(raw), "hash": digest}
            except UnicodeDecodeError:
                return {"file_path": file_path, "binary": True, "size": len(raw), "hash": digest}
        current = workspace_files(tree)
        return {
            "task_id": task_id,
            "files": list(current),
            "file_sizes": {n: meta["size"] for n, meta in current.items()},
            "changed_files": [name for name, meta in current.items() if meta["sha256"] != state["baseline"].get(name) and not name.startswith(".base_experiment/")],
        }

    def prepare(self, task_id, run, *, name="", test_paths=None, data_paths=None, ctx=None):
        key, tree, state = self.session(task_id)
        canonical_task_id = state.get("task_id") or self.task_record(task_id)["id"]
        manifest = files(tree)
        code_files, run_dict = prepare_submission_files(
            tree, list(manifest), run, self.root.parent / "datasets", explicit_data_paths=data_paths or (),
        )
        normalized = canonical_run(run_dict, code_files, tree, timeout=self.context.config.get("experiment_timeout_seconds", 180))
        record = self.submit(
            canonical_task_id,
            str(tree),
            code_files,
            normalized,
            actor="coder",
            test_paths=test_paths,
            name=name,
            origin="coder_workspace",
        )
        state["published"] = {k: manifest[k] for k in code_files if k in manifest}
        self.context.storage.put(key + "/state.json", state)
        return record
