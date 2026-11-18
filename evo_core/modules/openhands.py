"""OpenHands coding adapter: persistent SDK workspace, observed events, frozen handoff."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from uuid import uuid4

import psutil

from .local import LocalCoding
from .coding_observer import WorkspaceObserver, sdk_activity
from ..application.coding_activity import preview
from ..protocol import ToolDef
from ..runtime.host import call_scope
from ..system.domain import ExperimentSpec
from ..system.storage.artifacts import relative_path
from ..system.storage.datasets import prepare_submission_files

_IGNORE = {".git", ".research_modules", ".bg_processes", ".pytest_tmp", ".test_tmp", "__pycache__",
           ".venv", "venv", "node_modules", "results", "outputs", "figures", "archive_invalid",
           "coder", "researcher"}
_INSPECT_SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules",
                      ".research_modules", ".bg_processes", ".pytest_tmp", ".test_tmp"}
_EXCLUDED_FILES = {"AGENTS.md", "research_request.md", "literature_notes.md", "coder_handoff.json"}


def _task_dir_name(task_record: dict) -> str:
    raw = str((task_record.get("details") or {}).get("name") or task_record["id"]).strip()
    safe = "".join(ch if (ch.isalnum() or ch in "-_.") else "-" for ch in raw).strip("-.")
    return safe[:60] or task_record["id"]


def source_path(root, name):
    target = root / relative_path(name)
    if (not target.resolve().is_relative_to(root.resolve()) or target.is_symlink()
        or any(p in _IGNORE or p.startswith(".") for p in Path(name).parts)
        or Path(name).name in _EXCLUDED_FILES):
        raise ValueError(f"Not a source path: {name}")
    return target


def workspace_path(root, name):
    target = root / relative_path(name)
    if not target.resolve().is_relative_to(root.resolve()) or target.is_symlink():
        raise ValueError(f"Path outside coding workspace: {name}")
    return target


def inventory(root):
    result = {}
    if not root.exists():
        return result
    for directory, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in _IGNORE and not d.startswith(".")
                   and not (Path(directory) / d).is_symlink()]
        for name in files:
            relative = (Path(directory) / name).relative_to(root).as_posix()
            try:
                path = source_path(root, relative)
            except ValueError:
                continue
            result[relative] = sha256(path.read_bytes()).hexdigest()
    return result


def workspace_inventory(root):
    result = {}
    if not root.exists():
        return result
    for directory, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in _INSPECT_SKIP_DIRS and not (Path(directory) / d).is_symlink()]
        for name in files:
            path = Path(directory) / name
            if path.is_symlink():
                continue
            relative = path.relative_to(root).as_posix()
            data = path.read_bytes()
            result[relative] = {"sha256": sha256(data).hexdigest(), "size": len(data)}
    return result


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


class OpenHandsCoding(LocalCoding):
    def __init__(self, root, options):
        super().__init__(root, require_review=options.get("require_review", True))
        self.options = dict(options)
        relative_python = Path(".module_envs/openhands") / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        default = next((base / relative_python for base in Path(__file__).resolve().parents
                        if (base / relative_python).is_file()), Path(__file__).resolve().parents[2] / relative_python)
        self.python = Path(options.get("python_executable") or os.environ.get("EVO_OPENHANDS_PYTHON")
                           or default)
        if not self.python.is_file():
            raise ValueError("OpenHands environment missing: configure coding.options.python_executable or EVO_OPENHANDS_PYTHON")
        # SDK event filenames include UUIDs and atomic-write suffixes. Keep their
        # directory short enough for native Windows paths, including run snapshots.
        state_base = Path(options.get("state_root") or default.parents[3] / ".module_state/openhands")
        self.state_root = state_base / sha256(str(self.root.resolve()).encode()).hexdigest()[:12]
        self._locks_guard = threading.Lock()
        self._task_locks: dict[str, threading.Lock] = {}

    def _task_lock(self, task_id: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._task_locks.get(task_id)
            if lock is None:
                lock = threading.Lock()
                self._task_locks[task_id] = lock
            return lock

    def system_prompt_section(self, state, ctx):
        return (
            "# Coding role & workflow\n"
            "Workspaces are divided cleanly: `researcher/` is Researcher's free workspace (read-only to Coder); "
            "`coder/` holds each coding task's writable directory (read-only to Researcher). All file extensions are allowed.\n"
            "Use `create_coding_task(text, name=...)` and `implement_coding_task` to delegate software engineering tasks: "
            "code implementation, repository cloning/reading, environment setup, diagnostics, and codebase questions.\n"
            "- **Human naming everywhere**: Always name tasks, submissions, and experiments clearly and refer to them by `name`.\n"
            "- **Queueing, live steps & wakeup**: `implement_coding_task` defaults to `wait=false` (FIFO queue). Inspect Coder's "
            "step plan and progress with `poll_coding_tasks` or `inspect_coding_workspace`, pause until completion with "
            "`wait_for_coding_tasks`, or abort with `cancel_coding_task`.\n"
            "Read `read_coding_events(after_cursor=...)` for ordered actions, results, terminal output and file growth; "
            "use `read_coding_event(event_id, offset=...)` for full details. Supervise with "
            "`wait_for_coding_tasks(wake_on='progress', after_cursor=...)`; 'any'/'all' only wake on completion. "
            "Before cancelling, check recent results and actual workspace files and reuse existing artifacts; "
            "the self-reported step may be stale.\n"
            "- **Coder self-review & formal experiments**: Coder performs mandatory self-review on its code. Official Harness "
            "experiments run strictly from Coder submissions (`prepare_coding_submission(..., name=...)` -> `test_code_submission` "
            "-> `review_code_submission` -> `submit_experiment(code_submission=...)`).\n"
            "- **Branching from past experiments**: Pass `base_experiment` (by experiment name) to `create_coding_task` to seed "
            "a Coder worktree from an existing experiment's frozen source code and `.base_experiment/` context."
        )

    def session(self, task_id, workspace):
        task_record = self.task_record(task_id)
        canonical_id = task_record["id"]
        if task_record["kind"] != "coding_task":
            raise ValueError("Expected coding task")
        root = self.state_root / sha256(canonical_id.encode()).hexdigest()[:12]
        metadata = root / "session.json"
        if metadata.exists():
            data = json.loads(metadata.read_text(encoding="utf-8"))
            if data["project"] != str(workspace.resolve()):
                raise ValueError("Coding session belongs to a different workspace")
            tree = Path(data.get("tree") or (root / "workspace"))
            tree.mkdir(parents=True, exist_ok=True)
            return root, tree, data
        coder_root = Path(workspace) / "coder"
        coder_root.mkdir(parents=True, exist_ok=True)
        (Path(workspace) / "researcher").mkdir(parents=True, exist_ok=True)
        claimed = set()
        if self.state_root.exists():
            for sf in self.state_root.glob("*/session.json"):
                try:
                    claimed.add(str(Path(json.loads(sf.read_text(encoding="utf-8")).get("tree", "")).resolve()))
                except Exception:
                    pass
        folder = _task_dir_name(task_record)
        tree = coder_root / folder
        if str(tree.resolve()) in claimed:
            tree = coder_root / f"{folder}-{canonical_id}"
        tree.mkdir(parents=True, exist_ok=True)
        seed_dir_raw = (task_record.get("details") or {}).get("seed_dir", "")
        seed_dir = Path(seed_dir_raw).resolve() if seed_dir_raw else None
        if seed_dir is not None and (seed_dir / "source").is_dir():
            src_root = seed_dir / "source"
            baseline = inventory(src_root)
            for name in baseline:
                destination = source_path(tree, name)
                if destination.exists():
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src_root / name, destination)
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
            baseline = inventory(workspace)
            for name in baseline:
                destination = source_path(tree, name)
                if destination.exists():
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(workspace / name, destination)
        data = {
            "conversation_id": str(uuid4()),
            "baseline": baseline,
            "published": {},
            "task_id": canonical_id,
            "task_name": (task_record.get("details") or {}).get("name", ""),
            "tree": str(tree),
            "project": str(workspace.resolve()),
        }
        save_json(metadata, data)
        save_json(self.root / "openhands_sessions" / canonical_id / "location.json",
                  {"session_root": str(root), "worktree": str(tree)})
        return root, tree, data

    def changes(self, task_id, ctx, file_path=""):
        root, tree, data = self.session(task_id, Path(ctx.workspace))
        canonical_id = data["task_id"]
        if file_path:
            path = workspace_path(tree, file_path)
            raw = path.read_bytes()
            digest = sha256(raw).hexdigest()
            try:
                text = raw.decode("utf-8")
                return {"task_id": canonical_id, "file_path": file_path, "content": text, "size": len(raw), "hash": digest}
            except UnicodeDecodeError:
                return {"task_id": canonical_id, "file_path": file_path, "binary": True, "size": len(raw), "hash": digest}
        current = workspace_inventory(tree)
        baseline = data["baseline"]
        return {
            "task_id": canonical_id,
            "task_name": data.get("task_name", ""),
            "conversation_id": data["conversation_id"],
            "worktree": str(tree),
            "files": list(current),
            "file_sizes": {n: meta["size"] for n, meta in current.items()},
            "changed_files": [n for n, meta in current.items() if baseline.get(n) != meta["sha256"] and not n.startswith(".base_experiment/")],
            "deleted_files": sorted(set(baseline) - set(current)),
        }

    def implement(self, task_id, instruction="", *, ctx=None):
        if ctx is None:
            raise ValueError("OpenHands implementation needs an active runtime")
        canonical_id = self.task_record(task_id)["id"]
        lock = self._task_lock(canonical_id)
        if not lock.acquire(blocking=False):
            raise ValueError(f"Coding task {task_id} is already running")
        try:
            return self._implement(canonical_id, instruction, ctx)
        finally:
            lock.release()

    def _implement(self, task_id, instruction, ctx):
        root, tree, data = self.session(task_id, Path(ctx.workspace))
        attempt = root / "attempts" / uuid4().hex[:12]
        attempt.mkdir(parents=True)
        events_path, cancel_path = attempt / "events.jsonl", attempt / "cancel"
        key, base = ctx.config.resolved_api_credentials()
        model = self.options.get("model") or ctx.config.effective_aux_model()
        model = model if "/" in model else "openai/" + model
        llm = {"model": model, "api_key": key, "base_url": base, "usage_id": "coder", "api_mode": "chat",
               "max_output_tokens": self.options.get("max_output_tokens", ctx.config.max_output_tokens),
               "timeout": ctx.config.request_timeout, "num_retries": ctx.config.max_retries}
        if "deepseek" in model:
            llm["litellm_extra_body"] = {"thinking": {"type": ctx.config.thinking}}
            llm["reasoning_effort"] = ctx.config.reasoning_effort
        from ..sandbox import discover_science_python_dir
        sci_dir = discover_science_python_dir(
            self.options.get("science_python") or getattr(ctx.config, "science_python", None)
        )
        env_summary = (
            (ctx.state.metadata.get("execution_environment_summary") or "").strip()
            if getattr(ctx, "state", None) is not None
            else ""
        )
        env_line = f"\nExperiment execution environment: {env_summary}\n" if env_summary else "\n"
        researcher_dir = (Path(ctx.workspace) / "researcher").resolve()
        prompt = (
            f"Work within your writable coding workspace: {tree}. You have terminal, file editor, glob, grep, and task tracker tools. "
            f"Researcher's directory ({researcher_dir}) is available read-only for reference; never modify files inside it. "
            "First, before starting heavy work, call TaskTrackerTool (`command='plan'`) to record a concise 3-6 step high-level "
            "plan of the steps you will take (no need for fine-grained detail), and update step statuses as you progress so the "
            "researcher can follow your workflow. "
            "You may run Python, pytest, git clone, environment setup, or diagnostic scripts inside this workspace. "
            "Store cloned external repositories, temporary virtualenvs, or scratch downloads under hidden dot-directories "
            "such as `.refs/` or `.venv/` so they do not pollute formal project submissions. "
            "Note: any runs inside your terminal are development/debugging only and do NOT register as official Harness "
            "scientific evidence; never request secrets. "
            "Before finishing any code change, you MUST self-review your code (verify imports, syntax, edge cases, tests, "
            "and intended behavior) and summarize your self-review findings. "
            "If the request only asks you to read/analyze code, inspect a repository, or answer questions without modifying "
            "project files, answer directly with a clear factual summary without unnecessary file edits. "
            "When editing/writing project code, keep modules small and cohesive under `src/` (~300 lines per file), "
            "preserve completed edits on continuation, and do not print whole files in your final answer. "
            "Finish via FinishTool (or a concise final message) summarizing your findings, actual file changes, tests run, "
            "self-review check, and any remaining issues or limitations."
            f"{env_line}\n"
            f"Original task:\n{self.task_record(task_id)['text']}\n\nCurrent request:\n{instruction or 'Implement the task.'}"
        )
        request = {"workspace": str(tree), "read_only_dirs": [str(researcher_dir)],
                   "conversation_id": data["conversation_id"],
                   "persistence_dir": str(root / "conversations"), "events_path": str(events_path),
                   "cancel_path": str(cancel_path), "llm": llm, "prompt": prompt,
                   "max_iterations": self.options.get("max_iterations"),
                   "condenser_max_size": self.options.get("condenser_max_size", 180),
                   "science_python": str(sci_dir) if sci_dir else None}
        (attempt / "request.md").write_text(prompt, encoding="utf-8")
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
                   LITELLM_LOCAL_MODEL_COST_MAP="True", OPENHANDS_SUPPRESS_BANNER="1",
                   OH_PERSISTENCE_DIR=str(root / "sdk_home"))
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
        identity = ctx.host.identify("subagent:coder")
        seen = 0
        final = None
        steps: list[dict] = []
        recent_actions: list[dict] = []

        workspace_observer = WorkspaceObserver(tree)
        last_workspace_sample = 0.0

        def _push_progress(events=()):
            from ..application.coding import report_coding_progress
            current_step = next((s.get("title", "") for s in steps if s.get("status") == "in_progress"), "")
            report_coding_progress({
                "steps": steps,
                "current_step": current_step,
                "recent_actions": recent_actions[-6:],
                "sdk_events": seen,
                "worktree": str(tree),
                "events": list(events),
            })

        def collect(force=False):
            nonlocal seen, final, steps, last_workspace_sample
            lines = events_path.read_text(encoding="utf-8").splitlines() if events_path.exists() else []
            updated = False
            activities = []
            for line in lines[seen:]:
                try:
                    item = json.loads(line)
                except ValueError:
                    break
                seen += 1
                ref = ctx.host.artifacts.put(line.encode())
                if item["kind"] == "model":
                    log = item["log"]
                    usage = log.get("usage_summary") or {}
                    ctx.host.models.report_sdk_call(component="openhands", input_tokens=usage.get("prompt_tokens", 0),
                        output_tokens=usage.get("completion_tokens", 0), cached_tokens=usage.get("cache_read_tokens", 0),
                        duration_ms=max(0, log.get("latency_sec", 0) * 1000), request_ref=ref, response_ref=ref)
                elif item["kind"] in {"result", "error"}:
                    final = item
                activity = sdk_activity(item, f"{attempt.name}:sdk:{seen}")
                if activity:
                    activities.append(activity)
                event = item.get("event") or {}
                ev_kind = event.get("kind")
                tool_name = event.get("tool_name")
                if ev_kind == "ActionEvent":
                    action = event.get("action") or {}
                    if tool_name == "task_tracker" and isinstance(action.get("task_list"), list):
                        steps = [
                            {
                                "title": str(t.get("title") or ""),
                                "status": str(t.get("status") or "todo"),
                                **({"notes": str(t["notes"])} if t.get("notes") else {}),
                            }
                            for t in action["task_list"] if isinstance(t, dict)
                        ]
                        recent_actions.append({"tool": "task_tracker", "summary": f"Updated plan ({len(steps)} steps)"})
                    else:
                        detail = " ".join(str(action[k]) for k in ("command", "path", "pattern", "message") if action.get(k))
                        recent_actions.append({"tool": str(tool_name or ev_kind), "summary": preview(detail, 500)})
                    updated = True
                elif ev_kind == "ObservationEvent" and tool_name == "task_tracker":
                    obs = event.get("observation") or {}
                    if isinstance(obs.get("task_list"), list):
                        steps = [
                            {
                                "title": str(t.get("title") or ""),
                                "status": str(t.get("status") or "todo"),
                                **({"notes": str(t["notes"])} if t.get("notes") else {}),
                            }
                            for t in obs["task_list"] if isinstance(t, dict)
                        ]
                        updated = True
                ctx.emit_event("coder_sdk_event", backend="openhands", task_id=task_id, record_kind=item["kind"],
                    sdk_event_type=ev_kind, tool=tool_name, event_ref=asdict(ref),
                    preview=json.dumps(event.get("action") or event.get("observation") or item.get("message") or item.get("error") or "", ensure_ascii=False)[:600])
            if force or time.monotonic() - last_workspace_sample >= 2:
                change = workspace_observer.sample(attempt.name)
                if change:
                    activities.append(change)
                last_workspace_sample = time.monotonic()
            if updated or activities:
                _push_progress(activities)

        log_path = attempt / "worker.log"
        with call_scope(identity), log_path.open("wb") as log:
            ctx.emit_event("coder_backend_start", backend="openhands", task_id=task_id,
                           conversation_id=data["conversation_id"], worktree=str(tree), log_path=str(log_path))
            process = subprocess.Popen([str(self.python), "-u", "-B", str(Path(__file__).with_name("openhands_worker.py"))],
                stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, cwd=tree, env=env, **flags)
            process.stdin.write(json.dumps(request).encode("utf-8"))
            process.stdin.close()
            started, heartbeat, last_cmd_check = time.monotonic(), time.monotonic(), time.monotonic()
            cancel_started = None
            user_interrupted = False
            try:
                while process.poll() is None:
                    collect()
                    if (
                        ctx.research_system is not None
                        and ctx.study_id
                        and time.monotonic() - last_cmd_check >= 1.0
                    ):
                        last_cmd_check = time.monotonic()
                        try:
                            snap = ctx.research_system.store.snapshot(ctx.study_id)
                            pending_stop = any(
                                c.get("status") == "pending" and c.get("kind") in {"pause", "change_direction"}
                                for c in snap.get("commands", [])
                            )
                            if snap["study"]["status"] != "running" or pending_stop:
                                user_interrupted = True
                                cancel_path.touch(exist_ok=True)
                                cancel_started = cancel_started or time.monotonic()
                        except Exception:
                            pass
                    if ctx.host.cancellation.requested():
                        cancel_path.touch(exist_ok=True)
                        cancel_started = cancel_started or time.monotonic()
                    if cancel_started is not None and time.monotonic() - cancel_started > 3:
                        raise InterruptedError("OpenHands cancelled; partial workspace and SDK events retained")
                    limit = self.options.get("timeout_seconds")
                    if limit is not None and time.monotonic() - started > limit:
                        cancel_path.touch(exist_ok=True)
                        raise TimeoutError("OpenHands timed out; workspace retained")
                    if time.monotonic() - heartbeat >= 10:
                        ctx.emit_event("coder_backend_progress", backend="openhands", task_id=task_id,
                                       elapsed_seconds=round(time.monotonic() - started, 1), sdk_events=seen)
                        heartbeat = time.monotonic()
                    time.sleep(0.2)
            finally:
                if process.poll() is None:
                    try:
                        parent = psutil.Process(process.pid)
                        for child in parent.children(recursive=True):
                            try: child.kill()
                            except psutil.NoSuchProcess: pass
                        parent.kill()
                    except psutil.NoSuchProcess:
                        pass
                    process.wait(timeout=10)
                collect(force=True)
                ctx.emit_event("coder_backend_end", backend="openhands", task_id=task_id,
                               returncode=process.returncode, sdk_events=seen, log_path=str(log_path))
        if process.returncode or not final or final.get("kind") == "error" or final.get("status") != "finished":
            if user_interrupted and (final or {}).get("status") == "paused":
                raise InterruptedError(
                    f"OpenHands paused due to user pause or direction change; partial edits retained at {tree}; reuse task_id."
                )
            error = (final or {}).get("error") or log_path.read_text(encoding="utf-8", errors="replace")[-1800:]
            raise RuntimeError(f"OpenHands could not finish: {error}. Partial edits retained at {tree}; reuse task_id.")
        return {**self.changes(task_id, ctx), "backend": "openhands", "output": final.get("message", ""),
                "sdk_status": final.get("status"), "submissions": [], "log_path": str(log_path),
                "next_action": "Inspect changes; use prepare_coding_submission when a runnable version is ready."}

    def prepare(self, task_id, run, *, name: str = "", test_paths=None, data_paths=None, ctx):
        root, tree, data = self.session(task_id, Path(ctx.workspace))
        canonical_task_id = data["task_id"]
        all_files = [fn for fn in inventory(tree) if fn not in _EXCLUDED_FILES]
        code_files, normalized = prepare_submission_files(
            tree, all_files, run, self.root / "datasets", explicit_data_paths=data_paths or (),
        )
        if normalized.get("input_jobs") is not None:
            normalized["input_jobs"] = tuple(str(x).strip() for x in normalized["input_jobs"] if str(x).strip())
        if normalized.get("data_assets") is not None:
            normalized["data_assets"] = tuple(dict(a) for a in normalized["data_assets"])
        normalized.setdefault("timeout_seconds", ctx.config.plugins.harness.experiment_timeout_seconds)
        spec = ExperimentSpec(source_dir=str(tree), files=tuple(code_files), **normalized)
        if spec.entrypoint not in code_files or (spec.check_entrypoint and spec.check_entrypoint not in code_files):
            raise ValueError("Run entrypoint and checker must exist in the actual coding workspace")
        staged = inventory(tree)
        canonical = asdict(spec)
        canonical.pop("source_dir"); canonical.pop("files")
        rec = self.submit(
            canonical_task_id,
            str(tree),
            code_files,
            canonical,
            actor="subagent:coder",
            test_paths=test_paths,
            name=name,
            origin="coder_workspace",
        )
        data["published"] = {k: v for k, v in staged.items() if k in code_files}
        save_json(root / "session.json", data)
        return rec

    def tools(self, ctx):
        run_schema = {"type": "object", "properties": {
            "purpose": {"type": "string"}, "entrypoint": {"type": "string"},
            "protocol": {"type": "string"}, "data_version": {"type": "string"},
            "args": {"type": "array", "items": {"type": "string"}}, "seed": {"type": "integer"},
            "timeout_seconds": {"type": ["integer", "null"]}, "parent_id": {"type": ["string", "null"]},
            "check_entrypoint": {"type": ["string", "null"]}, "metrics_path": {"type": "string"},
            "module": {"type": "boolean"}, "check_runner": {"enum": ["auto", "pytest", "checks_json"]},
            "input_jobs": {"type": "array", "items": {"type": "string"}},
            "name": {"type": "string", "description": "Optional human experiment name, independent of code approval."}},
            "required": ["purpose", "entrypoint", "protocol", "data_version"], "additionalProperties": False}
        return [ToolDef("prepare_coding_submission", "Freeze actual OpenHands files with a researcher-specified run contract; returns unapproved code.",
            {"type": "object", "properties": {"task_id": {"type": "string"}, "run": run_schema, "name": {"type": "string"},
              "test_paths": {"type": "array", "items": {"type": "string"}}}, "required": ["task_id", "run"]},
            lambda task_id, run, name="", test_paths=None: json.dumps(self.prepare(task_id, run, name=name, test_paths=test_paths, ctx=ctx), ensure_ascii=False),
            permissions=("code.request",)),
            ToolDef("inspect_coding_workspace", "List actual files and changes in a persistent coding task workspace.",
                {"type": "object", "properties": {"task_id": {"type": "string"}, "file_path": {"type": "string"}}, "required": ["task_id"]},
                lambda task_id, file_path="": json.dumps(self.changes(task_id, ctx, file_path), ensure_ascii=False), permissions=("code.read",))]


def coding_factory(ctx, registry, options):
    return OpenHandsCoding(ctx.root / "coding", options)
