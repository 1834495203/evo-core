"""Workspace Python checks with their own durable records and no experiment reservation."""

import json
import os
import re
import subprocess
import sys
import threading
import time
from uuid import uuid4

from ..sandbox import _terminate_tree
from .run_feedback import failure_feedback
from ..system.domain import now
from ..system.storage.artifacts import relative_path


class EngineeringRuns:
    def __init__(self, ctx, python_executable):
        self.ctx = ctx
        self.python = python_executable
        self.root = ctx.research_system.root / "engineering"
        self.artifacts = ctx.research_system.artifacts
        self._io_lock = threading.Lock()

    def _finalize(self, root, workspace, record, manifest, started):
        logs = {name: f"artifact:{self.artifacts.put((root / name).read_bytes())}"
                for name in ("stdout.log", "stderr.log")}
        outputs = [p.relative_to(workspace).as_posix() for p in (workspace / "outputs").rglob("*")
                   if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(workspace)]
        record.update(finished_at=now(), duration_seconds=round(time.monotonic() - started, 3),
                      logs=logs, outputs=outputs)
        if record["status"] != "succeeded":
            stderr = (root / "stderr.log").read_bytes()[-8000:].decode("utf-8", errors="replace")
            stdout = (root / "stdout.log").read_bytes()[-4000:].decode("utf-8", errors="replace")
            record["failure"] = failure_feedback(
                stderr, error=record.get("error", ""), python=self.python, cwd=str(workspace),
                files=manifest, logs=logs, returncode=record.get("returncode"),
                stdout=stdout, source_root=self.ctx.workspace,
            )
        self.save(root, record)
        self.ctx.emit_event("diagnostic_finished", diagnostic_id=record["id"], status=record["status"])

    def save(self, root, record):
        with self._io_lock:
            temporary = root / "record.tmp"
            temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(temporary, root / "record.json")

    def wait_for(self, run_ids, timeout_seconds=120):
        deadline = time.monotonic() + max(0, min(1800, int(timeout_seconds)))
        targets = [rid.removeprefix("diagnostic:") for rid in run_ids]
        while True:
            records = [self.read(rid, _wait_running=False) for rid in targets]
            if not any(r.get("status") == "running" for r in records) or time.monotonic() >= deadline:
                return records
            time.sleep(0.05)

    def run(self, purpose, entrypoint="", files=None, args=None, timeout_seconds=60, kind="debug", wait=True, code=""):
        if not purpose.strip():
            raise ValueError("A diagnostic needs a purpose")
        if kind not in {"environment", "setup", "test", "debug", "analysis"}:
            raise ValueError("Unsupported diagnostic kind")
        inline_code = str(code or "")
        if not inline_code.strip() and not str(entrypoint or "").strip():
            raise ValueError("Provide a Python entrypoint or inline code")
        if str(entrypoint or "").strip():
            entrypoint = relative_path(entrypoint).as_posix()
            if not entrypoint.endswith(".py"):
                raise ValueError("Diagnostic entrypoint must be a .py file")
        else:
            entrypoint = "_inline_diag.py"

        if inline_code.strip():
            selected = tuple(dict.fromkeys(files or []))
            for name in selected:
                path = self.ctx.sandbox.resolve_path(name)
                if not path.is_file():
                    raise ValueError(f"Missing diagnostic input: {name}")
            manifest = self.artifacts.freeze(self.ctx.workspace, selected) if selected else {}
        else:
            selected = tuple(dict.fromkeys([entrypoint, *(files or [])]))
            for name in selected:
                # Match the workspace boundary for agent-authored files.
                path = self.ctx.sandbox.resolve_path(name)
                if not path.is_file():
                    raise ValueError(f"Missing diagnostic input: {name}")
            manifest = self.artifacts.freeze(self.ctx.workspace, selected)

        run_id = self.run_id(self.ctx.tool_request_key)
        root = self.root / run_id
        root.mkdir(parents=True)
        workspace = root / "workspace"
        if manifest:
            self.artifacts.materialize(manifest, workspace)
        else:
            workspace.mkdir(parents=True, exist_ok=True)
        if inline_code.strip():
            inline_target = workspace / relative_path(entrypoint)
            inline_target.parent.mkdir(parents=True, exist_ok=True)
            inline_target.write_text(inline_code, encoding="utf-8")
        command = [self.python, entrypoint, *(args or [])]
        max_timeout = 600 if kind in {"setup", "analysis"} else 300
        timeout = min(max(1, timeout_seconds), max_timeout)
        wall_limit = self.ctx.config.plugins.budget.max_wall_seconds
        if self.ctx.config.plugins.budget.enabled and wall_limit is not None:
            timeout = min(timeout, max(1, wall_limit - (time.time() - self.ctx.state.started_at)))
        record = {"id": run_id, "kind": kind, "purpose": purpose, "status": "running",
                  "command": command, "manifest": manifest, "study_id": self.ctx.study_id,
                  "started_at": now(), "timeout_seconds": timeout}
        self.save(root, record)
        self.ctx.emit_event("diagnostic_started", diagnostic_id=run_id, diagnostic_kind=kind)
        started = time.monotonic()
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8",
               "PYTHONUTF8": "1", "MPLBACKEND": "Agg"}
        for key in ("OPENAI_API_KEY", "CUSTOM_OPENAI_API_KEY", "DEEPSEEK_API_KEY"):
            env.pop(key, None)
        popen_kwargs = {
            "cwd": workspace,
            "env": env,
            "start_new_session": os.name != "nt",
            "stdin": subprocess.DEVNULL,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

        stdout = (root / "stdout.log").open("wb")
        stderr = (root / "stderr.log").open("wb")
        try:
            proc = subprocess.Popen(command, stdout=stdout, stderr=stderr, **popen_kwargs)
        except OSError as exc:
            stdout.close()
            stderr.close()
            record.update(status="failed", error=str(exc))
            self._finalize(root, workspace, record, manifest, started)
            return {k: v for k, v in record.items() if k not in {"manifest", "command"}} | {
                "reference": f"diagnostic:{run_id}",
                "stdout_tail": self.tail(root / "stdout.log"), "stderr_tail": self.tail(root / "stderr.log"),
            }

        def _await_and_finalize():
            try:
                try:
                    returncode = proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    _terminate_tree(proc)
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait()
                    record.update(status="timed_out", error=f"Exceeded {timeout:.1f} seconds")
                else:
                    record.update(status="succeeded" if returncode == 0 else "failed", returncode=returncode)
            finally:
                stdout.close()
                stderr.close()
            self._finalize(root, workspace, record, manifest, started)

        if not wait:
            threading.Thread(target=_await_and_finalize, daemon=True).start()
            return {
                "id": run_id,
                "kind": kind,
                "purpose": purpose,
                "status": "running",
                "study_id": self.ctx.study_id,
                "timeout_seconds": timeout,
                "reference": f"diagnostic:{run_id}",
                "note": f"Running in background; wait for completion with wait_for_evidence(experiments=['diagnostic:{run_id}'], wait_seconds=120).",
            }

        _await_and_finalize()
        return {k: v for k, v in record.items() if k not in {"manifest", "command"}} | {
            "reference": f"diagnostic:{run_id}",
            "stdout_tail": self.tail(root / "stdout.log"), "stderr_tail": self.tail(root / "stderr.log"),
        }

    @staticmethod
    def run_id(request_key=None):
        return f"diag_{request_key[5:17] if request_key else uuid4().hex[:12]}"

    @staticmethod
    def tail(path):
        with path.open("rb") as fh:
            fh.seek(max(0, path.stat().st_size - 800))
            return fh.read().decode("utf-8", errors="replace")

    def read(self, run_id, file_path="", offset=0, max_chars=2000, *, _wait_running=True):
        if not re.fullmatch("diag_[a-f0-9]{12}", run_id):
            raise ValueError("Invalid diagnostic reference")
        root = self.root / run_id
        with self._io_lock:
            record = json.loads((root / "record.json").read_text(encoding="utf-8"))
        if record["study_id"] != self.ctx.study_id:
            raise ValueError("Diagnostic belongs to another study")
        if not file_path:
            if _wait_running and record["status"] == "running":
                deadline = time.monotonic() + 1.5
                while record["status"] == "running" and time.monotonic() < deadline:
                    time.sleep(0.05)
                    with self._io_lock:
                        record = json.loads((root / "record.json").read_text(encoding="utf-8"))
            if record["status"] in {"failed", "timed_out"} and "failure" not in record:
                record["failure"] = self.failure(record)
            if record["status"] == "running":
                record["stdout_tail"] = self.tail(root / "stdout.log") if (root / "stdout.log").is_file() else ""
                record["stderr_tail"] = self.tail(root / "stderr.log") if (root / "stderr.log").is_file() else ""
                record["hint"] = (
                    f"Still running; call wait_for_evidence(experiments=['diagnostic:{run_id}'], wait_seconds=120) "
                    "instead of polling read_evidence."
                )
            return record
        if file_path in record.get("logs", {}):
            data = self.artifacts.read(record["logs"][file_path].removeprefix("artifact:"))
        else:
            target = root / "workspace" / relative_path(file_path)
            if (file_path not in record.get("outputs", []) or target.is_symlink()
                    or not target.resolve().is_relative_to(root.resolve())):
                raise ValueError("Unknown diagnostic output")
            with target.open("rb") as fh:
                fh.seek(max(0, offset))
                page = fh.read(max_chars)
            size = target.stat().st_size
            return {"content": page.decode("utf-8", errors="replace"), "total_bytes": size,
                    "next_offset": offset + len(page) if offset + len(page) < size else None}
        page = data[offset:offset + max_chars]
        return {"content": page.decode("utf-8", errors="replace"), "total_bytes": len(data),
                "next_offset": offset + len(page) if offset + len(page) < len(data) else None}

    def recent(self, limit):
        paths = sorted(self.root.glob("diag_*/record.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        results = []
        for path in paths:
            with self._io_lock:
                record = json.loads(path.read_text(encoding="utf-8"))
            if record["study_id"] != self.ctx.study_id:
                continue
            item = {k: record[k] for k in ("id", "kind", "purpose", "status")} | {
                "reference": f"diagnostic:{record['id']}"}
            if record["status"] in {"failed", "timed_out"}:
                item["failure"] = record.get("failure") or self.failure(record)
            results.append(item)
            if len(results) >= limit:
                break
        return results

    def failure(self, record):
        """Build concise feedback from a durable diagnostic receipt."""
        stderr = ""
        logs = record.get("logs") or {}
        if logs.get("stderr.log", "").startswith("artifact:"):
            try:
                stderr = self.artifacts.read(logs["stderr.log"].removeprefix("artifact:"))[-8000:].decode(
                    "utf-8", errors="replace")
            except (OSError, ValueError):
                pass
        command = record.get("command") or ()
        workspace = self.root / record["id"] / "workspace"
        return failure_feedback(stderr, error=record.get("error", ""),
                                python=command[0] if command else self.python,
                                cwd=str(workspace), files=record.get("manifest", {}), logs=logs,
                                returncode=record.get("returncode"),
                                source_root=self.ctx.workspace)
