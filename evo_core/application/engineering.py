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
from .execution import _expand_workspace_files
from .run_feedback import failure_feedback
from .targets import get_ssh_manager, resolve_target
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
            cmd = record.get("command") or ()
            fb = failure_feedback(
                stderr,
                error=record.get("error", ""),
                python=cmd[0] if cmd else self.python,
                cwd=str(record.get("remote_workspace") or workspace),
                files=manifest,
                logs=logs,
                returncode=record.get("returncode"),
                stdout=stdout,
                source_root=self.ctx.workspace,
            )
            fb["target"] = record.get("target", "local")
            record["failure"] = fb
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

    def run(self, purpose, entrypoint="", files=None, args=None, kind="debug", wait=True, code="", target=None, env_name=""):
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

        expanded_files = _expand_workspace_files(self.ctx.workspace, list(files or [])) if files else []
        resolved_target, tcfg = resolve_target(self.ctx, target)

        selected = tuple(
            dict.fromkeys(expanded_files if inline_code.strip() else [entrypoint, *expanded_files])
        )
        for name in selected:
            # Match the workspace boundary for agent-authored files.
            path = self.ctx.sandbox.resolve_path(name)
            if not path.is_file():
                if resolved_target != "local":
                    raise ValueError(
                        f"Missing local workspace file for diagnostic 'files': {name} "
                        f"(`files` only snapshots files from the local workspace; for files already on remote target "
                        f"'{resolved_target}', read their remote path / EVO_SCRATCH_DIR in code or run via execute)"
                    )
                raise ValueError(f"Missing diagnostic input: {name}")
        manifest = self.artifacts.freeze(self.ctx.workspace, selected) if selected else {}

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
        from ..system.storage.environments import (
            apply_env_vars,
            resolve_env_paths,
            wrap_argv_activate,
        )

        rs = getattr(self.ctx, "research_system", None)
        env_store = getattr(rs, "environments", None) if rs is not None else None
        raw_env_name = str(env_name or "").strip()
        if env_store is not None:
            env_spec = env_store.resolve(env_name, target=resolved_target)
        elif raw_env_name and raw_env_name.lower() not in {"none", "system", "default_system"}:
            raise ValueError(f"Unknown environment: {env_name!r}. Environment registry is unavailable.")
        else:
            env_spec = None

        ws_dir = str(getattr(self.ctx, "workspace", None) or getattr(self, "workspace", None) or ".")
        resolved_local = (
            resolve_env_paths(env_spec, ws_dir, posix=False)
            if env_spec is not None and tcfg.kind == "local"
            else None
        )
        local_py = str((resolved_local or {}).get("python") or "").strip()
        py_exe = tcfg.remote_python if tcfg.kind == "ssh" and tcfg.remote_python else (local_py or self.python)
        command = [py_exe, entrypoint, *(args or [])]
        local_act = str((resolved_local or {}).get("activate_script") or "").strip()
        if tcfg.kind == "local" and local_act:
            command = wrap_argv_activate(command, local_act)
        effective_env_name = str((env_spec or {}).get("name") or "")
        record = {"id": run_id, "kind": kind, "purpose": purpose, "status": "running",
                  "target": resolved_target, "env_name": effective_env_name, "command": command, "manifest": manifest,
                  "study_id": self.ctx.study_id, "started_at": now()}
        self.save(root, record)
        self.ctx.emit_event("diagnostic_started", diagnostic_id=run_id, diagnostic_kind=kind, target=resolved_target)
        started = time.monotonic()

        mod_reg = getattr(self.ctx, "module_registry", None)
        has_diag_mod = mod_reg is not None and mod_reg.has_capability("diagnostic.run")
        provider_id = mod_reg.provider("diagnostic.run") if has_diag_mod else ""
        use_diag_module = has_diag_mod and (resolved_target != "local" or not str(provider_id).endswith("ssh_remote"))
        if use_diag_module or tcfg.kind == "ssh":
            def _run_remote_and_finalize():
                stdout_text = ""
                stderr_text = ""
                try:
                    if use_diag_module:
                        import base64
                        service = mod_reg.service("diagnostic.run")
                        files_b64 = {
                            rel_p: base64.b64encode(self.artifacts.read(bhash)).decode("ascii")
                            for rel_p, bhash in manifest.items()
                        }
                        diag_kwargs = dict(
                            run_id=run_id,
                            kind=kind,
                            purpose=purpose,
                            entrypoint=entrypoint,
                            code=inline_code,
                            manifest=dict(manifest),
                            files_b64=files_b64,
                            args=list(args or ()),
                            target=resolved_target,
                        )
                        if env_spec is not None:
                            diag_kwargs["environment"] = env_spec
                        res = service.run(**diag_kwargs)
                    else:
                        mgr = get_ssh_manager(self.ctx)
                        if mgr is None:
                            raise RuntimeError(f"SSH target '{resolved_target}' could not be initialized")
                        res = mgr.run_diagnostic(
                            resolved_target,
                            run_id=run_id,
                            manifest=manifest,
                            artifacts=self.artifacts,
                            entrypoint=entrypoint,
                            inline_code=inline_code,
                            args=list(args or ()),
                            environment=env_spec,
                        )
                    stdout_text = str(res.get("stdout", ""))
                    stderr_text = str(res.get("stderr", ""))
                    if res.get("remote_workspace"):
                        record["remote_workspace"] = str(res["remote_workspace"])
                    for out_rel, raw_b64 in (res.get("output_files") or {}).items():
                        import base64
                        dest = workspace / relative_path(out_rel)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(base64.b64decode(raw_b64))
                    record["status"] = str(res.get("status") or ("succeeded" if res.get("returncode") == 0 else "failed"))
                    if res.get("returncode") is not None:
                        record["returncode"] = res.get("returncode")
                    if res.get("error"):
                        record["error"] = str(res.get("error"))
                except Exception as exc:
                    record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                    stderr_text = stderr_text or f"{type(exc).__name__}: {exc}\n"
                (root / "stdout.log").write_bytes(stdout_text.encode("utf-8", errors="replace"))
                (root / "stderr.log").write_bytes(stderr_text.encode("utf-8", errors="replace"))
                self._finalize(root, workspace, record, manifest, started)

            if not wait:
                threading.Thread(target=_run_remote_and_finalize, daemon=True).start()
                return {
                    "id": run_id,
                    "kind": kind,
                    "purpose": purpose,
                    "status": "running",
                    "target": resolved_target,
                    "env_name": effective_env_name,
                    "study_id": self.ctx.study_id,
                    "reference": f"diagnostic:{run_id}",
                    "note": f"Running in background; query live status with read_evidence(reference='diagnostic:{run_id}') or wait with wait_for_evidence(experiments=['diagnostic:{run_id}'], wait_seconds=120).",
                }
            _run_remote_and_finalize()
            return {k: v for k, v in record.items() if k not in {"manifest", "command"}} | {
                "reference": f"diagnostic:{run_id}",
                "stdout_tail": self.tail(root / "stdout.log"), "stderr_tail": self.tail(root / "stderr.log"),
            }

        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8",
               "PYTHONUTF8": "1", "MPLBACKEND": "Agg"}
        for key in ("OPENAI_API_KEY", "CUSTOM_OPENAI_API_KEY", "DEEPSEEK_API_KEY"):
            env.pop(key, None)
        if resolved_local is not None:
            env = apply_env_vars(env, resolved_local)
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
                returncode = proc.wait()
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
                "target": resolved_target,
                "study_id": self.ctx.study_id,
                "reference": f"diagnostic:{run_id}",
                "note": f"Running in background; query live status with read_evidence(reference='diagnostic:{run_id}') or wait with wait_for_evidence(experiments=['diagnostic:{run_id}'], wait_seconds=120).",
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
                if record.get("started_at"):
                    from datetime import datetime, timezone
                    try:
                        st = datetime.fromisoformat(record["started_at"])
                        record["elapsed_seconds"] = round(max(0.0, (datetime.now(timezone.utc) - st).total_seconds()), 1)
                    except Exception:
                        pass
                out_tail = ""
                err_tail = ""
                if record.get("target", "local") != "local":
                    mgr = get_ssh_manager(self.ctx)
                    if mgr is not None and hasattr(mgr, "tail_diagnostic"):
                        try:
                            out_tail, err_tail = mgr.tail_diagnostic(record["target"], run_id)
                        except Exception:
                            out_tail = self.tail(root / "stdout.log") if (root / "stdout.log").is_file() else ""
                            err_tail = self.tail(root / "stderr.log") if (root / "stderr.log").is_file() else ""
                else:
                    out_tail = self.tail(root / "stdout.log") if (root / "stdout.log").is_file() else ""
                    err_tail = self.tail(root / "stderr.log") if (root / "stderr.log").is_file() else ""
                record["stdout_tail"] = out_tail
                record["stderr_tail"] = err_tail
                record["hint"] = (
                    f"Still running; poll live output again with read_evidence(reference='diagnostic:{run_id}') "
                    f"or wait with wait_for_evidence(experiments=['diagnostic:{run_id}'], wait_seconds=120)."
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
        fb = failure_feedback(
            stderr,
            error=record.get("error", ""),
            python=command[0] if command else self.python,
            cwd=str(record.get("remote_workspace") or workspace),
            files=record.get("manifest", {}),
            logs=logs,
            returncode=record.get("returncode"),
            source_root=self.ctx.workspace,
        )
        fb["target"] = record.get("target", "local")
        return fb
