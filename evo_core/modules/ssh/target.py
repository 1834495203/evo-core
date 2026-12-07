"""High-level SSH remote target execution, diagnostics, dataset probe, and sync."""

from __future__ import annotations

import base64
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import posixpath
import shlex
import stat
import threading
import time
from typing import Any, Callable
from uuid import uuid4

from ...config import TargetConfig
from ...system.domain import ExecutionResult, Job, checks_passed, digest, document, encode
from ...system.storage.artifacts import ArtifactStore, relative_path
from ...system.storage.sqlite import SqliteResearchStore
from .transport import (
    ParamikoTransport,
    SSHTransport,
    _METADATA_ARTIFACTS,
    _REMOTE_LAUNCHER_SCRIPT,
    _is_missing_path_error,
    _is_transport_drop,
    _remap_remote_text,
    _rjoin,
    current_transport_factory,
)


class SSHRemoteTarget:
    """High-level execution, diagnostic, dataset probe, and sync operations for one SSH target."""

    def __init__(
        self,
        name: str,
        config: TargetConfig,
        *,
        password: str | None = None,
        transport_factory: Callable[[str, TargetConfig, str | None], SSHTransport] | None = None,
        cancellation: Any | None = None,
    ):
        self.name = name
        self.config = config
        self.password = password
        self._transport_factory = transport_factory
        self.cancellation = cancellation
        self._lock = threading.RLock()
        self._transport: SSHTransport | None = None
        self._resolved_root: str | None = None
        self._cached_card: dict[str, Any] | None = None
        self._active_run_dirs: set[str] = set()
        self._active_job_workspaces: dict[str, str] = {}
        self._closing: bool = False

    def _get_transport(self) -> SSHTransport:
        with self._lock:
            if self._transport is None:
                factory = self._transport_factory or current_transport_factory()
                if factory is not None:
                    self._transport = factory(self.name, self.config, self.password)
                else:
                    self._transport = ParamikoTransport(self.config, self.password, cancellation=self.cancellation)
                self._transport.connect()
            return self._transport

    def _reconnect_transport(self) -> SSHTransport:
        with self._lock:
            old = self._transport
            self._transport = None
        if old is not None:
            try:
                old.close()
            except Exception:
                pass
        return self._get_transport()

    def _remote_root(self) -> str:
        with self._lock:
            if self._resolved_root is None:
                tr = self._get_transport()
                self._resolved_root = tr.resolve_path(self.config.remote_root or "~/.evo_remote")
            return self._resolved_root

    def _base_env(self, *, seed: int | None = None) -> dict[str, str]:
        remote_root = self._remote_root()
        env = {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1",
            "MPLBACKEND": "Agg",
            "EVO_REMOTE_ROOT": remote_root,
            "EVO_SCRATCH_DIR": _rjoin(remote_root, "scratch"),
        }
        if self.config.gpu_ids:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(self.config.gpu_ids)
        for k, v in (self.config.env or {}).items():
            env[str(k)] = str(v)
        if seed is not None:
            env["EVO_EXPERIMENT_SEED"] = str(seed)
        return env

    def _sync_blob(self, tr: SSHTransport, blob_hash: str, data_loader: Callable[[], bytes]) -> str:
        blob_remote = _rjoin(self._remote_root(), "blobs", blob_hash[:2], blob_hash)
        if not tr.exists(blob_remote):
            tr.put_bytes(blob_remote, data_loader())
        return blob_remote

    def sync_manifest(self, manifest: dict[str, str], artifacts: ArtifactStore, dest_workspace: str) -> None:
        tr = self._get_transport()
        tr.mkdir_p(dest_workspace)
        for rel_path, blob_hash in sorted(manifest.items()):
            clean_rel = relative_path(rel_path).as_posix()
            blob_remote = self._sync_blob(tr, blob_hash, lambda h=blob_hash: artifacts.read(h))
            tr.link_or_copy(blob_remote, _rjoin(dest_workspace, clean_rel))

    def environment_card(self) -> dict[str, Any]:
        with self._lock:
            if self._cached_card is not None:
                return dict(self._cached_card)
        tr = self._get_transport()
        py = self.config.remote_python or "python3"
        probe = (
            "import json, platform, os, shutil\n"
            "tc = [b for b in ('gcc', 'g++', 'clang', 'cmake', 'make', 'cargo', 'nvcc', 'nvidia-smi') if shutil.which(b)]\n"
            "print(json.dumps({'os': platform.platform(), 'python': platform.python_version(), 'cpus': os.cpu_count(), 'toolchains': tc}))"
        )
        remote_root = self._remote_root()
        rc, out, _ = tr.exec_command(
            shlex.join([py, "-B", "-c", probe]),
            timeout=15,
            env=self._base_env(),
        )
        info: dict[str, Any] = {
            "remote_root": remote_root,
            "scratch_dir": _rjoin(remote_root, "scratch"),
        }
        if self.config.gpu_ids:
            info["gpus"] = ",".join(self.config.gpu_ids)
        if rc == 0 and out.strip():
            try:
                parsed = json.loads(out.strip().splitlines()[-1])
                if isinstance(parsed, dict):
                    info.update(parsed)
                    with self._lock:
                        self._cached_card = dict(info)
                    return info
            except json.JSONDecodeError:
                pass
        return info

    def _read_tail_text(self, tr: SSHTransport, remote_path: str, max_bytes: int = 1600) -> str:
        tail_fn = getattr(tr, "get_tail_bytes", None)
        if callable(tail_fn):
            raw = tail_fn(remote_path, max_bytes=max_bytes)
        elif tr.exists(remote_path):
            raw = tr.get_bytes(remote_path)[-max(0, int(max_bytes)):]
        else:
            raw = b""
        return raw.decode("utf-8", errors="replace")

    def tail_remote_workspace(self, remote_ws: str, max_bytes: int = 1600) -> tuple[str, str]:
        try:
            tr = self._get_transport()
            out = _remap_remote_text(self._read_tail_text(tr, _rjoin(remote_ws, "stdout.log"), max_bytes), remote_ws)
            err = _remap_remote_text(self._read_tail_text(tr, _rjoin(remote_ws, "stderr.log"), max_bytes), remote_ws)
            return out, err
        except Exception:
            return "", ""

    def tail_diagnostic(self, run_id: str, max_bytes: int = 1600) -> tuple[str, str]:
        remote_ws = _rjoin(self._remote_root(), "diagnostics", run_id, "workspace")
        return self.tail_remote_workspace(remote_ws, max_bytes=max_bytes)

    def tail_job(self, job_id: str, max_bytes: int = 1600) -> tuple[str, str]:
        with self._lock:
            remote_ws = self._active_job_workspaces.get(job_id)
        if not remote_ws:
            remote_ws = _rjoin(self._remote_root(), "runs", job_id, "workspace")
        return self.tail_remote_workspace(remote_ws, max_bytes=max_bytes)

    def resolve_env_paths(self, env_spec: dict[str, Any] | None) -> dict[str, Any] | None:
        if not env_spec:
            return None
        from ...system.storage.environments import resolve_env_paths as _resolve_env_paths

        tr = self._get_transport()
        scratch = _rjoin(self._remote_root(), "scratch")
        expanded = dict(env_spec)

        def _expand_tilde(raw: str) -> str:
            txt = str(raw or "").strip()
            if not txt:
                return ""
            if txt == "~" or txt.startswith("~/"):
                return tr.resolve_path(txt)
            return txt

        expanded["python"] = _expand_tilde(str(expanded.get("python") or ""))
        expanded["activate_script"] = _expand_tilde(str(expanded.get("activate_script") or ""))
        expanded["path_prepend"] = [
            _expand_tilde(str(p)) for p in (expanded.get("path_prepend") or ()) if str(p).strip()
        ]
        return _resolve_env_paths(expanded, scratch, posix=True)

    def check_remote_file(self, remote_path: str) -> bool:
        raw = str(remote_path or "").strip()
        if not raw:
            return False
        tr = self._get_transport()
        target = tr.resolve_path(raw) if (raw == "~" or raw.startswith("~/")) else raw
        return bool(tr.exists(target) and not tr.is_dir(target))

    def _merge_launcher_env(
        self,
        base_env: dict[str, str],
        env_spec: dict[str, Any] | None,
    ) -> dict[str, str]:
        merged = dict(base_env)
        if not env_spec:
            return merged
        for k, v in (env_spec.get("env") or {}).items():
            merged[str(k)] = str(v)
        if env_spec.get("name"):
            merged["EVO_ENV_NAME"] = str(env_spec["name"])
        return merged

    def _prepare_exec(
        self,
        tr: SSHTransport,
        command: str,
        env_spec: dict[str, Any] | None,
        *,
        seed: int | None = None,
    ) -> tuple[str, dict[str, str]]:
        resolved = self.resolve_env_paths(env_spec)
        run_env = self._merge_launcher_env(self._base_env(seed=seed), resolved)
        if not resolved:
            return command, run_env
        act = str(resolved.get("activate_script") or "").strip()
        prepend = [str(p).strip() for p in (resolved.get("path_prepend") or ()) if str(p).strip()]
        if isinstance(tr, ParamikoTransport):
            parts: list[str] = []
            if act:
                parts.append(f". {shlex.quote(act)}")
            if prepend:
                joined = ":".join(prepend)
                parts.append(f'export PATH={shlex.quote(joined)}:"$PATH"')
            parts.append(command)
            return " && ".join(parts), run_env
        if prepend:
            path_key = "PATH"
            existing = run_env.get("PATH", "")
            if not existing:
                for k, v in os.environ.items():
                    if k.upper() == "PATH":
                        path_key = k
                        existing = v
                        break
            existing_parts = [p for p in existing.split(os.pathsep) if p] if existing else []
            merged_parts: list[str] = []
            for p in [*prepend, *existing_parts]:
                if p not in merged_parts:
                    merged_parts.append(p)
            run_env[path_key] = os.pathsep.join(merged_parts)
        if act and os.name != "nt":
            from ...system.storage.environments import wrap_shell_activate

            command = wrap_shell_activate(command, act)
        return command, run_env

    def execute(
        self,
        command: str,
        *,
        timeout: int | None = None,
        environment: dict[str, Any] | None = None,
    ) -> tuple[int, str]:
        tr = self._get_transport()
        scratch = _rjoin(self._remote_root(), "scratch")
        tr.mkdir_p(scratch)
        eff_cmd, run_env = self._prepare_exec(tr, command, environment)
        rc, stdout, stderr = tr.exec_command(
            eff_cmd,
            cwd=scratch,
            timeout=None,
            env=run_env,
        )
        stdout = _remap_remote_text(stdout, scratch)
        stderr = _remap_remote_text(stderr, scratch)
        parts: list[str] = []
        if stdout:
            parts.append(stdout.rstrip())
        if stderr:
            parts.append(f"[stderr]\n{stderr.rstrip()}")
        if rc != 0:
            parts.append(f"[exit_code={rc}]")
        output = "\n".join(parts) if parts else f"(no output, exit_code={rc})"
        if len(output) > 24000:
            output = output[:11500] + "\n...[truncated]...\n" + output[-11500:]
        return rc, output

    def _resolve_scratch_rel(self, rel_path: str) -> str:
        import posixpath

        raw = str(rel_path or ".").strip().replace("\\", "/")
        if raw.startswith("/") or raw == "~" or raw.startswith("~/"):
            raise ValueError(f"Remote path must be relative to workspace: {rel_path}")
        norm = posixpath.normpath(raw)
        if norm == ".." or norm.startswith("../"):
            raise ValueError(f"Path escapes remote workspace: {rel_path}")
        return "." if norm in {"", "."} else norm

    def list_dir(self, path: str = ".") -> str:
        rel = self._resolve_scratch_rel(path)
        tr = self._get_transport()
        scratch = _rjoin(self._remote_root(), "scratch")
        tr.mkdir_p(scratch)
        target = scratch if rel == "." else _rjoin(scratch, rel)
        if not tr.exists(target):
            return f"Error: path does not exist: {path}"
        if not tr.is_dir(target):
            sz = tr.stat_size(target)
            return f"{rel} ({sz if sz is not None else 0} bytes)"
        items = tr.list_files(target)
        dirs: set[str] = set()
        files: dict[str, int] = {}
        for item_rel, sz in items:
            norm = item_rel.replace("\\", "/").strip("/")
            if not norm:
                continue
            head = norm.split("/", 1)[0]
            if head in {"__pycache__", ".git"}:
                continue
            if "/" in norm:
                dirs.add(head)
            else:
                files[head] = sz
        entries = [(d, True, 0) for d in sorted(dirs, key=str.lower)] + [
            (f, False, files[f]) for f in sorted(files, key=str.lower)
        ]
        if not entries:
            return f"(empty directory: {rel})"
        lines = [f"{name}/" if is_dir else f"{name}  ({sz} bytes)" for name, is_dir, sz in entries[:200]]
        if len(entries) > 200:
            lines.append(f"... ({len(entries) - 200} more entries)")
        return "\n".join(lines)

    def read_text_lines(self, file_path: str, offset: int = 0, limit: int = 250) -> str:
        rel = self._resolve_scratch_rel(file_path)
        tr = self._get_transport()
        scratch = _rjoin(self._remote_root(), "scratch")
        tr.mkdir_p(scratch)
        target = scratch if rel == "." else _rjoin(scratch, rel)
        if not tr.exists(target) or tr.is_dir(target):
            return f"Error: file not found on remote target: {file_path}"
        data = tr.get_bytes(target)
        raw = data.decode("utf-8", errors="replace").splitlines()
        total = len(raw)
        start = max(0, int(offset))
        count = max(1, min(600, int(limit)))
        sliced = raw[start : start + count]
        body = "\n".join(f"{start + i + 1}: {line}" for i, line in enumerate(sliced))
        if len(body) > 28_000:
            body = body[:28_000] + "\n... (output truncated by byte cap)"
        return f"[{rel}: lines {start + 1}-{start + len(sliced)} of {total}]\n{body}"

    def search_text(
        self,
        query: str,
        path: str = ".",
        limit: int = 12,
        case_sensitive: bool = False,
    ) -> dict[str, Any]:
        rel = self._resolve_scratch_rel(path)
        tr = self._get_transport()
        scratch = _rjoin(self._remote_root(), "scratch")
        tr.mkdir_p(scratch)
        py = self.config.remote_python or "python3"
        script = (
            "import json, os, re, sys\n"
            "query, root_arg, limit_s, cs_s = sys.argv[1:5]\n"
            "limit = max(1, min(25, int(limit_s)))\n"
            "pat = re.compile(re.escape(query), 0 if cs_s == '1' else re.IGNORECASE)\n"
            "skip = {'.git', '.research_modules', '.runtime', '.evo_run', '__pycache__', '.venv', 'venv', 'node_modules'}\n"
            "if not os.path.exists(root_arg): print(json.dumps({'error': f'Path not found: {root_arg}'})); sys.exit(0)\n"
            "paths = [root_arg] if os.path.isfile(root_arg) else []\n"
            "if os.path.isdir(root_arg):\n"
            "    for r, dirs, names in os.walk(root_arg, followlinks=False):\n"
            "        dirs[:] = sorted(d for d in dirs if d not in skip and not d.startswith('.'))\n"
            "        for n in sorted(names): paths.append(os.path.join(r, n))\n"
            "results, scanned, scanned_bytes = [], 0, 0\n"
            "for p in paths:\n"
            "    if scanned >= 500 or scanned_bytes >= 40_000_000:\n"
            "        print(json.dumps({'matches': results, 'truncated': True, 'scan_limit_reached': True, 'files_scanned': scanned})); sys.exit(0)\n"
            "    try:\n"
            "        sz = os.path.getsize(p)\n"
            "        if sz > (40_000_000 if os.path.isfile(root_arg) else 2_000_000): continue\n"
            "        raw = open(p, 'rb').read()\n"
            "    except OSError: continue\n"
            "    scanned += 1; scanned_bytes += len(raw)\n"
            "    if b'\\x00' in raw: continue\n"
            "    text = raw.decode('utf-8', errors='replace')\n"
            "    relp = os.path.relpath(p, '.').replace('\\\\', '/')\n"
            "    off = 0\n"
            "    for ln, line in enumerate(text.splitlines(True), 1):\n"
            "        for m in pat.finditer(line):\n"
            "            s = max(0, m.start() - 80); e = min(len(line), m.end() + 90)\n"
            "            results.append({'reference': relp, 'line': ln, 'column': m.start() + 1, 'match_offset': off + m.start(), 'read_offset': off + s, 'preview': line[s:e].rstrip()})\n"
            "            if len(results) == limit:\n"
            "                print(json.dumps({'matches': results, 'truncated': True, 'files_scanned': scanned})); sys.exit(0)\n"
            "        off += len(line)\n"
            "print(json.dumps({'matches': results, 'truncated': False, 'files_scanned': scanned}))\n"
        )
        helper_name = ".evo_search_helper.py"
        tr.put_bytes(_rjoin(scratch, helper_name), script.encode("utf-8"))
        rc, out, err = tr.exec_command(
            shlex.join([py, "-B", helper_name, query, rel, str(int(limit)), "1" if case_sensitive else "0"]),
            cwd=scratch,
            timeout=45,
            env=self._base_env(),
        )
        if rc != 0:
            raise RuntimeError(f"Remote search_text failed: {(err or out).strip()}")
        parsed = json.loads(out.strip() or "{}")
        if "error" in parsed:
            raise FileNotFoundError(parsed["error"])
        return parsed

    def probe_remote_dataset(self, remote_path: str) -> dict[str, Any]:
        tr = self._get_transport()
        resolved = tr.resolve_path(remote_path)
        if not tr.exists(resolved):
            raise ValueError(f"Remote dataset path not found on target '{self.name}': {remote_path}")
        if tr.is_dir(resolved):
            files = tr.list_files(resolved)
            file_count = len(files)
            total_size = sum(sz for _, sz in files)
            sample = [(rel, sz) for rel, sz in files[:64]]
        else:
            sz = tr.stat_size(resolved)
            if sz is None:
                raise ValueError(f"Unreadable remote dataset path on '{self.name}': {remote_path}")
            file_count = 1
            total_size = sz
            sample = [(posixpath.basename(resolved), sz)]
        meta_digest = hashlib.sha256(
            json.dumps(
                {"target": self.name, "path": resolved, "files": file_count, "bytes": total_size, "sample": sample},
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        return {
            "remote_path": resolved,
            "file_count": file_count,
            "size_bytes": total_size,
            "sha256": meta_digest,
        }

    def _poll_detached_run(self, tr: SSHTransport, run_dir: str) -> tuple[SSHTransport, dict[str, Any]]:
        done_file = _rjoin(run_dir, "_evo_done.json")
        poll_sleep = 0.05
        cancel_sent = False
        cancel_deadline: float | None = None
        reconnect_waits = (0.2, 1.0, 2.0, 4.0, 8.0, 8.0)
        consecutive_drops = 0
        cur_tr: SSHTransport | None = tr
        while True:
            try:
                if cur_tr is None:
                    cur_tr = self._reconnect_transport()
                if cur_tr.exists(done_file):
                    return cur_tr, json.loads(cur_tr.get_bytes(done_file).decode("utf-8"))
                consecutive_drops = 0
                cancelled = self._closing or (self.cancellation is not None and getattr(self.cancellation, "cancelled", False))
                if cancelled:
                    if not cancel_sent:
                        cur_tr.put_bytes(_rjoin(run_dir, "_evo_cancel"), b"1")
                        cancel_sent = True
                        cancel_deadline = time.monotonic() + 5.0
                    elif cancel_deadline is not None and time.monotonic() >= cancel_deadline:
                        return cur_tr, {"returncode": None, "cancelled": True, "error": "Execution cancelled"}
                    time.sleep(0.1)
                    continue
            except Exception as exc:
                if not _is_transport_drop(exc) or self._closing or consecutive_drops >= len(reconnect_waits):
                    raise
                delay = reconnect_waits[consecutive_drops]
                consecutive_drops += 1
                cur_tr = None
                time.sleep(delay)
                continue
            time.sleep(poll_sleep)
            poll_sleep = min(0.5, poll_sleep * 1.5)

    def run_diagnostic(
        self,
        *,
        run_id: str,
        manifest: dict[str, str] | None = None,
        artifacts: ArtifactStore | None = None,
        files_bytes: dict[str, bytes] | None = None,
        entrypoint: str,
        inline_code: str = "",
        args: list[str] | tuple[str, ...] = (),
        timeout_seconds: int | None = None,
        environment: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        tr = self._get_transport()
        remote_dir = _rjoin(self._remote_root(), "diagnostics", run_id)
        remote_ws = _rjoin(remote_dir, "workspace")
        tr.mkdir_p(remote_ws)
        if manifest and artifacts is not None:
            self.sync_manifest(manifest, artifacts, remote_ws)
        for rel_path, raw in sorted((files_bytes or {}).items()):
            clean_rel = relative_path(rel_path).as_posix()
            bhash = digest(raw)
            blob_remote = self._sync_blob(tr, bhash, lambda d=raw: d)
            tr.link_or_copy(blob_remote, _rjoin(remote_ws, clean_rel))
        if inline_code.strip():
            tr.put_bytes(_rjoin(remote_ws, entrypoint), inline_code.encode("utf-8"))
        resolved_env = self.resolve_env_paths(environment)
        spawn_py = self.config.remote_python or "python3"
        effective_py = str((resolved_env or {}).get("python") or "").strip() or spawn_py
        command = [effective_py, "-B", "-X", "utf8", entrypoint, *(str(a) for a in args)]
        run_env = self._merge_launcher_env(self._base_env(), resolved_env)
        spec_payload = {
            "workspace": remote_ws,
            "command": command,
            "timeout_seconds": None,
            "env": run_env,
            "path_prepend": list((resolved_env or {}).get("path_prepend") or ()),
            "activate_script": str((resolved_env or {}).get("activate_script") or ""),
        }
        tr.put_bytes(_rjoin(remote_dir, "_evo_spec.json"), json.dumps(spec_payload).encode("utf-8"))
        tr.put_bytes(_rjoin(remote_dir, "_evo_launcher.py"), _REMOTE_LAUNCHER_SCRIPT.encode("utf-8"))
        tr.put_bytes(_rjoin(remote_dir, "_evo_spawn.py"), _REMOTE_SPAWN_SCRIPT.encode("utf-8"))

        spawn_rc, spawn_out, spawn_err = tr.exec_command(
            shlex.join([spawn_py, "-B", "_evo_spawn.py"]),
            cwd=remote_dir,
            timeout=30,
            env=self._base_env(),
        )
        if spawn_rc != 0:
            return {
                "status": "failed",
                "returncode": spawn_rc,
                "error": f"Failed to launch remote diagnostic: {spawn_err or spawn_out}",
                "stdout": "",
                "stderr": spawn_err or spawn_out,
                "output_files": {},
                "remote_workspace": remote_ws,
            }

        with self._lock:
            self._active_run_dirs.add(remote_dir)
        try:
            tr, done_info = self._poll_detached_run(tr, remote_dir)
        finally:
            with self._lock:
                self._active_run_dirs.discard(remote_dir)

        stdout_bytes = tr.get_bytes(_rjoin(remote_ws, "stdout.log")) if tr.exists(_rjoin(remote_ws, "stdout.log")) else b""
        stderr_bytes = tr.get_bytes(_rjoin(remote_ws, "stderr.log")) if tr.exists(_rjoin(remote_ws, "stderr.log")) else b""
        stdout = _remap_remote_text(stdout_bytes.decode("utf-8", errors="replace"), remote_ws)
        stderr = _remap_remote_text(stderr_bytes.decode("utf-8", errors="replace"), remote_ws)

        output_files: dict[str, str] = {}
        outputs_dir = _rjoin(remote_ws, "outputs")
        if tr.exists(outputs_dir):
            fetched = 0
            for rel, sz in tr.list_files(outputs_dir):
                if sz <= 2_000_000 and fetched + sz <= 5_000_000:
                    data = tr.get_bytes(_rjoin(outputs_dir, rel))
                    output_files[f"outputs/{rel}"] = base64.b64encode(data).decode("ascii")
                    fetched += sz

        rc = done_info.get("returncode")
        error = str(done_info.get("error") or "")
        return {
            "status": "succeeded" if (rc == 0 and not error) else "failed",
            "returncode": rc,
            "error": error,
            "stdout": stdout,
            "stderr": stderr,
            "output_files": output_files,
            "remote_workspace": remote_ws,
        }

    def _stage_inputs(
        self,
        job: Job,
        store: SqliteResearchStore,
        artifacts: ArtifactStore,
        remote_ws: str,
    ) -> dict[str, str]:
        tr = self._get_transport()
        staged_sizes: dict[str, str] = {}

        for asset in tuple(job.spec.get("data_assets") or ()):
            mount = relative_path(asset["mount_path"]).as_posix()
            dst = _rjoin(remote_ws, mount)
            if asset.get("location") == "remote":
                if asset.get("target") != self.name:
                    raise ValueError(
                        f"Remote dataset '{asset.get('name') or asset.get('id')}' belongs to target "
                        f"'{asset.get('target')}', not '{self.name}'"
                    )
                tr.symlink_or_copy(tr.resolve_path(asset["remote_path"]), dst)
                staged_sizes[mount] = f"remote:{asset.get('sha256', '')}"
            else:
                blob_root = Path(asset["blob_root"]) if asset.get("blob_root") else None
                if blob_root is not None and blob_root.exists():
                    if asset.get("kind") == "file" and (blob_root / "data.bin").is_file():
                        data = (blob_root / "data.bin").read_bytes()
                        bhash = digest(data)
                        blob_remote = self._sync_blob(tr, bhash, lambda d=data: d)
                        tr.link_or_copy(blob_remote, dst)
                        staged_sizes[mount] = bhash
                    else:
                        for rel_member in sorted((asset.get("files") or {}).keys()):
                            member_path = blob_root / rel_member
                            if member_path.is_file():
                                data = member_path.read_bytes()
                                bhash = digest(data)
                                blob_remote = self._sync_blob(tr, bhash, lambda d=data: d)
                                mrel = f"{mount}/{rel_member}"
                                tr.link_or_copy(blob_remote, _rjoin(remote_ws, mrel))
                                staged_sizes[mrel] = bhash
                elif asset.get("source_path"):
                    src_path = Path(asset["source_path"])
                    if src_path.is_file():
                        data = src_path.read_bytes()
                        bhash = digest(data)
                        blob_remote = self._sync_blob(tr, bhash, lambda d=data: d)
                        tr.link_or_copy(blob_remote, dst)
                        staged_sizes[mount] = bhash
                    elif src_path.is_dir():
                        for item in sorted(src_path.rglob("*")):
                            if item.is_file() and not item.is_symlink():
                                rel = item.relative_to(src_path).as_posix()
                                data = item.read_bytes()
                                bhash = digest(data)
                                blob_remote = self._sync_blob(tr, bhash, lambda d=data: d)
                                mrel = f"{mount}/{rel}"
                                tr.link_or_copy(blob_remote, _rjoin(remote_ws, mrel))
                                staged_sizes[mrel] = bhash

        input_jobs = tuple(job.spec.get("input_jobs") or ())
        if not input_jobs:
            return staged_sizes

        input_meta: list[dict[str, Any]] = []
        own_metrics_path = relative_path(job.spec.get("metrics_path", "outputs/metrics.json")).as_posix()

        for input_id in input_jobs:
            src_job = store.get_job(input_id)
            res = src_job.result or {}
            archived = res.get("artifacts") or {}
            remote_arts = res.get("remote_artifacts") or {}
            input_meta.append({
                "job_id": src_job.id,
                "name": src_job.spec.get("name", ""),
                "purpose": (src_job.spec or {}).get("purpose", ""),
                "status": src_job.status,
                "checks_passed": checks_passed(src_job),
                "metrics": res.get("metrics", {}),
                "artifacts": sorted(archived.keys()),
                "remote_artifacts": sorted(remote_arts.keys()),
            })
            for rel_name, blob_hash in archived.items():
                if rel_name in _METADATA_ARTIFACTS:
                    continue
                blob_remote = self._sync_blob(tr, blob_hash, lambda h=blob_hash: artifacts.read(h))
                short = rel_name[len("outputs/"):] if rel_name.startswith("outputs/") else rel_name
                short_rel = relative_path(short).as_posix()
                for mount_root in ("inputs", "results"):
                    mount_rel = f"{mount_root}/{input_id}/{short_rel}"
                    tr.link_or_copy(blob_remote, _rjoin(remote_ws, mount_rel))
                    staged_sizes[mount_rel] = blob_hash
                if (
                    rel_name.startswith(("outputs/", "results/"))
                    and rel_name != own_metrics_path
                    and rel_name not in job.manifest
                ):
                    orig_rel = relative_path(rel_name).as_posix()
                    tr.link_or_copy(blob_remote, _rjoin(remote_ws, orig_rel))
                    staged_sizes[orig_rel] = blob_hash

            if (src_job.spec.get("target") or "local") == self.name:
                for rel_name, meta in remote_arts.items():
                    if not isinstance(meta, dict) or not meta.get("remote_path"):
                        continue
                    src_rpath = str(meta["remote_path"])
                    if not tr.exists(src_rpath):
                        continue
                    short = rel_name[len("outputs/"):] if rel_name.startswith("outputs/") else rel_name
                    short_rel = relative_path(short).as_posix()
                    tag = f"remote:{meta.get('size_bytes', '')}"
                    for mount_root in ("inputs", "results"):
                        mount_rel = f"{mount_root}/{input_id}/{short_rel}"
                        tr.link_or_copy(src_rpath, _rjoin(remote_ws, mount_rel))
                        staged_sizes[mount_rel] = tag
                    if (
                        rel_name.startswith(("outputs/", "results/"))
                        and rel_name != own_metrics_path
                        and rel_name not in job.manifest
                    ):
                        orig_rel = relative_path(rel_name).as_posix()
                        tr.link_or_copy(src_rpath, _rjoin(remote_ws, orig_rel))
                        staged_sizes[orig_rel] = tag

        manifest_bytes = encode({"jobs": input_meta}).encode("utf-8")
        tr.put_bytes(_rjoin(remote_ws, "inputs/input_jobs.json"), manifest_bytes)
        staged_sizes["inputs/input_jobs.json"] = digest(manifest_bytes)
        return staged_sizes

    def execute_job(
        self,
        job: Job,
        store: SqliteResearchStore,
        artifacts: ArtifactStore,
        *,
        max_archive_bytes: int | None = None,
    ) -> ExecutionResult:
        tr = self._get_transport()
        run_dir = _rjoin(self._remote_root(), "runs", job.id)
        if tr.exists(run_dir):
            run_dir = _rjoin(self._remote_root(), "runs", f"{job.id}_{uuid4().hex[:6]}")
        remote_ws = _rjoin(run_dir, "workspace")
        tr.mkdir_p(remote_ws)

        self.sync_manifest(job.manifest, artifacts, remote_ws)
        staged = self._stage_inputs(job, store, artifacts, remote_ws)

        resolved_env = self.resolve_env_paths(job.spec.get("environment") or None)
        spawn_py = self.config.remote_python or "python3"
        effective_py = str((resolved_env or {}).get("python") or "").strip() or spawn_py
        custom_cmd = tuple(job.spec.get("command") or ())
        if custom_cmd:
            command = [effective_py if str(tok) == "{python}" else str(tok) for tok in custom_cmd] + [
                str(a) for a in (job.spec.get("args") or ())
            ]
        else:
            entry = (
                ["-m", job.spec["entrypoint"][:-3].replace("/", ".")]
                if job.spec.get("module")
                else [job.spec["entrypoint"]]
            )
            command = [effective_py, *entry, *(str(a) for a in (job.spec.get("args") or ()))]

        run_env = self._merge_launcher_env(self._base_env(seed=int(job.spec.get("seed", 0))), resolved_env)
        spec_payload = {
            "workspace": remote_ws,
            "command": command,
            "timeout_seconds": None,
            "env": run_env,
            "path_prepend": list((resolved_env or {}).get("path_prepend") or ()),
            "activate_script": str((resolved_env or {}).get("activate_script") or ""),
        }
        tr.put_bytes(_rjoin(run_dir, "_evo_spec.json"), json.dumps(spec_payload).encode("utf-8"))
        tr.put_bytes(_rjoin(run_dir, "_evo_launcher.py"), _REMOTE_LAUNCHER_SCRIPT.encode("utf-8"))
        tr.put_bytes(_rjoin(run_dir, "_evo_spawn.py"), _REMOTE_SPAWN_SCRIPT.encode("utf-8"))

        spawn_rc, spawn_out, spawn_err = tr.exec_command(
            shlex.join([spawn_py, "-B", "_evo_spawn.py"]),
            cwd=run_dir,
            timeout=30,
            env=self._base_env(),
        )
        if spawn_rc != 0:
            return ExecutionResult(
                "failed",
                spawn_rc,
                {},
                {},
                f"Failed to launch remote job: {spawn_err or spawn_out}",
            )

        with self._lock:
            self._active_run_dirs.add(run_dir)
            self._active_job_workspaces[job.id] = remote_ws
        try:
            tr, done_info = self._poll_detached_run(tr, run_dir)
        finally:
            with self._lock:
                self._active_run_dirs.discard(run_dir)
                self._active_job_workspaces.pop(job.id, None)

        stdout_bytes = tr.get_bytes(_rjoin(remote_ws, "stdout.log")) if tr.exists(_rjoin(remote_ws, "stdout.log")) else b""
        stderr_bytes = tr.get_bytes(_rjoin(remote_ws, "stderr.log")) if tr.exists(_rjoin(remote_ws, "stderr.log")) else b""
        stdout_clean = _remap_remote_text(stdout_bytes.decode("utf-8", errors="replace"), remote_ws).encode("utf-8")
        stderr_clean = _remap_remote_text(stderr_bytes.decode("utf-8", errors="replace"), remote_ws).encode("utf-8")

        archived: dict[str, str] = {
            "stdout.log": artifacts.put(stdout_clean),
            "stderr.log": artifacts.put(stderr_clean),
            "execution.json": artifacts.put(encode({
                "target": self.name,
                "env_name": str((resolved_env or {}).get("name") or job.spec.get("env_name") or ""),
                "executable": effective_py,
                "command": command,
                "cwd": remote_ws,
                "seed": job.spec["seed"],
                "protocol": job.spec["protocol"],
                "data_version": job.spec["data_version"],
                "manifest": job.manifest,
                "input_jobs": list(job.spec.get("input_jobs") or ()),
            }).encode("utf-8")),
        }

        rc = done_info.get("returncode")
        error = str(done_info.get("error") or "")
        metrics: dict[str, Any] = {}
        remote_artifacts: dict[str, Any] = {}
        cap_bytes = int(max_archive_bytes if max_archive_bytes is not None else self.config.max_archive_bytes)

        def _collect_outputs(*, require_metrics: bool) -> None:
            nonlocal metrics, error
            metric_rel = relative_path(job.spec.get("metrics_path", "outputs/metrics.json")).as_posix()
            total_bytes = 0
            if require_metrics:
                metric_remote = _rjoin(remote_ws, metric_rel)
                if not tr.exists(metric_remote):
                    raise ValueError(f"Missing metrics output: {metric_rel}")
                metric_bytes = tr.get_bytes(metric_remote)
                metrics = json.loads(metric_bytes.decode("utf-8"))
                if not isinstance(metrics, dict) or not metrics:
                    raise ValueError("Declared metrics_path must contain a nonempty JSON object")
                encode(metrics)
                archived[metric_rel] = artifacts.put(metric_bytes)
                total_bytes = len(metric_bytes)

            primary_dir = metric_rel.split("/", 1)[0]
            roots: list[str] = []
            for root_name in (primary_dir, "outputs", "results", "figures"):
                if root_name not in roots and tr.exists(_rjoin(remote_ws, root_name)):
                    roots.append(root_name)

            candidates: dict[str, tuple[int, str]] = {}
            for rname in roots:
                rpath = _rjoin(remote_ws, rname)
                for rel_sub, sz in tr.list_files(rpath):
                    rel_posix = f"{rname}/{rel_sub}"
                    if (require_metrics and rel_posix == metric_rel) or rel_posix in _METADATA_ARTIFACTS:
                        continue
                    candidates[rel_posix] = (sz, _rjoin(rpath, rel_sub))

            overflow: list[dict[str, Any]] = []
            for rel_posix, (sz, rfull) in sorted(candidates.items(), key=lambda kv: (kv[1][0], kv[0])):
                if rel_posix in staged:
                    # Avoid re-archiving unchanged mounted/input files on re-check unless modified.
                    if staged[rel_posix].startswith("remote:"):
                        continue
                if total_bytes + sz <= cap_bytes:
                    data = tr.get_bytes(rfull)
                    if rel_posix in staged and digest(data) == staged[rel_posix]:
                        continue
                    total_bytes += len(data)
                    archived[rel_posix] = artifacts.put(data)
                else:
                    remote_artifacts[rel_posix] = {
                        "target": self.name,
                        "remote_path": rfull,
                        "size_bytes": sz,
                    }
                    overflow.append({"path": rel_posix, "size_bytes": sz, "target": self.name})
            if overflow:
                archived["outputs/_archive_overflow.json"] = artifacts.put(
                    encode({"limit_bytes": cap_bytes, "skipped_files": overflow}).encode("utf-8")
                )

        if rc == 0 and not error:
            try:
                _collect_outputs(require_metrics=True)
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
                metrics = {}
                error = f"Invalid experiment output: {exc}"
        else:
            if not error:
                prefix = "Command" if custom_cmd else "Python"
                error = f"{prefix} exited with code {rc}"
            try:
                _collect_outputs(require_metrics=False)
            except Exception:
                pass

        return ExecutionResult(
            "failed" if error else "succeeded",
            rc,
            metrics,
            archived,
            _remap_remote_text(error, remote_ws),
            remote_artifacts,
        )

    def run_check_script(
        self,
        job: Job,
        check_entrypoint: str,
        store: SqliteResearchStore,
        artifacts: ArtifactStore,
        *,
        extra_files: dict[str, bytes] | None = None,
        args: tuple[str, ...] = (),
        timeout_seconds: int | None = None,
        runner: str | None = None,
    ) -> dict[str, Any]:
        tr = self._get_transport()
        rel_entry = relative_path(check_entrypoint).as_posix()
        check_dir = _rjoin(self._remote_root(), "checks", f"{job.id}_check_{len(job.checks) + 1}_{uuid4().hex[:6]}")
        tr.mkdir_p(check_dir)

        self.sync_manifest(job.manifest, artifacts, check_dir)
        self._stage_inputs(job, store, artifacts, check_dir)

        result = job.result or {}
        archived = result.get("artifacts") or {}
        remote_arts = result.get("remote_artifacts") or {}

        for rel_name, blob_hash in archived.items():
            if not rel_name.startswith(("outputs/", "results/")):
                continue
            blob_remote = self._sync_blob(tr, blob_hash, lambda h=blob_hash: artifacts.read(h))
            tr.link_or_copy(blob_remote, _rjoin(check_dir, relative_path(rel_name).as_posix()))

        for rel_name, meta in remote_arts.items():
            if isinstance(meta, dict) and meta.get("remote_path") and tr.exists(str(meta["remote_path"])):
                tr.link_or_copy(str(meta["remote_path"]), _rjoin(check_dir, relative_path(rel_name).as_posix()))

        targets_payload = {
            "job_id": job.id,
            "study_id": job.study_id,
            "status": job.status,
            "spec": job.spec,
            "metrics": result.get("metrics", {}),
            "artifacts": [{"path": name, "archive_hash": key} for name, key in archived.items()],
            "remote_artifacts": remote_arts,
        }
        tr.put_bytes(_rjoin(check_dir, "inputs/check_targets.json"), encode(targets_payload).encode("utf-8"))

        check_manifest = dict(job.manifest)
        for rel_name, raw_bytes in (extra_files or {}).items():
            clean = relative_path(rel_name)
            if clean.parts[0] in {"outputs", "results", "inputs"}:
                raise ValueError("Checker source files cannot overwrite archived evidence")
            tr.put_bytes(_rjoin(check_dir, clean.as_posix()), raw_bytes)
            check_manifest[clean.as_posix()] = artifacts.put(raw_bytes)

        if not tr.exists(_rjoin(check_dir, rel_entry)):
            return {
                "entrypoint": check_entrypoint,
                "passed": False,
                "checks": [],
                "errors": [f"Missing check entrypoint: {check_entrypoint}"],
                "returncode": None,
            }

        from ...system.experiments.validation import check_runner
        selected_runner = check_runner(
            check_entrypoint,
            runner or (job.spec.get("check_runner", "auto") if check_entrypoint == job.spec.get("check_entrypoint") else "auto"),
        )
        resolved_env = self.resolve_env_paths(job.spec.get("environment") or None)
        py = str((resolved_env or {}).get("python") or "").strip() or (self.config.remote_python or "python3")

        if selected_runner == "pytest":
            cmd = shlex.join([
                py, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                "--junitxml", "outputs/pytest.xml", rel_entry, *(str(a) for a in args),
            ])
            eff_cmd, run_env = self._prepare_exec(tr, cmd, resolved_env)
            rc, stdout, stderr = tr.exec_command(eff_cmd, cwd=check_dir, timeout=None, env=run_env)
            stdout = _remap_remote_text(stdout, check_dir)
            stderr = _remap_remote_text(stderr, check_dir)
            errors: list[str] = []
            checks: list[dict[str, Any]] = []
            skipped = 0
            xml_remote = _rjoin(check_dir, "outputs/pytest.xml")
            xml_bytes = b""
            if tr.exists(xml_remote):
                xml_bytes = tr.get_bytes(xml_remote)
                try:
                    xml_root = ET.fromstring(xml_bytes.decode("utf-8", errors="replace"))
                    for case in xml_root.iter("testcase"):
                        if case.find("skipped") is not None:
                            skipped += 1
                            continue
                        failure = case.find("failure")
                        err_node = case.find("error")
                        checks.append({
                            "name": (case.get("classname", "") + "::" + case.get("name", "test")).strip(":"),
                            "passed": failure is None and err_node is None,
                        })
                    if not checks:
                        errors.append("pytest executed no non-skipped tests")
                    if any(not c["passed"] for c in checks):
                        errors.append("pytest assertions or collection failed")
                except ET.ParseError as exc:
                    errors.append(f"Invalid pytest report: {exc}")
            else:
                errors.append("Missing outputs/pytest.xml report")
            if rc != 0:
                errors.append(f"pytest exited with code {rc}")
            checks_bytes = encode({"checks": checks}).encode("utf-8")
            rec_artifacts = {
                "stdout.log": artifacts.put(stdout.encode("utf-8")),
                "stderr.log": artifacts.put(stderr.encode("utf-8")),
                "checks.json": artifacts.put(checks_bytes),
            }
            if xml_bytes:
                rec_artifacts["pytest.xml"] = artifacts.put(xml_bytes)
            return {
                "runner": "pytest",
                "passed": rc == 0 and bool(checks) and not errors,
                "returncode": rc,
                "checks": checks,
                "errors": errors,
                "tests_run": len(checks),
                "tests_skipped": skipped,
                "entrypoint": check_entrypoint,
                "source_manifest": check_manifest,
                "args": list(args),
                "stdout": stdout[-2000:],
                "stderr": stderr[-2000:],
                "artifacts": rec_artifacts,
            }

        cmd = shlex.join([py, "-B", "-X", "utf8", rel_entry, *(str(a) for a in args)])
        eff_cmd, run_env = self._prepare_exec(tr, cmd, resolved_env)
        rc, stdout, stderr = tr.exec_command(eff_cmd, cwd=check_dir, timeout=None, env=run_env)
        stdout = _remap_remote_text(stdout, check_dir)
        stderr = _remap_remote_text(stderr, check_dir)
        errors = []
        checks = []
        checks_remote = _rjoin(check_dir, "outputs/checks.json")
        checks_bytes = b""
        try:
            if not tr.exists(checks_remote):
                raise ValueError("Missing outputs/checks.json")
            checks_bytes = tr.get_bytes(checks_remote)
            doc = json.loads(checks_bytes.decode("utf-8"))
            encode(doc)
            raw_checks = doc.get("checks")
            if not isinstance(raw_checks, list) or not raw_checks:
                raise ValueError("outputs/checks.json must contain a non-empty 'checks' list")
            for item in raw_checks:
                if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"].strip():
                    raise ValueError("Each check entry must have a non-empty string 'name'")
                if type(item.get("passed")) is not bool:
                    raise ValueError(f"Check '{item.get('name')}' must have boolean 'passed'")
                checks.append(item)
            failed = [item["name"] for item in checks if not item["passed"]]
            if failed:
                errors.append("Failed checks: " + ", ".join(failed))
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            errors.append(f"Invalid or missing outputs/checks.json: {exc}")
            checks = []
        if rc != 0:
            errors.append(f"Check script exited with code {rc}")
        rec_artifacts = {
            "stdout.log": artifacts.put(stdout.encode("utf-8")),
            "stderr.log": artifacts.put(stderr.encode("utf-8")),
        }
        if checks_bytes:
            rec_artifacts["checks.json"] = artifacts.put(checks_bytes)
        return {
            "runner": "checks_json",
            "entrypoint": check_entrypoint,
            "source_manifest": check_manifest,
            "args": list(args),
            "artifacts": rec_artifacts,
            "passed": rc == 0 and not errors and bool(checks),
            "checks": checks,
            "errors": errors,
            "returncode": rc,
            "stdout": stdout[-2000:],
            "stderr": stderr[-2000:],
        }

    def close(self) -> None:
        with self._lock:
            self._closing = True
            run_dirs = list(self._active_run_dirs)
            tr = self._transport
        if tr is not None and run_dirs:
            for rdir in run_dirs:
                try:
                    tr.put_bytes(_rjoin(rdir, "_evo_cancel"), b"1")
                except Exception:
                    pass
            wait_deadline = time.monotonic() + 4.0
            while run_dirs and time.monotonic() < wait_deadline:
                remaining: list[str] = []
                for rdir in run_dirs:
                    try:
                        if not tr.exists(_rjoin(rdir, "_evo_done.json")):
                            remaining.append(rdir)
                    except Exception:
                        pass
                if not remaining:
                    break
                run_dirs = remaining
                time.sleep(0.1)
        with self._lock:
            if self._transport is not None:
                try:
                    self._transport.close()
                except Exception:
                    pass
                self._transport = None


