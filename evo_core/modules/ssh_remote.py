"""Pluggable SSH remote target manager, worker, hybrid pool, and capability module."""

from __future__ import annotations

import base64
from concurrent.futures import Future, ThreadPoolExecutor, wait as wait_futures
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, replace
import errno
import hashlib
import json
import os
from pathlib import Path
import posixpath
import shlex
import stat
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Protocol
from uuid import uuid4
import xml.etree.ElementTree as ET

from ..application.targets import coerce_target_config
from ..config import TargetConfig
from ..runtime.contracts import Capability, Export, Manifest, Module, Result, native_factory
from ..system.domain import ExecutionResult, Job, checks_passed, digest, document, encode
from ..system.storage.artifacts import ArtifactStore, relative_path
from ..system.storage.sqlite import SqliteResearchStore

_METADATA_ARTIFACTS = frozenset({
    "stdout.log",
    "stderr.log",
    "execution.json",
    "executor.json",
    "outputs/_archive_overflow.json",
})

_TRANSPORT_FACTORY_VAR: ContextVar[Any] = ContextVar("evo_ssh_transport_factory", default=None)
_GLOBAL_TRANSPORT_FACTORY: Any = None


@contextmanager
def use_transport_factory(factory: Any):
    """Temporarily override SSH transport creation (for tests and custom transports)."""
    global _GLOBAL_TRANSPORT_FACTORY
    token = _TRANSPORT_FACTORY_VAR.set(factory)
    prev_global = _GLOBAL_TRANSPORT_FACTORY
    _GLOBAL_TRANSPORT_FACTORY = factory
    try:
        yield factory
    finally:
        _TRANSPORT_FACTORY_VAR.reset(token)
        _GLOBAL_TRANSPORT_FACTORY = prev_global


def current_transport_factory() -> Any:
    return _TRANSPORT_FACTORY_VAR.get() or _GLOBAL_TRANSPORT_FACTORY


def _rjoin(base: str, *parts: str) -> str:
    clean = [str(p).strip("/\\").replace("\\", "/") for p in parts if str(p).strip("/\\")]
    head = str(base).rstrip("/\\").replace("\\", "/")
    if not clean:
        return head or "/"
    return "/".join([head, *clean]) if head else "/".join(clean)


def _remap_remote_text(text: str, remote_workspace: str) -> str:
    if not text or not remote_workspace:
        return text
    fwd = remote_workspace.replace("\\", "/").rstrip("/")
    bwd = remote_workspace.replace("/", "\\").rstrip("\\")
    for prefix in (fwd + "/", bwd + "\\", fwd, bwd):
        if prefix:
            text = text.replace(prefix, "")
    return text


def _is_missing_path_error(exc: Exception) -> bool:
    return isinstance(exc, FileNotFoundError) or getattr(exc, "errno", None) == errno.ENOENT


def _is_transport_drop(exc: Exception) -> bool:
    if isinstance(exc, EOFError):
        return True
    if any(cls.__name__ == "SSHException" for cls in type(exc).__mro__):
        return True
    return isinstance(exc, OSError) and not _is_missing_path_error(exc)


_REMOTE_LAUNCHER_SCRIPT = r"""
import json, os, shlex, signal, subprocess, sys, time
from pathlib import Path

root = Path(__file__).resolve().parent
spec = json.loads((root / "_evo_spec.json").read_text(encoding="utf-8"))
ws = Path(spec["workspace"])
ws.mkdir(parents=True, exist_ok=True)
env = dict(os.environ)
for k, v in (spec.get("env") or {}).items():
    env[str(k)] = str(v)
prepend = [str(p).strip() for p in (spec.get("path_prepend") or ()) if str(p).strip()]
if prepend:
    path_key = "PATH"
    if os.name == "nt":
        for k in env:
            if k.upper() == "PATH":
                path_key = k
                break
    existing = env.get(path_key, "")
    existing_parts = [p for p in existing.split(os.pathsep) if p] if existing else []
    merged_parts = []
    for p in [*prepend, *existing_parts]:
        if p not in merged_parts:
            merged_parts.append(p)
    env[path_key] = os.pathsep.join(merged_parts)

cmd = [str(c) for c in (spec.get("command") or ())]
act = str(spec.get("activate_script") or "").strip()
if act and os.name != "nt" and cmd:
    cmd = ["bash", "-c", f". {shlex.quote(act)} && exec {shlex.join(cmd)}"]

kwargs = {
    "cwd": str(ws),
    "env": env,
    "stdin": subprocess.DEVNULL,
}
if os.name != "nt":
    kwargs["start_new_session"] = True
else:
    kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW

out_f = (ws / "stdout.log").open("wb")
err_f = (ws / "stderr.log").open("wb")
rc = None
timed_out = False
cancelled = False
err_msg = ""
proc = None
try:
    proc = subprocess.Popen(cmd, stdout=out_f, stderr=err_f, **kwargs)
    (root / "_evo_child.pid").write_text(str(proc.pid), encoding="utf-8")
    timeout = spec.get("timeout_seconds")
    deadline = (time.monotonic() + float(timeout)) if timeout is not None else None
    while True:
        polled = proc.poll()
        if polled is not None:
            rc = polled
            break
        if (root / "_evo_cancel").exists():
            cancelled = True
            break
        if deadline is not None and time.monotonic() >= deadline:
            timed_out = True
            break
        time.sleep(0.15)
    if (cancelled or timed_out) and proc is not None and proc.poll() is None:
        try:
            if os.name != "nt":
                os.killpg(proc.pid, signal.SIGTERM)
            else:
                proc.terminate()
        except OSError:
            pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                if os.name != "nt":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            except OSError:
                pass
            proc.wait()
        err_msg = "Execution cancelled" if cancelled else "Experiment timed out"
except OSError as exc:
    err_msg = f"{type(exc).__name__}: {exc}"
finally:
    out_f.close()
    err_f.close()

done_payload = {
    "returncode": rc,
    "timed_out": timed_out,
    "cancelled": cancelled,
    "error": err_msg,
}
tmp = root / "_evo_done.tmp"
tmp.write_text(json.dumps(done_payload), encoding="utf-8")
os.replace(tmp, root / "_evo_done.json")
""".lstrip()


_REMOTE_SPAWN_SCRIPT = r"""
import os, subprocess, sys
from pathlib import Path

root = Path(__file__).resolve().parent
kwargs = {
    "cwd": str(root),
    "stdin": subprocess.DEVNULL,
    "stdout": (root / "_evo_launcher.stdout.log").open("wb"),
    "stderr": (root / "_evo_launcher.stderr.log").open("wb"),
    "close_fds": True,
}
if os.name != "nt":
    kwargs["start_new_session"] = True
else:
    kwargs["creationflags"] = (
        subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    )
subprocess.Popen([sys.executable, "-B", "-X", "utf8", str(root / "_evo_launcher.py")], **kwargs)
""".lstrip()


_PGID_EXEC_WRAPPER = (
    "import os, pathlib, subprocess, sys\n"
    "pf, cmd = sys.argv[1], sys.argv[2]\n"
    "p = subprocess.Popen(['sh', '-c', cmd], start_new_session=True)\n"
    "pathlib.Path(pf).write_text(str(p.pid), encoding='utf-8')\n"
    "rc = p.wait()\n"
    "try:\n"
    "    os.unlink(pf)\n"
    "except OSError:\n"
    "    pass\n"
    "sys.exit(rc)\n"
)


class SSHTransport(Protocol):
    def connect(self) -> None: ...
    def resolve_path(self, path: str) -> str: ...
    def exec_command(
        self,
        cmd: str,
        *,
        cwd: str | None = None,
        timeout: float | None = None,
        env: dict[str, str] | None = None,
    ) -> tuple[int, str, str]: ...
    def put_bytes(self, remote_path: str, data: bytes) -> None: ...
    def get_bytes(self, remote_path: str) -> bytes: ...
    def get_tail_bytes(self, remote_path: str, max_bytes: int = 1600) -> bytes: ...
    def stat_size(self, remote_path: str) -> int | None: ...
    def is_dir(self, remote_path: str) -> bool: ...
    def exists(self, remote_path: str) -> bool: ...
    def mkdir_p(self, remote_path: str) -> None: ...
    def link_or_copy(self, src: str, dst: str) -> None: ...
    def symlink_or_copy(self, src: str, dst: str) -> None: ...
    def list_files(self, remote_dir: str) -> list[tuple[str, int]]: ...
    def close(self) -> None: ...


class ParamikoTransport:
    """Lazy-importing persistent Paramiko SSH + SFTP transport."""

    def __init__(self, target: TargetConfig, password: str | None = None, *, cancellation: Any | None = None):
        self.target = target
        self.password = password
        self._cancellation = cancellation
        self._lock = threading.RLock()
        self._client: Any = None
        self._sftp: Any = None
        self._home: str | None = None
        self._active_pgid_files: set[str] = set()

    def _ensure(self) -> tuple[Any, Any]:
        with self._lock:
            if self._client is not None and self._sftp is not None:
                transport = self._client.get_transport()
                if transport is not None and transport.is_active():
                    return self._client, self._sftp
            self.close()
            try:
                import paramiko
            except ImportError as exc:
                raise RuntimeError(
                    "paramiko is required for SSH targets; install with `pip install evo-core[ssh]`"
                ) from exc
            if not self.target.host or not self.target.user:
                raise ValueError("SSH target requires non-empty host and user")
            client = paramiko.SSHClient()
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            connect_kwargs: dict[str, Any] = {
                "hostname": self.target.host,
                "port": int(self.target.port or 22),
                "username": self.target.user,
                "timeout": 20.0,
                "banner_timeout": 20.0,
            }
            if self.target.key_path:
                connect_kwargs["key_filename"] = str(Path(self.target.key_path).expanduser())
            if self.password:
                connect_kwargs["password"] = self.password
            client.connect(**connect_kwargs)
            transport = client.get_transport()
            if transport is not None:
                transport.set_keepalive(30)
            sftp = client.open_sftp()
            self._client = client
            self._sftp = sftp
            return client, sftp

    def connect(self) -> None:
        self._ensure()

    def resolve_path(self, path: str) -> str:
        text = str(path or "").strip() or "."
        with self._lock:
            _, sftp = self._ensure()
            if text == "~" or text.startswith("~/"):
                if self._home is None:
                    self._home = sftp.normalize(".")
                if text == "~":
                    return self._home
                return posixpath.join(self._home.rstrip("/"), text[2:])
            if text.startswith("/"):
                return posixpath.normpath(text)
            if self._home is None:
                self._home = sftp.normalize(".")
            return posixpath.normpath(posixpath.join(self._home, text))

    def mkdir_p(self, remote_path: str) -> None:
        norm = remote_path.replace("\\", "/").rstrip("/")
        if not norm:
            return
        with self._lock:
            _, sftp = self._ensure()
            parts: list[str] = []
            cur = norm
            while cur and cur != "/":
                try:
                    sftp.stat(cur)
                    break
                except OSError:
                    parts.append(cur)
                    cur = posixpath.dirname(cur)
            for directory in reversed(parts):
                try:
                    sftp.mkdir(directory)
                except OSError:
                    try:
                        sftp.stat(directory)
                    except OSError:
                        raise

    def put_bytes(self, remote_path: str, data: bytes) -> None:
        with self._lock:
            parent = posixpath.dirname(remote_path)
            if parent:
                self.mkdir_p(parent)
            _, sftp = self._ensure()
            tmp = f"{remote_path}.tmp.{uuid4().hex[:8]}"
            with sftp.open(tmp, "wb") as fh:
                fh.write(data)
            sftp.posix_rename(tmp, remote_path)

    def get_bytes(self, remote_path: str) -> bytes:
        with self._lock:
            _, sftp = self._ensure()
            with sftp.open(remote_path, "rb") as fh:
                return fh.read()

    def get_tail_bytes(self, remote_path: str, max_bytes: int = 1600) -> bytes:
        limit = max(0, int(max_bytes))
        if limit == 0:
            return b""
        with self._lock:
            _, sftp = self._ensure()
            try:
                st = sftp.stat(remote_path)
                if stat.S_ISDIR(st.st_mode):
                    return b""
                size = int(st.st_size)
                with sftp.open(remote_path, "rb") as fh:
                    if size > limit:
                        fh.seek(size - limit)
                    return fh.read(limit)
            except OSError as exc:
                if _is_missing_path_error(exc):
                    return b""
                raise

    def stat_size(self, remote_path: str) -> int | None:
        with self._lock:
            _, sftp = self._ensure()
            try:
                st = sftp.stat(remote_path)
                if stat.S_ISDIR(st.st_mode):
                    return None
                return int(st.st_size)
            except OSError as exc:
                if _is_missing_path_error(exc):
                    return None
                raise

    def is_dir(self, remote_path: str) -> bool:
        with self._lock:
            _, sftp = self._ensure()
            try:
                st = sftp.stat(remote_path)
                return stat.S_ISDIR(st.st_mode)
            except OSError as exc:
                if _is_missing_path_error(exc):
                    return False
                raise

    def exists(self, remote_path: str) -> bool:
        with self._lock:
            _, sftp = self._ensure()
            try:
                sftp.stat(remote_path)
                return True
            except OSError as exc:
                if _is_missing_path_error(exc):
                    return False
                raise

    def _exec_raw(
        self,
        raw_cmd: str,
        *,
        timeout: float | None = 30.0,
        reconnect: bool = True,
    ) -> tuple[int, str, str]:
        transport = None
        if reconnect:
            client, _ = self._ensure()
            transport = client.get_transport()
        else:
            with self._lock:
                if self._client is not None:
                    transport = self._client.get_transport()
        if transport is None or not transport.is_active():
            return 1, "", "SSH transport is not active"
        chan = transport.open_session()
        if timeout is not None:
            chan.settimeout(float(timeout))
        chan.exec_command(raw_cmd)
        out_chunks: list[bytes] = []
        err_chunks: list[bytes] = []
        deadline = (time.monotonic() + float(timeout)) if timeout is not None else None
        try:
            while True:
                if chan.recv_ready():
                    out_chunks.append(chan.recv(65536))
                    continue
                if chan.recv_stderr_ready():
                    err_chunks.append(chan.recv_stderr(65536))
                    continue
                if chan.exit_status_ready():
                    while chan.recv_ready():
                        out_chunks.append(chan.recv(65536))
                    while chan.recv_stderr_ready():
                        err_chunks.append(chan.recv_stderr(65536))
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    return (
                        124,
                        b"".join(out_chunks).decode("utf-8", errors="replace"),
                        b"".join(err_chunks).decode("utf-8", errors="replace") + f"\n[timed out after {timeout}s]",
                    )
                time.sleep(0.02)
            rc = chan.recv_exit_status()
            return (
                int(rc),
                b"".join(out_chunks).decode("utf-8", errors="replace"),
                b"".join(err_chunks).decode("utf-8", errors="replace"),
            )
        finally:
            try:
                chan.close()
            except Exception:
                pass

    def _terminate_pgid_file(self, pid_file: str, *, reconnect: bool = False) -> None:
        q = shlex.quote(pid_file)
        kill_cmd = (
            f"if [ -f {q} ]; then pgid=$(cat {q} 2>/dev/null); "
            "if [ -n \"$pgid\" ] && [ \"$pgid\" -gt 1 ] 2>/dev/null; then "
            "kill -TERM -- -\"$pgid\" 2>/dev/null; sleep 0.3; "
            "kill -KILL -- -\"$pgid\" 2>/dev/null; fi; "
            f"rm -f {q}; fi"
        )
        try:
            self._exec_raw(kill_cmd, timeout=10.0, reconnect=reconnect)
        except Exception:
            pass

    def exec_command(
        self,
        cmd: str,
        *,
        cwd: str | None = None,
        timeout: float | None = None,
        env: dict[str, str] | None = None,
    ) -> tuple[int, str, str]:
        client, _ = self._ensure()
        inner_parts: list[str] = []
        env_assigns = " ".join(
            f"{k}={shlex.quote(str(v))}"
            for k, v in (env or {}).items()
            if k.isidentifier()
        )
        if env_assigns:
            inner_parts.append(f"export {env_assigns}")
        if cwd:
            inner_parts.append(f"cd {shlex.quote(cwd)}")
        inner_parts.append(f"sh -c {shlex.quote(cmd)}")
        inner_cmd = " && ".join(inner_parts)
        py = self.target.remote_python or "python3"
        pid_file = f"/tmp/.evo_pgid_{uuid4().hex[:12]}"
        full_cmd = shlex.join([py, "-B", "-c", _PGID_EXEC_WRAPPER, pid_file, inner_cmd])

        transport = client.get_transport()
        chan = transport.open_session()
        if timeout is not None:
            chan.settimeout(float(timeout))
        with self._lock:
            self._active_pgid_files.add(pid_file)
        out_chunks: list[bytes] = []
        err_chunks: list[bytes] = []
        deadline = (time.monotonic() + float(timeout)) if timeout is not None else None
        try:
            chan.exec_command(full_cmd)
            while True:
                if chan.recv_ready():
                    out_chunks.append(chan.recv(65536))
                    continue
                if chan.recv_stderr_ready():
                    err_chunks.append(chan.recv_stderr(65536))
                    continue
                if chan.exit_status_ready():
                    while chan.recv_ready():
                        out_chunks.append(chan.recv(65536))
                    while chan.recv_stderr_ready():
                        err_chunks.append(chan.recv_stderr(65536))
                    break
                if self._cancellation is not None and getattr(self._cancellation, "cancelled", False):
                    self._terminate_pgid_file(pid_file, reconnect=False)
                    return (
                        130,
                        b"".join(out_chunks).decode("utf-8", errors="replace"),
                        b"".join(err_chunks).decode("utf-8", errors="replace") + "\n[cancelled]",
                    )
                if deadline is not None and time.monotonic() >= deadline:
                    self._terminate_pgid_file(pid_file, reconnect=False)
                    return (
                        124,
                        b"".join(out_chunks).decode("utf-8", errors="replace"),
                        b"".join(err_chunks).decode("utf-8", errors="replace") + f"\n[timed out after {timeout}s]",
                    )
                time.sleep(0.02)
            rc = chan.recv_exit_status()
            return (
                int(rc),
                b"".join(out_chunks).decode("utf-8", errors="replace"),
                b"".join(err_chunks).decode("utf-8", errors="replace"),
            )
        finally:
            with self._lock:
                self._active_pgid_files.discard(pid_file)
            try:
                chan.close()
            except Exception:
                pass

    def link_or_copy(self, src: str, dst: str) -> None:
        parent = posixpath.dirname(dst)
        if parent:
            self.mkdir_p(parent)
        rc, _, err = self._exec_raw(
            f"rm -f {shlex.quote(dst)} && (ln {shlex.quote(src)} {shlex.quote(dst)} 2>/dev/null || cp -f {shlex.quote(src)} {shlex.quote(dst)})",
            timeout=30,
        )
        if rc != 0:
            raise OSError(f"Failed to stage remote file {src} -> {dst}: {err}")

    def symlink_or_copy(self, src: str, dst: str) -> None:
        parent = posixpath.dirname(dst)
        if parent:
            self.mkdir_p(parent)
        rc, _, err = self._exec_raw(
            f"rm -rf {shlex.quote(dst)} && (ln -s {shlex.quote(src)} {shlex.quote(dst)} 2>/dev/null || cp -rf {shlex.quote(src)} {shlex.quote(dst)})",
            timeout=60,
        )
        if rc != 0:
            raise OSError(f"Failed to mount remote path {src} -> {dst}: {err}")

    def list_files(self, remote_dir: str) -> list[tuple[str, int]]:
        with self._lock:
            if not self.exists(remote_dir):
                return []
            _, sftp = self._ensure()
            results: list[tuple[str, int]] = []
            root_norm = remote_dir.rstrip("/")

            def _walk(cur_dir: str, rel_prefix: str) -> None:
                for attr in sorted(sftp.listdir_attr(cur_dir), key=lambda a: a.filename):
                    name = attr.filename
                    if name in {".", "..", "__pycache__"}:
                        continue
                    full = posixpath.join(cur_dir, name)
                    rel = f"{rel_prefix}/{name}" if rel_prefix else name
                    if stat.S_ISDIR(attr.st_mode):
                        _walk(full, rel)
                    elif stat.S_ISREG(attr.st_mode):
                        results.append((rel, int(attr.st_size)))

            if self.is_dir(root_norm):
                _walk(root_norm, "")
            else:
                sz = self.stat_size(root_norm)
                if sz is not None:
                    results.append((posixpath.basename(root_norm), sz))
            return results

    def close(self) -> None:
        with self._lock:
            pgids = list(self._active_pgid_files)
            self._active_pgid_files.clear()
        for pf in pgids:
            self._terminate_pgid_file(pf, reconnect=False)
        with self._lock:
            if self._sftp is not None:
                try:
                    self._sftp.close()
                except Exception:
                    pass
                self._sftp = None
            if self._client is not None:
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = None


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
        from ..system.storage.environments import resolve_env_paths as _resolve_env_paths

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
            from ..system.storage.environments import wrap_shell_activate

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

        from ..system.experiments.validation import check_runner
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


class SSHExperimentWorker:
    """Worker matching LocalPythonWorker interface, backed by SSHRemoteTarget."""

    def __init__(
        self,
        store: SqliteResearchStore,
        artifacts: ArtifactStore,
        target: SSHRemoteTarget,
        worker_id: str,
        *,
        max_archive_bytes: int | None = None,
    ):
        self.store = store
        self.artifacts = artifacts
        self.target = target
        self.worker_id = worker_id
        self.max_archive_bytes = max_archive_bytes

    def run_once(self, study_id: str | None = None) -> Job | None:
        job = self.store.claim(self.worker_id, study_id, targets={self.target.name})
        if job is None:
            return None
        return self.execute_claimed(job)

    def execute_claimed(self, job: Job) -> Job:
        try:
            result = self.execute(job)
        except Exception as exc:
            result = ExecutionResult("failed", None, {}, {}, f"{type(exc).__name__}: {exc}")
        finished = self.store.finish_job(job.id, self.worker_id, document(result))
        if finished.status == "succeeded" and finished.spec.get("check_entrypoint"):
            check_rec = self.target.run_check_script(
                finished,
                finished.spec["check_entrypoint"],
                self.store,
                self.artifacts,
                timeout_seconds=None,
            )
            finished = self.store.verify_job(finished.id, check_rec, self.worker_id)
        return finished

    def execute(self, job: Job) -> ExecutionResult:
        return self.target.execute_job(
            job,
            self.store,
            self.artifacts,
            max_archive_bytes=self.max_archive_bytes,
        )

    def verify_job(
        self,
        job_id: str,
        check_entrypoint: str,
        *,
        source_dir: Path | None = None,
        files: tuple[str, ...] = (),
        args: tuple[str, ...] = (),
        timeout_seconds: int | None = None,
        runner: str | None = None,
    ) -> Job:
        job = self.store.get_job(job_id)
        extra_files: dict[str, bytes] = {}
        if source_dir is not None:
            src_root = Path(source_dir).resolve()
            wanted = list(files)
            if check_entrypoint not in wanted:
                wanted.append(check_entrypoint)
            for name in wanted:
                rel = relative_path(name)
                candidate = src_root / rel
                if candidate.is_file():
                    if candidate.is_symlink() or not candidate.resolve().is_relative_to(src_root):
                        raise ValueError(f"Check file escapes source directory: {name}")
                    extra_files[name] = candidate.read_bytes()
        check_rec = self.target.run_check_script(
            job,
            check_entrypoint,
            self.store,
            self.artifacts,
            extra_files=extra_files,
            args=args,
            timeout_seconds=timeout_seconds,
            runner=runner,
        )
        return self.store.verify_job(job.id, check_rec, self.worker_id)


class SSHRemoteManager:
    """Session manager for all configured SSH targets."""

    def __init__(
        self,
        *,
        targets: dict[str, TargetConfig | dict[str, Any]],
        password_resolver: Callable[[str, TargetConfig], str | None] | None = None,
        transport_factory: Any | None = None,
        cancellation: Any | None = None,
    ):
        self._targets_cfg = {name: coerce_target_config(val) for name, val in (targets or {}).items()}
        self._password_resolver = password_resolver
        self._transport_factory = transport_factory
        self._cancellation = cancellation
        self._lock = threading.RLock()
        self._instances: dict[str, SSHRemoteTarget] = {}

    def target_names(self) -> list[str]:
        return [name for name, cfg in self._targets_cfg.items() if cfg.kind == "ssh"]

    def get_target(self, name: str) -> SSHRemoteTarget:
        with self._lock:
            if name in self._instances:
                return self._instances[name]
            cfg = self._targets_cfg.get(name)
            if cfg is None or cfg.kind != "ssh":
                raise ValueError(f"Unknown or non-SSH target: {name}")
            pwd = self._password_resolver(name, cfg) if callable(self._password_resolver) else cfg.password
            inst = SSHRemoteTarget(
                name,
                cfg,
                password=pwd,
                transport_factory=self._transport_factory,
                cancellation=self._cancellation,
            )
            self._instances[name] = inst
            return inst

    def execute(
        self,
        target_name: str,
        command: str,
        *,
        timeout: int | None = None,
        environment: dict[str, Any] | None = None,
    ) -> tuple[int, str]:
        return self.get_target(target_name).execute(command, timeout=timeout, environment=environment)

    def resolve_env_paths(self, target_name: str, env_spec: dict[str, Any] | None) -> dict[str, Any] | None:
        return self.get_target(target_name).resolve_env_paths(env_spec)

    def check_remote_file(self, target_name: str, remote_path: str) -> bool:
        return self.get_target(target_name).check_remote_file(remote_path)

    def list_dir(self, target_name: str, path: str = ".") -> str:
        return self.get_target(target_name).list_dir(path)

    def read_text_lines(self, target_name: str, file_path: str, offset: int = 0, limit: int = 250) -> str:
        return self.get_target(target_name).read_text_lines(file_path, offset=offset, limit=limit)

    def search_text(
        self,
        target_name: str,
        query: str,
        path: str = ".",
        limit: int = 12,
        case_sensitive: bool = False,
    ) -> dict[str, Any]:
        return self.get_target(target_name).search_text(
            query, path=path, limit=limit, case_sensitive=case_sensitive
        )

    def run_diagnostic(self, target_name: str, **kwargs) -> dict[str, Any]:
        return self.get_target(target_name).run_diagnostic(**kwargs)

    def tail_diagnostic(self, target_name: str, run_id: str, max_bytes: int = 1600) -> tuple[str, str]:
        return self.get_target(target_name).tail_diagnostic(run_id, max_bytes=max_bytes)

    def tail_job(self, target_name: str, job_id: str, max_bytes: int = 1600) -> tuple[str, str]:
        return self.get_target(target_name).tail_job(job_id, max_bytes=max_bytes)

    def probe_remote_dataset(self, target_name: str, remote_path: str) -> dict[str, Any]:
        return self.get_target(target_name).probe_remote_dataset(remote_path)

    def environment_card(self, target_name: str) -> dict[str, Any]:
        return self.get_target(target_name).environment_card()

    def worker(
        self,
        store: SqliteResearchStore,
        artifacts: ArtifactStore,
        target_name: str,
        worker_id: str,
        *,
        max_archive_bytes: int | None = None,
    ) -> SSHExperimentWorker:
        return SSHExperimentWorker(
            store,
            artifacts,
            self.get_target(target_name),
            worker_id,
            max_archive_bytes=max_archive_bytes,
        )

    def close_all(self) -> None:
        with self._lock:
            for inst in self._instances.values():
                inst.close()
            self._instances.clear()


class HybridWorkerPool:
    """Thread pool dispatching each claimed job to local or SSH workers by spec.target."""

    def __init__(
        self,
        store: SqliteResearchStore,
        artifacts: ArtifactStore,
        root: Path,
        *,
        local_workers: int = 2,
        python_executable: str | None = None,
        max_archive_bytes: int = 40_000_000,
        ssh_manager: SSHRemoteManager | None = None,
        default_target: str = "local",
        targets: dict[str, TargetConfig] | None = None,
    ):
        self.store = store
        self.artifacts = artifacts
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.python_executable = python_executable
        self.max_archive_bytes = int(max_archive_bytes)
        self.ssh_manager = ssh_manager
        self.default_target = default_target or "local"
        self.targets = dict(targets or {})

        ssh_cap = sum(
            max(1, int(cfg.max_parallel_workers))
            for cfg in self.targets.values()
            if cfg.kind == "ssh"
        )
        total_workers = max(1, int(local_workers) + ssh_cap)
        self._executor = ThreadPoolExecutor(max_workers=total_workers, thread_name_prefix="evo-hybrid")
        self._lock = threading.Lock()
        self._futures: list[Future[Job | None]] = []
        self._worker_seq = 0
        self._target_semaphores: dict[str, threading.Semaphore] = {}
        self._target_semaphores["local"] = threading.Semaphore(max(1, int(local_workers)))
        for tname, cfg in self.targets.items():
            self._target_semaphores[tname] = threading.Semaphore(max(1, int(cfg.max_parallel_workers)))

    def _next_worker_id(self) -> str:
        with self._lock:
            self._worker_seq += 1
            return f"hybrid-worker-{self._worker_seq}"

    def _run_one(self, study_id: str | None = None) -> Job | None:
        from ..system.experiments.worker import LocalPythonWorker

        wid = self._next_worker_id()
        # Only claim targets whose per-target concurrency slot is free, or block briefly inside sem.
        job = self.store.claim(wid, study_id)
        if job is None:
            return None
        target_name = str(job.spec.get("target") or self.default_target or "local").strip() or "local"
        tcfg = self.targets.get(target_name)
        sem = self._target_semaphores.get(target_name) or self._target_semaphores["local"]
        with sem:
            if target_name != "local":
                if tcfg is None:
                    res = ExecutionResult("failed", None, {}, {}, f"Execution target '{target_name}' is not configured")
                    return self.store.finish_job(job.id, wid, document(res))
                if tcfg.kind == "ssh":
                    if self.ssh_manager is None:
                        res = ExecutionResult("failed", None, {}, {}, f"SSH manager not configured for target '{target_name}'")
                        return self.store.finish_job(job.id, wid, document(res))
                    cap_bytes = min(self.max_archive_bytes, int(tcfg.max_archive_bytes))
                    worker = self.ssh_manager.worker(
                        self.store,
                        self.artifacts,
                        target_name,
                        wid,
                        max_archive_bytes=cap_bytes,
                    )
                    return worker.execute_claimed(job)
                if tcfg.kind != "local":
                    res = ExecutionResult(
                        "failed",
                        None,
                        {},
                        {},
                        f"Unsupported target kind '{tcfg.kind}' for target '{target_name}'",
                    )
                    return self.store.finish_job(job.id, wid, document(res))

            local_worker = LocalPythonWorker(
                self.store,
                self.artifacts,
                self.root,
                wid,
                python_executable=self.python_executable,
                max_archive_bytes=self.max_archive_bytes,
            )
            try:
                result = local_worker.execute(job)
            except Exception as exc:
                result = ExecutionResult("failed", None, {}, {}, f"{type(exc).__name__}: {exc}")
            finished = self.store.finish_job(job.id, wid, document(result))
            if finished.status == "succeeded" and finished.spec.get("check_entrypoint"):
                check_rec = local_worker.run_check_script(
                    finished,
                    finished.spec["check_entrypoint"],
                    timeout_seconds=None,
                )
                finished = self.store.verify_job(finished.id, check_rec, wid)
            return finished

    def submit_async(self, study_id: str | None = None) -> Future[Job | None]:
        fut = self._executor.submit(self._run_one, study_id)
        with self._lock:
            self._futures.append(fut)
        return fut

    def wait_all(self, timeout: float | None = None) -> list[Job]:
        with self._lock:
            pending = list(self._futures)
        if not pending:
            return []
        done, not_done = wait_futures(pending, timeout=timeout)
        results: list[Job] = []
        for fut in done:
            res = fut.result()
            if res is not None:
                results.append(res)
        with self._lock:
            self._futures = list(not_done)
        return results

    def drain(self, study_id: str | None = None, max_jobs: int = 32) -> list[Job]:
        completed: list[Job] = []
        lock = threading.Lock()
        remaining = [max(1, int(max_jobs))]

        def _slot() -> None:
            while True:
                with lock:
                    if remaining[0] <= 0:
                        return
                    remaining[0] -= 1
                job = self._run_one(study_id)
                if job is None:
                    return
                with lock:
                    completed.append(job)

        futs = [self._executor.submit(_slot) for _ in range(max(1, len(self._target_semaphores)))]
        for fut in futs:
            fut.result()
        return completed

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=False)


SSH_CAPABILITIES = Manifest(
    "local.ssh_remote",
    provides=(Capability("process.execute"), Capability("diagnostic.run")),
)


@native_factory(SSH_CAPABILITIES)
def ssh_module_factory(ctx):
    """Pluggable native module exposing remote process.execute and diagnostic.run over SSH."""
    targets_cfg = {
        k: coerce_target_config(v)
        for k, v in (ctx.config.get("targets") or {}).items()
    }

    def _resolve_pwd(tname: str, tcfg: TargetConfig) -> str | None:
        if tcfg.password:
            return tcfg.password
        raw_meta = (ctx.config.get("targets") or {}).get(tname) or {}
        secret_key = raw_meta.get("password_secret_key") or tcfg.password_env
        if secret_key:
            try:
                val = ctx.secrets(secret_key)
                if val:
                    return str(val)
            except Exception:
                pass
        if tcfg.password_env:
            return os.environ.get(tcfg.password_env)
        return None

    manager = SSHRemoteManager(
        targets=targets_cfg,
        password_resolver=_resolve_pwd,
        cancellation=ctx.cancellation,
    )

    def _exec(call, command, timeout=None, target="local", environment=None):
        if target == "local" or target not in targets_cfg:
            raise ValueError(f"ssh_remote cannot execute non-SSH target '{target}'")
        rc, output = manager.execute(target, command, timeout=timeout, environment=environment)
        return {"returncode": rc, "output": output}

    def _diag(
        call,
        run_id,
        kind,
        purpose,
        entrypoint,
        code="",
        manifest=None,
        files_b64=None,
        args=None,
        timeout_seconds=None,
        target="local",
        environment=None,
    ):
        if target == "local" or target not in targets_cfg:
            raise ValueError(f"ssh_remote cannot run diagnostic on non-SSH target '{target}'")
        decoded = {rel: base64.b64decode(raw_b64) for rel, raw_b64 in (files_b64 or {}).items()}
        return manager.run_diagnostic(
            target,
            run_id=run_id,
            files_bytes=decoded,
            entrypoint=entrypoint,
            inline_code=code,
            args=args or (),
            environment=environment,
        )

    def _export(cap, op, fn, props, req, out, perm):
        def handler(call, args):
            return Result(data=fn(call, **dict(args)))

        return Export(
            cap,
            op,
            handler,
            {"type": "object", "properties": props, "required": list(req), "additionalProperties": False},
            out,
            (perm,),
        )

    return Module(
        SSH_CAPABILITIES,
        (
            _export(
                "process.execute",
                "execute",
                _exec,
                {
                    "command": {"type": "string"},
                    "timeout": {"type": ["integer", "null"]},
                    "target": {"type": "string"},
                    "environment": {"type": ["object", "null"]},
                },
                ("command",),
                {"type": "object"},
                "process.execute",
            ),
            _export(
                "diagnostic.run",
                "run",
                _diag,
                {
                    "run_id": {"type": "string"},
                    "kind": {"type": "string"},
                    "purpose": {"type": "string"},
                    "entrypoint": {"type": "string"},
                    "code": {"type": "string"},
                    "manifest": {"type": "object"},
                    "files_b64": {"type": "object"},
                    "args": {"type": "array", "items": {"type": "string"}},
                    "timeout_seconds": {"type": ["integer", "null"]},
                    "target": {"type": "string"},
                    "environment": {"type": ["object", "null"]},
                },
                ("run_id", "kind", "purpose", "entrypoint"),
                {"type": "object"},
                "diagnostic.run",
            ),
        ),
        close_handler=manager.close_all,
    )
