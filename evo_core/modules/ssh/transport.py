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

from ...application.targets import coerce_target_config
from ...config import TargetConfig
from ...runtime.contracts import Capability, Export, Manifest, Module, Result, native_factory
from ...system.domain import ExecutionResult, Job, checks_passed, digest, document, encode
from ...system.storage.artifacts import ArtifactStore, relative_path
from ...system.storage.sqlite import SqliteResearchStore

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


