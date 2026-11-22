"""Persistent per-target execution environment registry (Python & non-Python)."""

from __future__ import annotations

from contextlib import closing
import json
import os
from pathlib import Path
import posixpath
import re
import shlex
import sqlite3
from typing import Any
import unicodedata

from ..domain import now


_BYPASS_NAMES = frozenset({"none", "system", "default_system"})


def _normalize_name(name: str) -> str:
    clean = unicodedata.normalize("NFC", str(name or "")).strip()
    if not clean:
        raise ValueError("Environment name cannot be empty")
    if any(ch in clean for ch in ("\n", "\r", "\x00")):
        raise ValueError("Environment name cannot contain control characters")
    if clean.lower() in _BYPASS_NAMES:
        raise ValueError(f"Reserved environment name: {clean!r}")
    return clean


def _resolve_one_path(raw_path: str, base_dir: str, *, posix: bool) -> str:
    text = str(raw_path or "").strip()
    if not text:
        return ""
    if posix:
        norm_raw = text.replace("\\", "/")
        if norm_raw == "~" or norm_raw.startswith("~/"):
            return norm_raw
        if re.match(r"^[A-Za-z]:/", norm_raw):
            return norm_raw[:2] + posixpath.normpath(norm_raw[2:])
        if norm_raw.startswith("/"):
            return posixpath.normpath(norm_raw)
        base_posix = str(base_dir).replace("\\", "/").rstrip("/") or "/"
        joined = posixpath.normpath(posixpath.join(base_posix, norm_raw))
        base_norm = posixpath.normpath(base_posix)
        if joined != base_norm and not joined.startswith(base_norm.rstrip("/") + "/"):
            raise ValueError(f"Environment path escapes workspace: {raw_path}")
        return joined
    expanded = os.path.expanduser(text)
    if os.path.isabs(expanded):
        return os.path.normpath(expanded)
    base = Path(os.path.abspath(os.path.normpath(str(base_dir))))
    joined = Path(os.path.abspath(os.path.normpath(os.path.join(str(base), expanded))))
    if not joined.is_relative_to(base):
        raise ValueError(f"Environment path escapes workspace: {raw_path}")
    return str(joined)


def resolve_env_paths(
    env_spec: dict[str, Any] | None,
    base_dir: str,
    *,
    posix: bool = True,
) -> dict[str, Any] | None:
    """Resolve relative python/path_prepend/activate_script entries against *base_dir*."""
    if not env_spec:
        return None
    out = dict(env_spec)
    py_raw = str(out.get("python") or "").strip()
    act_raw = str(out.get("activate_script") or "").strip()
    prepend_raw = [str(p).strip() for p in (out.get("path_prepend") or ()) if str(p).strip()]

    py_resolved = _resolve_one_path(py_raw, base_dir, posix=posix) if py_raw else ""
    act_resolved = _resolve_one_path(act_raw, base_dir, posix=posix) if act_raw else ""

    resolved_prepend: list[str] = []
    seen: set[str] = set()
    if py_resolved:
        py_parent = posixpath.dirname(py_resolved) if posix else str(Path(py_resolved).parent)
        if py_parent and py_parent not in seen:
            seen.add(py_parent)
            resolved_prepend.append(py_parent)
    for item in prepend_raw:
        p_res = _resolve_one_path(item, base_dir, posix=posix)
        if p_res and p_res not in seen:
            seen.add(p_res)
            resolved_prepend.append(p_res)

    out["python"] = py_resolved
    out["activate_script"] = act_resolved
    out["path_prepend"] = resolved_prepend
    return out


def apply_env_vars(
    base_env: dict[str, str],
    env_spec: dict[str, Any] | None,
    *,
    path_sep: str | None = None,
) -> dict[str, str]:
    """Return a copy of *base_env* with *env_spec* variables and PATH additions applied."""
    merged = {str(k): str(v) for k, v in base_env.items()}
    if not env_spec:
        return merged

    for k, v in (env_spec.get("env") or {}).items():
        merged[str(k)] = str(v)

    if env_spec.get("name"):
        merged["EVO_ENV_NAME"] = str(env_spec["name"])

    prepend = [str(p).strip() for p in (env_spec.get("path_prepend") or ()) if str(p).strip()]
    if prepend:
        sep = path_sep if path_sep is not None else os.pathsep
        path_key = "PATH"
        if os.name == "nt" and path_sep is None:
            for k in merged:
                if k.upper() == "PATH":
                    path_key = k
                    break
        existing = merged.get(path_key, "")
        existing_parts = [p for p in existing.split(sep) if p] if existing else []
        merged_parts: list[str] = []
        for p in [*prepend, *existing_parts]:
            if p not in merged_parts:
                merged_parts.append(p)
        merged[path_key] = sep.join(merged_parts)
    return merged


def wrap_shell_activate(command: str, activate_script: str) -> str:
    """Prefix a shell *command* with sourcing *activate_script* when provided."""
    act = str(activate_script or "").strip()
    if not act:
        return command
    return f". {shlex.quote(act)} && {command}"


def wrap_argv_activate(argv: list[str], activate_script: str) -> list[str]:
    """Wrap an argv list via bash sourcing *activate_script* on POSIX when provided."""
    act = str(activate_script or "").strip()
    if not act or os.name == "nt":
        return list(argv)
    return ["bash", "-c", f". {shlex.quote(act)} && exec {shlex.join(str(a) for a in argv)}"]


class EnvironmentStore:
    """Persistent registry of named Python & non-Python execution environments."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "environments.sqlite3"
        with closing(self._connect(write=True)) as db:
            db.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS environments (
                    name_key TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    target TEXT NOT NULL,
                    is_default INTEGER NOT NULL DEFAULT 0,
                    body TEXT NOT NULL
                );
                """
            )
            db.commit()

    def _connect(self, *, write: bool = False) -> sqlite3.Connection:
        db = sqlite3.connect(self.db_path, timeout=15, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=15000")
        if write:
            db.execute("BEGIN IMMEDIATE")
        return db

    def register(
        self,
        name: str,
        *,
        target: str = "local",
        python: str = "",
        env: dict[str, str] | None = None,
        path_prepend: list[str] | tuple[str, ...] | None = None,
        activate_script: str = "",
        description: str = "",
        is_default: bool = False,
    ) -> dict[str, Any]:
        clean_name = _normalize_name(name)
        name_key = clean_name.casefold()
        clean_target = str(target or "local").strip() or "local"
        clean_env = {str(k): str(v) for k, v in (env or {}).items() if str(k).strip()}
        clean_prepend: list[str] = []
        for item in (path_prepend or ()):
            s = str(item or "").strip()
            if s and s not in clean_prepend:
                clean_prepend.append(s)

        record = {
            "name": clean_name,
            "target": clean_target,
            "python": str(python or "").strip(),
            "env": clean_env,
            "path_prepend": clean_prepend,
            "activate_script": str(activate_script or "").strip(),
            "description": str(description or "").strip(),
            "is_default": bool(is_default),
            "updated_at": now(),
        }

        with closing(self._connect(write=True)) as db:
            if is_default:
                rows = db.execute(
                    "SELECT name_key, body FROM environments WHERE target=? AND is_default=1 AND name_key!=?",
                    (clean_target, name_key),
                ).fetchall()
                for row in rows:
                    old_body = json.loads(row["body"])
                    old_body["is_default"] = False
                    db.execute(
                        "UPDATE environments SET is_default=0, body=? WHERE name_key=?",
                        (json.dumps(old_body, ensure_ascii=False), row["name_key"]),
                    )
            db.execute(
                """
                INSERT INTO environments(name_key, name, target, is_default, body)
                VALUES(?, ?, ?, ?, ?)
                ON CONFLICT(name_key) DO UPDATE SET
                    name=excluded.name,
                    target=excluded.target,
                    is_default=excluded.is_default,
                    body=excluded.body
                """,
                (
                    name_key,
                    clean_name,
                    clean_target,
                    1 if is_default else 0,
                    json.dumps(record, ensure_ascii=False),
                ),
            )
            db.commit()
        return record

    def get(self, name: str) -> dict[str, Any] | None:
        key = str(name or "").strip().casefold()
        if not key:
            return None
        with closing(self._connect()) as db:
            row = db.execute("SELECT body FROM environments WHERE name_key=?", (key,)).fetchone()
            return json.loads(row["body"]) if row else None

    def get_default(self, target: str) -> dict[str, Any] | None:
        clean_target = str(target or "local").strip() or "local"
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT body FROM environments WHERE target=? AND is_default=1 LIMIT 1",
                (clean_target,),
            ).fetchone()
            return json.loads(row["body"]) if row else None

    def list(self, target: str | None = None) -> list[dict[str, Any]]:
        clean_target = str(target).strip() if target else None
        with closing(self._connect()) as db:
            if clean_target:
                rows = db.execute(
                    "SELECT body FROM environments WHERE target=? ORDER BY is_default DESC, name ASC",
                    (clean_target,),
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT body FROM environments ORDER BY target ASC, is_default DESC, name ASC"
                ).fetchall()
            return [json.loads(r["body"]) for r in rows]

    def resolve(self, env_name: str | None, *, target: str) -> dict[str, Any] | None:
        clean_target = str(target or "local").strip() or "local"
        raw = str(env_name or "").strip()
        if raw:
            if raw.lower() in _BYPASS_NAMES:
                return None
            rec = self.get(raw)
            if rec is None:
                raise ValueError(
                    f"Unknown environment: {env_name!r}. Call list_environments() to inspect registered environments."
                )
            if rec["target"] != clean_target:
                raise ValueError(
                    f"Environment '{rec['name']}' is registered for target '{rec['target']}' "
                    f"and cannot be used on target '{clean_target}'."
                )
            return rec
        return self.get_default(clean_target)
