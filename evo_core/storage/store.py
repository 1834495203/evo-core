"""Unified SQLite ResearchStore + content-addressed artifact storage.

Replaces the legacy split SQLite/projection/document stores with a single durable ledger.
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any
from uuid import uuid4

from ..domain.models import (
    CheckResult,
    ExperimentRun,
    ExperimentSpec,
    Note,
    Paper,
    SteerCommand,
    SteerKind,
    Study,
)

_SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS studies (
    id TEXT PRIMARY KEY,
    task TEXT NOT NULL,
    status TEXT NOT NULL,
    plan_version INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL,
    spec_json TEXT NOT NULL,
    status TEXT NOT NULL,
    exit_code INTEGER,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    checks_json TEXT NOT NULL DEFAULT '[]',
    checks_passed INTEGER,
    error TEXT NOT NULL DEFAULT '',
    artifacts_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL,
    finished_at REAL
);
CREATE TABLE IF NOT EXISTS notes (
    id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    refs_json TEXT NOT NULL DEFAULT '[]',
    version INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS papers (
    id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL,
    title TEXT NOT NULL,
    url TEXT NOT NULL,
    abstract TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    reading_depth TEXT NOT NULL DEFAULT 'abstract_only',
    content_hash TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS commands (
    id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    text TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending',
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    study_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
"""


class ResearchStore:
    """Single source of truth for studies, experiments, notes, papers, commands, and artifacts."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "research.sqlite3"
        self.artifacts_dir = self.root / "artifacts"
        self.artifacts_dir.mkdir(exist_ok=True)
        self._lock = threading.RLock()
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    # ---- Content-addressed artifacts ----

    def put_artifact(self, content: bytes | str) -> str:
        raw = content.encode("utf-8") if isinstance(content, str) else content
        sha = hashlib.sha256(raw).hexdigest()
        target = self.artifacts_dir / sha[:2] / sha
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        return sha

    def get_artifact(self, sha: str) -> bytes:
        clean = sha.removeprefix("artifact:").strip()
        path = self.artifacts_dir / clean[:2] / clean
        if not path.is_file():
            raise FileNotFoundError(f"Artifact not found: {sha}")
        return path.read_bytes()

    # ---- Studies ----

    def create_study(self, task: str, *, study_id: str | None = None) -> Study:
        sid = study_id or f"study-{uuid4().hex[:10]}"
        now = time.time()
        study = Study(id=sid, task=task, status="running", plan_version=1, created_at=now)
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO studies(id, task, status, plan_version, created_at) VALUES (?,?,?,?,?)",
                (study.id, study.task, study.status, study.plan_version, study.created_at),
            )
        self.append_event(sid, "study.created", {"task": task[:200]})
        return study

    def get_study(self, study_id: str) -> Study:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM studies WHERE id=?", (study_id,)).fetchone()
        if row is None:
            raise KeyError(f"Study not found: {study_id}")
        return Study(
            id=row["id"],
            task=row["task"],
            status=row["status"],
            plan_version=int(row["plan_version"]),
            created_at=float(row["created_at"]),
        )

    def list_studies(self) -> list[Study]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM studies ORDER BY created_at DESC").fetchall()
        return [
            Study(
                id=r["id"],
                task=r["task"],
                status=r["status"],
                plan_version=int(r["plan_version"]),
                created_at=float(r["created_at"]),
            )
            for r in rows
        ]

    def update_study_status(self, study_id: str, status: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE studies SET status=? WHERE id=?", (status, study_id))
        self.append_event(study_id, "study.status", {"status": status})

    # ---- Experiments ----

    def next_experiment_id(self, study_id: str) -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM experiments WHERE study_id=?", (study_id,)).fetchone()
        return f"exp_{int(row['c']) + 1}"

    def save_experiment(self, run: ExperimentRun) -> ExperimentRun:
        checks_passed_int = None if run.checks_passed is None else (1 if run.checks_passed else 0)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO experiments
                (id, study_id, spec_json, status, exit_code, metrics_json, checks_json,
                 checks_passed, error, artifacts_json, created_at, finished_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    run.id,
                    run.study_id,
                    json.dumps(asdict(run.spec), ensure_ascii=False),
                    run.status,
                    run.exit_code,
                    json.dumps(run.metrics, ensure_ascii=False),
                    json.dumps([asdict(c) for c in run.checks], ensure_ascii=False),
                    checks_passed_int,
                    run.error,
                    json.dumps(run.artifacts, ensure_ascii=False),
                    run.created_at,
                    run.finished_at,
                ),
            )
        return run

    @staticmethod
    def _row_to_experiment(row: sqlite3.Row) -> ExperimentRun:
        sd = json.loads(row["spec_json"])
        spec = ExperimentSpec(
            name=sd["name"],
            purpose=sd["purpose"],
            comparison=sd["comparison"],
            metrics=tuple(sd.get("metrics") or ()),
            entrypoint=sd.get("entrypoint", ""),
            command=sd.get("command", ""),
            files=tuple(sd.get("files") or ()),
            check_entrypoint=sd.get("check_entrypoint", ""),
            metrics_path=sd.get("metrics_path", "outputs/metrics.json"),
            parent_id=sd.get("parent_id"),
            backend=sd.get("backend", "local"),
        )
        checks = [CheckResult(**c) for c in json.loads(row["checks_json"] or "[]")]
        cp = row["checks_passed"]
        return ExperimentRun(
            id=row["id"],
            study_id=row["study_id"],
            spec=spec,
            status=row["status"],
            exit_code=row["exit_code"],
            metrics=json.loads(row["metrics_json"] or "{}"),
            checks=checks,
            checks_passed=None if cp is None else bool(cp),
            error=row["error"] or "",
            artifacts=json.loads(row["artifacts_json"] or "{}"),
            created_at=float(row["created_at"]),
            finished_at=row["finished_at"],
        )

    def get_experiment(self, job_id: str) -> ExperimentRun:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(f"Experiment not found: {job_id}")
        return self._row_to_experiment(row)

    def list_experiments(self, study_id: str) -> list[ExperimentRun]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM experiments WHERE study_id=? ORDER BY created_at ASC", (study_id,)
            ).fetchall()
        return [self._row_to_experiment(r) for r in rows]

    # ---- Notes ----

    def save_note(
        self,
        study_id: str,
        kind: str,
        text: str,
        *,
        note_id: str | None = None,
        status: str = "active",
        refs: tuple[str, ...] = (),
    ) -> Note:
        now = time.time()
        with self._lock, self._connect() as conn:
            if note_id:
                existing = conn.execute("SELECT version FROM notes WHERE id=?", (note_id,)).fetchone()
                version = int(existing["version"]) + 1 if existing else 1
                nid = note_id
            else:
                cnt = conn.execute("SELECT COUNT(*) AS c FROM notes WHERE study_id=?", (study_id,)).fetchone()["c"]
                nid = f"note-{int(cnt) + 1}"
                version = 1
            note = Note(
                id=nid,
                study_id=study_id,
                kind=kind,
                text=text,
                status=status,
                refs=tuple(refs),
                version=version,
                created_at=now,
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO notes(id, study_id, kind, text, status, refs_json, version, created_at)
                VALUES (?,?,?,?,?,?,?,?)
                """,
                (note.id, note.study_id, note.kind, note.text, note.status, json.dumps(list(note.refs)), note.version, note.created_at),
            )
        self.append_event(study_id, "note.saved", {"note_id": note.id, "kind": note.kind, "version": note.version})
        return note

    def list_notes(self, study_id: str, *, kind: str = "") -> list[Note]:
        sql = "SELECT * FROM notes WHERE study_id=?"
        params: list[Any] = [study_id]
        if kind:
            sql += " AND kind=?"
            params.append(kind)
        sql += " ORDER BY created_at ASC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            Note(
                id=r["id"],
                study_id=r["study_id"],
                kind=r["kind"],
                text=r["text"],
                status=r["status"],
                refs=tuple(json.loads(r["refs_json"] or "[]")),
                version=int(r["version"]),
                created_at=float(r["created_at"]),
            )
            for r in rows
        ]

    # ---- Papers ----

    def save_paper(
        self,
        study_id: str,
        title: str,
        url: str,
        *,
        abstract: str = "",
        notes: str = "",
        reading_depth: str = "abstract_only",
        content_hash: str = "",
    ) -> Paper:
        now = time.time()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM papers WHERE study_id=? AND url=?", (study_id, url)
            ).fetchone()
            if existing:
                pid = existing["id"]
            else:
                cnt = conn.execute("SELECT COUNT(*) AS c FROM papers WHERE study_id=?", (study_id,)).fetchone()["c"]
                pid = f"paper-{int(cnt) + 1}"
            paper = Paper(
                id=pid,
                study_id=study_id,
                title=title,
                url=url,
                abstract=abstract,
                notes=notes,
                reading_depth=reading_depth,
                content_hash=content_hash,
                created_at=now,
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO papers
                (id, study_id, title, url, abstract, notes, reading_depth, content_hash, created_at)
                VALUES (?,?,?,?,?,?,?,?,?)
                """,
                (paper.id, paper.study_id, paper.title, paper.url, paper.abstract, paper.notes, paper.reading_depth, paper.content_hash, paper.created_at),
            )
        return paper

    def get_paper(self, study_id: str, paper_id: str) -> Paper:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM papers WHERE study_id=? AND id=?", (study_id, paper_id)).fetchone()
        if row is None:
            raise KeyError(f"Paper not found: {paper_id}")
        return Paper(
            id=row["id"],
            study_id=row["study_id"],
            title=row["title"],
            url=row["url"],
            abstract=row["abstract"],
            notes=row["notes"],
            reading_depth=row["reading_depth"],
            content_hash=row["content_hash"],
            created_at=float(row["created_at"]),
        )

    def list_papers(self, study_id: str) -> list[Paper]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM papers WHERE study_id=? ORDER BY created_at ASC", (study_id,)
            ).fetchall()
        return [
            Paper(
                id=r["id"],
                study_id=r["study_id"],
                title=r["title"],
                url=r["url"],
                abstract=r["abstract"],
                notes=r["notes"],
                reading_depth=r["reading_depth"],
                content_hash=r["content_hash"],
                created_at=float(r["created_at"]),
            )
            for r in rows
        ]

    # ---- Steering commands & events ----

    def add_command(self, study_id: str, kind: SteerKind, text: str = "") -> SteerCommand:
        cid = f"cmd-{uuid4().hex[:8]}"
        cmd = SteerCommand(id=cid, study_id=study_id, kind=kind, text=text, status="pending", created_at=time.time())
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO commands(id, study_id, kind, text, status, created_at) VALUES (?,?,?,?,?,?)",
                (cmd.id, cmd.study_id, cmd.kind, cmd.text, cmd.status, cmd.created_at),
            )
        self.append_event(study_id, "command.queued", {"command_id": cid, "kind": kind})
        return cmd

    def pop_pending_commands(self, study_id: str) -> list[SteerCommand]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM commands WHERE study_id=? AND status='pending' ORDER BY created_at ASC",
                (study_id,),
            ).fetchall()
            if rows:
                conn.execute(
                    "UPDATE commands SET status='applied' WHERE study_id=? AND status='pending'",
                    (study_id,),
                )
        return [
            SteerCommand(
                id=r["id"],
                study_id=r["study_id"],
                kind=r["kind"],
                text=r["text"],
                status="applied",
                created_at=float(r["created_at"]),
            )
            for r in rows
        ]

    def append_event(self, study_id: str, kind: str, payload: dict[str, Any]) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO events(study_id, kind, payload_json, created_at) VALUES (?,?,?,?)",
                (study_id, kind, json.dumps(payload, ensure_ascii=False), time.time()),
            )
            return int(cur.lastrowid or 0)

    def event_cursor(self, study_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT MAX(seq) AS m FROM events WHERE study_id=?", (study_id,)).fetchone()
        return int(row["m"] or 0) if row else 0

    def snapshot(self, study_id: str) -> dict[str, Any]:
        study = self.get_study(study_id)
        return {
            "as_of": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "event_cursor": self.event_cursor(study_id),
            "study": asdict(study),
            "experiments": [asdict(e) for e in self.list_experiments(study_id)],
            "notes": [asdict(n) for n in self.list_notes(study_id)],
            "papers": [asdict(p) for p in self.list_papers(study_id)],
        }
