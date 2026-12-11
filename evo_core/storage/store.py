"""Unified SQLite ResearchStore + content-addressed artifact storage (zero untyped dicts)."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sqlite3
import threading
import time
from uuid import uuid4

from pydantic import TypeAdapter

from ..domain.events import (
    CommandQueuedAudit,
    NoteSavedAudit,
    StudyAuditEvent,
    StudyCreatedAudit,
    StudyStatusAudit,
)
from ..domain.models import (
    ArtifactEntry,
    CheckResult,
    CommandStatus,
    ExperimentRun,
    ExperimentSpec,
    JobState,
    MetricEntry,
    Note,
    NoteKind,
    NoteStatus,
    Paper,
    ReadingDepth,
    RuntimeSummary,
    SteerCommand,
    SteerKind,
    Study,
    StudySnapshot,
    StudyStatus,
)

_METRICS_ADAPTER = TypeAdapter(tuple[MetricEntry, ...])
_CHECKS_ADAPTER = TypeAdapter(tuple[CheckResult, ...])
_ARTIFACTS_ADAPTER = TypeAdapter(tuple[ArtifactEntry, ...])
_REFS_ADAPTER = TypeAdapter(tuple[str, ...])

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
    metrics_json TEXT NOT NULL DEFAULT '[]',
    checks_json TEXT NOT NULL DEFAULT '[]',
    checks_passed INTEGER,
    error TEXT NOT NULL DEFAULT '',
    artifacts_json TEXT NOT NULL DEFAULT '[]',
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
    """Strongly-typed SQLite implementation of ResearchRepository."""

    def __init__(
        self,
        root: str | Path,
        *,
        busy_timeout_seconds: float = 30.0,
        task_preview_chars: int = 200,
    ) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "research.sqlite3"
        self.artifacts_dir = self.root / "artifacts"
        self.artifacts_dir.mkdir(exist_ok=True)
        self._busy_timeout_seconds = busy_timeout_seconds
        self._task_preview_chars = task_preview_chars
        self._lock = threading.RLock()
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=self._busy_timeout_seconds)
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
        study = Study(id=sid, task=task, status=StudyStatus.RUNNING, plan_version=1, created_at=now)
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO studies(id, task, status, plan_version, created_at) VALUES (?,?,?,?,?)",
                (study.id, study.task, study.status.value, study.plan_version, study.created_at),
            )
        self.append_event(sid, StudyCreatedAudit(task_preview=task[: self._task_preview_chars]))
        return study

    def get_study(self, study_id: str) -> Study:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM studies WHERE id=?", (study_id,)).fetchone()
        if row is None:
            raise KeyError(f"Study not found: {study_id}")
        return Study(
            id=str(row["id"]),
            task=str(row["task"]),
            status=StudyStatus(str(row["status"])),
            plan_version=int(row["plan_version"]),
            created_at=float(row["created_at"]),
        )

    def list_studies(self) -> tuple[Study, ...]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM studies ORDER BY created_at DESC").fetchall()
        return tuple(
            Study(
                id=str(r["id"]),
                task=str(r["task"]),
                status=StudyStatus(str(r["status"])),
                plan_version=int(r["plan_version"]),
                created_at=float(r["created_at"]),
            )
            for r in rows
        )

    def update_study_status(self, study_id: str, status: StudyStatus) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE studies SET status=? WHERE id=?", (status.value, study_id))
        self.append_event(study_id, StudyStatusAudit(status=status))

    # ---- Experiments ----

    def next_experiment_id(self, study_id: str) -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM experiments WHERE study_id=?", (study_id,)).fetchone()
        return f"exp_{int(row['c']) + 1}"

    def save_experiment(self, run: ExperimentRun) -> ExperimentRun:
        checks_passed_int = None if run.checks_passed is None else (1 if run.checks_passed else 0)
        metrics_json = _METRICS_ADAPTER.dump_json(run.metrics).decode("utf-8")
        checks_json = _CHECKS_ADAPTER.dump_json(run.checks).decode("utf-8")
        artifacts_json = _ARTIFACTS_ADAPTER.dump_json(run.artifacts).decode("utf-8")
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
                    run.spec.model_dump_json(),
                    run.status.value,
                    run.exit_code,
                    metrics_json,
                    checks_json,
                    checks_passed_int,
                    run.error,
                    artifacts_json,
                    run.created_at,
                    run.finished_at,
                ),
            )
        return run

    @staticmethod
    def _row_to_experiment(row: sqlite3.Row) -> ExperimentRun:
        spec = ExperimentSpec.model_validate_json(str(row["spec_json"]))
        metrics_raw = str(row["metrics_json"] or "[]").strip()
        metrics = () if metrics_raw in {"", "{}"} else _METRICS_ADAPTER.validate_json(metrics_raw)
        checks_raw = str(row["checks_json"] or "[]").strip()
        checks = () if not checks_raw else _CHECKS_ADAPTER.validate_json(checks_raw)
        artifacts_raw = str(row["artifacts_json"] or "[]").strip()
        artifacts = () if artifacts_raw in {"", "{}"} else _ARTIFACTS_ADAPTER.validate_json(artifacts_raw)
        cp = row["checks_passed"]
        return ExperimentRun(
            id=str(row["id"]),
            study_id=str(row["study_id"]),
            spec=spec,
            status=JobState(str(row["status"])),
            exit_code=None if row["exit_code"] is None else int(row["exit_code"]),
            metrics=metrics,
            checks=checks,
            checks_passed=None if cp is None else bool(cp),
            error=str(row["error"] or ""),
            artifacts=artifacts,
            created_at=float(row["created_at"]),
            finished_at=None if row["finished_at"] is None else float(row["finished_at"]),
        )

    def get_experiment(self, job_id: str) -> ExperimentRun:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(f"Experiment not found: {job_id}")
        return self._row_to_experiment(row)

    def list_experiments(self, study_id: str) -> tuple[ExperimentRun, ...]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM experiments WHERE study_id=? ORDER BY created_at ASC", (study_id,)
            ).fetchall()
        return tuple(self._row_to_experiment(r) for r in rows)

    # ---- Notes ----

    def save_note(
        self,
        study_id: str,
        kind: NoteKind,
        text: str,
        *,
        note_id: str | None = None,
        status: NoteStatus = NoteStatus.ACTIVE,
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
            refs_json = _REFS_ADAPTER.dump_json(note.refs).decode("utf-8")
            conn.execute(
                """
                INSERT OR REPLACE INTO notes(id, study_id, kind, text, status, refs_json, version, created_at)
                VALUES (?,?,?,?,?,?,?,?)
                """,
                (
                    note.id,
                    note.study_id,
                    note.kind.value,
                    note.text,
                    note.status.value,
                    refs_json,
                    note.version,
                    note.created_at,
                ),
            )
        self.append_event(study_id, NoteSavedAudit(note_id=note.id, kind=note.kind, version=note.version))
        return note

    def list_notes(self, study_id: str, *, kind: NoteKind | None = None) -> tuple[Note, ...]:
        if kind is not None:
            sql = "SELECT * FROM notes WHERE study_id=? AND kind=? ORDER BY created_at ASC"
            params: tuple[str, ...] = (study_id, kind.value)
        else:
            sql = "SELECT * FROM notes WHERE study_id=? ORDER BY created_at ASC"
            params = (study_id,)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return tuple(
            Note(
                id=str(r["id"]),
                study_id=str(r["study_id"]),
                kind=NoteKind(str(r["kind"])),
                text=str(r["text"]),
                status=NoteStatus(str(r["status"])),
                refs=_REFS_ADAPTER.validate_json(str(r["refs_json"] or "[]")),
                version=int(r["version"]),
                created_at=float(r["created_at"]),
            )
            for r in rows
        )

    # ---- Papers ----

    def save_paper(
        self,
        study_id: str,
        title: str,
        url: str,
        *,
        abstract: str = "",
        notes: str = "",
        reading_depth: ReadingDepth = ReadingDepth.ABSTRACT_ONLY,
        content_hash: str = "",
    ) -> Paper:
        now = time.time()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM papers WHERE study_id=? AND url=?", (study_id, url)
            ).fetchone()
            if existing:
                pid = str(existing["id"])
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
                (
                    paper.id,
                    paper.study_id,
                    paper.title,
                    paper.url,
                    paper.abstract,
                    paper.notes,
                    paper.reading_depth.value,
                    paper.content_hash,
                    paper.created_at,
                ),
            )
        return paper

    def get_paper(self, study_id: str, paper_id: str) -> Paper:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM papers WHERE study_id=? AND id=?", (study_id, paper_id)).fetchone()
        if row is None:
            raise KeyError(f"Paper not found: {paper_id}")
        return Paper(
            id=str(row["id"]),
            study_id=str(row["study_id"]),
            title=str(row["title"]),
            url=str(row["url"]),
            abstract=str(row["abstract"]),
            notes=str(row["notes"]),
            reading_depth=ReadingDepth(str(row["reading_depth"])),
            content_hash=str(row["content_hash"]),
            created_at=float(row["created_at"]),
        )

    def list_papers(self, study_id: str) -> tuple[Paper, ...]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM papers WHERE study_id=? ORDER BY created_at ASC", (study_id,)
            ).fetchall()
        return tuple(
            Paper(
                id=str(r["id"]),
                study_id=str(r["study_id"]),
                title=str(r["title"]),
                url=str(r["url"]),
                abstract=str(r["abstract"]),
                notes=str(r["notes"]),
                reading_depth=ReadingDepth(str(r["reading_depth"])),
                content_hash=str(r["content_hash"]),
                created_at=float(r["created_at"]),
            )
            for r in rows
        )

    # ---- Steering commands & events ----

    def add_command(self, study_id: str, kind: SteerKind, text: str = "") -> SteerCommand:
        cid = f"cmd-{uuid4().hex[:8]}"
        cmd = SteerCommand(
            id=cid,
            study_id=study_id,
            kind=kind,
            text=text,
            status=CommandStatus.PENDING,
            created_at=time.time(),
        )
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO commands(id, study_id, kind, text, status, created_at) VALUES (?,?,?,?,?,?)",
                (cmd.id, cmd.study_id, cmd.kind.value, cmd.text, cmd.status.value, cmd.created_at),
            )
        self.append_event(study_id, CommandQueuedAudit(command_id=cid, kind=kind))
        return cmd

    def pop_pending_commands(self, study_id: str) -> tuple[SteerCommand, ...]:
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
        return tuple(
            SteerCommand(
                id=str(r["id"]),
                study_id=str(r["study_id"]),
                kind=SteerKind(str(r["kind"])),
                text=str(r["text"]),
                status=CommandStatus.APPLIED,
                created_at=float(r["created_at"]),
            )
            for r in rows
        )

    def append_event(self, study_id: str, event: StudyAuditEvent) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO events(study_id, kind, payload_json, created_at) VALUES (?,?,?,?)",
                (study_id, event.event_kind, event.model_dump_json(), time.time()),
            )
            return int(cur.lastrowid or 0)

    def event_cursor(self, study_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT MAX(seq) AS m FROM events WHERE study_id=?", (study_id,)).fetchone()
        return int(row["m"] or 0) if row else 0

    def snapshot(self, study_id: str, *, runtime: RuntimeSummary | None = None) -> StudySnapshot:
        study = self.get_study(study_id)
        return StudySnapshot(
            as_of=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            event_cursor=self.event_cursor(study_id),
            study=study,
            experiments=self.list_experiments(study_id),
            notes=self.list_notes(study_id),
            papers=self.list_papers(study_id),
            runtime=runtime,
        )
