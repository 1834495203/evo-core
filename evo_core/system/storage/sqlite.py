"""Single transactional write boundary for studies, evidence, jobs and commands."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Iterator

from ..domain import Job, ResearchRecord, Study, document, encode, experiment_name, experiment_name_key, job_from, now, study_from


class ConflictError(ValueError):
    """A stale proposal or mismatched idempotency key must be reconsidered."""


class SqliteResearchStore:
    def __init__(self, path: Path):
        self.path = path.resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS studies (
                    id TEXT PRIMARY KEY, revision INTEGER NOT NULL, body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS records (
                    id TEXT PRIMARY KEY, study_id TEXT NOT NULL REFERENCES studies(id), body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS record_revisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    record_id TEXT NOT NULL REFERENCES records(id),
                    study_id TEXT NOT NULL REFERENCES studies(id),
                    version INTEGER NOT NULL,
                    body TEXT NOT NULL,
                    updated_at TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS record_revisions_by_record ON record_revisions(record_id, version);
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, study_id TEXT NOT NULL REFERENCES studies(id),
                    request_key TEXT NOT NULL, status TEXT NOT NULL, body TEXT NOT NULL,
                    UNIQUE(study_id, request_key));
                CREATE TABLE IF NOT EXISTS commands (
                    id TEXT PRIMARY KEY, study_id TEXT NOT NULL REFERENCES studies(id),
                    status TEXT NOT NULL, body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS experiment_names (
                    study_id TEXT NOT NULL REFERENCES studies(id), name_key TEXT NOT NULL,
                    job_id TEXT NOT NULL UNIQUE REFERENCES jobs(id),
                    PRIMARY KEY(study_id, name_key));
                CREATE TABLE IF NOT EXISTS job_providers (
                    job_id TEXT PRIMARY KEY REFERENCES jobs(id), owner TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS execution_reservations (
                    study_id TEXT NOT NULL REFERENCES studies(id), request_key TEXT NOT NULL,
                    owner TEXT NOT NULL, fingerprint TEXT NOT NULL, job_id TEXT,
                    PRIMARY KEY(study_id, request_key));
                CREATE TABLE IF NOT EXISTS submission_names (
                    study_id TEXT NOT NULL REFERENCES studies(id), name_key TEXT NOT NULL,
                    request_key TEXT NOT NULL, PRIMARY KEY(study_id, name_key));
                CREATE TABLE IF NOT EXISTS events (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    study_id TEXT NOT NULL REFERENCES studies(id), kind TEXT NOT NULL,
                    actor TEXT NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS events_by_study ON events(study_id, sequence);
                CREATE TABLE IF NOT EXISTS counters (
                    prefix TEXT PRIMARY KEY,
                    val INTEGER NOT NULL
                );
            """)

    def next_id(self, prefix: str, *, sep: str = "-") -> str:
        key = f"{prefix}{sep}"
        with self.connection(write=True) as db:
            db.execute("INSERT OR IGNORE INTO counters VALUES(?, 0)", (key,))
            db.execute("UPDATE counters SET val = val + 1 WHERE prefix = ?", (key,))
            num = db.execute("SELECT val FROM counters WHERE prefix = ?", (key,)).fetchone()[0]
        return f"{prefix}{sep}{num}"

    @contextmanager
    def connection(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=10000")
        db.execute("PRAGMA foreign_keys=ON")
        try:
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            if db.in_transaction:
                db.commit()
        except BaseException:
            if db.in_transaction:
                db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def event(db, study_id: str, kind: str, payload: dict, actor: str = "controller") -> None:
        db.execute("INSERT INTO events(study_id,kind,actor,payload,created_at) VALUES(?,?,?,?,?)",
                   (study_id, kind, actor, encode(payload), now()))

    @staticmethod
    def study_in(db, study_id: str) -> Study:
        row = db.execute("SELECT body FROM studies WHERE id=?", (study_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown study: {study_id}")
        return study_from(json.loads(row[0]))

    @staticmethod
    def update_in(db, study: Study) -> Study:
        updated = replace(study, revision=study.revision + 1)
        count = db.execute("UPDATE studies SET revision=?,body=? WHERE id=? AND revision=?",
                           (updated.revision, encode(document(updated)), study.id, study.revision)).rowcount
        if count != 1:
            raise ConflictError("Study changed; refresh the snapshot")
        return updated

    def create(self, study: Study) -> None:
        with self.connection(write=True) as db:
            db.execute("INSERT INTO studies VALUES(?,?,?)", (study.id, study.revision, encode(document(study))))
            self.event(db, study.id, "study.created", document(study))

    def get(self, study_id: str) -> Study:
        with self.connection() as db:
            return self.study_in(db, study_id)

    def _validate_ref_belongs_to_study(self, db: sqlite3.Connection, study_id: str, ref: str) -> None:
        row = db.execute("SELECT study_id FROM records WHERE id=? UNION ALL SELECT study_id FROM jobs WHERE id=?",
                         (ref, ref)).fetchall()
        if row:
            if any(r[0] != study_id for r in row):
                raise ValueError(f"Reference is missing or belongs to another study: {ref}")
            return
        if re.fullmatch(r"diag_[a-f0-9]{12}", ref):
            diag_path = self.path.parent / "engineering" / ref / "record.json"
            if diag_path.is_file():
                try:
                    diag = json.loads(diag_path.read_text(encoding="utf-8"))
                except Exception:
                    diag = {}
                if diag.get("study_id") == study_id:
                    return
        if ref.startswith("artifact:"):
            digest_hex = ref.removeprefix("artifact:")
            if len(digest_hex) == 64 and all(c in "0123456789abcdef" for c in digest_hex):
                if (self.path.parent / "artifacts" / digest_hex).is_file():
                    return
        raise ValueError(f"Reference is missing or belongs to another study: {ref}")

    @staticmethod
    def _advance_phase(study: Study, target: str) -> Study:
        order = {
            "intake": 0,
            "planning": 1,
            "experimenting": 2,
            "analyzing": 3,
            "reporting": 4,
        }
        cur_rank = order.get(study.phase, -1)
        tgt_rank = order.get(target, -1)
        if tgt_rank > cur_rank and cur_rank >= 0:
            return replace(study, phase=target)
        return study

    def get_record(self, study_id: str, record_id: str) -> ResearchRecord:
        with self.connection() as db:
            row = db.execute(
                "SELECT body FROM records WHERE id=? AND study_id=?",
                (record_id, study_id),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown record: {record_id}")
            data = json.loads(row[0])
            return ResearchRecord(
                id=data["id"],
                study_id=data["study_id"],
                kind=data["kind"],
                text=data["text"],
                refs=tuple(data.get("refs") or ()),
                details=dict(data.get("details") or {}),
                created_at=data.get("created_at", now()),
            )

    def record_history(self, study_id: str, record_id: str) -> list[dict[str, Any]]:
        with self.connection() as db:
            rows = db.execute(
                "SELECT version, body, updated_at FROM record_revisions "
                "WHERE study_id=? AND record_id=? ORDER BY version ASC",
                (study_id, record_id),
            ).fetchall()
            return [
                {"version": r["version"], "updated_at": r["updated_at"], "record": json.loads(r["body"])}
                for r in rows
            ]

    def append(self, record: ResearchRecord, *, expected_revision: int | None = None) -> Study:
        with self.connection(write=True) as db:
            study = self.study_in(db, record.study_id)
            if expected_revision is not None and study.revision != expected_revision:
                raise ConflictError("Evidence arrived or the plan changed; refresh the snapshot")
            for ref in record.refs:
                self._validate_ref_belongs_to_study(db, study.id, ref)
            db.execute("INSERT INTO records VALUES(?,?,?)", (record.id, study.id, encode(document(record))))
            if record.kind == "report":
                study = replace(study, phase="reporting")
            elif record.kind in {"experiment", "observation", "limitation"}:
                has_finished_job = db.execute(
                    "SELECT 1 FROM jobs WHERE study_id=? AND status IN ('succeeded','failed') LIMIT 1",
                    (study.id,),
                ).fetchone() is not None
                study = self._advance_phase(study, "analyzing" if has_finished_job else "planning")
            elif record.kind in {"goal", "hypothesis", "literature", "source"}:
                study = self._advance_phase(study, "planning")
            if record.kind == "goal":
                explicit_phase = str(record.details.get("phase") or "").strip()
                if explicit_phase:
                    study = replace(study, phase=explicit_phase)
                next_act = str(record.details.get("next_action") or record.details.get("title") or record.text.strip()[:160]).strip()
                if next_act:
                    study = replace(study, next_action=next_act)
            elif record.kind == "decision" and record.details.get("next_action"):
                study = replace(study, next_action=record.details["next_action"])
            updated = self.update_in(db, study)
            self.event(db, study.id, f"research.{record.kind}", document(record))
            return updated

    def update_record(self, record: ResearchRecord, *, expected_revision: int | None = None) -> Study:
        with self.connection(write=True) as db:
            study = self.study_in(db, record.study_id)
            if expected_revision is not None and study.revision != expected_revision:
                raise ConflictError("Evidence arrived or the plan changed; refresh the snapshot")
            row = db.execute(
                "SELECT body FROM records WHERE id=? AND study_id=?",
                (record.id, study.id),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown record: {record.id}")
            for ref in record.refs:
                self._validate_ref_belongs_to_study(db, study.id, ref)
            old_body = row[0]
            old_data = json.loads(old_body)
            old_version = int((old_data.get("details") or {}).get("version") or 1)
            db.execute(
                "INSERT INTO record_revisions(record_id, study_id, version, body, updated_at) VALUES(?,?,?,?,?)",
                (record.id, study.id, old_version, old_body, now()),
            )
            db.execute(
                "UPDATE records SET body=? WHERE id=? AND study_id=?",
                (encode(document(record)), record.id, study.id),
            )
            if record.kind == "goal":
                explicit_phase = str(record.details.get("phase") or "").strip()
                if explicit_phase:
                    study = replace(study, phase=explicit_phase)
                if record.details.get("status", "active") == "active":
                    next_act = str(record.details.get("next_action") or record.details.get("title") or record.text.strip()[:160]).strip()
                    if next_act:
                        study = replace(study, next_action=next_act)
            elif record.kind == "experiment":
                study = self._advance_phase(study, "analyzing")
            updated = self.update_in(db, study)
            self.event(db, study.id, "research.note_updated", document(record))
            return updated

    def revise(self, study: Study, kind: str) -> Study:
        with self.connection(write=True) as db:
            updated = self.update_in(db, study)
            self.event(db, study.id, kind, document(updated))
            return updated

    @staticmethod
    def _used_budget_in(db: sqlite3.Connection, study_id: str) -> tuple[int, int]:
        jobs_used = db.execute(
            "SELECT count(*) FROM jobs WHERE study_id=? AND status!='failed'",
            (study_id,),
        ).fetchone()[0]
        pending = db.execute(
            "SELECT count(*) FROM execution_reservations WHERE study_id=? AND job_id IS NULL",
            (study_id,),
        ).fetchone()[0]
        return jobs_used + pending, pending

    def enqueue(self, job: Job, *, expected_revision: int | None = None) -> Job:
        with self.connection(write=True) as db:
            study = self.study_in(db, job.study_id)
            old = db.execute("SELECT body FROM jobs WHERE study_id=? AND request_key=?",
                             (study.id, job.request_key)).fetchone()
            if old:
                previous = job_from(json.loads(old[0]))
                if previous.fingerprint != job.fingerprint:
                    raise ConflictError("Idempotency key was already used for different inputs")
                return previous
            if expected_revision is not None and study.revision != expected_revision:
                raise ConflictError("Stale experiment proposal")
            if study.status != "running" or study.plan_version != job.plan_version:
                raise ConflictError("Study is paused or experiment uses an obsolete plan")
            count, _ = self._used_budget_in(db, study.id)
            if study.max_experiments is not None and count >= study.max_experiments:
                raise ValueError("Experiment budget exhausted; analyze existing evidence and report")
            name = experiment_name(job.spec.get("name", ""))
            if name and db.execute("SELECT job_id FROM experiment_names WHERE study_id=? AND name_key=?",
                                   (study.id, experiment_name_key(name))).fetchone():
                raise ValueError(f"Experiment name already exists in this study: {name!r}; choose a different name")
            db.execute("INSERT INTO jobs VALUES(?,?,?,?,?)",
                       (job.id, study.id, job.request_key, job.status, encode(document(job))))
            if name:
                db.execute("INSERT INTO experiment_names VALUES(?,?,?)",
                           (study.id, experiment_name_key(name), job.id))
            study = self._advance_phase(study, "experimenting")
            self.update_in(db, replace(study,
                next_action=f"Collect and interpret experiment {name or job.id}: {job.spec['purpose']}"))
            self.event(db, study.id, "experiment.queued", {"job_id": job.id, "name": name, "purpose": job.spec["purpose"]}, "harness")
            return job

    def get_job(self, job_id: str) -> Job:
        with self.connection() as db:
            row = db.execute("SELECT body FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown experiment: {job_id}")
            return job_from(json.loads(row[0]))

    def reserve_execution(self, study_id, plan_version, request_key, fingerprint, owner, *, name=""):
        """Reserve core budget before an external side effect, across processes.

        Uncertain submissions keep their reservation. Retrying the same key is
        safe only because providers must implement submission idempotency.
        """
        with self.connection(write=True) as db:
            study = self.study_in(db, study_id)
            previous = db.execute("SELECT owner,fingerprint,job_id FROM execution_reservations WHERE study_id=? AND request_key=?",
                                  (study_id, request_key)).fetchone()
            if previous:
                if previous[0] != owner or previous[1] != fingerprint:
                    raise ConflictError("Idempotency key was already used for another provider or different inputs")
                return previous[2]
            if study.status != "running" or study.plan_version != plan_version:
                raise ConflictError("Study is paused or experiment uses an obsolete plan")
            if db.execute("SELECT id FROM jobs WHERE study_id=? AND request_key=?", (study_id, request_key)).fetchone():
                raise ConflictError("Request key belongs to an existing experiment; use a new key after provider migration")
            name = experiment_name(name)
            name_key = experiment_name_key(name)
            if name and (db.execute("SELECT 1 FROM experiment_names WHERE study_id=? AND name_key=?", (study_id, name_key)).fetchone()
                         or db.execute("SELECT 1 FROM submission_names WHERE study_id=? AND name_key=?", (study_id, name_key)).fetchone()):
                raise ConflictError(f"Experiment name already exists in this study: {name!r}; choose a different name")
            count, _ = self._used_budget_in(db, study_id)
            if study.max_experiments is not None and count >= study.max_experiments:
                raise ValueError("Experiment budget exhausted; analyze existing evidence and report")
            db.execute("INSERT INTO execution_reservations VALUES(?,?,?,?,NULL)", (study_id, request_key, owner, fingerprint))
            if name: db.execute("INSERT INTO submission_names VALUES(?,?,?)", (study_id, name_key, request_key))
            self.update_in(db, study)
            self.event(db, study_id, "experiment.reserved", {"request_key": request_key, "owner": owner}, "core")
        return None

    def project_job(self, job: Job, owner: str) -> None:
        """Idempotent read projection of provider-owned facts, not a second executor.

        Immutable identity/input fields cannot be overwritten by another provider.
        A failed projection can be replayed by fetching the same provider record.
        """
        with self.connection(write=True) as db:
            study = self.study_in(db, job.study_id)
            source = db.execute("SELECT owner FROM job_providers WHERE job_id=?", (job.id,)).fetchone()
            if source is not None and source[0] != owner:
                raise ConflictError("Experiment belongs to another provider")
            reservation = db.execute("SELECT owner,fingerprint,job_id FROM execution_reservations WHERE study_id=? AND request_key=?",
                                     (job.study_id, job.request_key)).fetchone()
            if reservation:
                from ..domain import digest
                expected = digest(encode({"plan_version": job.plan_version, "spec": job.spec, "manifest": job.manifest}).encode())
                if reservation[0] != owner or reservation[1] != expected or reservation[2] not in {None, job.id}:
                    raise ConflictError("Provider changed reserved inputs or returned a different job for the same request")
            row = db.execute("SELECT body FROM jobs WHERE id=?", (job.id,)).fetchone()
            body = encode(document(job))
            previous_status = None
            if row:
                old = job_from(json.loads(row[0]))
                previous_status = old.status
                if any(getattr(old, key) != getattr(job, key) for key in
                       ("study_id", "request_key", "fingerprint", "manifest", "spec", "plan_version")):
                    raise ConflictError("Provider changed immutable experiment inputs")
                if row[0] == body:
                    db.execute("INSERT OR IGNORE INTO job_providers VALUES(?,?)", (job.id, owner))
                    db.execute("UPDATE execution_reservations SET job_id=? WHERE study_id=? AND request_key=?",
                               (job.id, job.study_id, job.request_key))
                    return
                if old.status in {"succeeded", "failed", "superseded"} and job.status in {"queued", "running"}: return
                if old.checks and not job.checks: return
                db.execute("UPDATE jobs SET status=?,body=? WHERE id=?", (job.status, body, job.id))
            else:
                db.execute("INSERT INTO jobs VALUES(?,?,?,?,?)", (job.id, job.study_id, job.request_key, job.status, body))
                name = experiment_name(job.spec.get("name", ""))
                if name:
                    db.execute("INSERT INTO experiment_names VALUES(?,?,?)", (job.study_id, experiment_name_key(name), job.id))
            db.execute("INSERT OR IGNORE INTO job_providers VALUES(?,?)", (job.id, owner))
            db.execute("UPDATE execution_reservations SET job_id=? WHERE study_id=? AND request_key=?",
                       (job.id, job.study_id, job.request_key))
            if study.plan_version == job.plan_version and previous_status != job.status:
                label = job.spec.get("name") or job.id
                if job.status in {"succeeded", "failed"}:
                    study = self._advance_phase(study, "analyzing")
                    study = replace(study, next_action=f"Experiment {label} finished; its results are available.")
                elif previous_status is None and job.status in {"queued", "running"}:
                    study = self._advance_phase(study, "experimenting")
                    study = replace(study, next_action=f"Collect and interpret experiment {label}: {job.spec.get('purpose', '')}")
            self.update_in(db, study)
            if previous_status != job.status:
                kind = {"queued": "experiment.queued", "running": "experiment.claimed", "succeeded": "experiment.finished",
                        "failed": "experiment.finished", "superseded": "experiment.superseded"}[job.status]
                self.event(db, job.study_id, kind, {"job_id": job.id, "name": job.spec.get("name", ""),
                           "status": job.status, "owner": owner, "result": job.result}, "projection")
            self.event(db, job.study_id, "experiment.projected", {"job_id": job.id, "status": job.status,
                       "owner": owner}, "projection")

    def resolve_job(self, reference: str, *, study_id: str | None = None) -> Job:
        """Resolve an exact ID or human name, never silently choose an ambiguous study."""
        reference = experiment_name(reference, allow_id=True)
        if not reference:
            raise ValueError("An experiment name or ID is required")
        with self.connection() as db:
            row = db.execute("SELECT body FROM jobs WHERE id=?", (reference,)).fetchone()
            if row is not None:
                job = job_from(json.loads(row[0]))
                if study_id is not None and job.study_id != study_id:
                    raise ValueError("Experiment belongs to another study")
                return job
            query = "SELECT j.body FROM experiment_names n JOIN jobs j ON j.id=n.job_id WHERE n.name_key=?"
            args = [experiment_name_key(reference)]
            if study_id is not None:
                query += " AND n.study_id=?"
                args.append(study_id)
            rows = db.execute(query, args).fetchall()
            if not rows:
                raise KeyError(f"Unknown experiment name or ID: {reference}")
            if len(rows) > 1:
                raise ValueError(f"Ambiguous experiment name: {reference!r}; specify its study or use the ID")
            return job_from(json.loads(rows[0][0]))

    def resolve_experiment_refs(self, study_id: str, refs) -> tuple[str, ...]:
        """Canonicalize named experiment, diagnostic, and paper references in this study."""
        resolved = []
        with self.connection() as db:
            source_by_paper_id: dict[str, str] | None = None
            for raw in refs:
                ref = str(raw or "").strip()
                if not ref:
                    continue
                if ref.startswith("diagnostic:"):
                    ref = ref.removeprefix("diagnostic:").strip()
                elif ref.startswith("paper:") or re.fullmatch(r"paper-\d+", ref):
                    paper_id = ref.removeprefix("paper:").strip()
                    if source_by_paper_id is None:
                        source_by_paper_id = {}
                        for body_json, in db.execute(
                            "SELECT body FROM records WHERE study_id=? ORDER BY rowid", (study_id,)
                        ):
                            rec = json.loads(body_json)
                            if rec.get("kind") == "source":
                                pid = ((rec.get("details") or {}).get("module_ref") or {}).get("id")
                                if pid:
                                    source_by_paper_id[str(pid)] = str(rec["id"])
                    if paper_id in source_by_paper_id:
                        resolved.append(source_by_paper_id[paper_id])
                        continue
                try:
                    key = experiment_name_key(ref)
                except ValueError:
                    resolved.append(ref)
                    continue
                # A ledger record ID has precedence over a human label.
                known = db.execute("SELECT id FROM records WHERE id=? AND study_id=?", (ref, study_id)).fetchone()
                row = None if known else db.execute(
                    "SELECT job_id FROM experiment_names WHERE study_id=? AND name_key=?",
                    (study_id, key),
                ).fetchone()
                resolved.append(row[0] if row else ref)
        return tuple(dict.fromkeys(resolved))

    def claim(
        self,
        worker_id: str,
        study_id: str | None = None,
        targets: tuple[str, ...] | set[str] | frozenset[str] | None = None,
    ) -> Job | None:
        with self.connection(write=True) as db:
            rows = db.execute("SELECT body FROM jobs WHERE status='queued' AND (? IS NULL OR study_id=?) ORDER BY rowid",
                              (study_id, study_id)).fetchall()
            for row in rows:
                job = job_from(json.loads(row[0]))
                if targets is not None and (job.spec.get("target") or "local") not in targets:
                    continue
                study = self.study_in(db, job.study_id)
                if study.status != "running":
                    continue
                pending = db.execute("SELECT body FROM commands WHERE study_id=? AND status='pending'",
                                     (study.id,)).fetchall()
                if any(json.loads(c[0])["kind"] in {"pause", "change_direction"} for c in pending):
                    continue
                # A plan change must never silently start an old queued experiment.
                if job.plan_version != study.plan_version:
                    stale = replace(job, status="superseded")
                    db.execute("UPDATE jobs SET status=?,body=? WHERE id=?",
                               (stale.status, encode(document(stale)), stale.id))
                    self.update_in(db, study)
                    self.event(db, study.id, "experiment.superseded", {"job_id": job.id}, "harness")
                    continue
                claimed = replace(job, status="running", worker_id=worker_id)
                db.execute("UPDATE jobs SET status=?,body=? WHERE id=?",
                           (claimed.status, encode(document(claimed)), claimed.id))
                self.update_in(db, study)
                self.event(db, study.id, "experiment.started", {"job_id": job.id}, worker_id)
                return claimed
            return None

    def finish_job(self, job_id: str, worker_id: str, result: dict[str, Any]) -> Job:
        if result.get("status") not in {"succeeded", "failed"}:
            raise ValueError("Worker result must be succeeded or failed")
        with self.connection(write=True) as db:
            row = db.execute("SELECT body FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(job_id)
            job = job_from(json.loads(row[0]))
            if job.worker_id != worker_id or job.status != "running":
                raise ConflictError("Result is not from the worker that claimed this running job")
            finished = replace(job, status=result["status"], result=result)
            db.execute("UPDATE jobs SET status=?,body=? WHERE id=?",
                       (finished.status, encode(document(finished)), finished.id))
            current = self.study_in(db, job.study_id)
            if current.plan_version == job.plan_version:
                current = self._advance_phase(current, "analyzing")
                current = replace(current, next_action=f"Experiment {job.spec.get('name') or job.id} finished; its results are available.")
            self.update_in(db, current)
            self.event(db, job.study_id, "experiment.finished", {"job_id": job.id, "result": result}, worker_id)
            return finished

    def verify_job(self, job_id: str, check_record: dict[str, Any], worker_id: str = "checker") -> Job:
        with self.connection(write=True) as db:
            row = db.execute("SELECT body FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown experiment: {job_id}")
            job = job_from(json.loads(row[0]))
            if job.status not in {"succeeded", "failed"}:
                raise ConflictError("Only finished experiments can be verified")
            checks = [*job.checks, check_record]
            passed = bool(check_record.get("passed")) and job.status == "succeeded" and all(
                bool(c.get("passed", False)) for c in checks
            )
            updated = replace(job, checks=checks)
            db.execute("UPDATE jobs SET body=? WHERE id=?", (encode(document(updated)), updated.id))
            self.update_in(db, self.study_in(db, job.study_id))
            evt_kind = "experiment.verified" if passed else "experiment.check_failed"
            self.event(db, job.study_id, evt_kind, {"job_id": job.id, "passed": passed, "check": check_record}, worker_id)
            return updated

    def list_studies(self) -> list[dict[str, Any]]:
        with self.connection() as db:
            rows = db.execute("SELECT body FROM studies ORDER BY rowid DESC").fetchall()
            return [json.loads(r[0]) for r in rows]

    def snapshot(self, study_id: str) -> dict[str, Any]:
        with self.connection() as db:
            db.execute("BEGIN")
            study = self.study_in(db, study_id)
            data: dict[str, Any] = {"study": document(study), "as_of": now()}
            for table in ("records", "jobs", "commands"):
                data[table] = [json.loads(r[0]) for r in db.execute(
                    f"SELECT body FROM {table} WHERE study_id=? ORDER BY rowid", (study_id,))]
            used, pending = self._used_budget_in(db, study_id)
            data["experiment_budget"] = {"limit": study.max_experiments, "used": used, "pending_reservations": pending,
                                         "remaining": None if study.max_experiments is None else max(0, study.max_experiments - used)}
            data["event_cursor"] = db.execute(
                "SELECT coalesce(max(sequence),0) FROM events WHERE study_id=?", (study_id,)).fetchone()[0]
            return data

    def events(self, study_id: str, after: int = 0, limit: int = 100) -> list[dict[str, Any]]:
        if after < 0 or not 1 <= limit <= 1000:
            raise ValueError("Invalid event cursor or page size")
        with self.connection() as db:
            self.study_in(db, study_id)
            rows = db.execute("SELECT * FROM events WHERE study_id=? AND sequence>? ORDER BY sequence LIMIT ?",
                              (study_id, after, limit)).fetchall()
            return [{**dict(r), "payload": json.loads(r["payload"])} for r in rows]
