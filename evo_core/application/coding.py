"""Core-owned review, frozen-source testing and execution authorization.

Providers implement code, but never grant themselves permission to execute it.
Approval keys include provider identity AND the complete frozen contract hash.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict
from datetime import datetime, timezone
import inspect
from pathlib import Path
import base64
import hashlib
import json
import sqlite3
import sys
import threading
import time
from uuid import uuid4

from .contracts import CodeSubmission, ExecutionAuthorization
from .coding_activity import CodingActivityLog, utc_now
from ..runtime.host import NamespaceStorage
from ..system.storage.artifacts import ArtifactStore, relative_path


CURRENT_PROGRESS_REPORTER: ContextVar = ContextVar("CURRENT_PROGRESS_REPORTER", default=None)


@contextmanager
def progress_scope(reporter):
    token = CURRENT_PROGRESS_REPORTER.set(reporter)
    try:
        yield
    finally:
        CURRENT_PROGRESS_REPORTER.reset(token)


def report_coding_progress(progress: dict) -> None:
    reporter = CURRENT_PROGRESS_REPORTER.get()
    if reporter is not None and isinstance(progress, dict):
        try:
            reporter(progress)
        except Exception:
            pass


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


class CodingTaskTracker:
    """Durable SQLite ledger for Researcher-assigned Coder queue tasks."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self):
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS coding_runs (
                    coding_run_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    task_name TEXT NOT NULL DEFAULT '',
                    study_id TEXT NOT NULL DEFAULT '',
                    base_experiment TEXT NOT NULL DEFAULT '',
                    instruction TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL,
                    submitted_at TEXT NOT NULL,
                    started_at TEXT NOT NULL DEFAULT '',
                    finished_at TEXT NOT NULL DEFAULT '',
                    output TEXT NOT NULL DEFAULT '',
                    changed_files_json TEXT NOT NULL DEFAULT '[]',
                    error TEXT NOT NULL DEFAULT '',
                    result_json TEXT NOT NULL DEFAULT '{}',
                    progress_json TEXT NOT NULL DEFAULT '{}',
                    noticed INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute("CREATE TABLE IF NOT EXISTS counters (prefix TEXT PRIMARY KEY, val INTEGER NOT NULL)")
            cols = {row[1] for row in conn.execute("PRAGMA table_info(coding_runs)").fetchall()}
            if "progress_json" not in cols:
                conn.execute("ALTER TABLE coding_runs ADD COLUMN progress_json TEXT NOT NULL DEFAULT '{}'")
            if "task_name" not in cols:
                conn.execute("ALTER TABLE coding_runs ADD COLUMN task_name TEXT NOT NULL DEFAULT ''")
            conn.execute(
                """
                UPDATE coding_runs
                   SET status = 'interrupted',
                       finished_at = ?,
                       error = CASE WHEN error = '' THEN 'Interrupted by process restart' ELSE error END,
                       noticed = 1
                 WHERE status IN ('queued', 'running')
                """,
                (_utc_now(),),
            )
            conn.commit()

    def next_run_id(self, prefix: str = "run") -> str:
        with self._lock, self._connect() as conn:
            conn.execute("INSERT OR IGNORE INTO counters VALUES(?, 0)", (prefix,))
            conn.execute("UPDATE counters SET val = val + 1 WHERE prefix = ?", (prefix,))
            num = conn.execute("SELECT val FROM counters WHERE prefix = ?", (prefix,)).fetchone()[0]
        return f"{prefix}-{num}"

    def _row_to_dict(self, row, include_result=False):
        changed_files = json.loads(row["changed_files_json"] or "[]")
        progress = json.loads(row["progress_json"] or "{}") if "progress_json" in row.keys() else {}
        task_name = row["task_name"] if "task_name" in row.keys() else ""
        elapsed_seconds = 0.0
        if row["started_at"]:
            try:
                start_dt = datetime.fromisoformat(row["started_at"])
                end_dt = datetime.fromisoformat(row["finished_at"]) if row["finished_at"] else datetime.now(timezone.utc)
                elapsed_seconds = round(max(0.0, (end_dt - start_dt).total_seconds()), 1)
            except Exception:
                elapsed_seconds = 0.0
        item = {
            "coding_run_id": row["coding_run_id"],
            "task_id": row["task_id"],
            "task_name": task_name,
            "study_id": row["study_id"],
            "base_experiment": row["base_experiment"],
            "instruction": row["instruction"],
            "status": row["status"],
            "submitted_at": row["submitted_at"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
            "elapsed_seconds": elapsed_seconds,
            "steps": list(progress.get("steps") or ()),
            "current_step": str(progress.get("current_step") or ""),
            "recent_actions": list(progress.get("recent_actions") or ()),
            "activity_cursor": int(progress.get("activity_cursor") or 0),
            "recent_events": list(progress.get("recent_events") or ()),
            "last_activity_at": progress.get("last_activity_at", ""),
            "last_progress_at": progress.get("last_progress_at", ""),
            "last_tool_result": progress.get("last_tool_result"),
            "workspace_changes": list(progress.get("workspace_changes") or ()),
            "workspace_files": sorted((progress.get("workspace_files") or {}).values(),
                                      key=lambda f: f.get("size_bytes", 0), reverse=True)[:10],
            "workspace_file_count": len(progress.get("workspace_files") or {}),
            "worktree": progress.get("worktree", ""),
            "changed_files": list(dict.fromkeys([*changed_files, *progress.get("changed_files", [])])),
            "output": row["output"],
            "error": row["error"],
        }
        if include_result:
            item["result"] = json.loads(row["result_json"] or "{}")
        return item

    def update_progress(self, coding_run_id, progress: dict):
        with self._lock, self._connect() as conn:
            old = conn.execute("SELECT progress_json FROM coding_runs WHERE coding_run_id=?", (coding_run_id,)).fetchone()
            previous = json.loads(old[0] or "{}") if old else {}
            merged = {**previous, **(progress or {})}
            merged["changed_files"] = list(dict.fromkeys([
                *previous.get("changed_files", []),
                *progress.get("changed_files", []),
            ]))
            files = dict(previous.get("workspace_files") or {})
            for change in merged.pop("file_updates", []):
                if change["change"] == "deleted":
                    files.pop(change["path"], None)
                else:
                    files[change["path"]] = change
            merged["workspace_files"] = files
            payload = json.dumps(merged, ensure_ascii=False)
            conn.execute(
                "UPDATE coding_runs SET progress_json = ? WHERE coding_run_id = ?",
                (payload, coding_run_id),
            )
            conn.commit()

    def create_run(self, coding_run_id, task_id, study_id="", instruction="", base_experiment="", task_name=""):
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO coding_runs
                    (coding_run_id, task_id, task_name, study_id, base_experiment, instruction, status, submitted_at)
                VALUES (?, ?, ?, ?, ?, ?, 'queued', ?)
                """,
                (coding_run_id, task_id, str(task_name or ""), str(study_id or ""), str(base_experiment or ""), str(instruction or ""), now),
            )
            conn.commit()

    def mark_running(self, coding_run_id):
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE coding_runs
                   SET status = 'running', started_at = ?
                 WHERE coding_run_id = ? AND status = 'queued'
                """,
                (_utc_now(), coding_run_id),
            )
            conn.commit()
            return cur.rowcount > 0

    def finish_run(self, coding_run_id, status, *, output="", changed_files=(), result=None, error="", noticed=False):
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE coding_runs
                   SET status = ?,
                       finished_at = ?,
                       output = ?,
                       changed_files_json = ?,
                       error = ?,
                       result_json = ?,
                       noticed = ?
                 WHERE coding_run_id = ?
                """,
                (
                    status,
                    _utc_now(),
                    str(output or ""),
                    json.dumps(list(changed_files or ())),
                    str(error or ""),
                    json.dumps(result or {}),
                    1 if noticed else 0,
                    coding_run_id,
                ),
            )
            conn.commit()

    def mark_noticed(self, coding_run_ids):
        ids = [cid for cid in coding_run_ids if cid]
        if not ids:
            return
        placeholders = ",".join("?" for _ in ids)
        with self._lock, self._connect() as conn:
            conn.execute(
                f"UPDATE coding_runs SET noticed = 1 WHERE coding_run_id IN ({placeholders})",
                tuple(ids),
            )
            conn.commit()

    def cancel_queued(self, target_id):
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM coding_runs
                 WHERE (coding_run_id = ? OR task_id = ? OR LOWER(task_name) = LOWER(?)) AND status = 'queued'
                 ORDER BY rowid DESC LIMIT 1
                """,
                (target_id, target_id, target_id),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                """
                UPDATE coding_runs
                   SET status = 'cancelled',
                       finished_at = ?,
                       error = 'Cancelled before execution',
                       noticed = 1
                 WHERE coding_run_id = ? AND status = 'queued'
                """,
                (_utc_now(), row["coding_run_id"]),
            )
            conn.commit()
            updated = conn.execute(
                "SELECT * FROM coding_runs WHERE coding_run_id = ?",
                (row["coding_run_id"],),
            ).fetchone()
            return self._row_to_dict(updated) if updated else None

    def get(self, target_id, include_result=False):
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM coding_runs
                 WHERE coding_run_id = ? OR task_id = ? OR LOWER(task_name) = LOWER(?)
                 ORDER BY CASE WHEN coding_run_id = ? THEN 0 WHEN task_id = ? THEN 1 ELSE 2 END, rowid DESC
                 LIMIT 1
                """,
                (target_id, target_id, target_id, target_id, target_id),
            ).fetchone()
            return self._row_to_dict(row, include_result=include_result) if row is not None else None

    def list_runs(self, study_id=None, target_ids=None, include_result=False):
        clauses = []
        params = []
        if study_id:
            clauses.append("study_id = ?")
            params.append(str(study_id))
        if target_ids:
            targets = [str(item) for item in target_ids if item]
            if not targets:
                return []
            ph = ",".join("?" for _ in targets)
            ph_lower = ",".join("LOWER(?)" for _ in targets)
            clauses.append(f"(coding_run_id IN ({ph}) OR task_id IN ({ph}) OR LOWER(task_name) IN ({ph_lower}))")
            params.extend(targets)
            params.extend(targets)
            params.extend(targets)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM coding_runs {where} ORDER BY rowid ASC",
                tuple(params),
            ).fetchall()
            return [self._row_to_dict(row, include_result=include_result) for row in rows]

    def take_completed_notices(self, study_id=None):
        clauses = ["status IN ('completed', 'failed', 'cancelled')", "noticed = 0"]
        params = []
        if study_id:
            clauses.append("study_id = ?")
            params.append(str(study_id))
        where = "WHERE " + " AND ".join(clauses)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM coding_runs {where} ORDER BY rowid ASC",
                tuple(params),
            ).fetchall()
            if not rows:
                return []
            ids = [row["coding_run_id"] for row in rows]
            ph = ",".join("?" for _ in ids)
            conn.execute(f"UPDATE coding_runs SET noticed = 1 WHERE coding_run_id IN ({ph})", tuple(ids))
            conn.commit()
            return [self._row_to_dict(row) for row in rows]


class CodingService:
    def __init__(self, registry, root, workspace):
        self.registry = registry
        self.provider = registry.service("code.implementation")
        self.owner = registry.provider("code.implementation")
        self.workspace = Path(workspace)
        self.root = Path(root) / "coding"
        self.records = NamespaceStorage(self.root / "reviews")
        self.artifacts = ArtifactStore(self.root / "sources")
        self.tracker = CodingTaskTracker(self.root / "coding_runs.sqlite3")
        self.activity = CodingActivityLog(self.root / "activity.sqlite3")
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="evo-coder")
        self._state_lock = threading.RLock()
        self._condition = threading.Condition(self._state_lock)
        self._cancel_events: dict[str, threading.Event] = {}
        self._futures: dict[str, object] = {}
        self._task_meta: dict[str, dict] = {}
        self._shutdown = False

    def __getattr__(self, name):
        return getattr(self.provider, name)

    def submit(self, task_id, source_dir, files, run, *, actor="coder", test_paths=None, name=""):
        if self.registry.is_native_capability("code.implementation"):
            values = {"task_id": task_id, "files": files, "run": run}
            if test_paths is not None: values["test_paths"] = test_paths
            if name: values["name"] = name
            return self.provider.submit(**values)
        from ..modules.adapters import call_supported
        return call_supported(self.provider.submit, task_id=task_id, source_dir=source_dir, files=files,
                              run=run, actor=actor, test_paths=test_paths, name=name)

    def _key(self, submission):
        key = hashlib.sha256(f"{self.owner}:{submission.id}:{submission.fingerprint}".encode()).hexdigest()
        return key + ".json"

    def _state(self, submission):
        try: return self.records.get(self._key(submission))
        except FileNotFoundError: return {}

    def submission(self, submission_id):
        return CodeSubmission.from_record(self.provider.inspect(submission_id=submission_id))

    def materialize_submission(self, submission_id) -> Path:
        submission = self.submission(submission_id)
        self._freeze(submission)
        target = self.root / "submissions" / submission.fingerprint[:16]
        if not target.exists():
            self.artifacts.materialize(submission.manifest, target)
        elif self.artifacts.freeze(target, tuple(submission.manifest)) != submission.manifest:
            import shutil
            shutil.rmtree(target, ignore_errors=True)
            self.artifacts.materialize(submission.manifest, target)
        return target

    def inspect(self, submission_id, file_path=""):
        record = self.provider.inspect(submission_id=submission_id, file_path=file_path) if file_path else self.provider.inspect(submission_id=submission_id)
        if file_path:
            if record.get("encoding") == "base64":
                return {
                    "submission_id": record.get("submission_id", submission_id),
                    "file_path": record.get("file_path", file_path),
                    "binary": True,
                    "size": record.get("size", 0),
                    "hash": record.get("hash", ""),
                    "content": f"<binary {record.get('size', 0)} bytes; sha256={str(record.get('hash', ''))[:12]}>",
                }
            return record
        submission = CodeSubmission.from_record(record)
        state = self._state(submission)
        # Provider-supplied approval/validation flags are never authoritative.
        return {**record, "details": {**record["details"],
            "approved": state.get("approved", False),
            "review_notes": state.get("notes", ""),
            "reviewed_by": state.get("reviewed_by", ""),
            "validation": state.get("validation", {})}}

    def review(self, submission_id, approved, notes, *, actor="researcher"):
        if not self.registry.host.policy.permits(actor, ("code.approve",)):
            raise PermissionError("Actor lacks permission to review or approve code submissions")
        submission = self.submission(submission_id)
        state = self._state(submission)
        state.update(approved=bool(approved), notes=notes, reviewed_by=actor,
                     owner=self.owner, submission_id=submission.id, fingerprint=submission.fingerprint)
        self.records.put(self._key(submission), state)
        # Compatibility projection only; execution authorization uses core state.
        if not self.registry.is_native_capability("code.implementation"):
            from ..modules.adapters import call_supported
            call_supported(self.provider.review, submission_id=submission.id, approved=approved, notes=notes, actor=actor)
        return self.inspect(submission.id)

    def _freeze(self, submission):
        for name, expected in submission.manifest.items():
            source = self.provider.inspect(submission_id=submission.id, file_path=name)
            data = base64.b64decode(source["content"], validate=True) if source.get("encoding") == "base64" else source["content"].encode("utf-8")
            if self.artifacts.put(data) != expected:
                raise ValueError(f"Provider returned source inconsistent with frozen manifest: {name}")

    def test_submission(self, submission_id, *, timeout=60, python_executable=None, test_paths=None):
        from ..system.experiments.validation import run_pytest
        submission = self.submission(submission_id)
        selected = test_paths if test_paths is not None else submission.test_paths
        if selected is None:
            selected = [name for name in submission.manifest
                        if Path(name).name.startswith("test_") or Path(name).name.endswith("_test.py")]
            checker = submission.run.get("check_entrypoint")
            if len(selected) > 1 and checker in selected: selected.remove(checker)
        if not selected:
            raise ValueError("No unit test paths in submission; declare test_paths containing frozen pytest test files")
        if any(name not in submission.manifest or not name.endswith(".py") for name in selected):
            raise ValueError("test_paths must name Python files included in the frozen submission")
        self._freeze(submission)
        target = self.root / "tests" / uuid4().hex[:10]
        self.artifacts.materialize(submission.manifest, target)
        sub_assets = (submission.run or {}).get("data_assets") or ()
        if sub_assets:
            from ..system.storage.datasets import mount_data_assets
            mount_data_assets(sub_assets, target)
        receipt = run_pytest(python_executable or sys.executable, target, targets=selected, timeout=timeout)
        output = receipt.pop("stdout") + receipt.pop("stderr")
        receipt.update(submission_id=submission.id, manifest=submission.manifest, source_manifest=submission.manifest,
                       fingerprint=submission.fingerprint, scope="submission", test_paths=list(selected),
                       output=output[-24000:], log_hash=self.artifacts.put(output.encode()))
        report = target / "outputs/pytest.xml"
        if report.is_file(): receipt["report_hash"] = self.artifacts.put(report.read_bytes())
        state = self._state(submission)
        state["validation"] = receipt
        self.records.put(self._key(submission), state)
        return receipt

    def authorize(self, submission_id, spec, *, resolve_experiment=None, require_tests=False):
        if not submission_id:
            raise ValueError("Approved code submission required: pass code_submission_id from a reviewed submission")
        submission = self.submission(submission_id)
        state = self._state(submission)
        if not state.get("approved"):
            raise ValueError("Approval required for this code version")
        receipt = state.get("validation") or {}
        if require_tests and not (receipt.get("passed") is True and receipt.get("source_manifest") == submission.manifest
                                  and int(receipt.get("tests_run", 0)) > 0):
            raise ValueError("A passing test receipt is required for the approved frozen submission")
        actual = self.artifacts.freeze(Path(spec.source_dir), tuple(spec.files))
        if actual != submission.manifest:
            raise ValueError("Code changed after submission; submit and review the new version")
        actual_run = asdict(spec)
        actual_run.pop("source_dir"); actual_run.pop("files")
        actual_run = json.loads(json.dumps(actual_run))
        expected_run = {"check_runner": "auto", "code_submission_id": "", "input_jobs": [], "data_assets": [], "name": "", **submission.run}
        if not expected_run.get("input_jobs") and actual_run.get("input_jobs"):
            expected_run["input_jobs"] = list(actual_run["input_jobs"])
        if actual_run.get("data_assets"):
            sub_assets = list(expected_run.get("data_assets") or [])
            req_assets = list(actual_run["data_assets"])
            sub_mounts = {a.get("mount_path"): a for a in sub_assets if isinstance(a, dict)}
            req_mounts = {a.get("mount_path"): a for a in req_assets if isinstance(a, dict)}
            if all(sub_mounts.get(k) == req_mounts.get(k) for k in sub_mounts):
                expected_run["data_assets"] = req_assets
        if resolve_experiment is not None:
            for contract in (expected_run, actual_run):
                contract["input_jobs"] = list(dict.fromkeys(resolve_experiment(ref) for ref in contract["input_jobs"]))
        for key in ("purpose", "timeout_seconds", "parent_id", "name", "code_submission_id"):
            expected_run[key] = actual_run[key]
        if actual_run != expected_run:
            differences = {key: {"approved": expected_run.get(key), "requested": actual_run.get(key)}
                           for key in set(expected_run) | set(actual_run) if expected_run.get(key) != actual_run.get(key)}
            raise ValueError(f"Run specification differs from the approved submission: {differences}")
        return ExecutionAuthorization(self.owner, submission.id, submission.fingerprint, actual)

    def _stage_base_experiment(self, base_experiment, ctx):
        if ctx is None or getattr(ctx, "research_system", None) is None:
            raise ValueError("base_experiment requires an active research_system context")
        system = ctx.research_system
        job = system.harness.resolve(base_experiment, study_id=ctx.study_id)
        seed_dir = self.root / "seeds" / uuid4().hex[:12]
        source_dir = seed_dir / "source"
        context_dir = seed_dir / "context"
        source_dir.mkdir(parents=True, exist_ok=True)
        context_dir.mkdir(parents=True, exist_ok=True)
        for rel, blob_hash in (job.manifest or {}).items():
            target = source_dir / relative_path(rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(system.artifacts.read(blob_hash))
        notes = [r for r in system.store.snapshot(job.study_id)["records"] if job.id in r.get("refs", ())]
        if system.modules.has_capability("notes.store"):
            from .services import notes_service
            for n in notes_service(system.modules).search():
                if job.id in (n.get("details") or {}).get("refs", []):
                    notes.append({"id": n["id"], "kind": n.get("kind", "note"), "text": n.get("text", "")})
        res_obj = job.result
        res_get = (
            (lambda k, d="": res_obj.get(k, d))
            if isinstance(res_obj, dict)
            else (lambda k, d="": getattr(res_obj, k, d) if res_obj is not None else d)
        )
        spec_obj = job.spec
        spec_get = (
            (lambda k, d="": spec_obj.get(k, d))
            if isinstance(spec_obj, dict)
            else (lambda k, d="": getattr(spec_obj, k, d))
        )
        artifacts_map = dict(res_get("artifacts", {}) or {})
        metrics_map = dict(res_get("metrics", {}) or {})
        from ..system.domain import checks_passed
        meta = {
            "job_id": job.id,
            "name": spec_get("name", ""),
            "purpose": spec_get("purpose", ""),
            "status": job.status,
            "checks_passed": checks_passed(job),
            "checks": list(job.checks or ()),
            "parent_id": spec_get("parent_id", ""),
            "input_jobs": list(spec_get("input_jobs", ()) or ()),
            "data_assets": list(spec_get("data_assets", ()) or ()),
            "code_submission_id": spec_get("code_submission_id", ""),
            "notes": notes,
            "metrics": metrics_map,
            "summary": res_get("summary", ""),
            "error": res_get("error", ""),
        }
        (context_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if metrics_map:
            (context_dir / "metrics.json").write_text(json.dumps(metrics_map, indent=2), encoding="utf-8")
        if artifacts_map:
            for artifact_name in ("stdout.log", "stderr.log", "metrics.json"):
                blob_hash = artifacts_map.get(artifact_name)
                if blob_hash:
                    (context_dir / artifact_name).write_bytes(system.artifacts.read(blob_hash))
        return job, seed_dir

    def task(self, text, name="", base_experiment="", *, ctx=None):
        seed_dir = ""
        resolved_job_id = ""
        if base_experiment:
            job, staged = self._stage_base_experiment(base_experiment, ctx)
            seed_dir = str(staged)
            resolved_job_id = job.id
        sig = inspect.signature(self.provider.task)
        params = sig.parameters
        accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        kwargs = {"text": text}
        if name:
            if accepts_varkw or "name" in params:
                kwargs["name"] = name
        if seed_dir or resolved_job_id:
            if not (accepts_varkw or "seed_dir" in params):
                raise ValueError("Configured coding provider does not support seeding from base_experiment")
            kwargs["seed_dir"] = seed_dir
            if accepts_varkw or "base_experiment" in params:
                kwargs["base_experiment"] = resolved_job_id
        record = self.provider.task(**kwargs)
        if isinstance(record, dict) and record.get("id"):
            task_id = record["id"]
            task_name = str((record.get("details") or {}).get("name") or name or "")
            with self._state_lock:
                self._task_meta[task_id] = {
                    "base_experiment": resolved_job_id,
                    "seed_dir": seed_dir,
                    "name": task_name,
                }
            if resolved_job_id:
                details = dict(record.get("details") or {})
                details["base_experiment"] = resolved_job_id
                record = {**record, "details": details}
        return record

    def _resolve_task_info(self, task_ref: str) -> tuple[str, str]:
        with self._state_lock:
            if task_ref in self._task_meta:
                return task_ref, self._task_meta[task_ref].get("name", "")
            for tid, meta in self._task_meta.items():
                if meta.get("name") and meta["name"].casefold() == str(task_ref).strip().casefold():
                    return tid, meta["name"]
        if hasattr(self.provider, "task_record"):
            try:
                rec = self.provider.task_record(task_ref)
                return rec["id"], str((rec.get("details") or {}).get("name") or "")
            except Exception:
                pass
        return task_ref, ""

    def _emit(self, ctx, kind, **details):
        if ctx is not None and hasattr(ctx, "emit_event"):
            try:
                ctx.emit_event(kind, **details)
            except Exception:
                pass

    def implement(self, task_id, instruction="", *, wait=True, ctx=None):
        canonical_task_id, task_name = self._resolve_task_info(task_id)
        with self._state_lock:
            if self._shutdown:
                raise RuntimeError("Coding service has been shut down")
            meta = self._task_meta.get(canonical_task_id, {})
            base_experiment = meta.get("base_experiment", "")
        study_id = str(getattr(ctx, "study_id", "") or "")
        coding_run_id = self.tracker.next_run_id("run")
        cancel_event = threading.Event()
        with self._state_lock:
            self._cancel_events[coding_run_id] = cancel_event
        self.tracker.create_run(
            coding_run_id,
            canonical_task_id,
            study_id=study_id,
            instruction=instruction,
            base_experiment=base_experiment,
            task_name=task_name,
        )
        self._emit(
            ctx,
            "coding.task_queued",
            coding_run_id=coding_run_id,
            task_id=canonical_task_id,
            task_name=task_name,
            base_experiment=base_experiment,
        )

        from ..runtime.host import CURRENT_CALL, call_scope, interrupt_scope

        identity = CURRENT_CALL.get(None)
        if identity is None and hasattr(self.registry, "host"):
            try:
                identity = self.registry.host.identify("main")
            except Exception:
                identity = None

        def _execute():
            if cancel_event.is_set():
                self.tracker.finish_run(
                    coding_run_id,
                    "cancelled",
                    error="Cancelled before execution",
                    noticed=bool(wait),
                )
                with self._condition:
                    self._condition.notify_all()
                return {"id": coding_run_id, "kind": "coding_run", "text": f"Coding task {task_name or canonical_task_id} was cancelled.",
                        "details": {"coding_run_id": coding_run_id, "task_id": canonical_task_id, "task_name": task_name, "status": "cancelled"}}
            if not self.tracker.mark_running(coding_run_id):
                row = self.tracker.get(coding_run_id, include_result=True)
                with self._condition:
                    self._condition.notify_all()
                return row.get("result") or {
                    "id": coding_run_id, "kind": "coding_run", "text": f"Coding task {task_name or canonical_task_id} is {row['status']}.",
                    "details": {"coding_run_id": coding_run_id, "task_id": canonical_task_id, "task_name": task_name, "status": row["status"]},
                }
            self._emit(ctx, "coding.task_started", coding_run_id=coding_run_id, task_id=canonical_task_id, task_name=task_name)

            def interrupted():
                if cancel_event.is_set():
                    return True
                if ctx is None or ctx.research_system is None or not ctx.study_id:
                    return False
                snapshot = ctx.research_system.store.snapshot(ctx.study_id)
                return snapshot["study"]["status"] != "running" or any(
                    c["status"] == "pending" and c["kind"] in {"pause", "change_direction"}
                    for c in snapshot.get("commands", [])
                )

            def report_cb(progress: dict):
                updates = dict(progress)
                reported_events = updates.pop("events", [])
                events = self.activity.append(coding_run_id, canonical_task_id, task_name,
                                              study_id, reported_events)
                if events:
                    updates.update(activity_cursor=events[-1]["cursor"],
                                   recent_events=self.activity.recent(coding_run_id),
                                   last_activity_at=utc_now())
                    changes = []
                    for event in events:
                        if event["type"] != "tool_action":
                            updates["last_progress_at"] = utc_now()
                        if event["type"] in {"tool_result", "tool_error", "terminal_output", "error"}:
                            updates["last_tool_result"] = event
                        changes.extend(event.get("file_changes", []))
                    if changes:
                        updates["workspace_changes"] = changes[-20:]
                        updates["changed_files"] = [item["path"] for item in changes]
                    updates["file_updates"] = [change for event in reported_events
                        for change in event.get("details", {}).get("file_changes", [])]
                self.tracker.update_progress(coding_run_id, updates)
                with self._condition:
                    self._condition.notify_all()

            try:
                if identity is not None:
                    with call_scope(identity), interrupt_scope(interrupted), progress_scope(report_cb):
                        raw = self._invoke_provider_implement(canonical_task_id, instruction, ctx)
                else:
                    with interrupt_scope(interrupted), progress_scope(report_cb):
                        raw = self._invoke_provider_implement(canonical_task_id, instruction, ctx)
            except Exception as exc:
                status = "cancelled" if cancel_event.is_set() else "failed"
                self.tracker.finish_run(
                    coding_run_id,
                    status,
                    error=str(exc),
                    noticed=bool(wait),
                )
                self._emit(
                    ctx,
                    "coding.task_cancelled" if status == "cancelled" else "coding.task_failed",
                    coding_run_id=coding_run_id,
                    task_id=canonical_task_id,
                    error=str(exc),
                )
                with self._condition:
                    self._cancel_events.pop(coding_run_id, None)
                    self._futures.pop(coding_run_id, None)
                    self._condition.notify_all()
                raise

            details = dict(raw.get("details") or {}) if (isinstance(raw, dict) and isinstance(raw.get("details"), dict)) else {}
            source_map = details if details else (raw if isinstance(raw, dict) else {})
            changed_files = list(source_map.get("changed_files") or ())
            output = str(source_map.get("output") or (raw.get("output") if isinstance(raw, dict) else "") or (raw.get("text") if isinstance(raw, dict) else "") or "")
            was_cancelled = cancel_event.is_set() or bool(source_map.get("cancelled"))
            status = "cancelled" if was_cancelled else "completed"
            if isinstance(raw, dict):
                if isinstance(raw.get("details"), dict):
                    raw = {**raw, "details": {**details, "coding_run_id": coding_run_id, "status": status}}
                else:
                    raw = {**raw, "coding_run_id": coding_run_id, "status": status}
            self.tracker.finish_run(
                coding_run_id,
                status,
                output=output,
                changed_files=changed_files,
                result=raw if isinstance(raw, dict) else {"value": raw},
                error=str(source_map.get("error") or ("Cancelled" if was_cancelled else "")),
                noticed=bool(wait),
            )
            self._emit(
                ctx,
                "coding.task_cancelled" if was_cancelled else "coding.task_completed",
                coding_run_id=coding_run_id,
                task_id=canonical_task_id,
                changed_files=changed_files,
            )
            with self._condition:
                self._cancel_events.pop(coding_run_id, None)
                self._futures.pop(coding_run_id, None)
                self._condition.notify_all()
            return raw

        future = self._executor.submit(_execute)
        with self._state_lock:
            self._futures[coding_run_id] = future

        if not wait:
            active = [r for r in self.tracker.list_runs(study_id=study_id or None) if r["status"] in ("queued", "running")]
            queue_pos = next((idx for idx, item in enumerate(active, 1) if item["coding_run_id"] == coding_run_id), len(active))
            label = task_name or canonical_task_id
            return {
                "id": coding_run_id,
                "kind": "coding_run",
                "text": f"Queued coding task {label} ({coding_run_id}, queue position {queue_pos}). Use poll_coding_tasks or wait_for_coding_tasks.",
                "details": {
                    "coding_run_id": coding_run_id,
                    "task_id": canonical_task_id,
                    "task_name": task_name,
                    "status": "queued",
                    "base_experiment": base_experiment,
                    "queue_position": queue_pos,
                },
            }
        result = future.result()
        self.tracker.mark_noticed([coding_run_id])
        return result

    def _invoke_provider_implement(self, task_id, instruction, ctx):
        if self.registry.is_native_capability("code.implementation"):
            return self.provider.implement(task_id=task_id, instruction=instruction)
        return self.provider.implement(task_id, instruction, ctx=ctx)

    def list_runs(self, study_id=None):
        return self.tracker.list_runs(study_id=study_id)

    def poll(self, task_ids=None, wait_seconds=5, study_id=None):
        targets = list(task_ids) if task_ids else None
        deadline = threading.Event()
        timeout = min(max(float(wait_seconds or 0), 0.0), 30.0)
        import time
        end_time = time.monotonic() + timeout
        with self._condition:
            while True:
                runs = self.tracker.list_runs(study_id=study_id, target_ids=targets)
                active = [r for r in runs if r["status"] in ("queued", "running")]
                terminal = [r for r in runs if r["status"] not in ("queued", "running")]
                if not runs or not active or (terminal and timeout == 0):
                    break
                remaining = end_time - time.monotonic()
                if remaining <= 0:
                    break
                # Wake up as soon as any task changes state, or wait up to remaining time.
                initial_terminal = len(terminal)
                self._condition.wait(timeout=remaining)
                after_runs = self.tracker.list_runs(study_id=study_id, target_ids=targets)
                after_terminal = [r for r in after_runs if r["status"] not in ("queued", "running")]
                after_active = [r for r in after_runs if r["status"] in ("queued", "running")]
                if not after_active or len(after_terminal) > initial_terminal:
                    runs = after_runs
                    break
            runs = self.tracker.list_runs(study_id=study_id, target_ids=targets)
        self.tracker.mark_noticed([
            r["coding_run_id"] for r in runs if r["status"] in ("completed", "failed", "cancelled")
        ])
        counts = {}
        for r in runs:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        return {"coding_tasks": runs, "counts": counts,
                "activity_cursor": self.activity.latest(study_id=study_id),
                "effective_wait_seconds": timeout}

    def events(self, task_ids=None, after_cursor=0, limit=10, *, study_id=None):
        runs = self.tracker.list_runs(study_id=study_id, target_ids=task_ids)
        return self.activity.page(study_id=study_id, run_ids=[r["coding_run_id"] for r in runs],
                                  after_cursor=after_cursor, limit=limit)

    def event_detail(self, event_id, offset=0, max_chars=8000, *, study_id=None):
        return self.activity.detail(event_id, study_id=study_id, offset=offset, max_chars=max_chars)

    def activity_snapshot(self, study_id=None, after_cursor=0):
        """A bounded current view for automatic notices; full history stays cursor-addressed."""
        rows = self.tracker.list_runs(study_id=study_id)
        latest = max((row["activity_cursor"] for row in rows), default=0)
        if latest <= after_cursor:
            return None
        tasks = []
        for row in sorted(rows, key=lambda r: r["activity_cursor"], reverse=True):
            if row["activity_cursor"] <= after_cursor:
                continue
            task = {**{k: row[k] for k in ("task_id", "task_name", "coding_run_id", "status",
                "elapsed_seconds", "last_activity_at", "last_progress_at", "last_tool_result", "worktree")},
                "self_reported_step": row["current_step"], "workspace_file_count": row["workspace_file_count"],
                "largest_observed_files": row["workspace_files"][:6], "recent_events": row["recent_events"][-2:]}
            if len(json.dumps([*tasks, task], ensure_ascii=False)) > 8000:
                task.pop("recent_events")
                task["largest_observed_files"] = task["largest_observed_files"][:3]
                if tasks:
                    break
            tasks.append(task)
        return {"after_cursor": after_cursor, "latest_cursor": latest, "tasks": tasks,
                "tasks_with_new_activity": sum(r["activity_cursor"] > after_cursor for r in rows),
                "history": "Use read_coding_events(after_cursor=...) and read_coding_event(event_id) for complete history/details."}

    @staticmethod
    def _budget_reached(ctx):
        state = getattr(ctx, "state", None)
        budget = getattr(getattr(getattr(ctx, "config", None), "plugins", None), "budget", None)
        if state is None or budget is None or not budget.enabled:
            return False
        calls = state.model_calls + int(state.metadata.get("subagent_model_calls") or 0)
        counter = getattr(getattr(ctx, "llm_client", None), "counts_snapshot", None)
        if callable(counter):
            calls = max(calls, sum(counter().values()))
        reason = ""
        if budget.max_calls is not None and calls >= budget.max_calls:
            reason = f"Reached max_calls={budget.max_calls} during Coder wait ({calls} calls)"
        if budget.max_wall_seconds is not None and time.time() - state.started_at >= budget.max_wall_seconds:
            reason = f"Reached max_wall_seconds={budget.max_wall_seconds} during Coder wait"
        if reason:
            state.metadata.update(budget_stop_requested=True, budget_stop_reason=reason)
            host = getattr(ctx, "host", None)
            if host is not None:
                host.cancellation.request()
        return bool(reason)

    def wait(self, task_ids=None, timeout_seconds=1800, wake_on="any", study_id=None, ctx=None,
             after_cursor=None, min_progress_seconds=30):
        mode = str(wake_on or "any").strip().lower()
        if mode not in {"any", "all", "progress", "activity"}:
            raise ValueError("wake_on must be 'any', 'all', 'progress' or 'activity'")
        targets = list(task_ids) if task_ids else None
        timeout = min(max(float(timeout_seconds or 0), 0.0), 3600.0)
        started_wait = time.monotonic()
        end_time = started_wait + timeout
        minimum = max(0, min(3600, float(min_progress_seconds)))
        interrupted = False
        timed_out = False
        wake_reason = "completed"

        def _should_interrupt():
            if ctx is None:
                return False
            if self._budget_reached(ctx):
                return True
            host = getattr(ctx, "host", None)
            if host is not None and getattr(host, "cancellation", None) is not None:
                try:
                    if host.cancellation.requested():
                        return True
                except Exception:
                    pass
            state = getattr(ctx, "state", None)
            if state is not None and getattr(state, "metadata", None) is not None:
                if state.metadata.get("budget_stop_requested") or state.metadata.get("user_pause_requested"):
                    return True
            system = getattr(ctx, "research_system", None)
            sid = getattr(ctx, "study_id", None)
            if system is not None and sid:
                try:
                    snap = system.store.snapshot(sid)
                    if snap["study"]["status"] != "running" or any(
                        c.get("status") == "pending" and c.get("kind") in {"pause", "change_direction"}
                        for c in snap.get("commands", [])
                    ):
                        return True
                except Exception:
                    pass
            return False

        with self._condition:
            initial_runs = self.tracker.list_runs(study_id=study_id, target_ids=targets)
            run_ids = [r["coding_run_id"] for r in initial_runs]
            cursor = (self.activity.latest(study_id=study_id, run_ids=run_ids)
                      if after_cursor is None else max(0, int(after_cursor)))
            baseline_terminal = {
                r["coding_run_id"]
                for r in initial_runs
                if r["status"] not in ("queued", "running")
            }
            while True:
                runs = self.tracker.list_runs(study_id=study_id, target_ids=targets)
                active = [r for r in runs if r["status"] in ("queued", "running")]
                newly_done = [
                    r for r in runs
                    if r["status"] not in ("queued", "running") and r["coding_run_id"] not in baseline_terminal
                ]
                if not runs or not active:
                    break
                if mode != "all" and newly_done:
                    break
                if _should_interrupt():
                    interrupted = True
                    wake_reason = "interrupted"
                    break
                progress = self.activity.progress_after(cursor, study_id=study_id, run_ids=run_ids,
                                                        activity=mode == "activity")
                if mode in {"progress", "activity"} and progress["cursor"] and (
                    progress["error_cursor"] or time.monotonic() - started_wait >= minimum
                ):
                    wake_reason = "error" if progress["error_cursor"] else mode
                    break
                remaining = end_time - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    wake_reason = "timeout"
                    break
                self._condition.wait(timeout=min(0.5, remaining))
            runs = self.tracker.list_runs(study_id=study_id, target_ids=targets)
            completed_during_wait = [
                r for r in runs
                if r["status"] not in ("queued", "running") and r["coding_run_id"] not in baseline_terminal
            ]

        self.tracker.mark_noticed([
            r["coding_run_id"] for r in runs if r["status"] in ("completed", "failed", "cancelled")
        ])
        counts = {}
        for r in runs:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        return {
            "coding_tasks": runs,
            "completed_during_wait": completed_during_wait,
            "counts": counts,
            "timed_out": timed_out,
            "interrupted": interrupted,
            "wake_reason": wake_reason,
            "activity": self.activity.page(study_id=study_id, run_ids=run_ids, after_cursor=cursor),
            "activity_cursor": self.activity.latest(study_id=study_id, run_ids=run_ids),
            "waited_seconds": round(time.monotonic() - started_wait, 3),
            "stop_reason": getattr(getattr(ctx, "state", None), "metadata", {}).get("budget_stop_reason", ""),
        }

    def cancel(self, task_id):
        cancelled = self.tracker.cancel_queued(task_id)
        if cancelled is not None:
            run_id = cancelled["coding_run_id"]
            with self._condition:
                event = self._cancel_events.pop(run_id, None)
                if event is not None:
                    event.set()
                future = self._futures.pop(run_id, None)
                if future is not None:
                    future.cancel()
                self._condition.notify_all()
            return {"cancelled": True, **cancelled}
        row = self.tracker.get(task_id)
        if row is None:
            raise KeyError(f"Unknown coding task or run: {task_id}")
        if row["status"] == "running":
            with self._condition:
                event = self._cancel_events.get(row["coding_run_id"])
                if event is not None:
                    event.set()
                self._condition.notify_all()
            return {"cancellation_requested": True, **row}
        return {"cancelled": False, "already_finished": True, **row}

    def take_completed_notices(self, study_id=None):
        return self.tracker.take_completed_notices(study_id=study_id)

    def shutdown(self):
        with self._condition:
            if self._shutdown:
                return
            self._shutdown = True
            for event in self._cancel_events.values():
                event.set()
            for row in self.tracker.list_runs():
                if row["status"] == "queued":
                    self.tracker.cancel_queued(row["coding_run_id"])
            self._condition.notify_all()
        self._executor.shutdown(wait=True, cancel_futures=True)


def coding_service(registry, workspace):
    """Stable instance per registry; no backend implementation escapes this port."""
    if not hasattr(registry, "_coding_application_service"):
        registry._coding_application_service = CodingService(registry, registry.context.root / "core", workspace)
    return registry._coding_application_service
