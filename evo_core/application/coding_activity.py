"""Durable, cursor-addressed public Coder activity, independent of its provider."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def preview(text, limit=700):
    text = str(text or "")
    if len(text) <= limit:
        return text
    head = limit // 3
    return text[:head] + "\n… [preview truncated; read event details] …\n" + text[-(limit - head):]


def public_details(value):
    """Keep tool inputs/results, excluding SDK private reasoning fields."""
    if isinstance(value, dict):
        if value.get("type") in {"thinking", "redacted_thinking", "reasoning"}:
            return {}
        return {k: public_details(v) for k, v in value.items()
                if k not in {"reasoning_content", "thinking_blocks"}}
    if isinstance(value, list):
        return [public_details(v) for v in value]
    return value


class CodingActivityLog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS coding_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
                task_id TEXT NOT NULL, task_name TEXT NOT NULL, study_id TEXT NOT NULL,
                event_key TEXT NOT NULL, timestamp TEXT NOT NULL, type TEXT NOT NULL,
                summary_json TEXT NOT NULL, details_json TEXT NOT NULL,
                UNIQUE(run_id, event_key))""")
            db.execute("CREATE INDEX IF NOT EXISTS coding_event_scope ON coding_events(study_id, run_id, id)")

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def _summary(row):
        return {"event_id": row["id"], "cursor": row["id"],
                "coding_run_id": row["run_id"], "task_id": row["task_id"],
                "task_name": row["task_name"], "timestamp": row["timestamp"],
                "type": row["type"], **json.loads(row["summary_json"])}

    def append(self, run_id, task_id, task_name, study_id, events):
        inserted = []
        with self.lock, self._connect() as db:
            for event in events:
                details = public_details(event.get("details") or {})
                summary = public_details(event.get("summary") or {})
                key = str(event.get("key") or "")
                if not key:
                    raise ValueError("Coder activity needs a stable event key")
                cur = db.execute("""INSERT OR IGNORE INTO coding_events
                    (run_id,task_id,task_name,study_id,event_key,timestamp,type,summary_json,details_json)
                    VALUES (?,?,?,?,?,?,?,?,?)""",
                    (run_id, task_id, task_name or "", study_id or "", key,
                     event.get("timestamp") or utc_now(), event["type"],
                     json.dumps(summary, ensure_ascii=False, default=str),
                     json.dumps(details, ensure_ascii=False, default=str)))
                if cur.rowcount:
                    row = db.execute("SELECT * FROM coding_events WHERE id=?", (cur.lastrowid,)).fetchone()
                    inserted.append(self._summary(row))
        return inserted

    @staticmethod
    def _scope(study_id, run_ids):
        clauses, args = [], []
        if study_id is not None:
            clauses.append("study_id=?"); args.append(study_id)
        if run_ids is not None:
            if not run_ids:
                clauses.append("0")
            else:
                clauses.append("run_id IN (" + ",".join("?" for _ in run_ids) + ")")
                args.extend(run_ids)
        return clauses, args

    def page(self, *, study_id=None, run_ids=None, after_cursor=0, limit=10):
        cursor, limit = max(0, int(after_cursor)), max(1, min(100, int(limit)))
        clauses, args = self._scope(study_id, run_ids)
        clauses.append("id>?"); args.append(cursor)
        with self.lock, self._connect() as db:
            rows = db.execute("SELECT * FROM coding_events WHERE " + " AND ".join(clauses)
                              + " ORDER BY id LIMIT ?", (*args, limit + 1)).fetchall()
        selected, used = [], 0
        for row in rows[:limit]:
            size = len(json.dumps(self._summary(row), ensure_ascii=False))
            if selected and used + size > 8000:
                break
            selected.append(row)
            used += size
        return {"events": [self._summary(row) for row in selected],
                "next_cursor": selected[-1]["id"] if selected else cursor,
                "has_more": len(rows) > len(selected)}

    def recent(self, run_id, limit=4):
        with self.lock, self._connect() as db:
            rows = db.execute("SELECT * FROM coding_events WHERE run_id=? ORDER BY id DESC LIMIT ?",
                              (run_id, limit)).fetchall()
        return [self._summary(row) for row in reversed(rows)]

    def latest(self, *, study_id=None, run_ids=None):
        clauses, args = self._scope(study_id, run_ids)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with self.lock, self._connect() as db:
            return db.execute("SELECT COALESCE(MAX(id),0) FROM coding_events" + where, args).fetchone()[0]

    def progress_after(self, cursor, *, study_id=None, run_ids=None, activity=False):
        clauses, args = self._scope(study_id, run_ids)
        clauses.append("id>?"); args.append(cursor)
        if not activity:
            clauses.append("type IN ('tool_result','tool_error','terminal_output','workspace_change','message','error','finished')")
        with self.lock, self._connect() as db:
            row = db.execute("SELECT COALESCE(MAX(id),0), COALESCE(MAX(CASE WHEN type IN "
                             "('error','tool_error') THEN id ELSE 0 END),0) FROM coding_events WHERE "
                             + " AND ".join(clauses), args).fetchone()
        return {"cursor": row[0], "error_cursor": row[1]}

    def detail(self, event_id, *, study_id=None, offset=0, max_chars=8000):
        clauses, args = self._scope(study_id, None)
        clauses.append("id=?"); args.append(int(event_id))
        with self.lock, self._connect() as db:
            row = db.execute("SELECT * FROM coding_events WHERE " + " AND ".join(clauses), args).fetchone()
        if row is None:
            raise ValueError("Coder event not found in this study")
        text = row["details_json"]
        offset, size = max(0, int(offset)), max(1, min(24000, int(max_chars)))
        end = min(len(text), offset + size)
        if offset > len(text):
            raise ValueError("Event offset exceeds its content length")
        return {**self._summary(row), "content": text[offset:end], "offset": offset,
                "total_chars": len(text), "next_offset": end if end < len(text) else None,
                "content_type": "application/json", "truncated": end < len(text)}
