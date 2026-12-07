"""Durable, replayable projections from authoritative records to legacy views.

Projection failure never rolls back an already committed provider record. Pending
events retain their payload/error and can be retried after restart. Deterministic
keys prevent duplicate ledger records after a crash between apply and ack.
"""
from hashlib import sha256
from pathlib import Path
import json
import sqlite3
from threading import RLock
from contextlib import contextmanager

from .services import notes_service


class ResearchProjections:
    def __init__(self, root):
        self.path = Path(root) / "projections.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = RLock()
        with self.connection() as db:
            db.execute("CREATE TABLE IF NOT EXISTS projections (id TEXT PRIMARY KEY, target TEXT NOT NULL, "
                       "payload TEXT NOT NULL, status TEXT NOT NULL, error TEXT NOT NULL DEFAULT '')")

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            with db: yield db
        finally: db.close()

    def publish(self, ctx, target, payload):
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False)
        key = sha256((target + encoded).encode()).hexdigest()
        with self.connection() as db:
            db.execute("INSERT OR IGNORE INTO projections(id,target,payload,status) VALUES(?,?,?,'pending')", (key, target, encoded))
        return self._apply(ctx, key)

    def _apply(self, ctx, key):
        with self.lock:
            with self.connection() as db:
                row = db.execute("SELECT target,payload,status FROM projections WHERE id=?", (key,)).fetchone()
            if row is None or row[2] == "applied": return None
            target, payload = row[0], json.loads(row[1])
            # A project outlives individual runs. Never project another run's
            # ledger event into the currently bound study/database.
            if payload.get("study_id") != ctx.study_id: return None
            if payload.get("run_id") and payload["run_id"] != ctx.state.run_id: return None
            try:
                if target == "ledger":
                    snapshot = ctx.research_system.queries.snapshot(ctx.study_id)
                    if not any(r["details"].get("projection_key") == key for r in snapshot["records"]):
                        from ..modules.services import ledger_refs
                        refs = ledger_refs(ctx.research_system, ctx.study_id, payload.get("refs", []))
                        ctx.research_system.notebook.record(ctx.study_id, payload["kind"], payload["text"],
                            refs, {**payload.get("details", {}), "projection_key": key},
                            plan_version=payload.get("details", {}).get("origin_plan_version"))
                elif target == "notes":
                    notes = notes_service(ctx.module_registry)
                    try: existing = notes.get(payload["record_id"])
                    except (KeyError, ValueError, RuntimeError, FileNotFoundError): existing = None
                    ledger_id = payload.get("ledger_id", payload["record_id"])
                    if not existing or existing["text"] != payload["text"] or existing["details"].get("ledger_record_id") != ledger_id:
                        notes.put(payload["kind"], payload["text"], record_id=payload["record_id"],
                            refs=payload.get("refs", []), study_id=ctx.study_id,
                            ledger_record_id=ledger_id, **(payload.get("metadata") or {}))
                else: raise ValueError("Unknown projection target")
                with self.connection() as db:
                    db.execute("UPDATE projections SET status='applied',error='' WHERE id=?", (key,))
            except Exception as exc:
                with self.connection() as db:
                    db.execute("UPDATE projections SET error=? WHERE id=?", (str(exc), key))
                if ctx.emit_event: ctx.emit_event("projection_warning", projection_id=key, target=target, error=str(exc))
                return str(exc)
        return None

    def replay(self, ctx):
        with self.connection() as db:
            ids = [row[0] for row in db.execute("SELECT id FROM projections WHERE status='pending' "
                "AND json_extract(payload,'$.study_id')=? AND (json_extract(payload,'$.run_id') IS NULL "
                "OR json_extract(payload,'$.run_id')=?) ORDER BY rowid LIMIT 100", (ctx.study_id, ctx.state.run_id))]
        for key in ids: self._apply(ctx, key)


def projections(ctx):
    registry = ctx.module_registry
    if not hasattr(registry, "_research_projections"):
        base_root = getattr(registry, "root", None) or getattr(getattr(registry, "context", None), "root", ctx.run_dir)
        registry._research_projections = ResearchProjections(Path(base_root) / "core")
    return registry._research_projections


def project_record(ctx, kind, text, refs=(), details=None):
    if ctx.research_system is None or not ctx.study_id: return None
    # Capture plan version at publication time. It must not silently move to a
    # newer plan if a transient projection failure is retried later.
    values = {**dict(details or {}), "origin_plan_version": ctx.research_system.store.get(ctx.study_id).plan_version}
    return projections(ctx).publish(ctx, "ledger", {"study_id": ctx.study_id, "kind": kind,
        "text": text, "refs": list(refs), "details": values})


def project_note(ctx, record, *, memory_evidence=None):
    if ctx.module_registry is None or not ctx.module_registry.has_capability("notes.store"): return None
    if memory_evidence is not None:
        attachment = {"document_ref": record.details["document_ref"]} if record.details.get("document_ref") else {}
        return projections(ctx).publish(ctx, "notes", {"study_id": ctx.study_id,
            "kind": record.kind, "text": record.text, "refs": list(record.refs),
            "record_id": f"{ctx.state.run_id}-{record.id}", "ledger_id": record.id, "run_id": ctx.state.run_id,
            "metadata": {"scope": "project", "project_memory": True,
                         "run_id": ctx.state.run_id, "run_dir": str(ctx.run_dir), "evidence": memory_evidence,
                         **attachment}})
    return projections(ctx).publish(ctx, "notes", {"study_id": ctx.study_id, "kind": record.kind,
        "text": record.text, "refs": list(record.refs), "record_id": record.id})


def project_source(ctx, title, url, excerpt, locator, *, reading_depth="abstract_only", content="", module_ref=None,
                   read_span=None):
    if ctx.research_system is None or not ctx.study_id: return None
    key = ctx.research_system.artifacts.put((content or excerpt).encode("utf-8"))
    details = {"url": url, "excerpt": excerpt, "locator": locator, "reading_depth": reading_depth,
               "content_hash": key, "module_ref": module_ref}
    if read_span is not None:
        details["read_span"] = read_span
    return project_record(ctx, "source", title, details=details)
