"""Atomic run state and per-call receipts for process restart."""

import hashlib
import json
import os
from uuid import uuid4

from ..llm import redact_secret


def write_checkpoint(path, value, secret=None):
    raw = json.dumps(value, ensure_ascii=False, indent=2, default=str)
    temp = path.with_name(f".{uuid4().hex[:12]}.tmp")
    try:
        temp.write_text(redact_secret(raw, secret), encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class ToolReceipts:
    def __init__(self, run_dir, run_id, secret=None):
        self.root = run_dir / "tool_receipts" / run_id
        self.root.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.secret = secret

    def key(self, turn, index, call_id):
        identity = json.dumps([self.run_id, turn, index, call_id])
        return "call_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]

    def begin(self, key, *, turn, index, call_id, name, arguments, plan_version):
        encoded = json.dumps(arguments, sort_keys=True, ensure_ascii=False, default=str)
        record = {"request_key": key, "turn": turn, "index": index, "call_id": call_id, "tool": name,
                  "arguments_sha256": hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
                  "plan_version": plan_version, "status": "started"}
        write_checkpoint(self.root / f"{key}.json", record, self.secret)
        return record

    def get(self, key):
        path = self.root / f"{key}.json"
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def complete(self, record, result, *, status="completed"):
        write_checkpoint(self.root / f"{record['request_key']}.json",
                         {**record, "status": status, "result": result}, self.secret)
