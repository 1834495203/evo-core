"""Public business wire contracts, independent of provider storage and SDKs.

Records deliberately retain the v1 tool envelope so existing clients can migrate
without losing IDs. `details` below is a documented contract, never a DB row.
"""
from dataclasses import dataclass
import json

from ..system.domain import ExperimentSpec
from ..system.storage.artifacts import relative_path

STRING = {"type": "string"}
STRINGS = {"type": "array", "items": STRING}
OBJECT = {"type": "object"}
RECORD = {"type": "object", "properties": {
    "id": STRING, "kind": STRING, "text": STRING, "details": OBJECT,
}, "required": ["id", "kind", "text", "details"]}
RECORDS = {"type": "array", "items": RECORD}
MANIFEST = {"type": "object", "minProperties": 1,
            "additionalProperties": {"type": "string", "pattern": "^[a-f0-9]{64}$"}}
SUBMISSION = {**RECORD, "properties": {**RECORD["properties"],
    "kind": {"const": "code_submission"},
    "details": {"type": "object", "properties": {
        "manifest": MANIFEST, "files": STRINGS, "run": OBJECT,
        "unit_test_paths": {"type": ["array", "null"], "items": STRING},
    }, "required": ["manifest", "files", "run"]}}}
JOB = {"type": "object", "properties": {
    "id": STRING, "study_id": STRING, "plan_version": {"type": "integer"},
    "request_key": STRING, "fingerprint": STRING, "spec": OBJECT,
    "manifest": MANIFEST, "status": {"enum": ["queued", "running", "succeeded", "failed", "superseded"]},
    "result": {"type": ["object", "null"]},
    "checks": {"type": "array", "items": OBJECT},
}, "required": ["id", "study_id", "plan_version", "request_key", "fingerprint", "spec", "manifest", "status"]}

# These are the minimum interfaces a replacement must implement. Richer optional
# operations are discovered explicitly; a missing required operation fails startup.
REQUIRED = {
    "literature.library": ("search", "add", "library", "read", "annotate", "get"),
    "notes.store": ("put", "get", "search"),
    "code.implementation": ("task", "implement", "prepare", "submit", "inspect"),
    "experiment.execution": ("submit", "get", "list_jobs", "verify", "read_artifact", "control"),
    "conversation.context": ("load", "save"),
    "observability.trace": ("log_span",),
}

# These public workflow tools are owned by the application. A provider may
# advertise their names, but the application adapter keeps review/projection
# semantics instead of exposing a second raw entry point.
TOOL_CAPABILITIES = {
    **dict.fromkeys(("find_papers", "add_paper", "admit_paper", "list_papers", "annotate_paper", "read_library_paper", "list_paper_searches", "read_paper_search"), "literature.library"),
    **dict.fromkeys(("write_long_term_note", "read_long_term_note", "search_long_term_notes"), "notes.store"),
    **dict.fromkeys(("create_coding_task", "implement_coding_task", "poll_coding_tasks", "wait_for_coding_tasks", "read_coding_events", "read_coding_event", "cancel_coding_task", "prepare_coding_submission", "inspect_coding_workspace", "submit_code", "inspect_code_submission", "review_code_submission", "test_code_submission"), "code.implementation"),
    **dict.fromkeys(("submit_experiment", "poll_experiments", "verify_experiment", "annotate_experiment", "inspect_experiment", "get_execution_environment", "register_experiment_dataset", "list_experiment_datasets"), "experiment.execution"),
}


def arguments(properties=None, required=()):
    return {"type": "object", "properties": properties or {},
            "required": list(required), "additionalProperties": False}


@dataclass(frozen=True)
class CodeSubmission:
    id: str
    manifest: dict[str, str]
    run: dict
    test_paths: tuple[str, ...] | None = None

    @classmethod
    def from_record(cls, record):
        from ..runtime.contracts import validate_payload
        validate_payload(SUBMISSION, record)
        details = record["details"]
        manifest = dict(details["manifest"])
        for name in manifest:
            relative_path(name)
        if set(details["files"]) != set(manifest):
            raise ValueError("Submission files differ from its frozen manifest")
        paths = details.get("unit_test_paths")
        return cls(record["id"], manifest, dict(details["run"]),
                   tuple(paths) if paths is not None else None)

    @property
    def fingerprint(self):
        from ..system.domain import digest, encode
        return digest(encode({"manifest": self.manifest, "run": self.run}).encode())


@dataclass(frozen=True)
class ExecutionAuthorization:
    owner: str
    submission_id: str
    fingerprint: str
    manifest: dict[str, str]


def canonical_run(run, files, source_dir, *, timeout=180):
    """One normalization shared by all coding and execution providers."""
    from dataclasses import asdict
    values = dict(run)
    values.setdefault("timeout_seconds", timeout)
    for key in ("entrypoint", "check_entrypoint", "metrics_path"):
        if values.get(key):
            values[key] = str(values[key]).strip().lstrip("/").replace("\\", "/")
    spec = ExperimentSpec(source_dir=str(source_dir), files=tuple(files), **values)
    result = asdict(spec)
    result.pop("source_dir"); result.pop("files")
    return json.loads(json.dumps(result))
