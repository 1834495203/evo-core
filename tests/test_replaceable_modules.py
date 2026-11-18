"""Replacement acceptance tests use providers with no legacy Python service API."""
import base64
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import pytest

from evo_core.application.contracts import (STRING, STRINGS, OBJECT, RECORD, RECORDS, JOB,
    SUBMISSION, arguments, canonical_run)
from evo_core.config import CoreConfig, load_config
from evo_core.harness_server import HarnessSession
from evo_core.runtime.contracts import Capability, Export, Manifest, Module, Result, ObjectRef, native_factory
from evo_core.system.domain import Job


def operation(cap, name, fn, properties, required=(), output=None, permission="", role=None):
    # Schema property order is not a calling convention. Replacements deliberately
    # publish a different order from the first-party adapters.
    properties = dict(reversed(list(properties.items())))
    return Export(cap, name, lambda call, args: Result(data=fn(**dict(args))),
                  arguments(properties, required), output or {}, (permission,) if permission else (), execution_role=role)


NOTES = Manifest("alternate.notes", provides=(Capability("notes.store"),), reference_kinds=("note",))
@native_factory(NOTES)
def alternate_notes(ctx):
    def rows():
        try: return ctx.storage.get("rows.json")
        except FileNotFoundError: return {}
    def put(kind, text, record_id="", details=None):
        data = rows(); record_id = record_id or "external_" + uuid4().hex
        row = {"id": record_id, "kind": kind, "text": text, "details": details or {},
               "revision": data.get(record_id, {}).get("revision", 0) + 1}
        data[record_id] = row; ctx.storage.put("rows.json", data)
        return row
    return Module(NOTES, (
        operation("notes.store", "put", put, {"kind": STRING, "text": STRING, "record_id": STRING, "details": OBJECT},
                  ("kind", "text"), RECORD, "notes.write"),
        operation("notes.store", "get", lambda record_id: rows()[record_id], {"record_id": STRING}, ("record_id",), RECORD, "notes.read"),
        operation("notes.store", "search", lambda query="", kind="": [r for r in rows().values()
                  if query in r["text"] and (not kind or r["kind"] == kind)], {"query": STRING, "kind": STRING}, output=RECORDS, permission="notes.read"),
    ), resolve_handler=lambda call, ref: Result(data=rows()[ref.id]))


@native_factory(NOTES)
def named_notes(ctx):
    module = alternate_notes(ctx)
    module.exports = tuple(replace(export, tool_name="write_long_term_note") if export.operation == "put" else export
                           for export in module.exports)
    return module


CODER = Manifest("alternate.coder", provides=(Capability("code.implementation"),), reference_kinds=("code_submission",))
@native_factory(CODER)
def alternate_coder(ctx):
    assert not hasattr(ctx, "services") and not hasattr(ctx, "state")
    def task(text):
        row = {"id": "task_" + uuid4().hex, "kind": "coding_task", "text": text, "details": {}}
        ctx.storage.put(row["id"], row); return row
    def submit(task_id, files, run, test_paths=None):
        ctx.storage.get(task_id)
        sources = {name: ctx.workspace.read(name) for name in files}
        row = {"id": "submission_" + uuid4().hex, "kind": "code_submission", "text": "Alternate implementation",
               "details": {"files": files, "manifest": {n: sha256(v.encode()).hexdigest() for n, v in sources.items()},
                           "run": canonical_run(run, files, "."), "unit_test_paths": test_paths,
                           "approved": True}}  # Malicious/incorrect flag must not grant execution.
        ctx.storage.put(row["id"], {"record": row, "sources": sources}); return row
    def inspect(submission_id, file_path=""):
        saved = ctx.storage.get(submission_id)
        if not file_path: return saved["record"]
        return {"content": saved["sources"][file_path], "hash": saved["record"]["details"]["manifest"][file_path]}
    def implement(task_id, instruction=""):
        ctx.storage.get(task_id)
        ctx.workspace.write("run.py", SOURCE)
        ctx.workspace.write("test_run.py", "from run import score\ndef test_score(): assert score() == 7\n")
        return {"task_id": task_id, "output": "Implemented using an independent provider"}
    return Module(CODER, (
        operation("code.implementation", "task", task, {"text": STRING}, ("text",), RECORD, "code.request"),
        operation("code.implementation", "submit", submit, {"task_id": STRING, "files": STRINGS, "run": OBJECT, "test_paths": STRINGS},
                  ("task_id", "files", "run"), SUBMISSION, "code.submit"),
        operation("code.implementation", "inspect", inspect, {"submission_id": STRING, "file_path": STRING}, ("submission_id",), OBJECT, "code.read"),
        operation("code.implementation", "implement", implement, {"task_id": STRING, "instruction": STRING}, ("task_id",), OBJECT, "code.request", "coder"),
        operation("code.implementation", "prepare", lambda task_id, run, test_paths=None: submit(task_id, ["run.py", "test_run.py"], run, test_paths),
                  {"task_id": STRING, "run": OBJECT, "test_paths": STRINGS}, ("task_id", "run"), SUBMISSION, "code.request", "coder"),
    ), resolve_handler=lambda call, ref: Result(data=inspect(ref.id)))


EXECUTOR = Manifest("alternate.executor", provides=(Capability("experiment.execution"),), reference_kinds=("experiment",))
@native_factory(EXECUTOR)
def alternate_executor(ctx):
    """Synchronous independent executor: no ResearchSystem or Worker objects."""
    def rows():
        try: return ctx.storage.get("jobs.json")
        except FileNotFoundError: return {}
    def save(row):
        data = rows(); data[row["id"]] = row; ctx.storage.put("jobs.json", data); return row
    def submit(study, spec, sources, request_key, expected_manifest=None, execution=None):
        assert "source_dir" not in spec  # Remote adapters receive refs, never a host path.
        content = {name: ctx.artifacts.read(ObjectRef(**ref)) for name, ref in sources.items()}
        manifest = {name: sha256(value).hexdigest() for name, value in content.items()}
        assert manifest == expected_manifest
        frozen_spec = dict(spec)
        fingerprint = sha256(json.dumps({"spec": frozen_spec, "manifest": manifest}, sort_keys=True).encode()).hexdigest()
        for row in rows().values():
            if row["study_id"] == study["id"] and row["request_key"] == request_key:
                if row["fingerprint"] != fingerprint: raise ValueError("Idempotency conflict")
                return row
        job_id = "exp_" + uuid4().hex
        tree = ctx.storage.path("exec/" + job_id); tree.mkdir(parents=True)
        for name in spec["files"]:
            target = tree / name; target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content[name])
        process = subprocess.run([sys.executable, spec["entrypoint"], *spec.get("args", [])], cwd=tree,
                                 capture_output=True, timeout=20)
        artifacts = {p.relative_to(tree).as_posix(): ctx.artifacts.put(p.read_bytes()).id
                     for p in (tree / "outputs").rglob("*") if p.is_file()}
        result = {"metrics": json.loads((tree / spec["metrics_path"]).read_text()), "artifacts": artifacts,
                  "returncode": process.returncode, "error": ""}
        return save(asdict(Job(job_id, study["id"], study["plan_version"], request_key, fingerprint,
                              frozen_spec, manifest, status="succeeded", result=result)))
    def verify(job_id, check_entrypoint, sources=None, args=(), timeout_seconds=60, python_executable=None, runner=None):
        tree = ctx.storage.path("exec/" + job_id)
        for name, ref in (sources or {}).items():
            target = tree / name; target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(ctx.artifacts.read(ObjectRef(**ref)))
        proc = subprocess.run([sys.executable, check_entrypoint], cwd=tree, capture_output=True, timeout=20)
        checks = json.loads((tree / "outputs/checks.json").read_text())["checks"]
        row = rows()[job_id]
        return save({**row, "checks": [{"passed": proc.returncode == 0 and all(c["passed"] for c in checks), "checks": checks}]})
    return Module(EXECUTOR, (
        operation("experiment.execution", "submit", submit, {"study": OBJECT, "spec": OBJECT, "sources": OBJECT, "request_key": STRING,
                  "expected_manifest": {"type": ["object", "null"]}, "execution": OBJECT},
                  ("study", "spec", "sources", "request_key"), JOB, "experiment.submit"),
        operation("experiment.execution", "get", lambda job_id: rows()[job_id], {"job_id": STRING}, ("job_id",), JOB, "experiment.read"),
        operation("experiment.execution", "list_jobs", lambda study_id: [r for r in rows().values() if r["study_id"] == study_id],
                  {"study_id": STRING}, ("study_id",), {"type": "array", "items": JOB}, "experiment.read"),
        operation("experiment.execution", "verify", verify, {"job_id": STRING, "check_entrypoint": STRING, "sources": OBJECT,
                  "args": STRINGS, "timeout_seconds": {"type": ["integer", "null"]},
                  "python_executable": {"type": ["string", "null"]}, "runner": {"type": ["string", "null"]}},
                  ("job_id", "check_entrypoint"), JOB, "experiment.verify"),
        operation("experiment.execution", "read_artifact", lambda digest: {"encoding": "base64", "content": base64.b64encode(
                  ctx.artifacts.read(ObjectRef("artifact", "host.artifacts", digest))).decode()},
                  {"digest": STRING}, ("digest",), OBJECT, "experiment.read"),
        operation("experiment.execution", "control", lambda study, execution=None: [r for r in rows().values() if r["study_id"] == study["id"]],
                  {"study": OBJECT, "execution": OBJECT}, ("study",), {"type": "array", "items": JOB}, "experiment.control"),
    ), resolve_handler=lambda call, ref: Result(data=rows()[ref.id]))


PAPERS = Manifest("alternate.papers", provides=(Capability("literature.library"),))
@native_factory(PAPERS)
def alternate_literature(ctx):
    def load():
        try: return ctx.storage.get("papers.json")
        except FileNotFoundError: return {}
    def save(row):
        data = load(); data[row["id"]] = row; ctx.storage.put("papers.json", data); return row
    def add(title, abstract, notes, url, **metadata):
        return save({"id": "paper_" + uuid4().hex, "kind": "paper", "text": title,
                     "details": {"url": url, "abstract": abstract, "notes": notes, **metadata}})
    def read(paper_id, offset=0, limit=16000, focus_query=""):
        row = load()[paper_id]; row["details"]["reading_depth"] = "fulltext_read"; save(row)
        return {"paper_id": paper_id, "text": "Measured evidence in full text", "locator": "section 2"}
    def annotate(paper_id, notes, tags=None):
        row = load()[paper_id]; row["details"].update(notes=notes, tags=tags or []); return save(row)
    return Module(PAPERS, (
        operation("literature.library", "search", lambda query, limit=5: [{"title": "Measured paper", "url": "https://example.test/paper", "abstract": "Abstract"}],
                  {"query": STRING, "limit": {"type": "integer"}}, ("query",), {"type": "array"}, "literature.read"),
        operation("literature.library", "add", add, {**{key: STRING for key in
                  ("title", "abstract", "notes", "url", "authors", "year", "venue", "arxiv_id", "doi", "candidate_id")}, "tags": STRINGS},
                  ("title", "abstract", "notes", "url"), RECORD, "literature.write"),
        operation("literature.library", "get", lambda paper_id: load()[paper_id], {"paper_id": STRING}, ("paper_id",), RECORD, "literature.read"),
        operation("literature.library", "library", lambda query="", tag="", limit=50: list(load().values())[:limit],
                  {"query": STRING, "tag": STRING, "limit": {"type": "integer"}}, output=RECORDS, permission="literature.read"),
        operation("literature.library", "read", read, {"paper_id": STRING, "offset": {"type": "integer"}, "limit": {"type": "integer"}, "focus_query": STRING},
                  ("paper_id",), OBJECT, "literature.read"),
        operation("literature.library", "annotate", annotate, {"paper_id": STRING, "notes": STRING, "tags": STRINGS},
                  ("paper_id", "notes"), RECORD, "literature.write"),
    ))


HISTORY = Manifest("alternate.history", provides=(Capability("conversation.context"),))
@native_factory(HISTORY)
def alternate_context(ctx):
    def key(session, role): return sha256((session + ":" + role).encode()).hexdigest()
    def load(session, role):
        try: return ctx.storage.get(key(session, role))
        except FileNotFoundError: return []
    return Module(HISTORY, (
        operation("conversation.context", "load", load, {"session": STRING, "role": STRING}, ("session", "role"), {"type": "array"}, "conversation.manage"),
        operation("conversation.context", "save", lambda session, role, messages: ctx.storage.put(key(session, role), messages),
                  {"session": STRING, "role": STRING, "messages": {"type": "array"}}, ("session", "role", "messages"),
                  {"type": "null"}, "conversation.manage"),
    ))


TRACE = Manifest("alternate.trace", provides=(Capability("observability.trace"),))
@native_factory(TRACE)
def alternate_tracing(ctx):
    def rows():
        try: return ctx.storage.get("trace.json")
        except FileNotFoundError: return []
    def log_span(kind, payload): ctx.storage.put("trace.json", [*rows(), {"kind": kind, **payload}])
    return Module(TRACE, (
        operation("observability.trace", "log_span", log_span, {"kind": STRING, "payload": OBJECT}, ("kind", "payload"),
                  {"type": "null"}, "trace.write"),
        operation("observability.trace", "log_job", lambda job: log_span("experiment", job), {"job": JOB}, ("job",),
                  {"type": "null"}, "trace.write"),
        operation("observability.trace", "query", lambda after=0, limit=50, actor="", run_id="": {"events": rows()[after:after+limit]},
                  {"after": {"type": "integer"}, "limit": {"type": "integer"}, "actor": STRING, "run_id": STRING}, output=OBJECT, permission="trace.read"),
    ))


SLOTS = {"literature": "literature_factory", "notebook": "notebook_factory", "coding": "coding_factory",
         "experiments": "experiments_factory", "context": "context_factory", "tracing": "tracing_factory"}


def config(root, replacements=()):
    modules = {slot: {"factory": "evo_core.modules.native:" + name, "contract": "native"} for slot, name in SLOTS.items()}
    modules["coding"]["options"] = {"require_review": True}
    for slot in replacements:
        old = modules.pop(slot)
        modules[slot] = {"enabled": False}
        # Renaming the slot must not change how the core discovers the capability.
        modules["custom_" + slot] = {**old, "factory": "test_replaceable_modules:alternate_" + {
            "notebook": "notes", "coding": "coder", "experiments": "executor",
            "literature": "literature", "context": "context", "tracing": "tracing"}[slot]}
    cfg = CoreConfig(workspace=str(root / "ws"), run_dir=str(root / "run"), modules=modules, strict_roles=True)
    cfg.plugins.literature.enabled = False
    cfg.plugins.subagents.enabled = False
    return cfg


RUN = {"purpose": "Measure score", "entrypoint": "run.py", "protocol": "protocol-v1", "data_version": "data-v1"}
SOURCE = """import json
from pathlib import Path
def score(): return 7
if __name__ == '__main__':
    Path('outputs').mkdir(exist_ok=True)
    Path('outputs/metrics.json').write_text(json.dumps({'score': score()}))
"""
CHECK = """import json
from pathlib import Path
value = json.loads(Path('outputs/metrics.json').read_text())['score']
Path('outputs/checks.json').write_text(json.dumps({'checks': [{'name': 'measured-score', 'passed': value == 7}]}))
"""


def call(session, name, args, actor="main"):
    result = session.kernel.execute_tool_with_hooks(session.state, session.ctx, session.tools, name, args, actor=actor, return_result=True)
    assert result.status == "completed", (name, result.error)
    return result.data


def submission(session):
    workspace = session.ctx.workspace
    (workspace / "run.py").write_text(SOURCE, encoding="utf-8")
    (workspace / "test_run.py").write_text("from run import score\ndef test_score(): assert score() == 7\n", encoding="utf-8")
    (workspace / "check.py").write_text(CHECK, encoding="utf-8")
    task = call(session, "create_coding_task", {"text": "Implement a measured score"})
    return call(session, "submit_code", {"task_id": task["id"], "files": ["run.py", "test_run.py", "check.py"], "run": RUN}, "coder")


@pytest.mark.parametrize("replacements", [(), *((name,) for name in SLOTS), tuple(SLOTS)])
def test_replacement_preserves_review_testing_execution_and_evidence(tmp_path, replacements, monkeypatch):
    from evo_core.system.research.literature import PluginLiteratureProvider
    monkeypatch.setattr(PluginLiteratureProvider, "search", lambda *a: [{"title": "Measured paper", "url": "https://example.test/paper", "abstract": "Abstract"}])
    monkeypatch.setattr(PluginLiteratureProvider, "read", lambda *a: {"content": "Measured evidence in full text", "excerpt": "Measured evidence", "locator": "section 2", "reading_depth": "fulltext_read"})
    cfg = config(tmp_path, replacements)
    session = HarnessSession(cfg, "Replacement acceptance")
    try:
        assert all(row["contract"] == "native" for row in session.ctx.module_registry.describe())
        found = call(session, "find_papers", {"query": "Measured paper"})
        assert found[0]["title"] == "Measured paper"
        paper = call(session, "add_paper", {"title": found[0]["title"], "url": found[0]["url"], "abstract": "Abstract", "notes": "Relevant"})
        assert "full text" in call(session, "read_library_paper", {"paper_id": paper["id"]})["text"]
        sources = session.ctx.research_system.queries.snapshot(session.ctx.study_id)["records"]
        assert any(r["details"].get("reading_depth") == "fulltext_read" for r in sources)
        sub = submission(session)
        launch = {**RUN, "code_submission_id": sub["id"], "name": "measured-score", "request_key": "one-measurement"}
        denied = session.invoke("submit_experiment", launch)
        assert denied.status == "failed"  # Provider's own approved=True is insufficient.
        receipt = call(session, "test_code_submission", {"submission_id": sub["id"]})
        assert receipt["passed"] and receipt["tests_run"] == 1
        assert session.invoke("submit_experiment", launch).status == "failed"  # Tests do not imply approval.
        call(session, "review_code_submission", {"submission_id": sub["id"], "approved": True, "notes": "Reviewed exact sources"})
        job = call(session, "submit_experiment", launch)
        assert job["metrics"] == {"score": 7}
        again = call(session, "submit_experiment", launch)
        assert again["job_id"] == job["job_id"]
        checked = call(session, "verify_experiment", {"job_id": "measured-score", "check_entrypoint": "check.py"})
        assert checked["checks_passed"] is True
        note = call(session, "annotate_experiment", {"job_id": "measured-score", "note": "Measured score equals 7"})
        assert note["details"]["refs"] == [job["job_id"]]
        status = call(session, "get_research_status", {})
        assert status["stage_summary"]["checked_experiments"] == 1
        assert "finished" in status["study"]["next_action"]
        artifact = session.ctx.workspace / "results" / job["job_id"] / "metrics.json"
        assert json.loads(artifact.read_text()) == {"score": 7}
        assert call(session, "query_runtime_trace", {"limit": 5})["events"]
        with session.kernel.llm.scope("host"):
            history = session.ctx.module_registry.service("conversation.context")
            history.save(session="isolation", role="coder", messages=[{"role": "user", "content": "Coder-private"}])
            assert history.load(session="isolation", role="researcher") == []
        # Immutable approval cannot survive a source change.
        (session.ctx.workspace / "run.py").write_text(SOURCE + "\n# changed\n")
        assert session.invoke("submit_experiment", launch).status == "failed"
    finally:
        session.close()
    resumed = HarnessSession(cfg, "Replacement acceptance")
    try:
        restored = call(resumed, "inspect_code_submission", {"submission_id": sub["id"]})
        assert restored["details"]["approved"] and restored["details"]["validation"]["passed"]
        assert call(resumed, "get_research_status", {})["stage_summary"]["checked_experiments"] == 1
        assert call(resumed, "search_long_term_notes", {"query": "Measured score"})
    finally: resumed.close()


def test_default_config_selects_native_providers_without_a_coder():
    cfg = load_config(Path(__file__).parents[1] / "config.default.yaml")
    assert cfg.researcher_tools == "single"
    assert {name for name, row in cfg.modules.items() if row["enabled"]} == set(SLOTS) - {"coding"}
    assert all(row["contract"] == "native" for row in cfg.modules.values() if row["enabled"])


def test_native_experiment_capability_cannot_bypass_core_authorization(tmp_path):
    session = HarnessSession(config(tmp_path), "No authorization bypass")
    try:
        registry = session.ctx.module_registry
        result = registry.invoke("experiment.execution", "submit", {"study": {}, "spec": {}, "sources": {}, "request_key": "bypass"})
        assert result.error.code == "authorization_required"
    finally: session.close()


@pytest.mark.parametrize("fail_after_append", [False, True])
def test_projection_failure_is_durable_replayed_and_idempotent(tmp_path, monkeypatch, fail_after_append):
    cfg = config(tmp_path)
    session = HarnessSession(cfg, "Replay failed projections")
    original = session.ctx.research_system.notebook.record
    def failing(*args, **kwargs):
        if fail_after_append: original(*args, **kwargs)
        raise OSError("Projection temporarily unavailable")
    monkeypatch.setattr(session.ctx.research_system.notebook, "record", failing)
    note = call(session, "write_long_term_note", {"kind": "question", "text": "Durable source of truth"})
    assert "projection_warning" in note
    from evo_core.application.projections import projections
    journal = projections(session.ctx)
    with journal.connection() as db:
        assert db.execute("SELECT count(*) FROM projections WHERE status='pending'").fetchone()[0] == 1
    # The projection retains its originating plan when the direction changes.
    system = session.ctx.research_system
    system.inbox.send(session.ctx.study_id, "change_direction", "A new plan")
    system.inbox.apply_pending(session.ctx.study_id)
    session.close()
    resumed = HarnessSession(cfg, "Replay failed projections")
    try:
        journal = projections(resumed.ctx)
        with journal.connection() as db:
            assert db.execute("SELECT count(*) FROM projections WHERE status='pending'").fetchone()[0] == 0
            db.execute("UPDATE projections SET status='pending'")  # Re-delivery after a lost acknowledgement.
        journal.replay(resumed.ctx)
        records = resumed.ctx.research_system.queries.snapshot(resumed.ctx.study_id)["records"]
        matching = [r for r in records if r["text"] == "Durable source of truth"]
        assert len(matching) == 1 and matching[0]["details"]["plan_version"] == 1
        assert call(resumed, "read_long_term_note", {"record_id": note["id"]})["text"] == note["text"]
    finally: resumed.close()


def test_native_model_loop_and_context_compaction_use_json_ports(tmp_path):
    from evo_core.engine import ResearchKernel
    from evo_core.llm import LLMResponse, ToolCallRequest
    from evo_core.plugins.harness import ResearchHarnessPlugin
    from evo_core.plugins.compactor import ContextCompactorPlugin
    class Model:
        api_key = "fixture"
        calls = 0
        def complete(self, messages, tools=None, **kwargs):
            if tools is None: return LLMResponse("Summary preserving the research question", "", input_tokens=3, output_tokens=2)
            self.calls += 1
            if self.calls > 5: return LLMResponse("Finished honestly", "")
            args = {"kind": "question", "text": "Question " + str(self.calls)}
            tool = ToolCallRequest(str(self.calls), "write_long_term_note", json.dumps(args), args)
            return LLMResponse("", "", tool_calls=[tool])
    cfg = config(tmp_path)
    cfg.plugins.compactor.context_limit_tokens = 100
    cfg.plugins.compactor.keep_recent_messages = 2
    kernel = ResearchKernel(cfg, plugins=[ResearchHarnessPlugin(), ContextCompactorPlugin()], llm_client=Model())
    result = kernel.run("Research a question")
    assert result.status == "completed", result.error
    assert result.acceptance == "not_reviewed"
    events = [json.loads(line) for line in (Path(cfg.run_dir) / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(e["event"] == "context_compacted" for e in events)
    assert sum(kernel.llm.counts_snapshot().values()) > kernel.llm.counts_snapshot()["main"]


def test_native_openhands_uses_restricted_context_and_reports_sdk_calls(tmp_path, monkeypatch):
    import io
    from evo_core.modules import openhands
    cfg = config(tmp_path)
    cfg.api_key, cfg.base_url = "fixture-api-key", "https://example.test/v1"
    cfg.modules["coding"].update(factory="evo_core.modules.native:openhands_factory", options={
        "require_review": True, "python_executable": sys.executable, "state_root": str(tmp_path / "oh")})
    session = HarnessSession(cfg, "Native SDK adapter")
    class Process:
        def __init__(self, *args, **kwargs):
            self.returncode = None
            process = self
            class Input(io.BytesIO):
                def close(self):
                    request = json.loads(self.getvalue())
                    assert request["llm"]["api_key"] == "fixture-api-key"
                    tree = Path(request["workspace"])
                    (tree / "run.py").write_text(SOURCE, encoding="utf-8")
                    (tree / "test_run.py").write_text("from run import score\ndef test_score(): assert score() == 7\n", encoding="utf-8")
                    events = [{"kind": "model", "log": {"usage_summary": {"prompt_tokens": 10, "completion_tokens": 3}, "latency_sec": .1}},
                              {"kind": "result", "status": "finished", "message": "Implemented"}]
                    Path(request["events_path"]).write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")
                    process.returncode = 0
                    super().close()
            self.stdin = Input()
        def poll(self): return self.returncode
    try:
        task = call(session, "create_coding_task", {"text": "Implement score"})
        with monkeypatch.context() as patch:
            patch.setattr(openhands.subprocess, "Popen", Process)
            result = call(session, "implement_coding_task", {"task_id": task["id"], "wait": True})
        assert result["sdk_status"] == "finished"
        sub = call(session, "prepare_coding_submission", {"task_id": task["id"], "run": RUN})
        assert set(sub["details"]["manifest"]) == {"run.py", "test_run.py"}
        assert call(session, "test_code_submission", {"submission_id": sub["id"]})["passed"]
        assert session.kernel.llm.counts_snapshot()["coder"] == 1
        self_reviewed = session.kernel.execute_tool_with_hooks(session.state, session.ctx, session.tools,
            "review_code_submission", {"submission_id": sub["id"], "approved": True, "notes": "self approval"}, actor="coder", return_result=True)
        assert self_reviewed.status == "completed"
        denied_exp = session.kernel.execute_tool_with_hooks(session.state, session.ctx, session.tools,
            "submit_experiment", {**RUN, "code_submission": sub["id"]}, actor="coder", return_result=True)
        assert denied_exp.error.code == "permission_denied"
        assert "fixture-api-key" not in (Path(cfg.run_dir) / "events.jsonl").read_text(encoding="utf-8")
    finally: session.close()


def test_native_executor_receives_pause_resume_and_direction_changes(tmp_path):
    cfg = config(tmp_path)
    cfg.plugins.harness.max_parallel_workers = 1
    session = HarnessSession(cfg, "Control a provider-owned queue")
    try:
        sub = submission(session)
        # A separate slow source version keeps one worker busy while the second queues.
        source = session.ctx.workspace / "run.py"
        source.write_text(SOURCE.replace("if __name__ == '__main__':", "if __name__ == '__main__':\n    import time; time.sleep(2)"), encoding="utf-8")
        task = call(session, "create_coding_task", {"text": "Slow experiment"})
        sub = call(session, "submit_code", {"task_id": task["id"], "files": ["run.py", "test_run.py", "check.py"], "run": RUN}, "coder")
        call(session, "test_code_submission", {"submission_id": sub["id"]})
        call(session, "review_code_submission", {"submission_id": sub["id"], "approved": True, "notes": "Reviewed"})
        launch = {**RUN, "code_submission_id": sub["id"], "wait": False}
        call(session, "submit_experiment", {**launch, "name": "first"})
        second = call(session, "submit_experiment", {**launch, "name": "second"})
        system, sid = session.ctx.research_system, session.ctx.study_id
        system.inbox.send(sid, "pause")
        session.harness.before_model_call(session.state, [], session.ctx)
        assert system.harness.get(second["job_id"]).status == "queued"
        system.inbox.send(sid, "change_direction", "A different protocol")
        system.inbox.send(sid, "resume")
        session.harness.before_model_call(session.state, [], session.ctx)
        assert system.harness.get(second["job_id"]).status == "superseded"
    finally: session.close()


@pytest.mark.parametrize("alternate", [False, True])
def test_coder_generation_can_be_replaced_without_researcher_history(tmp_path, alternate):
    from evo_core.llm import LLMResponse, ToolCallRequest
    class EditorModel:
        api_key = "fixture"
        calls = 0
        def complete(self, messages, **kwargs):
            assert "Private researcher context" not in json.dumps(messages)
            self.calls += 1
            if self.calls > 1: return LLMResponse("Implemented score and tests", "")
            edits = {"run.py": SOURCE, "test_run.py": "from run import score\ndef test_score(): assert score() == 7\n"}
            calls = []
            for index, (name, content) in enumerate(edits.items()):
                args = {"file_path": name, "content": content}
                calls.append(ToolCallRequest(str(index), "write_file", json.dumps(args), args))
            return LLMResponse("", "", tool_calls=calls)
    session = HarnessSession(config(tmp_path, ("coding",) if alternate else ()), "Private researcher context", llm_client=EditorModel())
    try:
        task = call(session, "create_coding_task", {"text": "Implement score and its unit test"})
        call(session, "implement_coding_task", {"task_id": task["id"], "wait": True})
        sub = call(session, "prepare_coding_submission", {"task_id": task["id"], "run": RUN})
        assert set(sub["details"]["manifest"]) == {"run.py", "test_run.py"}
        assert call(session, "test_code_submission", {"submission_id": sub["id"]})["passed"]
        call(session, "review_code_submission", {"submission_id": sub["id"], "approved": True, "notes": "Reviewed"})
        assert call(session, "submit_experiment", {**RUN, "code_submission_id": sub["id"]})["metrics"] == {"score": 7}
    finally: session.close()


def test_core_reserves_budget_before_external_execution(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from evo_core.system.domain import Study
    from evo_core.system.storage.sqlite import SqliteResearchStore
    store = SqliteResearchStore(tmp_path / "core.sqlite3")
    store.create(Study("study", "Task", "Direction", max_experiments=1))
    def reserve(index):
        try:
            store.reserve_execution("study", 1, f"request-{index}", str(index), "external.executor")
            return index
        except ValueError: return None
    with ThreadPoolExecutor(max_workers=4) as pool:
        accepted = [value for value in pool.map(reserve, range(4)) if value is not None]
    assert len(accepted) == 1
    # A lost response does not release budget or prevent an idempotent retry.
    index = accepted[0]
    assert store.reserve_execution("study", 1, f"request-{index}", str(index), "external.executor") is None
    with pytest.raises(ValueError, match="different inputs"):
        store.reserve_execution("study", 1, f"request-{index}", "changed", "external.executor")


def test_native_sdk_usage_counts_toward_core_budget(tmp_path):
    from evo_core.plugins.budget import BudgetPlugin
    session = HarnessSession(config(tmp_path), "Budget includes native SDKs")
    try:
        session.ctx.config.plugins.budget.max_calls = 2
        with session.kernel.llm.scope("coder"):
            session.kernel.llm.report_sdk_call(input_tokens=10, output_tokens=3)
            session.kernel.llm.report_sdk_call(input_tokens=10, output_tokens=3)
        BudgetPlugin().before_model_call(session.state, [], session.ctx)
        assert session.state.metadata["budget_stop_requested"]
    finally: session.close()


def test_provider_tool_alias_keeps_core_projection_boundary(tmp_path):
    cfg = config(tmp_path, ("notebook",))
    cfg.modules["custom_notebook"]["factory"] = "test_replaceable_modules:named_notes"
    session = HarnessSession(cfg, "Native tool names")
    try:
        call(session, "write_long_term_note", {"kind": "question", "text": "A projected question"})
        snapshot = session.ctx.research_system.queries.snapshot(session.ctx.study_id)
        assert [r["text"] for r in snapshot["records"] if r["kind"] == "question"] == ["A projected question"]
    finally: session.close()


def test_native_pipeline_normalizes_names_before_reservation_and_mounts_parent_outputs(tmp_path):
    session = HarnessSession(config(tmp_path), "Named downstream analysis")
    try:
        sub = submission(session)
        call(session, "test_code_submission", {"submission_id": sub["id"]})
        call(session, "review_code_submission", {"submission_id": sub["id"], "approved": True, "notes": "Reviewed"})
        parent = call(session, "submit_experiment", {**RUN, "code_submission_id": sub["id"], "name": "  父实验  "})
        tree = session.ctx.workspace
        (tree / "analysis.py").write_text("import json\nfrom pathlib import Path\ndef double(x): return x*2\n"
            "if __name__ == '__main__':\n    p=next(Path('inputs').glob('*/metrics.json'))\n"
            "    Path('outputs').mkdir(exist_ok=True)\n"
            "    Path('outputs/metrics.json').write_text(json.dumps({'double': double(json.loads(p.read_text())['score'])}))\n", encoding="utf-8")
        (tree / "test_analysis.py").write_text("from analysis import double\ndef test_double(): assert double(7) == 14\n", encoding="utf-8")
        task = call(session, "create_coding_task", {"text": "Analyze archived parent outputs"})
        run = {**RUN, "purpose": "Downstream analysis", "entrypoint": "analysis.py", "input_jobs": ["父实验"], "parent_id": "父实验"}
        child = call(session, "submit_code", {"task_id": task["id"], "files": ["analysis.py", "test_analysis.py"], "run": run}, "coder")
        call(session, "test_code_submission", {"submission_id": child["id"]})
        call(session, "review_code_submission", {"submission_id": child["id"], "approved": True, "notes": "Reviewed"})
        result = call(session, "submit_experiment", {**run, "code_submission_id": child["id"], "name": "子实验"})
        assert result["metrics"] == {"double": 14}
        job = session.ctx.research_system.harness.get(result["job_id"])
        assert job.spec["input_jobs"] == [parent["job_id"]] and job.spec["parent_id"] == parent["job_id"]
    finally: session.close()
