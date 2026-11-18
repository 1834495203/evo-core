"""First-party native providers. Each owns its backend and narrow ModuleContext.

No provider receives a kernel, ResearchSystem, HookContext or ModuleRegistry.
Cross-provider coordination and evidence projections belong to application/.
"""
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from threading import RLock
import base64
import json

from ..application.contracts import (STRING, STRINGS, OBJECT, RECORD, RECORDS,
    SUBMISSION, JOB, arguments)
from ..runtime.contracts import Capability, Export, Manifest, Module, Result, ObjectRef, native_factory
from .local import SQLiteDocuments, LocalLiterature, LocalContexts


def _root(ctx):
    return Path(ctx.config.get("data_dir") or ctx.storage.path("data"))


def _export(cap, operation, fn, properties, required=(), output=None, permission="", role=None):
    def handler(call, args):
        value = fn(call, **dict(args))
        return Result(data=value)
    return Export(cap, operation, handler, arguments(properties, required), output or {},
                  (permission,) if permission else (), execution_role=role)


NOTES = Manifest("local.notebook", provides=(Capability("notes.store"),), reference_kinds=("note",))


@native_factory(NOTES)
def notebook_factory(ctx):
    root = _root(ctx)
    backend = SQLiteDocuments(root / "notebook.sqlite3", mirror_dir=root / "notebook_md")
    cap = "notes.store"
    def put(call, kind, text, record_id="", details=None):
        return backend.put(kind, text, record_id=record_id, **dict(details or {}))
    return Module(NOTES, (
        _export(cap, "put", put, {"kind": STRING, "text": STRING, "record_id": STRING, "details": OBJECT},
                ("kind", "text"), RECORD, "notes.write"),
        _export(cap, "get", lambda call, record_id: backend.get(record_id), {"record_id": STRING},
                ("record_id",), RECORD, "notes.read"),
        _export(cap, "search", lambda call, query="", kind="": backend.search(query, kind),
                {"query": STRING, "kind": STRING}, output=RECORDS, permission="notes.read"),
        _export(cap, "index", lambda call, limit=15: backend.index(limit), {"limit": {"type": "integer"}},
                output={"type": "array"}, permission="notes.read"),
    ), resolve_handler=lambda call, ref: Result(data=backend.get(ref.id)))


LITERATURE = Manifest("local.literature", provides=(Capability("literature.library"),), reference_kinds=("paper", "paper_search"))


@native_factory(LITERATURE)
def literature_factory(ctx):
    from ..system.research.literature import PluginLiteratureProvider
    backend = LocalLiterature(_root(ctx), PluginLiteratureProvider(timeout=ctx.config.get("timeout", 25)))
    cap = "literature.library"
    add_props = {key: STRING for key in ("title", "abstract", "notes", "url", "authors", "year", "venue", "arxiv_id", "doi", "candidate_id", "name")}
    add_props["tags"] = STRINGS
    def add(call, title, abstract, notes, url, **metadata):
        return backend.add(title, abstract, notes, url, **metadata)
    return Module(LITERATURE, (
        _export(cap, "search", lambda call, query, limit=5: backend.search(query, limit),
                {"query": STRING, "limit": {"type": "integer"}}, ("query",), {"type": "array", "items": OBJECT}, "literature.read"),
        _export(cap, "add", add, add_props, ("title", "abstract", "notes", "url"), RECORD, "literature.write"),
        _export(cap, "get", lambda call, paper_id: backend.get(paper_id), {"paper_id": STRING}, ("paper_id",), RECORD, "literature.read"),
        _export(cap, "library", lambda call, query="", tag="", limit=50: backend.library(query, tag, limit),
                {"query": STRING, "tag": STRING, "limit": {"type": "integer"}}, output=RECORDS, permission="literature.read"),
        _export(cap, "read", lambda call, paper_id, offset=0, limit=16000, focus_query="": backend.read(paper_id, offset, limit, focus_query),
                {"paper_id": STRING, "offset": {"type": "integer"}, "limit": {"type": "integer"}, "focus_query": STRING},
                ("paper_id",), {"type": "object", "required": ["paper_id", "text"]}, "literature.read"),
        _export(cap, "annotate", lambda call, paper_id, notes, tags=None: backend.annotate(paper_id, notes, tags),
                {"paper_id": STRING, "notes": STRING, "tags": STRINGS}, ("paper_id", "notes"), RECORD, "literature.write"),
        _export(cap, "search_history", lambda call, query="", limit=20: backend.search_history(query, limit),
                {"query": STRING, "limit": {"type": "integer"}}, output={"type": "array"}, permission="literature.read"),
        _export(cap, "read_search", lambda call, search_id: backend.read_search(search_id),
                {"search_id": STRING}, ("search_id",), RECORD, "literature.read"),
        _export(cap, "candidate", lambda call, candidate_id: backend.candidate(candidate_id),
                {"candidate_id": STRING}, ("candidate_id",), OBJECT, "literature.read"),
    ), resolve_handler=lambda call, ref: Result(data=backend.read_search(ref.id) if ref.kind == "paper_search" else backend.get(ref.id)))


CODING_EVENTS = ("coder_sdk_event", "coder_backend_start", "coder_backend_progress", "coder_backend_end")
CODING = Manifest("local.coding", provides=(Capability("code.implementation"),),
                  reference_kinds=("code_submission", "coding_task"), events=CODING_EVENTS)


def _coding_module(ctx, backend):
    cap = "code.implementation"
    workspace = Path(ctx.config["workspace"])
    settings = dict(ctx.config.get("model_settings") or {})
    # This compatibility view contains only this SDK's settings and host ports.
    # It is constructed here; it is never the researcher's live context/state.
    class SDKSettings:
        max_output_tokens = settings.get("max_output_tokens", 24000)
        request_timeout = settings.get("request_timeout", 180)
        max_retries = settings.get("max_retries", 4)
        thinking = settings.get("thinking", "enabled")
        reasoning_effort = settings.get("reasoning_effort", "medium")
        science_python = ctx.config.get("science_python")
        plugins = SimpleNamespace(harness=SimpleNamespace(experiment_timeout_seconds=ctx.config.get("experiment_timeout_seconds", 180)))
        def resolved_api_credentials(self):
            return ctx.secrets("OPENAI_API_KEY"), ctx.secrets("OPENAI_BASE_URL")
        def effective_aux_model(self): return settings.get("model", "deepseek-flash")
    def runtime(call):
        return SimpleNamespace(workspace=workspace, config=SDKSettings(), state=None, research_system=None, study_id=None,
            observe_file=ctx.workspace.write, emit_event=ctx.emit,
            host=SimpleNamespace(artifacts=ctx.artifacts, models=ctx.models, cancellation=ctx.cancellation,
                                 identify=lambda actor=None: call.identity))
    def submit(call, task_id, files, run, test_paths=None, name=""):
        from ..application.contracts import canonical_run
        normalized = canonical_run(run, files, workspace, timeout=ctx.config.get("experiment_timeout_seconds", 180))
        return backend.submit(task_id, str(workspace), files, normalized, actor=call.identity.actor_id, test_paths=test_paths, name=name)
    def task_create(call, text, name="", seed_dir="", base_experiment=""):
        kwargs = {}
        if name: kwargs["name"] = name
        if seed_dir: kwargs["seed_dir"] = seed_dir
        if base_experiment: kwargs["base_experiment"] = base_experiment
        return backend.task(text, **kwargs)
    exports = [
        _export(cap, "task", task_create, {"text": STRING, "name": STRING, "seed_dir": STRING, "base_experiment": STRING}, ("text",), RECORD, "code.request"),
        _export(cap, "submit", submit, {"task_id": STRING, "files": STRINGS, "run": OBJECT, "name": STRING, "test_paths": STRINGS},
                ("task_id", "files", "run"), SUBMISSION, "code.submit"),
        _export(cap, "inspect", lambda call, submission_id, file_path="": backend.inspect(submission_id, file_path),
                {"submission_id": STRING, "file_path": STRING}, ("submission_id",), OBJECT, "code.read"),
        _export(cap, "instructions", lambda call: backend.system_prompt_section(None, None) or "",
                {}, output=STRING, permission="code.read"),
    ]
    if hasattr(backend, "prepare"):
        exports.extend((
            _export(cap, "implement", lambda call, task_id, instruction="": backend.implement(task_id, instruction, ctx=runtime(call)),
                    {"task_id": STRING, "instruction": STRING}, ("task_id",), OBJECT, "code.request", "coder"),
            _export(cap, "prepare", lambda call, task_id, run, name="", test_paths=None, data_paths=None: backend.prepare(task_id, run, name=name, test_paths=test_paths, data_paths=data_paths, ctx=runtime(call)),
                    {"task_id": STRING, "run": OBJECT, "name": STRING, "test_paths": STRINGS, "data_paths": STRINGS}, ("task_id", "run"), SUBMISSION, "code.request", "coder"),
            _export(cap, "changes", lambda call, task_id, file_path="": backend.changes(task_id, runtime(call), file_path),
                    {"task_id": STRING, "file_path": STRING}, ("task_id",), OBJECT, "code.read"),
        ))
    def resolve(call, ref):
        return Result(data=backend.inspect(ref.id) if ref.kind == "code_submission" else backend.task_record(ref.id))
    return Module(CODING, tuple(exports), resolve_handler=resolve)


@native_factory(CODING)
def coding_factory(ctx):
    """Native file-editing model agent with isolated task sessions."""
    from .native_coder import NativeModelCoding
    return _coding_module(ctx, NativeModelCoding(_root(ctx), ctx))


@native_factory(CODING)
def openhands_factory(ctx):
    from .openhands import OpenHandsCoding
    return _coding_module(ctx, OpenHandsCoding(_root(ctx), dict(ctx.config)))


CONTEXT = Manifest("local.context", provides=(Capability("conversation.context"),))


@native_factory(CONTEXT)
def context_factory(ctx):
    backend = LocalContexts(_root(ctx))
    cap = "conversation.context"
    common = {"session": STRING, "role": STRING}
    def compact(call, session, role, messages, **options):
        rows = list(messages); events = []
        def record(prev_tokens, summarized_msgs, kept_msgs, response):
            events.append({"prev_tokens": prev_tokens, "summarized_msgs": summarized_msgs, "kept_msgs": kept_msgs,
                           "input_tokens": response.input_tokens, "output_tokens": response.output_tokens})
        backend.edit_and_compact(session, role, rows, llm_client=ctx.models, on_compact=record, **options)
        return {"messages": rows, "compactions": events}
    props = {**common, "messages": {"type": "array"}, "model": {"type": ["string", "null"]},
             **{key: {"type": "integer"} for key in ("context_limit_tokens", "keep_recent_messages", "header_tokens")},
             "compact_fraction": {"type": "number"}, "workspace_files": STRINGS, "todos": {"type": "array"}}
    return Module(CONTEXT, (
        _export(cap, "load", lambda call, session, role: backend.load(session, role), common, ("session", "role"), {"type": "array"}, "conversation.manage"),
        _export(cap, "save", lambda call, session, role, messages: backend.save(session, role, messages),
                {**common, "messages": {"type": "array"}}, ("session", "role", "messages"), {"type": "null"}, "conversation.manage"),
        _export(cap, "offload_tool_output", lambda call, **args: backend.offload_tool_output(**args),
                {**common, "tool_name": STRING, "content": STRING, "max_chars": {"type": "integer"}},
                ("session", "role", "tool_name", "content"), STRING, "conversation.manage"),
        _export(cap, "edit_and_compact", compact, props, ("session", "role", "messages"), OBJECT, "conversation.manage"),
    ))


TRACE = Manifest("local.tracing", provides=(Capability("observability.trace"),))


@native_factory(TRACE)
def tracing_factory(ctx):
    from ..system.observability.tracker import ExperimentTracker
    backend = ExperimentTracker(_root(ctx), mlflow_tracking_uri=ctx.config.get("mlflow_tracking_uri"))
    cap = "observability.trace"
    def log_llm(call, actor, call_num, request_messages, response, **options):
        value = SimpleNamespace(**response)
        value.tool_calls = [SimpleNamespace(**row) for row in response.get("tool_calls", [])]
        return backend.log_llm_call(actor, call_num, request_messages, value, **options)
    return Module(TRACE, (
        _export(cap, "log_span", lambda call, kind, payload: backend.log_span(kind, payload),
                {"kind": STRING, "payload": OBJECT}, ("kind", "payload"), {"type": "null"}, "trace.write"),
        _export(cap, "log_job", lambda call, job: backend.log_job(job), {"job": JOB}, ("job",), {"type": "null"}, "trace.write"),
        _export(cap, "log_llm_call", log_llm, {"actor": STRING, "call_num": {"type": "integer"},
                "request_messages": {"type": "array"}, "response": OBJECT, "duration_ms": {"type": ["number", "null"]},
                "parent_span_id": {"type": ["string", "null"]}},
                ("actor", "call_num", "request_messages", "response"), {"type": "null"}, "trace.write"),
        _export(cap, "query", lambda call, **args: backend.query(**args),
                {"after": {"type": "integer"}, "limit": {"type": "integer"}, "actor": STRING, "run_id": STRING},
                output=OBJECT, permission="trace.read"),
    ))


EXPERIMENTS = Manifest("local.experiments", provides=(Capability("experiment.execution"),),
                       reference_kinds=("experiment",), task_operations=("get", "result"))


@native_factory(EXPERIMENTS)
def experiments_factory(ctx):
    from ..system.experiments.backend import build_execution_backend
    from ..system.domain import Study, ExperimentSpec, Job
    services = build_execution_backend(_root(ctx))
    from .local import LocalExperiments
    backend = LocalExperiments(services)
    lock = RLock(); pools = {}; scheduled = {}; last_execution = {}
    def materialize(sources):
        from ..system.domain import digest, encode
        manifest = {name: services.artifacts.put(ctx.artifacts.read(ObjectRef(**ref))) for name, ref in sources.items()}
        if not manifest: return None, manifest
        target = services.root / "source_inputs" / digest(encode(manifest).encode())[:24]
        if not target.exists(): services.artifacts.materialize(manifest, target)
        if services.artifacts.freeze(target, tuple(manifest)) != manifest:
            raise ValueError("Provider source staging was modified")
        return target, manifest
    def schedule(job, settings):
        previous = scheduled.get(job.id)
        if previous is None or previous.done():
            key = json.dumps(settings, sort_keys=True)
            if key not in pools: pools[key] = backend.worker_pool(**settings)
            scheduled[job.id] = pools[key].submit_async(job.study_id)
    def update_study(study):
        incoming = Study(**study)
        with services.store.connection(write=True) as db:
            db.execute("INSERT INTO studies VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET revision=excluded.revision,body=excluded.body",
                       (incoming.id, incoming.revision, json.dumps(study)))
            pending = db.execute("SELECT body FROM jobs WHERE study_id=? AND status='queued'", (incoming.id,)).fetchall()
            for row in pending:
                job = Job(**json.loads(row[0]))
                if job.plan_version != incoming.plan_version:
                    obsolete = replace(job, status="superseded")
                    db.execute("UPDATE jobs SET status=?,body=? WHERE id=?", (obsolete.status, json.dumps(asdict(obsolete)), job.id))
        return incoming
    def submit(call, study, spec, sources, request_key, expected_manifest=None, execution=None):
        with lock:
            incoming = update_study(study)
            tree, manifest = materialize(sources)
            if set(spec["files"]) != set(manifest): raise ValueError("Source references differ from experiment files")
            job = backend.submit(incoming.id, incoming.plan_version, ExperimentSpec(source_dir=str(tree), **spec), request_key,
                                 expected_manifest=expected_manifest)
            last_execution[incoming.id] = execution or {}
            if job.status == "queued": schedule(job, execution or {})
            return asdict(job)
    def control(call, study, execution=None):
        with lock:
            incoming = update_study(study)
            if execution is not None: last_execution[incoming.id] = execution
            if incoming.status == "running":
                for row in backend.list_jobs(incoming.id):
                    if row["status"] == "queued": schedule(Job(**row), last_execution.get(incoming.id, {}))
            return backend.list_jobs(incoming.id)
    def close():
        for pool in pools.values(): pool.shutdown()
    def list_jobs(call, study_id):
        try: return backend.list_jobs(study_id)
        except KeyError: return []
    def verify(call, job_id, check_entrypoint, sources=None, **options):
        with lock:
            tree, manifest = materialize(sources or {})
        return asdict(backend.verify(job_id, check_entrypoint, source_dir=tree, files=tuple(manifest), **options))
    def task(call, operation, ref):
        row = asdict(backend.get(ref.id))
        if operation == "result" and row["status"] in {"queued", "running"}: return Result(status="running", task=ref)
        if operation == "result" and row["status"] == "failed":
            return Result.failure("task_failed", (row.get("result") or {}).get("error", "Experiment failed"))
        return Result(data=row)
    return Module(EXPERIMENTS, (
        _export("experiment.execution", "submit", submit, {"study": OBJECT, "spec": OBJECT, "sources": OBJECT, "request_key": STRING,
                "expected_manifest": {"type": ["object", "null"]}, "execution": OBJECT},
                ("study", "spec", "sources", "request_key"), JOB, "experiment.submit"),
        _export("experiment.execution", "get", lambda call, job_id: asdict(backend.get(job_id)),
                {"job_id": STRING}, ("job_id",), JOB, "experiment.read"),
        _export("experiment.execution", "resolve", lambda call, reference, study_id=None: asdict(backend.resolve(reference, study_id=study_id)),
                {"reference": STRING, "study_id": {"type": ["string", "null"]}}, ("reference",), JOB, "experiment.read"),
        _export("experiment.execution", "list_jobs", list_jobs,
                {"study_id": STRING}, ("study_id",), {"type": "array", "items": JOB}, "experiment.read"),
        _export("experiment.execution", "verify", verify,
                {"job_id": STRING, "check_entrypoint": STRING, "sources": OBJECT, "args": STRINGS,
                 "timeout_seconds": {"type": ["integer", "null"]}, "python_executable": {"type": ["string", "null"]},
                 "runner": {"type": ["string", "null"]}}, ("job_id", "check_entrypoint"), JOB, "experiment.verify"),
        _export("experiment.execution", "read_artifact", lambda call, digest: {"encoding": "base64", "content": base64.b64encode(services.artifacts.read(digest)).decode()},
                {"digest": STRING}, ("digest",), OBJECT, "experiment.read"),
        _export("experiment.execution", "environment_info", lambda call, python_executable=None: backend.environment_info(python_executable=python_executable),
                {"python_executable": {"type": ["string", "null"]}}, output=OBJECT, permission="workspace.read"),
        _export("experiment.execution", "control", control, {"study": OBJECT, "execution": OBJECT}, ("study",),
                {"type": "array", "items": JOB}, "experiment.control"),
    ), task_handler=task, close_handler=close,
        resolve_handler=lambda call, ref: Result(data=asdict(backend.get(ref.id))))
