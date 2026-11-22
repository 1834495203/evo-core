"""Compatibility boundary for the original local services, not kernel policy."""
import inspect
import json
import os
from pathlib import Path
import re
from dataclasses import asdict, is_dataclass

from ..runtime.contracts import Capability, Manifest, Export, Result

# Business interfaces live here. The loader/dispatcher never switch on module names.
PORTS = {
    "literature": ("literature.library", ("search", "add", "library", "read", "annotate")),
    "notebook": ("notes.store", ("put", "get", "search")),
    "experiments": ("experiment.execution", ("submit", "get", "worker", "worker_pool")),
    "context": ("conversation.context", ("load", "save")),
    "tracing": ("observability.trace", ("log_span", "log_job")),
}


def call_supported(fn, /, **kwargs):
    """Legacy signature adaptation, exactly one invocation even on failure."""
    try: signature = inspect.signature(fn)
    except (TypeError, ValueError): return fn(**kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()):
        return fn(**kwargs)
    return fn(**{key: value for key, value in kwargs.items() if key in signature.parameters})


def plain(value):
    return json.loads(json.dumps(asdict(value) if is_dataclass(value) else value,
                                default=lambda v: asdict(v) if is_dataclass(v) else str(v), allow_nan=False))


def local_manifest(name, factory):
    cap = PORTS.get(name, (f"extension.{name}", ()))[0]
    kinds = {"literature": ("paper",), "notebook": ("note",),
             "experiments": ("experiment",)}.get(name, ())
    return Manifest(f"local.{name}", provides=(Capability(cap),), reference_kinds=kinds,
                    task_operations=("get", "result") if name == "experiments" else ())


def local_task(instance, ref, operation):
    from ..runtime.contracts import Error
    job = plain(instance.get(ref.id))
    if operation == "get": return Result(data=job)
    if job["status"] in {"queued", "running"}: return Result(status="running", task=ref)
    if job["status"] == "failed":
        return Result(status="failed", data=job, error=Error("task_failed", (job.get("result") or {}).get("error", "Experiment failed")))
    return Result(data=job)


def local_reference(name, instance, ref):
    if name == "literature": return Result(data=instance.get(ref.id))
    if name == "notebook": return Result(data=instance.get(ref.id))
    if name == "experiments": return Result(data=plain(instance.get(ref.id)))
    return Result.failure("reference_unsupported", ref.kind)


def validate_legacy(name, instance):
    methods = PORTS.get(name, ("", ()))[1]
    missing = [method for method in methods if not callable(getattr(instance, method, None))]
    if missing:
        raise ValueError(f"Invalid module {name}; missing methods: {missing}")


def local_exports(name, instance):
    cap = PORTS.get(name, (f"extension.{name}", ()))[0]
    operations = {
        "literature": ("search", "add", "library", "read", "annotate"),
        "notebook": ("put", "get", "search", "index"),
        "experiments": ("get", "list_jobs"),
        "context": ("load", "save", "offload_tool_output"),
        "tracing": ("log_span", "log_job", "query"),
    }.get(name, ())
    for operation in operations:
        fn = getattr(instance, operation, None)
        if not callable(fn): continue
        parameters = inspect.signature(fn).parameters
        properties = {p: {} for p, v in parameters.items()
                      if v.kind not in {v.VAR_POSITIONAL, v.VAR_KEYWORD}}
        required = [p for p, v in parameters.items() if v.default is v.empty and p in properties]
        permission = {"literature": "literature.read", "notebook": "notes.read",
                      "experiments": "experiment.read", "context": "conversation.manage", "tracing": "trace.write"}[name]
        if operation in {"add", "annotate"}: permission = "literature.write"
        if operation == "put": permission = "notes.write"
        if name == "tracing" and operation == "query": permission = "trace.read"
        def handler(ctx, args, fn=fn):
            return Result(data=plain(fn(**dict(args))))
        yield Export(cap, operation, handler,
                     {"type": "object", "properties": properties, "required": required,
                      "additionalProperties": any(v.kind is v.VAR_KEYWORD for v in parameters.values())}, {}, (permission,))




def configure_host(host, config):
    from ..runtime.host import Policy
    strict = bool(config.strict_roles) if config.strict_roles is not None else False
    researcher = {"workspace.read", "workspace.write", "process.execute",
        "notes.read", "notes.write", "literature.read", "literature.write", "experiment.submit", "experiment.read",
        "experiment.verify", "diagnostic.run", "tasks.read", "tasks.cancel", "objects.read", "trace.read", "runtime.plan"}
    grants = {
        "host": {"*"},
        "researcher": researcher if strict else {"*"},
        "qa": {"workspace.read", "notes.read", "literature.read", "experiment.read", "tasks.read", "objects.read", "trace.read"},
    }
    grants.update(config.role_permissions)
    aliases = {"main": "researcher", "mcp": "researcher", "observer": "qa"}
    delegations = {"host": ["*"]}
    delegations.update(config.role_delegations)
    host.policy = Policy(grants, strict=strict, aliases=aliases, delegations=delegations)
    host.solo_researcher = True
    target_meta = {}
    target_passwords = {}
    for tname, tcfg in (getattr(config, "targets", {}) or {}).items():
        if hasattr(tcfg, "kind"):
            pwd = tcfg.password or (os.environ.get(tcfg.password_env) if tcfg.password_env else None)
            secret_key = f"EVO_TARGET_PASSWORD_{re.sub(r'[^A-Za-z0-9]+', '_', tname).upper()}" if pwd else ""
            if pwd:
                target_passwords[secret_key] = pwd
            target_meta[tname] = {
                "kind": tcfg.kind, "host": tcfg.host, "port": tcfg.port, "user": tcfg.user,
                "key_path": tcfg.key_path, "remote_root": tcfg.remote_root, "remote_python": tcfg.remote_python,
                "max_parallel_workers": tcfg.max_parallel_workers, "max_archive_bytes": tcfg.max_archive_bytes,
                "gpu_ids": list(tcfg.gpu_ids), "datasets": dict(tcfg.datasets),
                "allowed_paths": list(tcfg.allowed_paths), "env": dict(tcfg.env),
                "description": tcfg.description, "password_secret_key": secret_key,
            }
    host.provider_defaults = {"workspace": str(Path(config.workspace).resolve()),
        "science_python": config.science_python,
        "max_archive_bytes": getattr(config.plugins.harness, "max_archive_bytes", 40_000_000),
        "default_target": getattr(config, "default_target", "local"),
        "targets": target_meta,
        "mlflow_tracking_uri": config.plugins.harness.mlflow_tracking_uri,
        "model_settings": {"model": config.effective_aux_model(), "max_output_tokens": config.max_output_tokens,
            "request_timeout": config.request_timeout, "max_retries": config.max_retries,
            "thinking": config.thinking, "reasoning_effort": config.reasoning_effort}}
    original_secrets = host.secret_provider
    def sdk_secret(name):
        if name in target_passwords:
            return target_passwords[name]
        if name in {"OPENAI_API_KEY", "OPENAI_BASE_URL"}:
            key, base = config.resolved_api_credentials()
            return key if name == "OPENAI_API_KEY" else base
        return original_secrets(name)
    host.secret_provider = sdk_secret
    from ..application.execution import guard_execution
    host.capability_guard = lambda cap, op, args: guard_execution(host, cap, op, args)
    host.write_permissions = file_permissions


def file_permissions(arguments):
    name = str(arguments.get("file_path", "")).strip().lstrip("/").replace("\\", "/").lower()
    parts = [p for p in name.split("/") if p]
    if any(part in {".research_modules", ".runtime", ".evo_run"} for part in parts):
        return ("runtime.admin",)
    return ("workspace.write",)


def annotate_tool(tool, registry=None):
    """Legacy tool permissions are declared by the application adapter, not the kernel."""
    permissions = {
        "ls": "workspace.read", "read_file": "workspace.read", "write_file": "workspace.write", "edit_file": "workspace.write",
        "execute": "process.execute", "run_in_background": "process.execute", "stop_process": "process.execute",
        "check_process": "workspace.read", "list_processes": "workspace.read", "write_todos": "runtime.plan", "think": "runtime.plan",
        "find_papers": "literature.read", "list_papers": "literature.read", "read_library_paper": "literature.read",
        "add_paper": "literature.write", "annotate_paper": "literature.write",
        "admit_paper": "literature.write", "list_paper_searches": "literature.read", "read_paper_search": "literature.read",
        "write_long_term_note": "notes.write", "search_long_term_notes": "notes.read", "read_long_term_note": "notes.read",
        "record_research_note": "notes.write", "record_research_document": "notes.write", "query_research_records": "notes.read",
        "read_research_document": "notes.read", "set_research_focus": "runtime.plan", "get_research_status": "experiment.read",
        "submit_experiment": "experiment.submit", "poll_experiments": "experiment.read", "inspect_experiment": "experiment.read",
        "verify_experiment": "experiment.verify",
        "get_execution_environment": "workspace.read",
        "register_experiment_dataset": "workspace.write", "list_experiment_datasets": "workspace.read",
        "register_environment": "workspace.write", "list_environments": "workspace.read",
        "annotate_experiment": "notes.write", "list_modules": "workspace.read",
        "archive_research_report": "notes.write", "export_research_bundle": "notes.read",
    }
    if not tool.permissions and not tool.wire_result:
        tool.permissions = (permissions.get(tool.name, "extension.call"),)
    if tool.name in {"write_file", "edit_file"} and tool.owner == "host":
        tool.permission_resolver = file_permissions
        tool.permissions = ()
    references = {
        "add_paper": ("literature.library", "paper"), "annotate_paper": ("literature.library", "paper"),
        "admit_paper": ("literature.library", "paper"),
        "write_long_term_note": ("notes.store", "note"), "read_long_term_note": ("notes.store", "note"),
        "submit_experiment": ("experiment.execution", "experiment"),
    }
    if registry and not tool.wire_result and tool.name in references:
        cap, kind = references[tool.name]
        if registry.has_capability(cap):
            tool.owner = registry.provider(cap)
            tool.reference_kind = kind
    return tool


def bind_runtime_tools(registry, tools, invoke):
    """Local service operations use the same authorized path as agent tools.

    This is the application compatibility adapter. Native providers keep their own exports.
    Worker construction and authorization internals are deliberately not public RPC methods.
    """
    aliases = {
        "literature": {"search": "find_papers", "add": "add_paper", "library": "list_papers",
                       "read": "read_library_paper", "annotate": "annotate_paper", "history": "list_paper_searches",
                       "read_search": "read_paper_search", "admit": "admit_paper"},
        "notebook": {"put": "write_long_term_note", "get": "read_long_term_note", "search": "search_long_term_notes"},
        "experiments": {"submit": "submit_experiment", "verify": "verify_experiment",
                        "annotate": "annotate_experiment", "environment": "get_execution_environment"},
    }
    record = {"type": "object", "required": ["id", "kind", "text", "details"]}
    for slot, operations in aliases.items():
        if not registry.has_legacy(slot): continue
        capability = PORTS[slot][0]
        for operation, name in operations.items():
            tool = tools.get(name)
            if tool is None: continue
            def handler(ctx, args, name=name):
                return invoke(name, dict(args), ctx.identity.actor_id)
            output = {}
            if name in {"add_paper", "annotate_paper", "write_long_term_note", "read_long_term_note"}:
                output = record
            elif name in {"find_papers", "list_papers", "search_long_term_notes"}:
                output = {"type": "array", "items": {"type": "object"}}
            elif name == "read_library_paper":
                output = {"type": "object", "required": ["paper_id", "text"]}
            tool.output_schema = output
            export = Export(capability, operation, handler, tool.parameters, output, tool.permissions)
            export.validate()
            registry._exports[(capability, operation)] = (slot, export)


def ledger_refs(system, study_id, refs):
    """Translate project references only at the legacy ledger boundary."""
    records = system.queries.snapshot(study_id)["records"]
    translated = []
    for ref in refs:
        identifier = ref.get("id", "") if isinstance(ref, dict) else str(ref)
        if isinstance(ref, dict):
            candidates = [r for r in records
                if ((r["details"].get("module_ref") or {}).get("owner") == ref["owner"]
                    and (r["details"].get("module_ref") or {}).get("id") == identifier)
                or (r["details"].get("module_record_owner") == ref["owner"] and r["details"].get("module_record_id") == identifier)
                or (ref["owner"] == "local.notebook" and r["id"] == identifier)]
        else:
            candidates = [r for r in records if r["id"] == identifier
                          or r["details"].get("module_record_id") == identifier
                          or (r["details"].get("module_ref") or {}).get("id") == identifier]
        translated.append(candidates[-1]["id"] if candidates else identifier)
    return tuple(translated)
