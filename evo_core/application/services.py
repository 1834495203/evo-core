"""Application ports selected by capability, independently of YAML slot names."""


class NotesService:
    def __init__(self, registry):
        self.registry = registry
        self.provider = registry.service("notes.store")

    def __getattr__(self, name): return getattr(self.provider, name)

    def get(self, record_id): return self.provider.get(record_id=record_id)

    def search(self, query="", kind=""): return self.provider.search(query=query, kind=kind)

    def put(self, kind, text, *, record_id="", **details):
        metadata = {**dict(details.pop("details", {}) or {}), **details}
        if self.registry.is_native_capability("notes.store"):
            return self.provider.put(kind=kind, text=text, record_id=record_id, details=metadata)
        return self.provider.put(kind, text, record_id=record_id, **metadata)


def notes_service(registry):
    return NotesService(registry)


def native_options(factory, options, root, host, services):
    """First-party migration defaults; third-party factories receive only their options.

    Keep existing project library/context/coding paths while switching protocols.
    The registry itself does not need to interpret these application options.
    """
    if factory.__module__ != "evo_core.modules.native": return options
    cap = factory.manifest.provides[0].name
    directories = {"notes.store": root, "literature.library": root / "literature",
        "code.implementation": root / "coding", "experiment.execution": root / "experiments",
        "conversation.context": root / "context",
        "observability.trace": services.root / "tracking" if services is not None else root / "tracing"}
    common = dict(getattr(host, "provider_defaults", {}))
    defaults = {"data_dir": str(directories[cap])}
    if cap == "code.implementation":
        defaults.update({key: value for key, value in common.items()
                         if key in {"workspace", "science_python", "model_settings", "experiment_timeout_seconds"}})
        defaults.setdefault("workspace", str(root.parent))
        defaults["secret_names"] = ["OPENAI_API_KEY", "OPENAI_BASE_URL"]
    if cap == "observability.trace": defaults["mlflow_tracking_uri"] = common.get("mlflow_tracking_uri")
    return {**defaults, **options}


def prompt_sections(registry):
    """Native providers return data; they never see mutable runtime hook state."""
    sections = []
    if registry.is_native_capability("code.implementation"):
        sections.append(
            "# Coding workflow\n"
            "Workspaces are physically separated without file-extension limits: Researcher writes freely inside `researcher/` "
            "(and root deliverables) and may read `coder/` read-only; Coder writes freely inside its task directory under `coder/` "
            "and reads `researcher/` read-only.\n"
            "The Coder handles code implementation, repository inspection, environment setup, diagnostics, codebase Q&A, "
            "and mandatory code self-review, producing modified files or a conversational summary.\n"
            "Formal Harness experiments execute strictly from reviewed Coder submissions (`submit_experiment(code_submission=...)`), "
            "not ad-hoc Researcher scripts.\n"
            "Always assign concise human `name`s when creating coding tasks, code submissions, experiments, notes, or papers, "
            "and reference them by name instead of long IDs.\n"
            "Tasks submitted via `create_coding_task` + `implement_coding_task` run sequentially in a background FIFO queue "
            "(`wait=false` by default). Track Coder's step plan and live progress via `poll_coding_tasks` or `inspect_coding_workspace`, "
            "Read `read_coding_events(after_cursor=...)` for the chronological tool calls, actual execution results, errors, "
            "streamed terminal output and file growth; `read_coding_event(event_id, offset=...)` retrieves full event details. "
            "For supervision use `wait_for_coding_tasks(wake_on='progress', after_cursor=..., min_progress_seconds=30)` "
            "to wake on new evidence while batching routine activity. Drain pages using next_cursor; activity_cursor is the "
            "latest watermark, not proof you have read every event. 'any'/'all' only wake on completion. "
            "Before cancelling or restarting, inspect recent results and file sizes and preserve/reuse existing artifacts; "
            "a stale self-reported step or a long-running command alone does not establish a stall.\n"
            "Pass `base_experiment` (by experiment name) to `create_coding_task` to branch from an existing experiment's frozen code and context, "
            "and `inspect_experiment` to view any past experiment's frozen code, results, and logs. "
            "The researcher decides the research order and when to finish."
        )
        if registry.supports("code.implementation", "instructions"):
            text = registry.service("code.implementation").instructions()
            if text: sections.append(text)
    if registry.is_native_capability("notes.store") and registry.supports("notes.store", "index"):
        import json
        index = registry.service("notes.store").index(limit=15)
        if index: sections.append("# Project memory index\n" + json.dumps(index, ensure_ascii=False))
    return sections
