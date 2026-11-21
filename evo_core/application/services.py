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
    if factory.__module__ not in {"evo_core.modules.native", "evo_core.modules.ssh_remote"}:
        return options
    cap = factory.manifest.provides[0].name
    directories = {
        "notes.store": root,
        "literature.library": root / "literature",
        "experiment.execution": root / "experiments",
        "conversation.context": root / "context",
        "observability.trace": services.root / "tracking" if services is not None else root / "tracing",
    }
    common = dict(getattr(host, "provider_defaults", {}))
    defaults = {"data_dir": str(directories[cap])} if cap in directories else {}
    if cap == "observability.trace":
        defaults["mlflow_tracking_uri"] = common.get("mlflow_tracking_uri")
    if cap in {"experiment.execution", "process.execute", "diagnostic.run"}:
        for key in ("default_target", "targets", "max_archive_bytes"):
            if key in common:
                defaults[key] = common[key]
    return {**defaults, **options}


def prompt_sections(registry):
    """Native providers return data; they never see mutable runtime hook state."""
    sections = []
    if registry.is_native_capability("notes.store") and registry.supports("notes.store", "index"):
        import json
        index = registry.service("notes.store").index(limit=15)
        if index: sections.append("# Project memory index\n" + json.dumps(index, ensure_ascii=False))
    return sections
