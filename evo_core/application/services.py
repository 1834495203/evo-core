"""Application service accessors."""

from __future__ import annotations


class NotesService:
    def __init__(self, registry):
        self.registry = registry
        self.provider = registry.service("notes.store")

    def __getattr__(self, name):
        return getattr(self.provider, name)

    def get(self, record_id):
        return self.provider.get(record_id=record_id)

    def search(self, query="", kind=""):
        return self.provider.search(query=query, kind=kind)

    def put(self, kind, text, *, record_id="", **details):
        metadata = {**dict(details.pop("details", {}) or {}), **details}
        return self.provider.put(kind, text, record_id=record_id, **metadata)


def notes_service(registry) -> NotesService:
    return NotesService(registry)
