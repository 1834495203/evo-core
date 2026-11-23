"""Tool adapters only. No agent loop or scientific workflow lives here."""
from dataclasses import asdict
import json

from ..protocol import ToolDef
from ..system.domain import ExperimentSpec


def _call_supported(fn, /, **kwargs):
    from .adapters import call_supported
    return call_supported(fn, **kwargs)


def module_tools(ctx):
    registry = ctx.module_registry or (ctx.research_system.modules if ctx.research_system else None)
    if registry is None:
        return []
    tools = []
    from ..application.projections import project_record, project_source
    from .documents import install_document_capture
    install_document_capture(ctx, registry)

    def expose(name, description, handler, properties=None, required=()):
        def call(**kwargs):
            return json.dumps(handler(**kwargs), ensure_ascii=False, default=str)
        tools.append(ToolDef(name, description, {"type": "object", "properties": properties or {},
                                                "required": list(required)}, call))

    string = {"type": "string"}
    strings = {"type": "array", "items": string}
    refs_schema = {"type": "array", "items": {"anyOf": [string, {"type": "object", "properties": {
        "kind": string, "owner": string, "id": string, "version": {"type": ["string", "null"]}},
        "required": ["kind", "owner", "id"], "additionalProperties": False}]}}
    expose("list_modules", "Inspect enabled modules and their replaceable implementations.", registry.describe)

    if registry.has_capability("literature.library"):
        lib = registry.service("literature.library")
        def find_papers(query, limit=5):
            candidates = lib.search(query=query, limit=limit)
            if ctx.research_system is not None and ctx.study_id:
                content_hash = ctx.research_system.artifacts.put(json.dumps(candidates, ensure_ascii=False).encode())
                project_record(ctx, "search", query,
                    details={"candidate_count": len(candidates), "search_id": candidates[0].get("search_id", "") if candidates else "",
                             "content_hash": content_hash, "content_type": "application/json", "admitted": False})
            return candidates
        expose("find_papers", "Search candidates and save search history; admission to the paper library remains your choice.", find_papers,
               {"query": string, "limit": {"type": "integer"}}, ["query"])
        if hasattr(lib, "search_history"):
            expose("list_paper_searches", "Retrieve saved searches without admitting their candidates.", lib.search_history,
                   {"query": string, "limit": {"type": "integer"}})
            expose("read_paper_search", "Read the candidates and original metadata from a saved search.", lib.read_search,
                   {"search_id": string}, ["search_id"])

        def add_paper(title, abstract, notes, url, authors="", year="", venue="", arxiv_id="", doi="", tags=None, candidate_id="", name=""):
            meta = {
                k: v for k, v in {
                    "authors": authors, "year": year, "venue": venue,
                    "arxiv_id": arxiv_id, "doi": doi, "tags": tags, "candidate_id": candidate_id, "name": name,
                }.items() if v
            }
            existing = None
            if not (notes or tags or name):
                matches = _call_supported(lib.library, query=url, limit=8)
                existing = next((p for p in matches if p.get("details", {}).get("url") == url), None)
            if existing:
                rec = lib.get(paper_id=existing["id"])
                title = rec["text"]
                abstract = rec["details"].get("abstract") or abstract
            else:
                rec = _call_supported(lib.add, title=title, abstract=abstract, notes=notes, url=url, **meta)
            if ctx.research_system is not None and ctx.study_id:
                try:
                    excerpt = f"{abstract}\n\nNotes: {notes}".strip() or title
                    if str(url).startswith(("http://", "https://")):
                        project_source(ctx,
                            title, url, excerpt[:600], "admitted_card", reading_depth="abstract_only",
                            module_ref={"owner": registry.provider("literature.library"), "kind": "paper", "id": rec["id"]}
                        )
                    else:
                        study = ctx.research_system.store.get(ctx.study_id)
                        project_record(ctx,
                            "source", title,
                            details={"url": url, "excerpt": excerpt[:600], "locator": "admitted_card",
                                     "reading_depth": "abstract_only", "plan_version": study.plan_version},
                        )
                except Exception as exc:
                    ctx.emit_event("projection_warning", source="literature", record_id=rec["id"], error=str(exc))
            return rec

        if hasattr(lib, "candidate"):
            def admit_paper(candidate_id, notes, tags=None, name=""):
                candidate = lib.candidate(candidate_id=candidate_id)
                return add_paper(candidate["title"], candidate.get("abstract") or "", notes, candidate["url"],
                    authors=str(candidate.get("authors") or ""), venue=str(candidate.get("venue") or ""),
                    year=str(candidate.get("year") or str(candidate.get("published") or "")[:4]),
                    arxiv_id=str(candidate.get("arxiv_id") or ""), doi=candidate.get("doi") or "", tags=tags, candidate_id=candidate_id, name=name)
            expose("admit_paper", "Explicitly admit one saved search candidate with a short name and your notes; preserves its original metadata.",
                   admit_paper, {"candidate_id": string, "notes": string, "name": string, "tags": strings}, ["candidate_id", "notes"])

        expose("add_paper", "Explicitly admit a paper to the project library with a short name, abstract, metadata and your notes.", add_paper,
               {"title": string, "abstract": string, "notes": string, "url": string, "name": string,
                "authors": string, "year": string, "venue": string, "arxiv_id": string,
                "doi": string, "tags": strings}, ["title", "abstract", "notes", "url"])

        def list_papers(query="", tag="", limit=50):
            return _call_supported(lib.library, query=query, tag=tag, limit=limit)

        expose("list_papers", "Search admitted paper cards (title, abstract, notes), without full-text payloads.", list_papers,
               {"query": string, "tag": string, "limit": {"type": "integer"}})

        def read_library_paper(paper_id, offset=0, limit=16000, focus_query="", section="", view="content"):
            out = _call_supported(
                lib.read,
                paper_id=paper_id,
                offset=offset,
                limit=limit,
                focus_query=focus_query,
                section=section,
                view=view,
            )
            if ctx.research_system is not None and ctx.study_id:
                try:
                    card = lib.get(paper_id=paper_id) if hasattr(lib, "get") else {}
                    details = card.get("details") or {}
                    url = str(details.get("url") or "")
                    title = str(card.get("text") or paper_id)
                    text = str(out.get("text") or "")
                    reading_depth = str(out.get("reading_depth") or details.get("reading_depth") or "unknown")
                    out = {**out, "reading_depth": reading_depth, "title": title, "url": url}
                    if url.startswith(("http://", "https://")) and text:
                        module_ref = {"owner": registry.provider("literature.library"), "kind": "paper",
                                      "id": card.get("id") or out.get("paper_id") or paper_id}
                        read_span = None
                        spans = out.get("read_spans")
                        if view in {"outline", "tables", "equations"}:
                            read_span = {"view": view, "offset": max(0, int(offset or 0)), "excerpt_chars": len(text)}
                        elif isinstance(spans, list) and spans:
                            read_span = {"spans": spans, "excerpt_chars": len(text)}
                            if focus_query.strip():
                                read_span["focus_query"] = focus_query.strip()
                            if section.strip():
                                read_span["section"] = section.strip()
                        elif focus_query.strip():
                            read_span = {"focus_query": focus_query.strip(), "offset": max(0, int(offset or 0)), "excerpt_chars": len(text)}
                        else:
                            start = max(0, int(offset or 0))
                            read_span = {"start": start, "end": start + len(text)}
                        if read_span is not None and isinstance(out.get("total_chars"), int):
                            read_span["total_chars"] = out["total_chars"]
                        locator = str(out.get("locator") or "fulltext")
                        if read_span is not None and "start" in read_span:
                            locator += f" | chars {read_span['start']}–{read_span['end']}"
                        _, focused, excerpt = text.partition("## Focused Excerpts")
                        preview = excerpt.strip() if focused and excerpt.strip() else text
                        warning = project_source(
                            ctx, title, url, preview[:600], locator, reading_depth=reading_depth, content=text,
                            module_ref=module_ref, read_span=read_span,
                        )
                        out["locator"] = locator
                        if not warning:
                            from ..system.domain import digest
                            content_hash = digest(text.encode("utf-8"))
                            snapshot = ctx.research_system.queries.snapshot(ctx.study_id)
                            for rec in reversed(snapshot["records"]):
                                meta = rec["details"]
                                if (rec["kind"] == "source" and meta.get("module_ref") == module_ref
                                        and meta.get("read_span") == read_span and meta.get("content_hash") == content_hash):
                                    out["source_id"] = rec["id"]
                                    break
                except Exception as exc:
                    ctx.emit_event("projection_warning", source="literature_read", paper_id=paper_id, error=str(exc))
            return out

        expose("read_library_paper", "Fetch/cache full text by paper name, title, or short ID; paginate or focus by query.", read_library_paper,
               {"paper_id": string, "offset": {"type": "integer"}, "limit": {"type": "integer"}, "focus_query": string, "section": string, "view": string}, ["paper_id"])

        def annotate_paper(paper_id, notes, tags=None):
            kwargs = {"paper_id": paper_id, "notes": notes}
            if tags is not None:
                kwargs["tags"] = tags
            return _call_supported(lib.annotate, **kwargs)

        expose("annotate_paper", "Update your paper notes/tags by paper name or short ID without fetching full text.", annotate_paper,
               {"paper_id": string, "notes": string, "tags": strings}, ["paper_id", "notes"])

    if registry.has_capability("notes.store"):
        from ..application.services import notes_service
        notes = notes_service(registry)

        def write_note(kind, text, record_id="", refs=None, summary="", memory_type="semantic", scope="project", details=None, name=""):
            ref_list = list(refs or [])
            if ctx.research_system is not None and ctx.study_id:
                ref_list = [ctx.research_system.store.resolve_experiment_refs(ctx.study_id, [ref])[0]
                            if isinstance(ref, str) else ref for ref in ref_list]
            put_kwargs = {**dict(details or {}), "kind": kind, "text": text, "record_id": record_id, "refs": ref_list}
            if name:
                put_kwargs["name"] = name
            if ctx.study_id:
                put_kwargs["study_id"] = ctx.study_id
            if summary:
                put_kwargs["summary"] = summary
            if memory_type:
                put_kwargs["memory_type"] = memory_type
            if scope:
                put_kwargs["scope"] = scope
            rec = _call_supported(notes.put, **put_kwargs)
            if ctx.research_system is not None and ctx.study_id and kind in {
                "question", "reproduction", "observation", "hypothesis", "method",
                "decision", "limitation", "summary", "review", "protocol", "document",
            }:
                try:
                    extra = {**dict(details or {}), "module_record_id": rec["id"], "module_record_owner": registry.provider("notes.store")}
                    if kind == "decision":
                        extra["choice"] = "continue"
                        extra["next_action"] = summary or text[:120]
                    from .adapters import ledger_refs
                    warning = project_record(ctx, kind, text, ledger_refs(ctx.research_system, ctx.study_id, ref_list), extra)
                    if warning: rec["projection_warning"] = warning
                except Exception as exc:
                    rec["projection_warning"] = str(exc)
                    if getattr(ctx, "emit_event", None):
                        ctx.emit_event("projection_warning", source="notes", record_id=rec["id"], error=str(exc))
            return rec

        expose("write_long_term_note", "Persist arbitrary tasks, goals, ideas, questions or experiment notes across runs; pass a short name to reference it later.", write_note,
               {"kind": string, "text": string, "name": string, "record_id": string, "refs": refs_schema,
                "summary": string, "memory_type": string, "scope": string, "details": {"type": "object"}}, ["kind", "text"])
        expose("search_long_term_notes", "Retrieve project memory across runs, optionally filtered by kind.", notes.search,
               {"query": string, "kind": string})
        expose("read_long_term_note", "Read the full content and revision details of a long-term note by name or short ID.", notes.get,
               {"record_id": string}, ["record_id"])

    if registry.has_capability("experiment.execution"):
        exps = (ctx.research_system.harness if ctx.research_system is not None
                else registry.service("experiment.execution"))
        if hasattr(exps, "environment_info"):
            def get_execution_environment():
                from ..plugins.harness import _resolve_science_python
                return exps.environment_info(python_executable=_resolve_science_python(ctx))
            expose("get_execution_environment", "Inspect the configured local experiment Python interpreter and pre-installed packages.", get_execution_environment)
        if registry.has_capability("notes.store"):
            def annotate_experiment(job_id, note, kind="observation"):
                job = exps.resolve(job_id, study_id=ctx.study_id)
                return write_note(kind, note, refs=[job.id])

            expose("annotate_experiment", "Write an experiment description, finding, limitation, or flaw/exclusion note directly onto an experiment record.", annotate_experiment,
                   {"job_id": {"type": "string", "description": "Experiment name or ID in the current study."}, "note": string, "kind": string}, ["job_id", "note"])

    from ..application.contracts import TOOL_CAPABILITIES
    tools.extend(registry.native_tools(reserved=TOOL_CAPABILITIES))
    from ..runtime.contracts import TaskRef
    for tool_name, operation in (("get_module_task", "get"), ("get_module_result", "result"), ("cancel_module_task", "cancel")):
        def task_call(owner, task_id, operation=operation):
            return registry.task(TaskRef(owner, task_id), operation)
        tools.append(ToolDef(tool_name, "Query or cancel a task owned by a module; unsupported operations return an explicit error.",
                             {"type": "object", "properties": {"owner": string, "task_id": string},
                              "required": ["owner", "task_id"], "additionalProperties": False}, task_call,
                             permissions=("tasks.cancel" if operation == "cancel" else "tasks.read",), wire_result=True))
    from ..runtime.contracts import ObjectRef
    def resolve_ref(owner, kind, object_id):
        return registry.resolve(ObjectRef(kind, owner, object_id))
    tools.append(ToolDef("resolve_module_ref", "Resolve an owner-qualified object reference without knowing its backend.",
                         {"type": "object", "properties": {"owner": string, "kind": string, "object_id": string},
                          "required": ["owner", "kind", "object_id"], "additionalProperties": False}, resolve_ref,
                         permissions=("objects.read",), wire_result=True))
    def query_trace(after=0, limit=50, actor="", run_id=""):
        return registry.invoke("observability.trace", "query", {"after": after, "limit": limit, "actor": actor, "run_id": run_id})
    tools.append(ToolDef("query_runtime_trace", "Read model/tool trace events with parent IDs and input/output references.",
        {"type": "object", "properties": {"after": {"type": "integer", "minimum": 0}, "limit": {"type": "integer", "minimum": 1, "maximum": 500},
                                         "actor": string, "run_id": string}, "additionalProperties": False},
        query_trace, permissions=("trace.read",), wire_result=True))

    for item in registry.describe():
        if registry.is_native(item["name"]):
            continue
        module = registry.get(item["name"])
        contribute = getattr(module, "tools", None)
        if contribute:
            tools.extend(contribute(ctx))
    names = [t.name for t in tools]
    if len(names) != len(set(names)):
        raise ValueError("Modules contributed duplicate tool names")
    return tools
