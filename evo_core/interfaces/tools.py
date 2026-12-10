"""Clean LLM tool definitions wired directly to strongly-typed ResearchServices."""

from __future__ import annotations

from dataclasses import asdict
import json
from typing import Any

from ..core.services import (
    ExperimentService,
    LiteratureService,
    NotebookService,
    WorkspaceService,
)
from ..domain.models import ExperimentSpec, ToolDef
from ..storage.store import ResearchStore


def _json_tool(name: str, description: str, properties: dict[str, Any], required: list[str], fn: Any) -> ToolDef:
    def _wrapped(**kwargs: Any) -> str:
        result = fn(**kwargs)
        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False, default=str)

    return ToolDef(
        name=name,
        description=description,
        parameters={"type": "object", "properties": properties, "required": required},
        handler=_wrapped,
    )


def build_tools(
    *,
    store: ResearchStore,
    workspace: WorkspaceService,
    experiments: ExperimentService,
    notebook: NotebookService,
    literature: LiteratureService,
    max_output_chars: int = 48_000,
) -> dict[str, ToolDef]:
    s = {"type": "string"}
    i = {"type": "integer"}
    b = {"type": "boolean"}
    sa = {"type": "array", "items": s}

    def _run_experiment(
        name: str,
        purpose: str,
        comparison: str,
        metrics: list[str],
        entrypoint: str = "",
        command: str = "",
        files: list[str] | None = None,
        check_entrypoint: str = "",
        metrics_path: str = "outputs/metrics.json",
        parent_id: str | None = None,
        wait: bool = True,
    ) -> dict[str, Any]:
        spec = ExperimentSpec(
            name=name,
            purpose=purpose,
            comparison=comparison,
            metrics=tuple(metrics),
            entrypoint=entrypoint,
            command=command,
            files=tuple(files or ()),
            check_entrypoint=check_entrypoint,
            metrics_path=metrics_path,
            parent_id=parent_id,
            backend=experiments.backend.name,
        )
        run = experiments.submit(spec, wait=wait)
        return asdict(run)

    def _execute(command: str, purpose: str = "debug", timeout: int = 120) -> dict[str, Any]:
        res = experiments.exec_shell(command, timeout=float(timeout))
        out = res.stdout[:max_output_chars]
        err = res.stderr[: max_output_chars // 2]
        return {
            "purpose": purpose,
            "exit_code": res.exit_code,
            "timed_out": res.timed_out,
            "elapsed_seconds": res.elapsed_seconds,
            "stdout": out,
            "stderr": err,
        }

    def _read_evidence(reference: str, offset: int = 0, max_chars: int = 12_000) -> dict[str, Any]:
        if reference.startswith("artifact:"):
            raw = store.get_artifact(reference).decode("utf-8", errors="replace")
            start = max(0, int(offset))
            end = min(len(raw), start + max(1, int(max_chars)))
            return {"reference": reference, "text": raw[start:end], "total_chars": len(raw), "next_offset": end if end < len(raw) else None}
        if reference.startswith("exp_"):
            run = experiments.refresh(reference)
            payload = asdict(run)
            if run.status == "running":
                tail = experiments.tail(reference)
                payload["stdout_tail"] = tail.stdout_tail
                payload["stderr_tail"] = tail.stderr_tail
            return payload
        if reference.startswith("workspace:"):
            return workspace.read_file(reference.removeprefix("workspace:"), offset=offset, limit=max_chars)
        return workspace.read_file(reference, offset=offset, limit=max_chars)

    def _wait_for_evidence(job_id: str, timeout: int = 180) -> dict[str, Any]:
        run = experiments.wait(job_id, timeout=float(timeout))
        payload = asdict(run)
        if run.status == "running":
            tail = experiments.tail(job_id)
            payload["stdout_tail"] = tail.stdout_tail
            payload["stderr_tail"] = tail.stderr_tail
        return payload

    def _notebook(
        kind: str,
        text: str,
        note_id: str | None = None,
        status: str = "active",
        refs: list[str] | None = None,
    ) -> dict[str, Any]:
        note = notebook.record(kind, text, note_id=note_id, status=status, refs=tuple(refs or ()))
        return asdict(note)

    tools_list = [
        _json_tool("ls", "List files in a workspace directory.", {"path": s}, [], workspace.ls),
        _json_tool("read_file", "Read a workspace text file.", {"path": s, "offset": i, "limit": i}, ["path"], workspace.read_file),
        _json_tool("write_file", "Write a workspace file (checks Python syntax).", {"path": s, "content": s}, ["path", "content"], workspace.write_file),
        _json_tool("edit_file", "Replace target_text with replacement in a file.", {"path": s, "target_text": s, "replacement": s}, ["path", "target_text", "replacement"], workspace.edit_file),
        _json_tool("search_text", "Search text across workspace files.", {"query": s, "path": s, "limit": i}, ["query"], workspace.search_text),
        _json_tool("execute", "Run a quick shell command inside the sandbox.", {"command": s, "purpose": s, "timeout": i}, ["command"], _execute),
        _json_tool(
            "run_experiment",
            "Submit a formal reproducible experiment in an isolated frozen directory.",
            {
                "name": s,
                "purpose": s,
                "comparison": s,
                "metrics": sa,
                "entrypoint": s,
                "command": s,
                "files": sa,
                "check_entrypoint": s,
                "metrics_path": s,
                "parent_id": s,
                "wait": b,
            },
            ["name", "purpose", "comparison", "metrics"],
            _run_experiment,
        ),
        _json_tool("wait_for_evidence", "Wait for an async experiment to finish or return its live log tail.", {"job_id": s, "timeout": i}, ["job_id"], _wait_for_evidence),
        _json_tool("verify_experiment", "Run an independent verification script on a completed experiment.", {"job_id": s, "check_entrypoint": s}, ["job_id", "check_entrypoint"], lambda job_id, check_entrypoint: asdict(experiments.verify(job_id, check_entrypoint))),
        _json_tool("read_evidence", "Read an archived artifact, experiment record/tail, or workspace file.", {"reference": s, "offset": i, "max_chars": i}, ["reference"], _read_evidence),
        _json_tool("notebook", "Record or revise a living research note (goal/hypothesis/experiment/literature).", {"kind": s, "text": s, "note_id": s, "status": s, "refs": sa}, ["kind", "text"], _notebook),
        _json_tool("read_paper", "Fetch and read a paper (arXiv ID, URL, or paper-N) with optional focus/view.", {"reference": s, "offset": i, "limit": i, "focus_query": s, "section": s, "view": s}, ["reference"], literature.read),
    ]
    return {t.name: t for t in tools_list}
