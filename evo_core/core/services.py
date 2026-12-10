"""Strongly-typed application services (zero dynamic RPC or dict-bag indirection)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import shlex
import sys
import time
from typing import Any

from ..domain.models import (
    CheckResult,
    ExecResult,
    ExperimentRun,
    ExperimentSpec,
    JobLaunchSpec,
    LogTail,
    Note,
    Paper,
    SandboxPolicy,
)
from ..domain.ports import ExecutionBackend
from ..storage.store import ResearchStore
from .literature_fetch import (
    _extract_arxiv_id,
    _select_focused_excerpt_with_spans,
    extract_section_text,
    fetch_paper_content,
    format_equations,
    format_outline,
    format_tables,
)


class WorkspaceService:
    """Safe workspace file operations with optional Python AST syntax verification."""

    def __init__(self, workspace: Path, *, check_python_syntax: bool = True) -> None:
        self.workspace = workspace.resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.check_python_syntax = check_python_syntax

    def _resolve(self, rel_path: str) -> Path:
        p = (self.workspace / rel_path).resolve()
        if not p.is_relative_to(self.workspace):
            raise ValueError(f"Path escapes workspace: {rel_path}")
        return p

    def ls(self, path: str = ".") -> list[str]:
        target = self._resolve(path)
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")
        return sorted(
            (item.name + ("/" if item.is_dir() else ""))
            for item in target.iterdir()
            if item.name != "__pycache__"
        )

    def read_file(self, path: str, *, offset: int = 0, limit: int = 16_000) -> dict[str, Any]:
        target = self._resolve(path)
        text = target.read_text(encoding="utf-8", errors="replace")
        start = max(0, int(offset))
        end = min(len(text), start + max(1, int(limit)))
        return {
            "path": path,
            "text": text[start:end],
            "total_chars": len(text),
            "next_offset": end if end < len(text) else None,
        }

    def _validate_syntax(self, target: Path, content: str) -> None:
        if self.check_python_syntax and target.suffix == ".py":
            ast.parse(content, filename=str(target))

    def write_file(self, path: str, content: str) -> dict[str, Any]:
        target = self._resolve(path)
        self._validate_syntax(target, content)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"path": path, "bytes": len(content.encode("utf-8"))}

    def edit_file(self, path: str, target_text: str, replacement: str) -> dict[str, Any]:
        target = self._resolve(path)
        original = target.read_text(encoding="utf-8")
        if target_text not in original:
            raise ValueError(f"Target text not found in {path}")
        updated = original.replace(target_text, replacement, 1)
        self._validate_syntax(target, updated)
        target.write_text(updated, encoding="utf-8")
        return {"path": path, "bytes": len(updated.encode("utf-8"))}

    def search_text(self, query: str, *, path: str = ".", limit: int = 20) -> list[dict[str, Any]]:
        base = self._resolve(path)
        pattern = re.compile(query, re.IGNORECASE)
        hits: list[dict[str, Any]] = []
        files = [base] if base.is_file() else sorted(p for p in base.rglob("*") if p.is_file())
        for fp in files:
            if "__pycache__" in fp.parts or ".git" in fp.parts:
                continue
            try:
                lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for idx, line in enumerate(lines, start=1):
                if pattern.search(line):
                    hits.append({
                        "path": fp.relative_to(self.workspace).as_posix(),
                        "line": idx,
                        "text": line[:200],
                    })
                    if len(hits) >= limit:
                        return hits
        return hits


class NotebookService:
    """Living research working memory backed directly by ResearchStore."""

    def __init__(self, store: ResearchStore, study_id: str) -> None:
        self.store = store
        self.study_id = study_id

    def record(
        self,
        kind: str,
        text: str,
        *,
        note_id: str | None = None,
        status: str = "active",
        refs: tuple[str, ...] = (),
    ) -> Note:
        auto_refs = set(refs)
        for token in re.findall(r"\b(?:exp_\d+|paper-\d+|note-\d+)\b", text):
            auto_refs.add(token)
        return self.store.save_note(
            self.study_id,
            kind,
            text,
            note_id=note_id,
            status=status,
            refs=tuple(sorted(auto_refs)),
        )

    def list(self, *, kind: str = "") -> list[Note]:
        return self.store.list_notes(self.study_id, kind=kind)

    def render_markdown(self, *, max_chars: int = 4000) -> str:
        notes = self.list()
        if not notes:
            return ""
        lines = [f"- [{n.id} | {n.kind} | {n.status}] {n.text}" for n in notes[-25:]]
        return "\n".join(lines)[:max_chars]


class LiteratureService:
    """Paper discovery and full-text reading backed by ResearchStore artifacts."""

    def __init__(self, store: ResearchStore, study_id: str) -> None:
        self.store = store
        self.study_id = study_id

    def add(self, title: str, url: str, *, abstract: str = "", notes: str = "") -> Paper:
        return self.store.save_paper(self.study_id, title, url, abstract=abstract, notes=notes)

    def read(
        self,
        reference: str,
        *,
        offset: int = 0,
        limit: int = 12_000,
        focus_query: str = "",
        section: str = "",
        view: str = "content",
    ) -> dict[str, Any]:
        # Resolve paper-* ID or bare arXiv ID / URL
        paper: Paper | None = None
        if reference.startswith("paper-"):
            paper = self.store.get_paper(self.study_id, reference)
            url = paper.url
        else:
            aid = _extract_arxiv_id(reference)
            url = f"https://arxiv.org/abs/{aid}" if aid else reference

        if paper and paper.content_hash:
            text = self.store.get_artifact(paper.content_hash).decode("utf-8", errors="replace")
            title = paper.title
            depth = paper.reading_depth
        else:
            fetched = fetch_paper_content(url)
            text = fetched["text"]
            title = fetched.get("title") or (paper.title if paper else url)
            depth = fetched.get("reading_depth", "fulltext_read")
            sha = self.store.put_artifact(text)
            paper = self.store.save_paper(
                self.study_id, title, url, reading_depth=depth, content_hash=sha
            )

        if view == "outline":
            out_txt, next_off = format_outline(text, max_chars=limit), None
        elif view == "tables":
            out_txt, next_off = format_tables(text, offset=offset, cap=limit)
        elif view == "equations":
            out_txt, next_off = format_equations(text, offset=offset, cap=limit)
        elif section.strip():
            out_txt, _, next_off, _ = extract_section_text(text, section, offset=offset, cap=limit)
        elif focus_query.strip():
            out_txt, _, next_off, _ = _select_focused_excerpt_with_spans(text, focus_query, limit, offset=offset)
        else:
            start = max(0, int(offset))
            out_txt = text[start : start + limit]
            next_off = start + limit if start + limit < len(text) else None

        return {
            "paper_id": paper.id,
            "title": title,
            "url": url,
            "reading_depth": depth,
            "text": out_txt,
            "total_chars": len(text),
            "next_offset": next_off,
        }

    def list(self) -> list[Paper]:
        return self.store.list_papers(self.study_id)


class ExperimentService:
    """Submits, tracks, tails, and verifies formal experiments via the unified ExecutionBackend."""

    def __init__(
        self,
        store: ResearchStore,
        backend: ExecutionBackend,
        policy: SandboxPolicy,
        workspace: Path,
        study_id: str,
        *,
        max_experiments: int | None = None,
    ) -> None:
        self.store = store
        self.backend = backend
        self.policy = policy
        self.workspace = workspace.resolve()
        self.study_id = study_id
        self.max_experiments = max_experiments

    def exec_shell(self, cmd: str, *, timeout: float = 120.0) -> ExecResult:
        return self.backend.exec(cmd, policy=self.policy, timeout=timeout)

    def submit(self, spec: ExperimentSpec, *, wait: bool = True, poll_interval: float = 0.5) -> ExperimentRun:
        if self.max_experiments is not None:
            used = sum(1 for e in self.store.list_experiments(self.study_id) if e.status != "failed")
            if used >= self.max_experiments:
                raise RuntimeError(f"Experiment budget reached ({self.max_experiments}).")

        job_id = self.store.next_experiment_id(self.study_id)
        if spec.command:
            argv = shlex.split(spec.command)
        elif spec.entrypoint:
            argv = [self.policy.python_executable or sys.executable, spec.entrypoint]
        else:
            raise ValueError("ExperimentSpec requires either 'entrypoint' or 'command'.")

        launch = JobLaunchSpec(
            job_id=job_id,
            name=spec.name,
            command=argv,
            workspace_files=spec.files,
            policy=self.policy,
            metrics_path=spec.metrics_path,
        )
        run = ExperimentRun(id=job_id, study_id=self.study_id, spec=spec, status="running", created_at=time.time())
        self.store.save_experiment(run)
        self.backend.start_job(job_id, launch)
        self.store.append_event(self.study_id, "experiment.started", {"job_id": job_id, "name": spec.name})

        if wait:
            return self.wait(job_id, poll_interval=poll_interval)
        return run

    def refresh(self, job_id: str) -> ExperimentRun:
        run = self.store.get_experiment(job_id)
        if run.status in {"succeeded", "failed", "cancelled"}:
            return run
        st = self.backend.job_status(job_id)
        if st.state == "running":
            return run

        run.status = st.state
        run.exit_code = st.exit_code
        run.error = st.error
        run.finished_at = time.time()

        results_dir = self.workspace / "results" / job_id
        pulled = self.backend.pull_outputs(job_id, results_dir)
        for rel in pulled:
            fp = results_dir / rel
            if fp.is_file():
                run.artifacts[rel] = self.store.put_artifact(fp.read_bytes())

        metrics_rel = run.spec.metrics_path.removeprefix("outputs/")
        metrics_file = results_dir / metrics_rel
        if metrics_file.is_file():
            try:
                run.metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
            except Exception as exc:
                run.status = "failed"
                run.error = f"Invalid metrics JSON: {exc}"
        elif run.status == "succeeded":
            run.status = "failed"
            run.error = f"Missing metrics file: {run.spec.metrics_path}"

        self.store.save_experiment(run)
        if run.status == "succeeded" and run.spec.check_entrypoint:
            run = self.verify(job_id, run.spec.check_entrypoint)
        self.store.append_event(
            self.study_id,
            "experiment.finished",
            {"job_id": job_id, "status": run.status, "checks_passed": run.checks_passed},
        )
        return run

    def wait(self, job_id: str, *, timeout: float | None = None, poll_interval: float = 0.5) -> ExperimentRun:
        t0 = time.monotonic()
        while True:
            run = self.refresh(job_id)
            if run.status in {"succeeded", "failed", "cancelled"}:
                return run
            if timeout is not None and (time.monotonic() - t0) >= timeout:
                return run
            time.sleep(poll_interval)

    def tail(self, job_id: str, *, max_bytes: int = 4000) -> LogTail:
        return self.backend.tail_job(job_id, max_bytes=max_bytes)

    def verify(self, job_id: str, check_entrypoint: str) -> ExperimentRun:
        import subprocess as _sp

        run = self.store.get_experiment(job_id)
        results_dir = self.workspace / "results" / job_id
        check_path = (self.workspace / check_entrypoint).resolve()
        if not check_path.is_file():
            raise FileNotFoundError(f"Check script not found: {check_entrypoint}")

        if self.backend.name == "remote":
            proc = _sp.run(
                [sys.executable, str(check_path), str(results_dir)],
                cwd=str(self.workspace),
                capture_output=True,
                text=True,
                timeout=120,
            )
            rc, stderr = proc.returncode, proc.stderr or ""
        else:
            py = self.policy.python_executable or sys.executable
            res = self.backend.exec(
                f'"{py}" "{check_path}" "{results_dir}"',
                policy=self.policy,
                timeout=120.0,
            )
            rc, stderr = res.exit_code, res.stderr

        checks_file = results_dir / "checks.json"
        if checks_file.is_file():
            raw = json.loads(checks_file.read_text(encoding="utf-8"))
            items = raw.get("checks") if isinstance(raw, dict) else raw
            run.checks = [
                CheckResult(name=str(c["name"]), passed=bool(c["passed"]), detail=str(c.get("detail", "")))
                for c in (items or [])
            ]
            run.checks_passed = bool(run.checks) and all(c.passed for c in run.checks)
        else:
            run.checks = [CheckResult(name="exit_code", passed=(rc == 0), detail=stderr[:300])]
            run.checks_passed = rc == 0
        return self.store.save_experiment(run)

    def list(self) -> list[ExperimentRun]:
        return [self.refresh(e.id) for e in self.store.list_experiments(self.study_id)]
