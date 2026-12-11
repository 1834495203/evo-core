"""Stateless, constructor-injected application services returning strict domain DTOs (zero dicts)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

from pydantic import TypeAdapter

from ..config import (
    ExperimentPolicyConfig,
    LiteraturePolicyConfig,
    NotebookPolicyConfig,
    WorkspacePolicyConfig,
)
from ..domain.events import ExperimentFinishedAudit, ExperimentStartedAudit
from ..domain.models import (
    ArtifactEntry,
    CheckResult,
    CheckSuitePayload,
    DirectoryListing,
    ExecResult,
    ExperimentRun,
    ExperimentSpec,
    FileSlice,
    FileWriteReceipt,
    JobLaunchSpec,
    JobState,
    LogTail,
    MetricEntry,
    Note,
    NoteKind,
    NoteStatus,
    Paper,
    PaperReadSlice,
    PaperViewMode,
    SandboxPolicy,
    TextSearchHit,
    TextSearchResult,
)
from ..domain.ports import ExecutionBackend, PaperContentFetcherPort, ResearchRepository
from .literature_fetch import (
    extract_arxiv_id,
    extract_section_text,
    format_equations,
    format_outline,
    format_tables,
    select_focused_excerpt,
)

_CHECKS_TUPLE_ADAPTER = TypeAdapter(tuple[CheckResult, ...])
_AUTO_REF_PATTERN = re.compile(r"\b(?:exp_\d+|paper-\d+|note-\d+)\b")


def _parse_metrics_entries(raw_json: str) -> tuple[MetricEntry, ...]:
    """Parse metrics JSON text into immutable MetricEntry records without leaking dicts."""
    decoder = json.JSONDecoder(object_pairs_hook=list)
    parsed = decoder.decode(raw_json)
    if not isinstance(parsed, list):
        raise ValueError("metrics.json root must be a JSON object")
    entries: list[MetricEntry] = []
    for pair in parsed:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError("metrics.json root must be a JSON object")
        key, val = pair
        if isinstance(val, (bool, int, float, str)):
            entries.append(MetricEntry(name=str(key), value=val))
        else:
            entries.append(MetricEntry(name=str(key), value=json.dumps(val, ensure_ascii=False)))
    return tuple(entries)


def _parse_check_results(raw_json: str) -> tuple[CheckResult, ...]:
    stripped = raw_json.strip()
    if stripped.startswith("["):
        return _CHECKS_TUPLE_ADAPTER.validate_json(stripped)
    suite = CheckSuitePayload.model_validate_json(stripped)
    return suite.checks


class WorkspaceService:
    """Stateless workspace file service governed by WorkspacePolicyConfig."""

    def __init__(
        self,
        workspace: Path,
        *,
        policy: WorkspacePolicyConfig,
        check_python_syntax: bool = True,
    ) -> None:
        self.workspace = workspace.resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self._policy = policy
        self._check_python_syntax = check_python_syntax

    def _resolve(self, rel_path: str) -> Path:
        p = (self.workspace / rel_path).resolve()
        if not p.is_relative_to(self.workspace):
            raise ValueError(f"Path escapes workspace: {rel_path}")
        return p

    def ls(self, path: str = ".") -> DirectoryListing:
        target = self._resolve(path)
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")
        entries = tuple(
            sorted(
                (item.name + ("/" if item.is_dir() else ""))
                for item in target.iterdir()
                if item.name != "__pycache__"
            )
        )
        return DirectoryListing(path=path, entries=entries)

    def read_file(self, path: str, *, offset: int = 0, limit: int | None = None) -> FileSlice:
        eff_limit = self._policy.default_read_limit_chars if limit is None else limit
        target = self._resolve(path)
        text = target.read_text(encoding="utf-8", errors="replace")
        start = max(0, int(offset))
        end = min(len(text), start + max(1, int(eff_limit)))
        return FileSlice(
            path=path,
            text=text[start:end],
            total_chars=len(text),
            next_offset=end if end < len(text) else None,
        )

    def _validate_syntax(self, target: Path, content: str) -> None:
        if self._check_python_syntax and target.suffix == ".py":
            ast.parse(content, filename=str(target))

    def write_file(self, path: str, content: str) -> FileWriteReceipt:
        target = self._resolve(path)
        self._validate_syntax(target, content)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return FileWriteReceipt(path=path, bytes_written=len(content.encode("utf-8")))

    def edit_file(self, path: str, target_text: str, replacement: str) -> FileWriteReceipt:
        target = self._resolve(path)
        original = target.read_text(encoding="utf-8")
        if target_text not in original:
            raise ValueError(f"Target text not found in {path}")
        updated = original.replace(target_text, replacement, 1)
        self._validate_syntax(target, updated)
        target.write_text(updated, encoding="utf-8")
        return FileWriteReceipt(path=path, bytes_written=len(updated.encode("utf-8")))

    def search_text(self, query: str, *, path: str = ".", limit: int | None = None) -> TextSearchResult:
        eff_limit = self._policy.default_search_limit if limit is None else limit
        preview_cap = self._policy.search_line_preview_chars
        base = self._resolve(path)
        pattern = re.compile(query, re.IGNORECASE)
        hits: list[TextSearchHit] = []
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
                    hits.append(
                        TextSearchHit(
                            path=fp.relative_to(self.workspace).as_posix(),
                            line=idx,
                            text=line[:preview_cap],
                        )
                    )
                    if len(hits) >= eff_limit:
                        return TextSearchResult(query=query, hits=tuple(hits))
        return TextSearchResult(query=query, hits=tuple(hits))


class NotebookService:
    """Stateless research working-memory service backed by ResearchRepository."""

    def __init__(self, repository: ResearchRepository, *, policy: NotebookPolicyConfig) -> None:
        self._repository = repository
        self._policy = policy

    def record(
        self,
        study_id: str,
        kind: NoteKind,
        text: str,
        *,
        note_id: str | None = None,
        status: NoteStatus = NoteStatus.ACTIVE,
        refs: tuple[str, ...] = (),
    ) -> Note:
        auto_refs = set(refs)
        for token in _AUTO_REF_PATTERN.findall(text):
            auto_refs.add(token)
        return self._repository.save_note(
            study_id,
            kind,
            text,
            note_id=note_id,
            status=status,
            refs=tuple(sorted(auto_refs)),
        )

    def list_notes(self, study_id: str, *, kind: NoteKind | None = None) -> tuple[Note, ...]:
        return self._repository.list_notes(study_id, kind=kind)

    def render_markdown(self, study_id: str) -> str:
        notes = self.list_notes(study_id)
        if not notes:
            return ""
        recent = notes[-self._policy.max_pinned_notes :]
        lines = [f"- [{n.id} | {n.kind.value} | {n.status.value}] {n.text}" for n in recent]
        return "\n".join(lines)[: self._policy.max_rendered_chars]


class LiteratureService:
    """Stateless paper discovery and reading service backed by ResearchRepository & PaperContentFetcherPort."""

    def __init__(
        self,
        repository: ResearchRepository,
        fetcher: PaperContentFetcherPort,
        *,
        policy: LiteraturePolicyConfig,
        workspace: Path | None = None,
    ) -> None:
        self._repository = repository
        self._fetcher = fetcher
        self._policy = policy
        self._workspace = workspace.resolve() if workspace else None

    def add(self, study_id: str, title: str, url: str, *, abstract: str = "", notes: str = "") -> Paper:
        return self._repository.save_paper(study_id, title, url, abstract=abstract, notes=notes)

    def read(
        self,
        study_id: str,
        reference: str,
        *,
        offset: int = 0,
        limit: int | None = None,
        focus_query: str = "",
        section: str = "",
        view: PaperViewMode = PaperViewMode.CONTENT,
    ) -> PaperReadSlice:
        eff_limit = self._policy.default_read_limit_chars if limit is None else limit
        paper: Paper | None = None
        if reference.startswith("paper-"):
            paper = self._repository.get_paper(study_id, reference)
            url = paper.url
        else:
            aid = extract_arxiv_id(reference)
            url = f"https://arxiv.org/abs/{aid}" if aid else reference

        if paper is not None and paper.content_hash:
            text = self._repository.get_artifact(paper.content_hash).decode("utf-8", errors="replace")
            title = paper.title
            depth = paper.reading_depth
        else:
            fetched = self._fetcher.fetch(url, workspace=self._workspace)
            text = fetched.text
            title = fetched.title or (paper.title if paper else url)
            depth = fetched.reading_depth
            sha = self._repository.put_artifact(text)
            paper = self._repository.save_paper(
                study_id,
                title,
                fetched.url,
                reading_depth=depth,
                content_hash=sha,
            )
            url = fetched.url

        if view == PaperViewMode.OUTLINE:
            out_txt = format_outline(text, max_chars=min(eff_limit, self._policy.outline_max_chars))
            next_off: int | None = None
        elif view == PaperViewMode.TABLES:
            out_txt, next_off = format_tables(text, offset=offset, cap=eff_limit)
        elif view == PaperViewMode.EQUATIONS:
            out_txt, next_off = format_equations(text, offset=offset, cap=eff_limit)
        elif section.strip():
            sec_slice = extract_section_text(text, section, offset=offset, cap=eff_limit)
            out_txt, next_off = sec_slice.text, sec_slice.next_offset
        elif focus_query.strip():
            exc_slice = select_focused_excerpt(
                text,
                focus_query,
                eff_limit,
                offset=offset,
                policy=self._policy,
            )
            out_txt, next_off = exc_slice.text, exc_slice.next_offset
        else:
            start = max(0, int(offset))
            out_txt = text[start : start + eff_limit]
            next_off = start + eff_limit if start + eff_limit < len(text) else None

        return PaperReadSlice(
            paper_id=paper.id,
            title=title,
            url=url,
            reading_depth=depth,
            text=out_txt,
            total_chars=len(text),
            next_offset=next_off,
        )

    def list_papers(self, study_id: str) -> tuple[Paper, ...]:
        return self._repository.list_papers(study_id)


class ExperimentService:
    """Stateless formal experiment lifecycle service governed by ExperimentPolicyConfig."""

    def __init__(
        self,
        repository: ResearchRepository,
        backend: ExecutionBackend,
        sandbox_policy: SandboxPolicy,
        workspace: Path,
        *,
        policy: ExperimentPolicyConfig,
        max_experiments: int | None = None,
    ) -> None:
        self._repository = repository
        self._backend = backend
        self._sandbox_policy = sandbox_policy
        self._workspace = workspace.resolve()
        self._policy = policy
        self._max_experiments = max_experiments

    @property
    def backend_name(self) -> str:
        return self._backend.name

    def exec_shell(self, cmd: str, *, timeout: float | None = None) -> ExecResult:
        eff_timeout = self._policy.default_exec_timeout_seconds if timeout is None else timeout
        return self._backend.exec(cmd, policy=self._sandbox_policy, timeout=eff_timeout)

    def submit(self, study_id: str, spec: ExperimentSpec, *, wait: bool = True) -> ExperimentRun:
        if self._max_experiments is not None:
            used = sum(1 for e in self._repository.list_experiments(study_id) if e.status != JobState.FAILED)
            if used >= self._max_experiments:
                raise RuntimeError(f"Experiment budget reached ({self._max_experiments}).")

        job_id = self._repository.next_experiment_id(study_id)
        if spec.command:
            argv = tuple(shlex.split(spec.command))
        elif spec.entrypoint:
            argv = (self._sandbox_policy.python_executable or sys.executable, spec.entrypoint)
        else:
            raise ValueError("ExperimentSpec requires either 'entrypoint' or 'command'.")

        launch = JobLaunchSpec(
            job_id=job_id,
            name=spec.name,
            command=argv,
            workspace_files=spec.files,
            policy=self._sandbox_policy,
            metrics_path=spec.metrics_path,
        )
        run = ExperimentRun(
            id=job_id,
            study_id=study_id,
            spec=spec,
            status=JobState.RUNNING,
            created_at=time.time(),
        )
        self._repository.save_experiment(run)
        self._backend.start_job(job_id, launch)
        self._repository.append_event(study_id, ExperimentStartedAudit(job_id=job_id, name=spec.name))

        if wait:
            return self.wait(study_id, job_id)
        return run

    def refresh(self, study_id: str, job_id: str) -> ExperimentRun:
        run = self._repository.get_experiment(job_id)
        if run.status.is_terminal():
            return run
        st = self._backend.job_status(job_id)
        if st.state == JobState.RUNNING:
            return run

        results_dir = self._workspace / "results" / job_id
        pulled = self._backend.pull_outputs(job_id, results_dir)
        artifact_entries: list[ArtifactEntry] = list(run.artifacts)
        existing_paths = {item.relative_path for item in artifact_entries}
        for rel in pulled:
            fp = results_dir / rel
            if fp.is_file() and rel not in existing_paths:
                artifact_entries.append(ArtifactEntry(relative_path=rel, sha256=self._repository.put_artifact(fp.read_bytes())))

        final_status = st.state
        final_error = st.error
        parsed_metrics: tuple[MetricEntry, ...] = ()

        metrics_rel = run.spec.metrics_path.removeprefix("outputs/")
        metrics_file = results_dir / metrics_rel
        if metrics_file.is_file():
            try:
                parsed_metrics = _parse_metrics_entries(metrics_file.read_text(encoding="utf-8"))
            except Exception as exc:
                final_status = JobState.FAILED
                final_error = f"Invalid metrics JSON: {exc}"
        elif final_status == JobState.SUCCEEDED:
            final_status = JobState.FAILED
            final_error = f"Missing metrics file: {run.spec.metrics_path}"

        updated = run.model_copy(
            update={
                "status": final_status,
                "exit_code": st.exit_code,
                "error": final_error,
                "finished_at": time.time(),
                "artifacts": tuple(artifact_entries),
                "metrics": parsed_metrics,
            }
        )
        self._repository.save_experiment(updated)
        if updated.status == JobState.SUCCEEDED and updated.spec.check_entrypoint:
            updated = self.verify(study_id, job_id, updated.spec.check_entrypoint)
        self._repository.append_event(
            study_id,
            ExperimentFinishedAudit(
                job_id=job_id,
                status=updated.status,
                checks_passed=updated.checks_passed,
            ),
        )
        return updated

    def wait(self, study_id: str, job_id: str, *, timeout: float | None = None) -> ExperimentRun:
        t0 = time.monotonic()
        while True:
            run = self.refresh(study_id, job_id)
            if run.status.is_terminal():
                return run
            if timeout is not None and (time.monotonic() - t0) >= timeout:
                return run
            time.sleep(self._policy.poll_interval_seconds)

    def tail(self, job_id: str, *, max_bytes: int | None = None) -> LogTail:
        eff_bytes = self._policy.default_tail_max_bytes if max_bytes is None else max_bytes
        return self._backend.tail_job(job_id, max_bytes=eff_bytes)

    def verify(self, study_id: str, job_id: str, check_entrypoint: str) -> ExperimentRun:
        run = self._repository.get_experiment(job_id)
        results_dir = self._workspace / "results" / job_id
        check_path = (self._workspace / check_entrypoint).resolve()
        if not check_path.is_file():
            raise FileNotFoundError(f"Check script not found: {check_entrypoint}")

        verify_timeout = self._policy.verify_timeout_seconds
        if self._backend.name == "remote":
            proc = subprocess.run(
                [sys.executable, str(check_path), str(results_dir)],
                cwd=str(self._workspace),
                capture_output=True,
                text=True,
                timeout=verify_timeout,
            )
            rc, stderr = proc.returncode, proc.stderr or ""
        else:
            py = self._sandbox_policy.python_executable or sys.executable
            res = self._backend.exec(
                f'"{py}" "{check_path}" "{results_dir}"',
                policy=self._sandbox_policy,
                timeout=verify_timeout,
            )
            rc, stderr = res.exit_code, res.stderr

        checks_file = results_dir / "checks.json"
        if checks_file.is_file():
            checks = _parse_check_results(checks_file.read_text(encoding="utf-8"))
            checks_passed = bool(checks) and all(c.passed for c in checks)
        else:
            checks = (
                CheckResult(
                    name="exit_code",
                    passed=(rc == 0),
                    detail=stderr[: self._policy.verify_stderr_preview_chars],
                ),
            )
            checks_passed = rc == 0

        updated = run.model_copy(update={"checks": checks, "checks_passed": checks_passed})
        return self._repository.save_experiment(updated)

    def list_experiments(self, study_id: str) -> tuple[ExperimentRun, ...]:
        return tuple(self.refresh(study_id, e.id) for e in self._repository.list_experiments(study_id))
