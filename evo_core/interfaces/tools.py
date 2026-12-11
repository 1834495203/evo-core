"""Constructor-injected ResearchToolFactory binding stateless services into LangChain StructuredTools."""

from __future__ import annotations

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from ..config import ExperimentPolicyConfig, LiteraturePolicyConfig, WorkspacePolicyConfig
from ..core.services import (
    ExperimentService,
    LiteratureService,
    NotebookService,
    WorkspaceService,
)
from ..domain.models import (
    ArtifactSlice,
    ExperimentEvidenceView,
    ExperimentSpec,
    JobState,
    NoteKind,
    NoteStatus,
    PaperViewMode,
    ShellExecReceipt,
)
from ..domain.ports import ResearchRepository


# ---- Strongly-Typed Pydantic Tool Input Schemas ----


class LsInput(BaseModel):
    path: str = Field(default=".", description="Relative directory path inside the workspace.")


class ReadFileInput(BaseModel):
    path: str = Field(description="Relative file path inside the workspace.")
    offset: int = Field(default=0, ge=0, description="Character offset to start reading from.")
    limit: int | None = Field(default=None, ge=1, description="Optional maximum characters to return.")


class WriteFileInput(BaseModel):
    path: str = Field(description="Relative file path inside the workspace.")
    content: str = Field(description="Full UTF-8 text content to write.")


class EditFileInput(BaseModel):
    path: str = Field(description="Relative file path inside the workspace.")
    target_text: str = Field(description="Exact text snippet to replace.")
    replacement: str = Field(description="Replacement text.")


class SearchTextInput(BaseModel):
    query: str = Field(description="Regular expression or text query to search for.")
    path: str = Field(default=".", description="Relative directory or file path to search within.")
    limit: int | None = Field(default=None, ge=1, description="Optional maximum matching lines to return.")


class ExecuteInput(BaseModel):
    command: str = Field(description="Shell command to execute inside the sandbox.")
    purpose: str = Field(default="debug", description="Purpose tag (environment/setup/test/debug/analysis).")
    timeout: int | None = Field(default=None, ge=1, description="Optional execution timeout in seconds.")


class RunExperimentInput(BaseModel):
    name: str = Field(description="Short descriptive experiment name.")
    purpose: str = Field(description="Scientific question or hypothesis tested by this run.")
    comparison: str = Field(description="Baseline or variant being compared against.")
    metrics: list[str] = Field(description="Planned metric names expected in metrics.json.")
    entrypoint: str = Field(default="", description="Relative Python entrypoint script path.")
    command: str = Field(default="", description="Optional custom command overriding entrypoint.")
    files: list[str] | None = Field(default=None, description="Workspace files/dirs to freeze for this run.")
    check_entrypoint: str = Field(default="", description="Optional independent verification script path.")
    metrics_path: str = Field(default="outputs/metrics.json", description="Relative path where metrics JSON is written.")
    parent_id: str | None = Field(default=None, description="Optional parent experiment ID for lineage.")
    wait: bool = Field(default=True, description="Whether to block until completion (false for async).")


class WaitForEvidenceInput(BaseModel):
    job_id: str = Field(description="Experiment ID (e.g. exp_1).")
    timeout: int | None = Field(default=None, ge=1, description="Optional maximum seconds to wait.")


class VerifyExperimentInput(BaseModel):
    job_id: str = Field(description="Completed experiment ID (e.g. exp_1).")
    check_entrypoint: str = Field(description="Relative path to the verification script.")


class ReadEvidenceInput(BaseModel):
    reference: str = Field(description="Evidence reference: artifact:<sha>, exp_<id>, workspace:<path>, or relative path.")
    offset: int = Field(default=0, ge=0, description="Character offset for paginated reading.")
    max_chars: int | None = Field(default=None, ge=1, description="Optional maximum characters to return.")


class NotebookInput(BaseModel):
    kind: NoteKind = Field(description="Note category.")
    text: str = Field(description="Concise, evidence-grounded note content.")
    note_id: str | None = Field(default=None, description="Existing note ID to revise in place.")
    status: NoteStatus = Field(default=NoteStatus.ACTIVE, description="Note status.")
    refs: list[str] | None = Field(default=None, description="Explicit evidence IDs referenced by this note.")


class ReadPaperInput(BaseModel):
    reference: str = Field(description="arXiv ID, URL, or paper-N identifier.")
    offset: int = Field(default=0, ge=0, description="Pagination offset.")
    limit: int | None = Field(default=None, ge=1, description="Optional maximum characters to return.")
    focus_query: str = Field(default="", description="Optional focused query to extract relevant passages.")
    section: str = Field(default="", description="Optional section title filter.")
    view: PaperViewMode = Field(default=PaperViewMode.CONTENT, description="View mode.")


class ResearchToolFactory:
    """Stateless factory creating study-scoped LangChain StructuredTools from injected services."""

    def __init__(
        self,
        *,
        repository: ResearchRepository,
        workspace_service: WorkspaceService,
        experiment_service: ExperimentService,
        notebook_service: NotebookService,
        literature_service: LiteratureService,
        workspace_policy: WorkspacePolicyConfig,
        experiment_policy: ExperimentPolicyConfig,
        literature_policy: LiteraturePolicyConfig,
        max_output_chars: int,
    ) -> None:
        self._repository = repository
        self._workspace = workspace_service
        self._experiments = experiment_service
        self._notebook = notebook_service
        self._literature = literature_service
        self._workspace_policy = workspace_policy
        self._experiment_policy = experiment_policy
        self._literature_policy = literature_policy
        self._max_output_chars = max_output_chars

    def create_tools(self, study_id: str) -> tuple[StructuredTool, ...]:
        def _ls(path: str = ".") -> str:
            return self._workspace.ls(path).model_dump_json()

        def _read_file(path: str, offset: int = 0, limit: int | None = None) -> str:
            return self._workspace.read_file(path, offset=offset, limit=limit).model_dump_json()

        def _write_file(path: str, content: str) -> str:
            return self._workspace.write_file(path, content).model_dump_json()

        def _edit_file(path: str, target_text: str, replacement: str) -> str:
            return self._workspace.edit_file(path, target_text, replacement).model_dump_json()

        def _search_text(query: str, path: str = ".", limit: int | None = None) -> str:
            return self._workspace.search_text(query, path=path, limit=limit).model_dump_json()

        def _execute(command: str, purpose: str = "debug", timeout: int | None = None) -> str:
            eff_timeout = (
                self._experiment_policy.default_exec_timeout_seconds
                if timeout is None
                else float(timeout)
            )
            res = self._experiments.exec_shell(command, timeout=eff_timeout)
            stderr_cap = self._max_output_chars // self._experiment_policy.stderr_truncation_divisor
            receipt = ShellExecReceipt(
                purpose=purpose,
                exit_code=res.exit_code,
                timed_out=res.timed_out,
                elapsed_seconds=res.elapsed_seconds,
                stdout=res.stdout[: self._max_output_chars],
                stderr=res.stderr[:stderr_cap],
            )
            return receipt.model_dump_json()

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
        ) -> str:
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
                backend=self._experiments.backend_name,
            )
            return self._experiments.submit(study_id, spec, wait=wait).model_dump_json()

        def _wait_for_evidence(job_id: str, timeout: int | None = None) -> str:
            eff_timeout = (
                self._experiment_policy.default_wait_timeout_seconds
                if timeout is None
                else float(timeout)
            )
            run = self._experiments.wait(study_id, job_id, timeout=eff_timeout)
            if run.status == JobState.RUNNING:
                tail = self._experiments.tail(job_id)
                view = ExperimentEvidenceView(
                    experiment=run,
                    stdout_tail=tail.stdout_tail,
                    stderr_tail=tail.stderr_tail,
                )
            else:
                view = ExperimentEvidenceView(experiment=run)
            return view.model_dump_json()

        def _verify_experiment(job_id: str, check_entrypoint: str) -> str:
            return self._experiments.verify(study_id, job_id, check_entrypoint).model_dump_json()

        def _read_evidence(reference: str, offset: int = 0, max_chars: int | None = None) -> str:
            eff_max = self._workspace_policy.default_evidence_max_chars if max_chars is None else max_chars
            if reference.startswith("artifact:"):
                raw = self._repository.get_artifact(reference).decode("utf-8", errors="replace")
                start = max(0, int(offset))
                end = min(len(raw), start + max(1, int(eff_max)))
                slice_obj = ArtifactSlice(
                    reference=reference,
                    text=raw[start:end],
                    total_chars=len(raw),
                    next_offset=end if end < len(raw) else None,
                )
                return slice_obj.model_dump_json()
            if reference.startswith("exp_"):
                run = self._experiments.refresh(study_id, reference)
                if run.status == JobState.RUNNING:
                    tail = self._experiments.tail(reference)
                    view = ExperimentEvidenceView(
                        experiment=run,
                        stdout_tail=tail.stdout_tail,
                        stderr_tail=tail.stderr_tail,
                    )
                else:
                    view = ExperimentEvidenceView(experiment=run)
                return view.model_dump_json()
            if reference.startswith("workspace:"):
                return self._workspace.read_file(
                    reference.removeprefix("workspace:"),
                    offset=offset,
                    limit=eff_max,
                ).model_dump_json()
            return self._workspace.read_file(reference, offset=offset, limit=eff_max).model_dump_json()

        def _notebook(
            kind: NoteKind,
            text: str,
            note_id: str | None = None,
            status: NoteStatus = NoteStatus.ACTIVE,
            refs: list[str] | None = None,
        ) -> str:
            note = self._notebook.record(
                study_id,
                kind,
                text,
                note_id=note_id,
                status=status,
                refs=tuple(refs or ()),
            )
            return note.model_dump_json()

        def _read_paper(
            reference: str,
            offset: int = 0,
            limit: int | None = None,
            focus_query: str = "",
            section: str = "",
            view: PaperViewMode = PaperViewMode.CONTENT,
        ) -> str:
            eff_limit = self._literature_policy.default_read_limit_chars if limit is None else limit
            return self._literature.read(
                study_id,
                reference,
                offset=offset,
                limit=eff_limit,
                focus_query=focus_query,
                section=section,
                view=view,
            ).model_dump_json()

        return (
            StructuredTool.from_function(func=_ls, name="ls", description="List files in a workspace directory.", args_schema=LsInput),
            StructuredTool.from_function(func=_read_file, name="read_file", description="Read a workspace text file.", args_schema=ReadFileInput),
            StructuredTool.from_function(func=_write_file, name="write_file", description="Write a workspace file (checks Python syntax).", args_schema=WriteFileInput),
            StructuredTool.from_function(func=_edit_file, name="edit_file", description="Replace target_text with replacement in a file.", args_schema=EditFileInput),
            StructuredTool.from_function(func=_search_text, name="search_text", description="Search text across workspace files.", args_schema=SearchTextInput),
            StructuredTool.from_function(func=_execute, name="execute", description="Run a quick shell command inside the sandbox.", args_schema=ExecuteInput),
            StructuredTool.from_function(func=_run_experiment, name="run_experiment", description="Submit a formal reproducible experiment in an isolated frozen directory.", args_schema=RunExperimentInput),
            StructuredTool.from_function(func=_wait_for_evidence, name="wait_for_evidence", description="Wait for an async experiment to finish or return its live log tail.", args_schema=WaitForEvidenceInput),
            StructuredTool.from_function(func=_verify_experiment, name="verify_experiment", description="Run an independent verification script on a completed experiment.", args_schema=VerifyExperimentInput),
            StructuredTool.from_function(func=_read_evidence, name="read_evidence", description="Read an archived artifact, experiment record/tail, or workspace file.", args_schema=ReadEvidenceInput),
            StructuredTool.from_function(func=_notebook, name="notebook", description="Record or revise a living research note.", args_schema=NotebookInput),
            StructuredTool.from_function(func=_read_paper, name="read_paper", description="Fetch and read a paper with optional focus/view.", args_schema=ReadPaperInput),
        )
