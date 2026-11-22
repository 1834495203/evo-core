"""Composition root. Construction starts neither models nor experiment processes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .delivery.reports import ProgressReportWriter
from .experiments.harness import LocalExperimentHarness
from .experiments.worker import LocalPythonWorker, ParallelWorkerPool
from .interaction.commands import UserCommandInbox
from .interaction.queries import ResearchQueries
from .observability.events import ResearchEvents
from .observability.tracker import ExperimentTracker
from .research.controller import ResearchController
from .research.literature import LiteratureReviewPolicy
from .research.notebook import ResearchNotebook
from .runtime.context import ResearchContextBuilder
from .runtime.coordinator import AgentCoordinator
from .storage.artifacts import ArtifactStore
from .storage.datasets import DatasetStore
from .storage.environments import EnvironmentStore
from .storage.sqlite import SqliteResearchStore


@dataclass(frozen=True)
class ResearchSystem:
    root: Path
    store: SqliteResearchStore
    artifacts: ArtifactStore
    datasets: DatasetStore
    notebook: ResearchNotebook
    controller: ResearchController
    harness: LocalExperimentHarness
    inbox: UserCommandInbox
    queries: ResearchQueries
    events: ResearchEvents
    coordinator: AgentCoordinator
    reports: ProgressReportWriter
    tracker: ExperimentTracker
    modules: object = None
    environments: EnvironmentStore | None = None

    def worker(self, worker_id: str, *, python_executable: str | None = None) -> LocalPythonWorker:
        if self.modules is not None and self.modules.has_capability("experiment.execution"):
            if self.modules.is_native_capability("experiment.execution"):
                raise ValueError("This provider owns execution; use submit(), not local worker objects")
            return self.modules.service("experiment.execution").worker(worker_id, python_executable=python_executable)
        return LocalPythonWorker(
            self.store,
            self.artifacts,
            self.root / "executions",
            worker_id,
            python_executable=python_executable,
        )

    def worker_pool(
        self,
        max_workers: int = 2,
        *,
        executor: str = "local",
        python_executable: str | None = None,
        max_archive_bytes: int | None = None,
    ) -> ParallelWorkerPool:
        if self.modules is not None and self.modules.has_capability("experiment.execution"):
            if max_archive_bytes is not None:
                return self.harness.worker_pool(
                    max_workers,
                    executor=executor,
                    python_executable=python_executable,
                    max_archive_bytes=max_archive_bytes,
                )
            return self.harness.worker_pool(max_workers, executor=executor,
                                                              python_executable=python_executable)
        extra = {"max_archive_bytes": max_archive_bytes} if max_archive_bytes is not None else {}
        if executor == "docker":
            from .experiments.docker_worker import DockerExperimentWorker

            return ParallelWorkerPool(
                self.store,
                self.artifacts,
                self.root / "executions",
                max_workers=max_workers,
                worker_factory=lambda wid: DockerExperimentWorker(
                    self.store,
                    self.artifacts,
                    self.root / "executions",
                    wid,
                    python_executable=python_executable,
                ),
            )
        return ParallelWorkerPool(
            self.store,
            self.artifacts,
            self.root / "executions",
            max_workers=max_workers,
            python_executable=python_executable,
            **extra,
        )


def build_system(
    root: str | Path,
    *,
    experiments_between_reviews: int = 3,
    mlflow_tracking_uri: str | None = None,
    module_specs: dict | None = None,
    module_root: str | Path | None = None,
    host=None,
) -> ResearchSystem:
    root = Path(root).resolve()
    store = SqliteResearchStore(root / "research.sqlite3")
    artifacts = ArtifactStore(root / "artifacts")
    datasets = DatasetStore(root / "datasets")
    environments = EnvironmentStore(root / "environments")
    notebook = ResearchNotebook(store, artifacts)
    controller = ResearchController(store, notebook)
    harness = LocalExperimentHarness(store, artifacts)
    inbox = UserCommandInbox(store)
    queries = ResearchQueries(store)
    events = ResearchEvents(store)
    contexts = ResearchContextBuilder(
        LiteratureReviewPolicy(experiments_between_reviews=experiments_between_reviews)
    )
    coordinator = AgentCoordinator(store, controller, notebook, harness, inbox, contexts)
    tracker = ExperimentTracker(root / "tracking", mlflow_tracking_uri=mlflow_tracking_uri)
    system = ResearchSystem(
        root,
        store,
        artifacts,
        datasets,
        notebook,
        controller,
        harness,
        inbox,
        queries,
        events,
        coordinator,
        ProgressReportWriter(queries),
        tracker,
        environments=environments,
    )
    from ..modules.registry import build_modules
    modules = build_modules(module_root or root / "modules", system, module_specs, host=host)
    object.__setattr__(system, "modules", modules)
    if modules.has_capability("experiment.execution"):
        if modules.is_native_capability("experiment.execution"):
            from ..application.experiments import ExperimentGateway
            execution = ExperimentGateway(modules, store, artifacts)
        else:
            execution = modules.service("experiment.execution")
        object.__setattr__(system, "harness", execution)
        system.coordinator.harness = system.harness
    if modules.has_capability("observability.trace"):
        object.__setattr__(system, "tracker", modules.service("observability.trace", actor="host"))
    return system
