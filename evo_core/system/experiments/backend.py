"""Local executor dependencies, without a researcher, controller or UI."""
from pathlib import Path
from types import SimpleNamespace

from .harness import LocalExperimentHarness
from ..storage.artifacts import ArtifactStore
from ..storage.sqlite import SqliteResearchStore


def build_execution_backend(root):
    root = Path(root)
    store = SqliteResearchStore(root / "research.sqlite3")
    artifacts = ArtifactStore(root / "artifacts")
    return SimpleNamespace(root=root, store=store, artifacts=artifacts,
                           harness=LocalExperimentHarness(store, artifacts))
