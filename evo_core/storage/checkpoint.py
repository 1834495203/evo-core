"""Strongly-typed runtime checkpoint repository for state.json, summary.json, and live_snapshot.json."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ..domain.models import PersistedRunState, RunHandle, RuntimeSummary, StudySnapshot


class RunCheckpointStore:
    """Persists and restores typed checkpoint artifacts with secret redaction."""

    def __init__(
        self,
        run_dir: str | Path,
        *,
        secrets: Sequence[str] = (),
        min_redact_length: int = 4,
    ) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._secrets = tuple(secrets)
        self._min_redact_length = min_redact_length

    @property
    def state_path(self) -> Path:
        return self.run_dir / "state.json"

    @property
    def summary_path(self) -> Path:
        return self.run_dir / "summary.json"

    @property
    def live_snapshot_path(self) -> Path:
        return self.run_dir / "live_snapshot.json"

    @property
    def launcher_path(self) -> Path:
        return self.run_dir / "launcher.json"

    def _redact(self, raw_json: str) -> str:
        out = raw_json
        for secret in self._secrets:
            if secret and len(secret) >= self._min_redact_length:
                out = out.replace(secret, "[REDACTED]")
        return out

    def load_state(self) -> PersistedRunState | None:
        if not self.state_path.is_file():
            return None
        return PersistedRunState.model_validate_json(self.state_path.read_text(encoding="utf-8"))

    def load_summary(self) -> RuntimeSummary | None:
        if not self.summary_path.is_file():
            return None
        try:
            return RuntimeSummary.model_validate_json(self.summary_path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def load_live_snapshot(self) -> StudySnapshot | None:
        if not self.live_snapshot_path.is_file():
            return None
        try:
            return StudySnapshot.model_validate_json(self.live_snapshot_path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def load_launcher(self) -> RunHandle | None:
        if not self.launcher_path.is_file():
            return None
        try:
            return RunHandle.model_validate_json(self.launcher_path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def save_launcher(self, handle: RunHandle) -> None:
        self.launcher_path.write_text(self._redact(handle.model_dump_json(indent=2)), encoding="utf-8")

    def save_checkpoint(self, state: PersistedRunState, snapshot: StudySnapshot) -> None:
        self.live_snapshot_path.write_text(self._redact(snapshot.model_dump_json(indent=2)), encoding="utf-8")
        self.summary_path.write_text(self._redact(state.runtime.model_dump_json(indent=2)), encoding="utf-8")
        self.state_path.write_text(self._redact(state.model_dump_json(indent=2)), encoding="utf-8")
