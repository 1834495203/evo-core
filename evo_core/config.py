"""Strongly-typed immutable configuration for EvoCore (zero raw dicts, zero hidden magic numbers)."""

from __future__ import annotations

from enum import StrEnum
import os
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, field_validator
import yaml

from .domain.models import EnvVar, MountSpec, NetworkMode, SandboxMode, SandboxPolicy


class _ImmutableConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SandboxBackendKind(StrEnum):
    LOCAL = "local"
    DOCKER = "docker"
    REMOTE = "remote"


class ThinkingMode(StrEnum):
    ENABLED = "enabled"
    DISABLED = "disabled"
    PROVIDER_DEFAULT = "provider_default"


class ReasoningEffort(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ApiCredentials(_ImmutableConfig):
    api_key: str
    base_url: str


class DotEnvStore(_ImmutableConfig):
    entries: tuple[EnvVar, ...] = ()

    def get(self, name: str) -> str | None:
        for item in self.entries:
            if item.name == name:
                return item.value
        return None


class ConfigOverrides(_ImmutableConfig):
    workspace: str | None = None
    run_dir: str | None = None
    model: str | None = None
    max_calls: int | None = None
    clear_max_calls: bool = False


class BudgetConfig(_ImmutableConfig):
    max_calls: int | None = Field(default=None, ge=1)
    max_wall_seconds: float | None = Field(default=None, gt=0.0)
    max_experiments: int | None = Field(default=None, ge=1)


class RetryPolicyConfig(_ImmutableConfig):
    backoff_factor: float = Field(default=2.0, gt=0.0)
    network_backoff_multiplier: float = Field(default=2.0, gt=0.0)
    initial_delay_seconds: float = Field(default=1.0, ge=0.0)
    max_delay_seconds: float = Field(default=45.0, gt=0.0)
    network_max_delay_seconds: float = Field(default=60.0, gt=0.0)
    network_min_attempts: int = Field(default=6, ge=1)
    jitter: bool = True
    jitter_min_seconds: float = Field(default=0.1, ge=0.0)
    jitter_max_seconds: float = Field(default=1.0, ge=0.0)


class CompactorConfig(_ImmutableConfig):
    enabled: bool = True
    context_limit_tokens: int = Field(default=1_000_000, ge=1_000)
    trigger_ratio: float = Field(default=0.80, gt=0.0, le=1.0)
    clear_tool_trigger_ratio: float = Field(default=0.80, gt=0.0, le=1.0)
    min_clear_trigger_tokens: int = Field(default=1_000, ge=100)
    keep_recent_messages: int = Field(default=28, ge=2)
    keep_recent_tools: int = Field(default=24, ge=1)
    max_tool_result_chars: int = Field(default=24_000, ge=200)
    offload_preview_min_chars: int = Field(default=500, ge=50)
    offload_preview_divisor: int = Field(default=3, ge=2)
    transcript_archive_cap_chars: int = Field(default=120_000, ge=1_000)
    summary_max_output_tokens: int = Field(default=1_600, ge=128)
    summary_max_chars: int = Field(default=7_000, ge=256)
    chars_per_token_estimate: float = Field(default=3.5, gt=0.5)


class WorkspacePolicyConfig(_ImmutableConfig):
    default_read_limit_chars: int = Field(default=16_000, ge=1)
    default_search_limit: int = Field(default=20, ge=1)
    search_line_preview_chars: int = Field(default=200, ge=20)
    default_evidence_max_chars: int = Field(default=12_000, ge=1)


class NotebookPolicyConfig(_ImmutableConfig):
    max_pinned_notes: int = Field(default=25, ge=1)
    max_rendered_chars: int = Field(default=4_000, ge=200)


class LiteraturePolicyConfig(_ImmutableConfig):
    default_read_limit_chars: int = Field(default=12_000, ge=1)
    outline_max_chars: int = Field(default=8_000, ge=200)
    fetch_timeout_seconds: float = Field(default=25.0, gt=0.0)
    pdf_fetch_min_timeout_seconds: float = Field(default=45.0, gt=0.0)
    url_fetch_min_timeout_seconds: float = Field(default=35.0, gt=0.0)
    http_max_attempts: int = Field(default=3, ge=1)
    rate_limit_backoff_seconds: float = Field(default=2.0, gt=0.0)
    transport_backoff_seconds: float = Field(default=1.5, gt=0.0)
    fulltext_min_chars: int = Field(default=1_500, ge=100)
    table_block_char_cap: int = Field(default=2_600, ge=200)
    text_block_char_cap: int = Field(default=1_800, ge=200)
    opening_context_max_chars: int = Field(default=1_500, ge=100)


class ExperimentPolicyConfig(_ImmutableConfig):
    default_exec_timeout_seconds: float = Field(default=120.0, gt=0.0)
    default_wait_timeout_seconds: float = Field(default=180.0, gt=0.0)
    verify_timeout_seconds: float = Field(default=120.0, gt=0.0)
    poll_interval_seconds: float = Field(default=0.5, gt=0.0)
    default_tail_max_bytes: int = Field(default=4_000, ge=128)
    verify_stderr_preview_chars: int = Field(default=300, ge=32)
    stderr_truncation_divisor: int = Field(default=2, ge=1)
    cancel_grace_timeout_seconds: float = Field(default=5.0, gt=0.0)
    remote_sync_max_file_bytes: int = Field(default=2_000_000, ge=1_024)
    remote_exec_timeout_padding_seconds: float = Field(default=15.0, ge=1.0)


class QaPolicyConfig(_ImmutableConfig):
    snapshot_max_chars: int = Field(default=40_000, ge=1_000)
    max_output_tokens: int = Field(default=1_500, ge=128)
    request_timeout_seconds: float = Field(default=60.0, gt=0.0)
    summary_recent_experiments: int = Field(default=6, ge=1)
    summary_recent_notes: int = Field(default=5, ge=1)
    note_preview_chars: int = Field(default=180, ge=32)


class OperatorPolicyConfig(_ImmutableConfig):
    status_tail_max_bytes: int = Field(default=1_600, ge=128)
    experiment_tail_max_bytes: int = Field(default=4_000, ge=128)
    status_recent_notes_count: int = Field(default=5, ge=1)
    status_note_preview_chars: int = Field(default=240, ge=32)
    probe_timeout_seconds: float = Field(default=30.0, gt=0.0)
    probe_max_output_tokens: int = Field(default=256, ge=32)


class RuntimePolicyConfig(_ImmutableConfig):
    unbounded_recursion_limit: int = Field(default=10_000, ge=50)
    min_recursion_limit: int = Field(default=100, ge=10)
    recursion_step_multiplier: int = Field(default=4, ge=2)
    recursion_call_padding: int = Field(default=5, ge=1)
    min_secret_redact_length: int = Field(default=4, ge=1)
    sqlite_busy_timeout_seconds: float = Field(default=30.0, gt=0.0)
    study_event_preview_chars: int = Field(default=200, ge=32)
    final_report_filename: str = "final_report.md"


class SandboxConfig(_ImmutableConfig):
    backend: SandboxBackendKind = SandboxBackendKind.LOCAL
    mode: SandboxMode = SandboxMode.WORKSPACE_WRITE
    network: NetworkMode = NetworkMode.OFF
    docker_image: str = "python:3.12-slim"
    python_executable: str = ""
    mounts: tuple[MountSpec, ...] = ()
    env: tuple[EnvVar, ...] = ()
    remote_url: str = ""
    remote_token: str | None = None
    remote_token_env: str | None = None
    remote_token_file: str | None = None
    remote_http_timeout_seconds: float = Field(default=120.0, gt=0.0)

    @field_validator("network", mode="before")
    @classmethod
    def _coerce_yaml_boolean_network(cls, value: object) -> object:
        if isinstance(value, bool):
            return NetworkMode.ON if value else NetworkMode.OFF
        return value

    @field_validator("env", mode="before")
    @classmethod
    def _coerce_env_entries(cls, value: object) -> tuple[EnvVar, ...]:
        if value is None:
            return ()
        if isinstance(value, (tuple, list)):
            return tuple(
                item if isinstance(item, EnvVar) else EnvVar.model_validate(item)
                for item in value
            )
        if hasattr(value, "items"):
            return tuple(
                EnvVar(name=str(k), value=str(v))
                for k, v in getattr(value, "items")()
            )
        raise TypeError("sandbox.env must be a sequence of EnvVar or key/value pairs")

    def to_policy(self, workspace: Path) -> SandboxPolicy:
        return SandboxPolicy(
            mode=self.mode,
            workspace=str(workspace.resolve()),
            mounts=self.mounts,
            network=self.network,
            env=self.env,
            python_executable=self.python_executable,
        )

    def resolve_remote_token(self) -> str | None:
        if self.remote_token:
            return self.remote_token
        if self.remote_token_file:
            secret = read_secret_file(self.remote_token_file)
            if secret:
                return secret
        if self.remote_token_env:
            env_store = load_env_file_values()
            return os.environ.get(self.remote_token_env) or env_store.get(self.remote_token_env)
        return None


class CoreConfig(_ImmutableConfig):
    model: str = "deepseek-flash"
    auxiliary_model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    thinking: ThinkingMode = ThinkingMode.ENABLED
    reasoning_effort: ReasoningEffort = ReasoningEffort.MEDIUM
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=24_000, ge=64)
    request_timeout: float = Field(default=180.0, gt=0.0)
    max_retries: int = Field(default=4, ge=0)

    workspace: str = "./workspace"
    run_dir: str = "./run_meta"
    prompts_dir: str | None = "./prompts"
    max_output_chars: int = Field(default=48_000, ge=256)
    check_python_syntax: bool = True

    budget: BudgetConfig = BudgetConfig()
    retry_policy: RetryPolicyConfig = RetryPolicyConfig()
    compactor: CompactorConfig = CompactorConfig()
    workspace_policy: WorkspacePolicyConfig = WorkspacePolicyConfig()
    notebook_policy: NotebookPolicyConfig = NotebookPolicyConfig()
    literature_policy: LiteraturePolicyConfig = LiteraturePolicyConfig()
    experiment_policy: ExperimentPolicyConfig = ExperimentPolicyConfig()
    qa_policy: QaPolicyConfig = QaPolicyConfig()
    operator_policy: OperatorPolicyConfig = OperatorPolicyConfig()
    runtime_policy: RuntimePolicyConfig = RuntimePolicyConfig()
    sandbox: SandboxConfig = SandboxConfig()

    def effective_aux_model(self) -> str:
        return self.auxiliary_model or self.model

    def with_overrides(self, overrides: ConfigOverrides) -> CoreConfig:
        updated_budget = self.budget
        if overrides.clear_max_calls:
            updated_budget = updated_budget.model_copy(update={"max_calls": None})
        elif overrides.max_calls is not None:
            updated_budget = updated_budget.model_copy(update={"max_calls": overrides.max_calls})

        return self.model_copy(
            update={
                "workspace": overrides.workspace if overrides.workspace is not None else self.workspace,
                "run_dir": overrides.run_dir if overrides.run_dir is not None else self.run_dir,
                "model": overrides.model if overrides.model is not None else self.model,
                "budget": updated_budget,
            }
        )

    def secrets_to_redact(self, extra_secret: str | None = None) -> tuple[str, ...]:
        ordered: list[str] = []
        for candidate in (extra_secret, self.api_key, self.sandbox.resolve_remote_token()):
            if candidate and candidate not in ordered:
                ordered.append(str(candidate))
        return tuple(ordered)

    def resolved_api_credentials(self, env_file: Path | None = None) -> ApiCredentials:
        env_store = load_env_file_values(env_file)
        api_key = (
            self.api_key
            or os.environ.get("CUSTOM_OPENAI_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or env_store.get("OPENAI_API_KEY")
        )
        base_url = (
            self.base_url
            or os.environ.get("CUSTOM_OPENAI_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or env_store.get("OPENAI_BASE_URL")
        )
        if not api_key or not base_url:
            raise ValueError(
                "Missing API credentials: configure OPENAI_API_KEY and OPENAI_BASE_URL "
                "in .env, environment variables, or config."
            )
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError(f"Invalid base_url: {base_url!r}")
        return ApiCredentials(api_key=api_key, base_url=base_url.rstrip("/"))


def load_env_file_values(env_file: Path | None = None) -> DotEnvStore:
    """Load typed EnvVar entries from the first available .env file without mutating os.environ."""
    candidates = (env_file,) if env_file else (
        Path.cwd() / ".env",
        Path(__file__).resolve().parents[1] / ".env",
    )
    for candidate in candidates:
        if candidate and candidate.is_file():
            raw = dotenv_values(candidate, encoding="utf-8-sig")
            entries = tuple(
                EnvVar(name=str(k), value=str(v))
                for k, v in raw.items()
                if v is not None
            )
            return DotEnvStore(entries=entries)
    return DotEnvStore()


def read_secret_file(raw_path: str | None) -> str | None:
    """Read a trimmed secret from a file path (resolved against cwd or repo root)."""
    text = str(raw_path or "").strip()
    if not text:
        return None
    cand = Path(text).expanduser()
    search = (cand,) if cand.is_absolute() else (
        Path.cwd() / cand,
        Path(__file__).resolve().parents[1] / cand,
    )
    for path in search:
        if path.is_file():
            val = path.read_text(encoding="utf-8-sig").strip()
            if val:
                return val
    return None


def load_config(
    config_path: str | Path | None = None,
    overrides: ConfigOverrides | None = None,
) -> CoreConfig:
    if config_path is None:
        cfg = CoreConfig()
    else:
        path = Path(config_path)
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found: {path}")
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        cfg = CoreConfig() if loaded is None else CoreConfig.model_validate(loaded)
    if overrides is not None:
        cfg = cfg.with_overrides(overrides)
    return cfg
