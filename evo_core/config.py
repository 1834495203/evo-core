"""Strongly-typed configuration loading for EvoCore (unified .env & secret file support)."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from dotenv import dotenv_values
import yaml

from .domain.models import MountSpec, NetworkMode, SandboxMode, SandboxPolicy


@dataclass
class BudgetConfig:
    max_calls: int | None = None
    max_wall_seconds: float | None = None
    max_experiments: int | None = None


@dataclass
class CompactorConfig:
    enabled: bool = True
    context_limit_tokens: int = 1_000_000
    trigger_ratio: float = 0.80
    keep_recent_messages: int = 28
    keep_recent_tools: int = 24
    max_tool_result_chars: int = 24_000


@dataclass
class SandboxConfig:
    backend: str = "local"  # local | docker | remote
    mode: SandboxMode = "workspace_write"
    network: NetworkMode = "off"
    docker_image: str = "python:3.12-slim"
    python_executable: str = ""
    mounts: list[dict[str, Any]] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    remote_url: str = ""
    remote_token: str | None = None
    remote_token_env: str | None = None
    remote_token_file: str | None = None

    def to_policy(self, workspace: Path) -> SandboxPolicy:
        parsed_mounts = tuple(
            MountSpec(
                source=str(m["source"]),
                target=str(m["target"]),
                read_only=bool(m.get("read_only", True)),
            )
            for m in self.mounts
            if isinstance(m, dict) and m.get("source") and m.get("target")
        )
        return SandboxPolicy(
            mode=self.mode,
            workspace=str(workspace.resolve()),
            mounts=parsed_mounts,
            network=self.network,
            env=dict(self.env),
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
            env_values = load_env_file_values()
            return os.environ.get(self.remote_token_env) or env_values.get(self.remote_token_env)
        return None


@dataclass
class CoreConfig:
    model: str = "deepseek-flash"
    auxiliary_model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    thinking: str = "enabled"
    reasoning_effort: str = "medium"
    temperature: float = 0.2
    max_output_tokens: int = 24_000
    request_timeout: float = 180.0
    max_retries: int = 4

    workspace: str = "./workspace"
    run_dir: str = "./run_meta"
    prompts_dir: str | None = "./prompts"
    max_output_chars: int = 48_000
    check_python_syntax: bool = True

    budget: BudgetConfig = field(default_factory=BudgetConfig)
    compactor: CompactorConfig = field(default_factory=CompactorConfig)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)

    def effective_aux_model(self) -> str:
        return self.auxiliary_model or self.model

    def secrets_to_redact(self, extra_secret: str | None = None) -> list[str]:
        secrets: list[str] = []
        if extra_secret:
            secrets.append(str(extra_secret))
        if self.api_key:
            secrets.append(str(self.api_key))
        tok = self.sandbox.resolve_remote_token()
        if tok:
            secrets.append(tok)
        return list(dict.fromkeys(s for s in secrets if s))

    def resolved_api_credentials(self, env_file: Path | None = None) -> tuple[str, str]:
        env_values = load_env_file_values(env_file)
        api_key = (
            self.api_key
            or os.environ.get("CUSTOM_OPENAI_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or env_values.get("OPENAI_API_KEY")
        )
        base_url = (
            self.base_url
            or os.environ.get("CUSTOM_OPENAI_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or env_values.get("OPENAI_BASE_URL")
        )
        if not api_key or not base_url:
            raise ValueError(
                "Missing API credentials: configure OPENAI_API_KEY and OPENAI_BASE_URL "
                "in .env, environment variables, or config."
            )
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError(f"Invalid base_url: {base_url!r}")
        return api_key, base_url.rstrip("/")


def load_env_file_values(env_file: Path | None = None) -> dict[str, str]:
    """Load key/value pairs from the first available .env file without mutating os.environ."""
    candidates = [env_file] if env_file else [
        Path.cwd() / ".env",
        Path(__file__).resolve().parents[1] / ".env",
    ]
    for candidate in candidates:
        if candidate and candidate.is_file():
            raw = dotenv_values(candidate, encoding="utf-8-sig")
            return {str(k): str(v) for k, v in raw.items() if v is not None}
    return {}


def read_secret_file(raw_path: str | None) -> str | None:
    """Read a trimmed secret from a file path (resolved against cwd or repo root)."""
    text = str(raw_path or "").strip()
    if not text:
        return None
    cand = Path(text).expanduser()
    search = [cand] if cand.is_absolute() else [
        Path.cwd() / cand,
        Path(__file__).resolve().parents[1] / cand,
    ]
    for path in search:
        if path.is_file():
            val = path.read_text(encoding="utf-8-sig").strip()
            if val:
                return val
    return None


def _merge_dataclass(instance: Any, updates: dict[str, Any]) -> Any:
    for key, val in updates.items():
        if not hasattr(instance, key):
            continue
        current = getattr(instance, key)
        if isinstance(val, dict) and hasattr(current, "__dataclass_fields__"):
            _merge_dataclass(current, val)
        else:
            setattr(instance, key, val)
    return instance


def load_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> CoreConfig:
    cfg = CoreConfig()
    if config_path is not None:
        path = Path(config_path)
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found: {path}")
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError("Config root must be a YAML mapping.")
        _merge_dataclass(cfg, raw)
    if overrides:
        _merge_dataclass(cfg, overrides)
    return cfg
