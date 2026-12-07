"""Configuration loading for evo-core (pure dataclasses, no global state)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml
from dotenv import dotenv_values


@dataclass
class BudgetPluginConfig:
    enabled: bool = True
    max_calls: int | None = None
    max_wall_seconds: float | None = None
    soft_converge_ratio: float = 0.75
    hard_report_ratio: float = 0.90


@dataclass
class CompactorPluginConfig:
    enabled: bool = True
    context_limit_tokens: int = 128_000
    trigger_ratio: float = 0.82
    keep_recent_messages: int = 14
    max_tool_result_chars: int = 12_000
    edit_ratio: float = 0.65
    keep_recent_tools: int = 12
    min_clear_tokens: int = 8_000
    keep_recent_images: int = 2


@dataclass
class TargetConfig:
    kind: str = "local"  # local | docker | ssh
    host: str = ""
    port: int = 22
    user: str = ""
    password: str | None = None
    password_env: str | None = None
    password_file: str | None = None
    key_path: str | None = None
    remote_root: str = "~/.evo_remote"
    remote_python: str = "python3"
    max_parallel_workers: int = 1
    max_archive_bytes: int = 40_000_000
    gpu_ids: list[str] = field(default_factory=list)
    datasets: dict[str, str] = field(default_factory=dict)
    allowed_paths: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    description: str = ""


@dataclass
class HarnessPluginConfig:
    enabled: bool = True
    max_experiments: int | None = None
    max_parallel_workers: int = 2
    experiments_between_reviews: int = 3
    executor: str = "local"  # local | ssh
    max_archive_bytes: int = 40_000_000
    mlflow_tracking_uri: str | None = None
    require_verification: bool = False


@dataclass
class SanityGatePluginConfig:
    enabled: bool = True
    check_python_syntax: bool = True
    enforce_test_before_sweep: bool = True


@dataclass
class PluginsConfig:
    budget: BudgetPluginConfig = field(default_factory=BudgetPluginConfig)
    compactor: CompactorPluginConfig = field(default_factory=CompactorPluginConfig)
    harness: HarnessPluginConfig = field(default_factory=HarnessPluginConfig)
    sanity_gate: SanityGatePluginConfig = field(default_factory=SanityGatePluginConfig)


@dataclass
class CoreConfig:
    """Explicit runtime configuration for ResearchKernel and its plugins."""

    model: str = "deepseek-flash"
    modules: dict[str, Any] = field(default_factory=dict)
    strict_roles: bool | None = None
    role_permissions: dict[str, list[str]] = field(default_factory=dict)
    role_delegations: dict[str, list[str]] = field(default_factory=dict)
    auxiliary_model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    thinking: str = "enabled"  # enabled | disabled | provider_default
    reasoning_effort: str = "high"
    temperature: float = 0.2
    max_output_tokens: int = 24_000
    request_timeout: float = 180.0
    max_retries: int = 4

    workspace: str = "./workspace"
    run_dir: str = "./run_meta"
    prompts_dir: str | None = None
    science_python: str | None = None
    dangerous_mode: bool = False
    max_output_chars: int = 24_000

    plugins: PluginsConfig = field(default_factory=PluginsConfig)
    researcher_tools: str = "single"
    vision: bool = False
    default_target: str = "local"
    targets: dict[str, TargetConfig] = field(default_factory=dict)

    def secrets_to_redact(self, extra_secret: str | None = None) -> list[str]:
        secrets: list[str] = []
        if extra_secret:
            secrets.append(str(extra_secret))
        if self.api_key:
            secrets.append(str(self.api_key))
        env_values = load_env_file_values()
        for tcfg in self.targets.values():
            pwd = tcfg.password if isinstance(tcfg, TargetConfig) else (tcfg or {}).get("password")
            pwd_env = tcfg.password_env if isinstance(tcfg, TargetConfig) else (tcfg or {}).get("password_env")
            pwd_file = tcfg.password_file if isinstance(tcfg, TargetConfig) else (tcfg or {}).get("password_file")
            if pwd:
                secrets.append(str(pwd))
            if pwd_file:
                file_secret = read_secret_file(str(pwd_file))
                if file_secret:
                    secrets.append(file_secret)
            if pwd_env:
                val = os.environ.get(pwd_env) or env_values.get(pwd_env)
                if val:
                    secrets.append(val)
        return list(dict.fromkeys(s for s in secrets if s))

    def resolved_api_credentials(self, env_file: Path | None = None) -> tuple[str, str]:
        """Resolve (api_key, base_url) from config, environment, or .env without mutating env."""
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

    def effective_aux_model(self) -> str:
        return self.auxiliary_model or self.model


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
    """Read a trimmed secret from a file path (resolved against cwd or package root)."""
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
    """Load CoreConfig from YAML file (if given) and apply explicit overrides."""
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
    normalized_targets: dict[str, TargetConfig] = {}
    for tname, tval in (cfg.targets or {}).items():
        key = str(tname).strip()
        if not key:
            continue
        if isinstance(tval, TargetConfig):
            normalized_targets[key] = tval
        elif isinstance(tval, dict):
            normalized_targets[key] = _merge_dataclass(TargetConfig(), tval)
        else:
            raise ValueError(f"Invalid target configuration for '{tname}'")
    cfg.targets = normalized_targets
    cfg.researcher_tools = "single"
    return cfg
