"""Execution backend factory (local, Docker, or remote HTTP runner)."""

from __future__ import annotations

from pathlib import Path

from ..config import ExperimentPolicyConfig, SandboxBackendKind, SandboxConfig
from ..domain.ports import ExecutionBackend
from .docker import DockerSandboxBackend
from .local import LocalSandboxBackend
from .remote import RemoteHttpBackend


def build_backend(
    cfg: SandboxConfig,
    *,
    workspace: Path,
    executions_dir: Path,
    experiment_policy: ExperimentPolicyConfig | None = None,
) -> ExecutionBackend:
    exp_pol = experiment_policy or ExperimentPolicyConfig()
    if cfg.backend == SandboxBackendKind.LOCAL:
        return LocalSandboxBackend(
            workspace,
            executions_dir,
            cancel_grace_timeout_seconds=exp_pol.cancel_grace_timeout_seconds,
        )
    if cfg.backend == SandboxBackendKind.DOCKER:
        return DockerSandboxBackend(workspace, executions_dir, image=cfg.docker_image)
    if cfg.backend == SandboxBackendKind.REMOTE:
        return RemoteHttpBackend(
            cfg.remote_url,
            workspace=workspace,
            token=cfg.resolve_remote_token(),
            timeout=cfg.remote_http_timeout_seconds,
            max_sync_file_bytes=exp_pol.remote_sync_max_file_bytes,
            exec_timeout_padding_seconds=exp_pol.remote_exec_timeout_padding_seconds,
        )
    raise ValueError(f"Unsupported sandbox backend: {cfg.backend!r}")


__all__ = [
    "DockerSandboxBackend",
    "LocalSandboxBackend",
    "RemoteHttpBackend",
    "build_backend",
]
