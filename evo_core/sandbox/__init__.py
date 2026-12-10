"""Execution backend factory (local, Docker, or remote HTTP runner)."""

from __future__ import annotations

from pathlib import Path

from ..config import SandboxConfig
from ..domain.ports import ExecutionBackend
from .docker import DockerSandboxBackend
from .local import LocalSandboxBackend
from .remote import RemoteHttpBackend


def build_backend(
    cfg: SandboxConfig,
    *,
    workspace: Path,
    executions_dir: Path,
) -> ExecutionBackend:
    kind = (cfg.backend or "local").strip().lower()
    if kind == "local":
        return LocalSandboxBackend(workspace, executions_dir)
    if kind == "docker":
        return DockerSandboxBackend(workspace, executions_dir, image=cfg.docker_image)
    if kind == "remote":
        return RemoteHttpBackend(cfg.remote_url, workspace=workspace, token=cfg.resolve_remote_token())
    raise ValueError(f"Unsupported sandbox backend: {kind!r}. Choose 'local', 'docker', or 'remote'.")


__all__ = [
    "DockerSandboxBackend",
    "LocalSandboxBackend",
    "RemoteHttpBackend",
    "build_backend",
]
