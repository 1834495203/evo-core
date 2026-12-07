"""Compatibility facade for the modular SSH remote execution package."""

from .ssh import (
    HybridWorkerPool,
    ParamikoTransport,
    SSHExperimentWorker,
    SSHRemoteManager,
    SSHRemoteTarget,
    SSHTransport,
    _METADATA_ARTIFACTS,
    _REMOTE_LAUNCHER_SCRIPT,
    _is_missing_path_error,
    _is_transport_drop,
    _remap_remote_text,
    _rjoin,
    current_transport_factory,
    use_transport_factory,
)

__all__ = [
    "HybridWorkerPool",
    "ParamikoTransport",
    "SSHExperimentWorker",
    "SSHRemoteManager",
    "SSHRemoteTarget",
    "SSHTransport",
    "current_transport_factory",
    "use_transport_factory",
]
