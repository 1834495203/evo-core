"""EvoCore: strongly-typed autonomous scientific research kernel with Constructor DI."""

from .bootstrap import KernelBuilder
from .config import CoreConfig, SandboxConfig, load_config
from .core.kernel import ResearchKernel
from .core.llm import ChatClient
from .interfaces.mcp_server import EvoCoreOperator
from .storage.store import ResearchStore

__all__ = [
    "ChatClient",
    "CoreConfig",
    "EvoCoreOperator",
    "KernelBuilder",
    "ResearchKernel",
    "ResearchStore",
    "SandboxConfig",
    "load_config",
]
