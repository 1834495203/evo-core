"""Core research services and remote execution backends."""

from .services import ServiceRegistry, build_modules

__all__ = ["ServiceRegistry", "build_modules"]
