"""
Runtime detection and configuration for Smart Buffet CV.

Usage:
    from shared.runtime import RuntimeDetector, RuntimeConfig, get_runtime

    # In main.py (once at startup):
    config = RuntimeDetector.detect()
    set_runtime(config)

    # In any component:
    runtime = get_runtime()
    device = runtime.gpu_device
"""
from shared.runtime.environment import (
    RuntimeConfig,
    RuntimeDetector,
    get_runtime,
    set_runtime,
)
from shared.runtime.service_base import ServiceBase

__all__ = [
    "RuntimeConfig",
    "RuntimeDetector",
    "get_runtime",
    "set_runtime",
    "ServiceBase",
]
