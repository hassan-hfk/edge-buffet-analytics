"""
Base class for all Smart Buffet CV services.

Provides common initialization logic:
- Environment setup (tqdm, threading)
- GStreamer initialization (in child process, not main)
- Signal handlers for graceful shutdown
"""
import signal
import threading
from abc import ABC, abstractmethod
from typing import Callable, Optional

from shared.logging_config import get_logger
logger = get_logger("mbo.runtime")
from shared.runtime.environment import RuntimeConfig


class ServiceBase(ABC):
    """
    Abstract base class for services (buffet, restaurant).

    Subclasses must implement run() method.
    """

    def __init__(self, runtime: RuntimeConfig, service_name: str):
        """
        Initialize service with runtime configuration.

        Args:
            runtime: RuntimeConfig from RuntimeDetector.detect()
            service_name: Name for logging (e.g., "buffet", "restaurant")
        """
        self.runtime = runtime
        self.service_name = service_name
        self._shutdown_requested = False
        self._shutdown_callback: Optional[Callable] = None

    def setup_environment(self) -> None:
        """
        Common initialization for all services.

        Call this at the start of run() in subclasses.
        """
        # 1. Disable tqdm's monitor thread (causes issues with multiprocessing)
        try:
            from tqdm import tqdm
            tqdm.monitor_interval = 0
        except ImportError:
            pass

        # 2. Initialize threading early (some libraries need this)
        # Just accessing active_count() ensures threading module is fully loaded
        threading.active_count()

        logger.info(f"[{self.service_name}] Environment setup complete")

    def init_gstreamer_safe(self) -> bool:
        """
        Initialize GStreamer in this process if available.

        IMPORTANT: This must be called in the SERVICE PROCESS (child),
        not in main.py (parent). With mp.set_start_method('spawn'),
        child processes don't inherit Gst.init() from parent.

        Returns:
            True if GStreamer was initialized, False otherwise.
        """
        if not self.runtime.gstreamer_available:
            logger.debug(f"[{self.service_name}] GStreamer not available, skipping init")
            return False

        try:
            import gi
            gi.require_version('Gst', '1.0')
            from gi.repository import Gst

            if not Gst.is_initialized():
                Gst.init(None)
                logger.info(f"[{self.service_name}] GStreamer initialized")
            else:
                logger.debug(f"[{self.service_name}] GStreamer already initialized")

            return True

        except (ImportError, ValueError) as e:
            logger.warning(f"[{self.service_name}] GStreamer init failed: {e}")
            return False

    def setup_signal_handlers(self, on_shutdown: Callable[[], None]) -> None:
        """
        Register signal handlers for graceful shutdown.

        Args:
            on_shutdown: Callback to execute when SIGINT/SIGTERM received.
        """
        self._shutdown_callback = on_shutdown

        def signal_handler(sig: int, frame) -> None:
            if self._shutdown_requested:
                return  # Avoid double-shutdown
            self._shutdown_requested = True

            sig_name = signal.Signals(sig).name
            logger.info(f"[{self.service_name}] {sig_name} received, shutting down...")

            try:
                if self._shutdown_callback:
                    self._shutdown_callback()
            except Exception as e:
                logger.warning(f"[{self.service_name}] Error during shutdown: {e}")

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

    @property
    def shutdown_requested(self) -> bool:
        """Check if shutdown was requested via signal."""
        return self._shutdown_requested

    @abstractmethod
    def run(self, service_config: dict) -> None:
        """
        Main entry point for the service.

        Subclasses must implement this method.

        Args:
            service_config: Configuration from backend /contracted-services
        """
        pass
