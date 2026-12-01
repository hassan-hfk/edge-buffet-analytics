"""
Runtime Environment Detection for Smart Buffet CV.

Detects platform, GPU capabilities, and available backends at startup.
Provides a single source of truth (RuntimeConfig) for all components.
"""
import os
import platform
from dataclasses import dataclass, field
from typing import Literal

from shared.logging_config import get_logger
logger = get_logger("mbo.runtime")


@dataclass(frozen=True)
class RuntimeConfig:
    """
    Immutable runtime configuration detected at startup.

    This is the SINGLE SOURCE OF TRUTH for device selection.
    Components receive device from RuntimeConfig, not environment variables.
    """
    # Platform identification
    mode: Literal["jetson", "macos", "linux", "windows"]

    # Jetson model identification (None if not Jetson)
    # Used for selecting architecture-specific TensorRT engines
    jetson_model: Literal["thor", "orin-nano", None]

    # GPU device for main process (YOLO inference)
    gpu_device: str  # "cuda:0" | "mps" | "cpu"

    # Device for embeddings in worker processes
    # IMPORTANT: On Jetson, this must be "cpu" to avoid CUDA Error 35
    # (YOLO runs on GPU in main process, workers can't share CUDA context with spawn)
    worker_embedding_device: str  # "cpu" on Jetson, "mps" on macOS, "cpu" on Linux

    # Video recorder backend
    recorder_backend: Literal["deepstream", "opencv"]

    # Capability flags
    gstreamer_available: bool
    nvdec_available: bool
    cuda_available: bool
    mps_available: bool

    # Additional features (extensible)
    features: dict = field(default_factory=dict)

    def __str__(self) -> str:
        jetson_str = f", jetson={self.jetson_model}" if self.jetson_model else ""
        return (
            f"RuntimeConfig(mode={self.mode}{jetson_str}, gpu={self.gpu_device}, "
            f"worker_embed={self.worker_embedding_device}, "
            f"recorder={self.recorder_backend})"
        )

    def get_model_path(self) -> str:
        """
        Get the appropriate YOLO model path for this platform.

        Returns:
            - models/jetson-thor.engine for Jetson AGX Thor
            - models/jetson-orin-nano.engine for Jetson Orin Nano
            - models/weights.pt for development (macOS/Linux/Windows)

        Note: TensorRT engines are architecture-specific and must be
        regenerated on each Jetson model using the pt_to_engine scripts.
        """
        if self.jetson_model == "thor":
            return "models/jetson-thor.engine"
        elif self.jetson_model == "orin-nano":
            return "models/jetson-orin-nano.engine"
        else:
            # Development: use PyTorch weights
            return "models/weights.pt"


class RuntimeDetector:
    """
    Detects runtime environment and creates RuntimeConfig.

    Call detect() once at startup in main.py, then pass the config
    to all services and components.
    """

    # NVIDIA hardware decoder device paths (Jetson)
    NVDEC_DEVICES = ["/dev/v4l2-nvdec", "/dev/nvhost-nvdec"]

    @classmethod
    def detect(cls) -> RuntimeConfig:
        """
        Detect runtime environment and return immutable config.

        Detection order:
        1. Platform (Darwin/Linux/Windows)
        2. GPU capabilities (CUDA > MPS > CPU)
        3. GStreamer availability
        4. NVDEC hardware (Jetson)
        5. Derive recorder backend and worker device
        """
        system = platform.system()

        # Detect GPU capabilities
        cuda_available = cls._detect_cuda()
        mps_available = cls._detect_mps()

        # Detect GStreamer (try import, don't init yet)
        gstreamer_available = cls._detect_gstreamer()

        # Detect NVDEC hardware (Jetson-specific)
        nvdec_available = cls._detect_nvdec()

        # Determine mode and Jetson model
        jetson_model = None
        if system == "Darwin":
            mode = "macos"
        elif system == "Windows":
            mode = "windows"
        elif nvdec_available or (system == "Linux" and cuda_available):
            mode = "jetson"  # Linux + CUDA/NVDEC = Jetson
            jetson_model = cls._detect_jetson_model()
        else:
            mode = "linux"

        # Determine GPU device for main process (YOLO)
        if mode == "jetson" and cuda_available:
            gpu_device = "cuda:0"
        elif mode == "macos" and mps_available:
            gpu_device = "mps"
        else:
            gpu_device = "cpu"

        # Determine worker embedding device
        # CRITICAL: On Jetson, workers must use CPU to avoid CUDA Error 35
        # (spawn creates new process, can't share CUDA context)
        if mode == "jetson":
            worker_embedding_device = "cpu"
        elif mode == "macos" and mps_available:
            worker_embedding_device = "mps"
        else:
            worker_embedding_device = "cpu"

        # Determine recorder backend
        if mode == "jetson" and (nvdec_available or gstreamer_available):
            recorder_backend = "deepstream"
        else:
            recorder_backend = "opencv"

        # MCAP recording capacity per device. Defaults conservadores hasta
        # que tools/benchmark/recording_capacity.py (Fase 3) mida N_max real.
        # Cada x264 software cuesta CPU; en Thor 17 simultáneos saturan.
        if jetson_model == "thor":
            max_recording_cameras = 8
        elif jetson_model == "orin-nano":
            max_recording_cameras = 2
        else:
            max_recording_cameras = 4

        features = {
            "max_recording_cameras": max_recording_cameras,
        }

        config = RuntimeConfig(
            mode=mode,
            jetson_model=jetson_model,
            gpu_device=gpu_device,
            worker_embedding_device=worker_embedding_device,
            recorder_backend=recorder_backend,
            gstreamer_available=gstreamer_available,
            nvdec_available=nvdec_available,
            cuda_available=cuda_available,
            mps_available=mps_available,
            features=features,
        )

        logger.info(f"[RuntimeDetector] Detected: {config}")
        return config

    @staticmethod
    def _detect_cuda() -> bool:
        """Check if CUDA is available via PyTorch."""
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:
            return False

    @staticmethod
    def _detect_mps() -> bool:
        """Check if MPS (Apple Metal) is available via PyTorch."""
        try:
            import torch
            return torch.backends.mps.is_available()
        except Exception:
            return False

    @staticmethod
    def _detect_gstreamer() -> bool:
        """Check if GStreamer (PyGObject) is importable."""
        try:
            import gi
            gi.require_version('Gst', '1.0')
            from gi.repository import Gst  # noqa: F401
            return True
        except (ImportError, ValueError):
            return False

    @classmethod
    def _detect_nvdec(cls) -> bool:
        """Check if NVIDIA hardware decoder is present (Jetson)."""
        return any(os.path.exists(d) for d in cls.NVDEC_DEVICES)

    @staticmethod
    def _detect_jetson_model() -> Literal["thor", "orin-nano", None]:
        """
        Detect specific Jetson model from GPU name.

        Returns:
            "thor" for Jetson AGX Thor
            "orin-nano" for Jetson Orin Nano
            None if not a known Jetson or detection fails
        """
        try:
            import torch
            if not torch.cuda.is_available():
                return None

            gpu_name = torch.cuda.get_device_name(0).lower()

            if "thor" in gpu_name:
                return "thor"
            elif "orin" in gpu_name:
                return "orin-nano"
            else:
                return None
        except Exception:
            return None


# Singleton instance (set by main.py after detection)
_runtime_config: RuntimeConfig | None = None


def get_runtime() -> RuntimeConfig:
    """
    Get the global RuntimeConfig instance.

    Raises RuntimeError if called before RuntimeDetector.detect()
    was called in main.py.
    """
    if _runtime_config is None:
        raise RuntimeError(
            "RuntimeConfig not initialized. "
            "Call RuntimeDetector.detect() in main.py first."
        )
    return _runtime_config


def set_runtime(config: RuntimeConfig) -> None:
    """Set the global RuntimeConfig instance (called by main.py)."""
    global _runtime_config
    _runtime_config = config
