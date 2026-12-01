# ===== DINOv3 (ViT-S/16 o ViT-B/16) =====
import os
import numpy as np
import torch
from torch.nn.functional import normalize as tnorm
from transformers import AutoModel, AutoImageProcessor
from PIL import Image as PILImage

from shared.logging_config import get_logger
logger = get_logger("mbo.embedding")


class Dinov3FeatureExtractor:
    """
    DINOv3 feature extractor for embedding images.

    Singleton: reuses the same GPU model across all managers.

    Args:
        model_dir: Path to the DINOv3 model directory
        device: Device to run inference on ("cuda", "mps", "cpu").
                If None, falls back to DINOV3_DEVICE env var or auto-detect.
                NOTE: On Jetson, workers should use "cpu" (from RuntimeConfig.worker_embedding_device)
                to avoid CUDA Error 35 when using multiprocessing with spawn.
    """
    _instance = None

    def __new__(cls, model_dir="models/dinov3-vits16", device: str = None):
        """Singleton: reuse the same model across all managers."""
        if cls._instance is not None:
            return cls._instance
        inst = super().__new__(cls)

        # Device selection priority:
        # 1. Explicit device parameter (from RuntimeConfig.worker_embedding_device)
        # 2. DINOV3_DEVICE env var for backwards compatibility
        # 3. Auto-detect
        if device:
            inst.device = device
            logger.debug(f"[DINOv3] Using device from RuntimeConfig: {device}")
        else:
            # Backwards compatibility: read from DINOV3_DEVICE env var
            dinov3_device = os.environ.get("DINOV3_DEVICE", "auto").lower()

            # Safe CUDA detection with error handling (avoids TensorRT init errors in workers)
            cuda_available = False
            mps_available = False

            if dinov3_device in ("auto", "cuda"):
                try:
                    cuda_available = torch.cuda.is_available()
                except Exception as e:
                    logger.warning(f"[DINOv3] CUDA detection failed: {e}")
                    cuda_available = False

            if dinov3_device in ("auto", "mps"):
                try:
                    mps_available = torch.backends.mps.is_available()
                except Exception:
                    mps_available = False

            # Priority: explicit > CUDA > MPS > CPU
            if dinov3_device == "cuda" and cuda_available:
                inst.device = "cuda"
            elif dinov3_device == "mps" and mps_available:
                inst.device = "mps"
            elif dinov3_device == "auto":
                if cuda_available:
                    inst.device = "cuda"
                elif mps_available:
                    inst.device = "mps"
                else:
                    inst.device = "cpu"
            else:
                inst.device = "cpu"

        logger.info(f"[DINOv3] Initialized with device: {inst.device}")

        inst.model_dir = model_dir
        inst.processor = AutoImageProcessor.from_pretrained(model_dir)
        inst.model = AutoModel.from_pretrained(model_dir).to(inst.device).eval()

        # Crear CUDA stream dedicado para aislar operaciones de otros modelos (ej: YOLO)
        inst.stream = None
        if 'cuda' in inst.device:
            inst.stream = torch.cuda.Stream(device=inst.device)
            logger.debug(f"[DINOv3] Created dedicated CUDA stream for {inst.device}")

        cls._instance = inst
        return inst

    def __init__(self, model_dir="models/dinov3-vits16", device: str = None):
        pass  # All init done in __new__ (singleton)

    @torch.no_grad()
    def embed_from_pil(self, img: PILImage.Image) -> np.ndarray:
        """
        Devuelve un vector de embeddings de DINOv3 (dim ~384/768 según variante).
        Se usa el CLS token normalizado en L2.
        """
        img = img.resize((224, 224))
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)

        # Usar CUDA stream dedicado si disponible
        if self.stream is not None:
            with torch.cuda.stream(self.stream):
                outputs = self.model(**inputs)
                feats = outputs.last_hidden_state[:, 0]   # CLS token: [1, dim]
                feats = tnorm(feats, p=2, dim=1)          # L2-normalizado
            self.stream.synchronize()
        else:
            outputs = self.model(**inputs)
            feats = outputs.last_hidden_state[:, 0]
            feats = tnorm(feats, p=2, dim=1)

        return feats.squeeze(0).cpu().numpy().astype("float32")

    @torch.no_grad()
    def embed_batch_from_pil(self, images: list) -> np.ndarray:
        """
        Batch embedding de múltiples PIL images en un solo forward pass.
        Retorna array (N, dim) con embeddings L2-normalizados.
        """
        if not images:
            return np.empty((0, 0), dtype="float32")
        resized = [img.resize((224, 224)) for img in images]
        inputs = self.processor(images=resized, return_tensors="pt").to(self.device)

        # Usar CUDA stream dedicado si disponible
        if self.stream is not None:
            with torch.cuda.stream(self.stream):
                outputs = self.model(**inputs)
                feats = outputs.last_hidden_state[:, 0]   # CLS tokens: [N, dim]
                feats = tnorm(feats, p=2, dim=1)
            self.stream.synchronize()
        else:
            outputs = self.model(**inputs)
            feats = outputs.last_hidden_state[:, 0]
            feats = tnorm(feats, p=2, dim=1)

        return feats.cpu().numpy().astype("float32")