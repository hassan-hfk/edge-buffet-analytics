"""
UseCaseBase: Abstract base class for use cases.

Provides common functionality for all use cases:
- Event emission via events_queue
- Embedding extraction via EmbeddingClient
- Consistent interface for detection processing

Use cases can inherit from this class to get these features,
or implement them directly if they need more control.

Usage:
    class MyUseCase(UseCaseBase):
        def process_detections(self, frame_yolo, frame_fullres, detections, frame_idx):
            # Process detections
            event = {...}
            self.emit_event(event)
"""
from abc import ABC, abstractmethod
from typing import Optional, Any, Union
import numpy as np
from PIL import Image as PILImage

from shared.logging_config import get_logger
logger = get_logger("mbo.usecase")


class UseCaseBase(ABC):
    """
    Abstract base class for use cases.

    Provides common functionality:
    - emit_event(): Send events to backend via events_queue
    - get_embedding(): Get DINOv3 embedding for image
    - Camera name and debug settings

    Subclasses must implement:
    - process_detections(): Main detection processing logic

    Parameters
    ----------
    context : ServiceContext, optional
        Shared dependencies. If provided, extracts camera_name, events_queue, etc.
    camera_name : str, optional
        Camera identifier (alternative to context).
    events_queue : Queue, optional
        Events output queue (alternative to context).
    embedding_client : EmbeddingClient, optional
        Client for GPU embeddings (alternative to context).
    debug_show : bool
        Whether to enable debug visualization.
    """

    def __init__(
        self,
        context=None,
        camera_name: str = "",
        events_queue=None,
        embedding_client=None,
        debug_show: bool = False,
    ):
        # Support both context-based and parameter-based initialization
        if context is not None:
            self.camera_name = context.camera_name
            self.events_queue = context.events_queue
            self._embedding_client = context.embedding_client
            self.debug_show = context.debug_show
            self._context = context
        else:
            self.camera_name = camera_name
            self.events_queue = events_queue
            self._embedding_client = embedding_client
            self.debug_show = debug_show
            self._context = None

        # Lazy-loaded local extractor (fallback if no embedding_client)
        self._local_extractor = None

    @abstractmethod
    def process_detections(
        self,
        frame_yolo: np.ndarray,
        frame_fullres: np.ndarray,
        detections: Any,
        frame_idx: int = 0,
    ):
        """
        Process detections from YOLO.

        This is the main entry point called by the worker/coordinator.
        Subclasses implement their specific detection processing logic here.

        Parameters
        ----------
        frame_yolo : np.ndarray
            Frame at YOLO resolution (for visualization).
        frame_fullres : np.ndarray
            Frame at full resolution (for cropping/embedding).
        detections : sv.Detections or list
            Detected objects from YOLO.
        frame_idx : int
            Frame index/counter.
        """
        pass

    def emit_event(self, event: dict) -> bool:
        """
        Send event to backend via events queue.

        Parameters
        ----------
        event : dict
            Event data to send.

        Returns
        -------
        bool
            True if event was queued, False if queue is full/unavailable.
        """
        if self.events_queue is None:
            logger.warning(f"[{self.camera_name}] No events_queue, event dropped")
            return False

        try:
            self.events_queue.put_nowait(event)
            return True
        except Exception as e:
            logger.warning(f"[{self.camera_name}] Failed to queue event: {e}")
            return False

    def get_embedding(self, image: Union[PILImage.Image, np.ndarray]) -> Optional[np.ndarray]:
        """
        Get DINOv3 embedding for image.

        Uses EmbeddingClient if available (GPU via main process),
        otherwise falls back to local extractor (slower).

        Parameters
        ----------
        image : PIL.Image or np.ndarray
            Image to embed. If np.ndarray, assumed BGR format.

        Returns
        -------
        np.ndarray or None
            Embedding vector, or None if extraction failed.
        """
        # Convert BGR numpy to PIL if needed
        if isinstance(image, np.ndarray):
            import cv2
            pil_image = PILImage.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            pil_image = image

        # Use EmbeddingClient if available
        if self._embedding_client is not None:
            return self._embedding_client.embed(pil_image)

        # Fallback: lazy-load local extractor
        if self._local_extractor is None:
            from shared.embedding.dinov3_feature_extractor import Dinov3FeatureExtractor
            self._local_extractor = Dinov3FeatureExtractor()
            logger.info(f"[{self.camera_name}] Loaded local DINOv3 extractor (fallback)")

        return self._local_extractor.embed_from_pil(pil_image)

    def reset(self):
        """
        Reset use case state.

        Called between turns or when reinitializing.
        Subclasses should override to clear their specific state.
        """
        pass
