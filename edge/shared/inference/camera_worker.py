"""
Camera Worker Process for multiprocessing architecture.
Each worker handles a subset of cameras with its own ByteTrack trackers and managers.

Moved from services/buffet/workers/camera_worker.py for unified usage.
"""
import multiprocessing as mp
from queue import Empty
from dataclasses import dataclass
from typing import Dict, List
import traceback

import numpy as np
import supervision as sv

from shared.logging_config import get_logger
logger = get_logger("mbo.inference")
from shared.inference import DetectionPacket
from shared.usecases import get_usecase_class


@dataclass
class WorkerConfig:
    """Configuration for a camera worker."""
    worker_id: int
    camera_names: List[str]
    model_names: dict
    debug_show: bool
    usecase_types: Dict[str, str] = None  # cam_name -> usecase_type
    embedding_queue: object = None  # Request queue to EmbeddingService (main process)
    embedding_response_queue: object = None  # Response queue (created by service in main process)
    # Servicio host del worker. Determina variantes de comportamiento por use case
    # (p.ej. "restaurant" activa modo vision-only en PassoutUseCase).
    # Fallback cuando una cámara no trae su propio service_kind.
    service_kind: str = "buffet"
    # cam_name -> "buffet"|"restaurant". En UnifiedService mezclamos cámaras de
    # ambos servicios en el mismo worker; este dict permite el switch per-cámara.
    camera_service_kinds: Dict[str, str] = None


class CameraWorker(mp.Process):
    """
    Process worker that handles a subset of cameras.
    Receives YOLO detections and executes all post-processing.
    """

    def __init__(
        self,
        config: WorkerConfig,
        detection_queue: mp.Queue,    # Input: detections from YOLO
        events_queue: mp.Queue,       # Output: events for backend
        display_queue: mp.Queue = None,  # Output: annotated frames for DEBUG_SHOW
        shutdown_event: mp.Event = None,  # Shutdown signal
        log_queue: mp.Queue = None,   # Phase 5: ship mbo.* logs to main
    ):
        super().__init__(name=f"CameraWorker-{config.worker_id}")
        self.config = config
        self.detection_queue = detection_queue
        self.events_queue = events_queue
        self.display_queue = display_queue
        self.shutdown_event = shutdown_event
        self.log_queue = log_queue

    def run(self):
        """Entry point of the worker process."""
        # Phase 5: BEFORE anything else logs in this process, route mbo.*
        # through the shared queue so records reach main's listener. The
        # listener dispatches each record to MCAPLogHandler AND to main's
        # stderr — so worker logs (use_case, item_group, etc.) remain
        # visible in `docker logs` for ops debugging. If log_queue is None
        # (MCAP wiring not active), keep the compat shim's stderr handler.
        if self.log_queue is not None:
            from shared.iotlog.log_queue import attach_to_mbo
            attach_to_mbo(self.log_queue)

        import os
        import time

        # Small delay to let GPU context settle in main process
        time.sleep(0.5)

        # Reset manager state (each process gets fresh state)
        # Import here to avoid loading at module level
        from usecases.consumption_counter.tray_manager import DishIdManager
        from usecases.consumption_counter.item_group_manager import ItemGroupManager
        DishIdManager.reset_all_state()
        ItemGroupManager.reset_all_state()

        # Create EmbeddingClient if embedding queues are provided
        embedding_client = None
        if self.config.embedding_queue is not None and self.config.embedding_response_queue is not None:
            from core.inference import EmbeddingClient
            embedding_client = EmbeddingClient(
                request_queue=self.config.embedding_queue,
                response_queue=self.config.embedding_response_queue,
                worker_id=self.config.worker_id
            )
            logger.info(f"[Worker-{self.config.worker_id}] Using EmbeddingClient (GPU via main process)")
            ItemGroupManager.set_embedding_client(embedding_client)
        else:
            # Fallback to legacy behavior (load extractor in worker)
            logger.warning(f"[Worker-{self.config.worker_id}] No embedding queues, falling back to local extractor")
            import torch
            if torch.cuda.is_available():
                os.environ["DINOV3_DEVICE"] = "cpu"
            DishIdManager.reload_extractor()
            ItemGroupManager.reload_extractor()

        # Initialize UseCases for each assigned camera using registry
        usecases = {}
        usecase_types = self.config.usecase_types or {}

        for cam_name in self.config.camera_names:
            uc_type = usecase_types.get(cam_name, "consumption_counter")
            usecases[cam_name] = self._instantiate_usecase(
                uc_type, cam_name, embedding_client
            )

        logger.info(f"[Worker-{self.config.worker_id}] Started with cameras: {self.config.camera_names}, debug_show={self.config.debug_show}")

        # Main loop
        while not self.shutdown_event.is_set():
            try:
                # Wait for detection with timeout to allow shutdown check
                packet: DetectionPacket = self.detection_queue.get(timeout=0.1)

                cam_name = packet.cam_name
                if cam_name not in usecases:
                    continue

                usecase = usecases[cam_name]

                # Update scale weight if available in metadata (for passout)
                if packet.metadata and hasattr(usecase, 'on_weight_update'):
                    weight_grams = packet.metadata.get('scale_weight_grams', 0)
                    stable = packet.metadata.get('scale_stable', True)
                    connected = packet.metadata.get('scale_connected', True)
                    usecase.on_weight_update(weight_grams / 1000.0, 'kg', stable, connected)

                    # Handle PRINT event if pending (for passout)
                    pending_print = packet.metadata.get('pending_print_weight')
                    if pending_print is not None:
                        has_cb = hasattr(usecase, 'on_print_block')
                        logger.info(
                            f"[Worker] PRINT received in metadata for {cam_name}: "
                            f"weight_kg={pending_print:.3f}, has_on_print_block={has_cb}, "
                            f"usecase_type={type(usecase).__name__}"
                        )
                        if has_cb:
                            usecase.on_print_block(pending_print)

                # Reconstruct sv.Detections from arrays
                detections = self._reconstruct_detections(packet)

                # Process
                usecase.process_detections(
                    frame_yolo=packet.frame_yolo,
                    frame_fullres=packet.frame_fullres,
                    detections=detections,
                    frame_idx=packet.frame_idx
                )

                # Send annotated frame to main process for DEBUG_SHOW
                if self.display_queue is not None and hasattr(usecase, 'get_debug_frame'):
                    annotated_frame = usecase.get_debug_frame()
                    if annotated_frame is not None:
                        try:
                            self.display_queue.put_nowait((cam_name, annotated_frame))
                        except Exception:
                            pass  # Queue full, skip frame

            except Empty:
                continue
            except Exception:
                logger.exception(f"[Worker-{self.config.worker_id}] Error")

        # Cleanup
        logger.info(f"[Worker-{self.config.worker_id}] Shutting down...")
        self._cleanup(usecases)
        logger.info(f"[Worker-{self.config.worker_id}] Shutdown complete")

    def _instantiate_usecase(self, uc_type: str, cam_name: str, embedding_client):
        """Instantiate a UseCase using the registry."""
        UseCase_class = get_usecase_class(uc_type)

        # Different usecases have different constructor signatures
        if uc_type == "consumption_counter":
            return UseCase_class(
                cam=cam_name,
                model_names=self.config.model_names,
                debug_show=self.config.debug_show,
                events_output_queue=self.events_queue,
                embedding_client=embedding_client
            )
        elif uc_type == "people_counter":
            return UseCase_class(
                cam=cam_name,
                debug_show=self.config.debug_show
            )
        elif uc_type == "passout":
            # Passout: frame dimensions are defaults, updated on first frame.
            # Restaurant → vision-only (sin báscula, trigger por estabilidad
            # visual del bbox); buffet → comportamiento clásico con peso.
            # En UnifiedService la decisión es per-cámara porque ambos servicios
            # comparten coordinator/worker.
            cam_kinds = self.config.camera_service_kinds or {}
            cam_kind = cam_kinds.get(cam_name, self.config.service_kind)
            return UseCase_class(
                station_id=cam_name,
                frame_width=1920,
                frame_height=1080,
                debug_show=self.config.debug_show,
                events_queue=self.events_queue,
                embedding_client=embedding_client,
                model_names=self.config.model_names,
                vision_only=(cam_kind == "restaurant"),
            )
        elif uc_type == "weighing":
            return UseCase_class(
                camera_name=cam_name,
                scale_id=f"scale_{cam_name}",
            )
        elif uc_type == "showcooking":
            # ShowCooking uses factory pattern
            return UseCase_class.create(
                cam_id=cam_name,
                debug_show=self.config.debug_show
            )
        else:
            # Fallback: try common constructor pattern
            return UseCase_class(
                cam=cam_name,
                debug_show=self.config.debug_show
            )

    def _reconstruct_detections(self, packet: DetectionPacket) -> sv.Detections:
        """Reconstruct Detections object from serialized arrays."""
        if len(packet.detections_xyxy) == 0:
            return sv.Detections.empty()

        return sv.Detections(
            xyxy=packet.detections_xyxy,
            confidence=packet.detections_conf,
            class_id=packet.detections_cls
        )

    def _cleanup(self, usecases: dict):
        """Clean up resources before shutdown."""
        # Stop internal workers of each UseCase
        for uc in usecases.values():
            # Stop events sender if owned by this UseCase
            if hasattr(uc, 'events_sender') and uc.events_sender is not None:
                try:
                    uc.events_sender.stop()
                    uc.events_sender.join(timeout=2)
                except Exception:
                    pass

            # Stop other workers
            for attr_name in dir(uc):
                if not attr_name.endswith('_worker'):
                    continue
                attr = getattr(uc, attr_name, None)
                if attr is None:
                    continue
                if hasattr(attr, 'stop') and hasattr(attr, 'join'):
                    try:
                        attr.stop()
                        attr.join(timeout=2)
                    except Exception:
                        pass

        # Unload extractors
        try:
            from usecases.consumption_counter.tray_manager import DishIdManager
            from usecases.consumption_counter.item_group_manager import ItemGroupManager
            DishIdManager.unload_extractor()
            ItemGroupManager.unload_extractor()
        except Exception:
            pass
