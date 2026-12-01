from dataclasses import dataclass
from typing import Optional
import queue
import numpy as np

from shared.logging_config import get_logger
logger = get_logger("mbo.usecase.consumption")
from shared.system.threading.worker_thread import WorkerThread

@dataclass
class IdentificationItem:
    """Item para cola de identificación de bandejas nuevas."""
    cam_code: str
    tray_id: int
    tracker_exposed_uuid: str            # UUID único de la bandeja
    crop_bgr: np.ndarray      # Crop BGR exacto (para embedding)
    crop_bgr_with_margin: np.ndarray  # Crop BGR con 25% margen (para image_url)
    bbox_xyxy: list           # Bounding box [x1, y1, x2, y2]
    frame_idx: int            # Frame en que se detectó
    embedding: np.ndarray     # Embedding DINOv3 del AnchorTracker
    retry_count: int = 0      # Contador de reintentos

class TrayIdentificationWorker(WorkerThread):
    """
    Worker thread que procesa identificaciones de bandejas nuevas de forma asíncrona.
    - Recibe IdentificationItem de la queue
    - Genera embedding DINOv3 (GPU)
    - Llama a identify_dish() (puede tardar segundos)
    - Actualiza _CAM_STATE con el resultado
    - Emite eventos pendientes acumulados durante la identificación
    """

    def __init__(self, input_queue, events_queue, output_queue=None, waiting_time_if_empty=0.1):
        """
        Parameters
        ----------
        input_queue : Queue
            Cola de entrada con IdentificationItem.
        events_queue : Queue
            Cola para emitir eventos (TOUCH, etc.) cuando se complete la identificación.
        output_queue : None
            No se usa (sink worker).
        waiting_time_if_empty : float
            Tiempo de espera cuando la cola está vacía.
        """
        if output_queue is not None:
            logger.warning(f"[TrayIdentificationWorker] output_queue proporcionada será ignorada")
        super().__init__(input_queue, None, waiting_time_if_empty)
        self.events_queue = events_queue
        logger.info(f"[{self.__class__.__name__}] Started")

    def process(self, item: IdentificationItem) -> None:
        if item is None:
            return None

        # Validación de imagen
        if item.crop_bgr is None or item.crop_bgr.size == 0:
            logger.warning(f"[ASYNC_ID] Cámara {item.cam_code} | Bandeja #{item.tray_id} - Crop inválido/vacío, skipping")
            return None

        # Asegurar memoria contigua para compatibilidad con OpenCV/PyTorch
        item.crop_bgr = np.ascontiguousarray(item.crop_bgr)

        try:
            # Import here to avoid circular dependency
            from usecases.consumption_counter.tray_manager import DishIdManager

            uuid_short = item.tracker_exposed_uuid[:8] if item.tracker_exposed_uuid else 'N/A'
            logger.debug(f"[ASYNC_ID] Cámara {item.cam_code} | Bandeja #{item.tray_id} (UUID:{uuid_short}) | Iniciando identificación...")

            # --- Standard identification path ---
            # La re-identificación visual proactiva ya fue ejecutada en el hilo principal (enqueue_identification)
            # Aquí nos centramos en: generar embedding -> llamar a identify_dish -> actualizar identificación

            # Llamar a identify_dish (PUEDE TARDAR SEGUNDOS)
            result = DishIdManager.identify_dish(
                tray_jpg=item.crop_bgr,
                cam_code=item.cam_code,
                tracker_exposed_uuid=item.tracker_exposed_uuid,
                embedding=item.embedding,  # Usar embedding del AnchorTracker
                tray_jpg_with_margin=item.crop_bgr_with_margin  # Crop con margen para image_url
            )

            if result:
                dish_id = result.get('ID')
                dish_name = result.get('Dishname', 'ERROR')
                known_dish = result.get('known_dish', True)
                embedding = result.get('embedding')
                image_b64 = result.get('image_b64')

                # Actualizar estado de la bandeja
                DishIdManager.update_tray_identification(
                    cam_code=item.cam_code,
                    tray_id=item.tray_id,
                    dish_id=dish_id,
                    dish_name=dish_name,
                    known_dish=known_dish,
                    events_queue=self.events_queue,
                    embedding=embedding,
                    frame_idx=item.frame_idx,
                    tracker_exposed_uuid=item.tracker_exposed_uuid,
                    image_url=image_b64
                )

                # NOTE: Color histograms removed — swap detection handled by AnchorTracker.

                known_str = "" if known_dish else " [NO IDENTIFICADO]"
                logger.info(
                    f"[ASYNC_ID_OK] Cámara {item.cam_code} | Bandeja #{item.tray_id}\n"
                    f"    → Plato: \"{dish_name}\" (ID:{dish_id}){known_str}"
                )
            else:
                # Identificación fallida - marcar como error
                DishIdManager.update_tray_identification(
                    cam_code=item.cam_code,
                    tray_id=item.tray_id,
                    dish_id=None,
                    dish_name="ERROR",
                    known_dish=False,
                    events_queue=self.events_queue,
                    frame_idx=item.frame_idx,
                    tracker_exposed_uuid=item.tracker_exposed_uuid
                )
                logger.warning(f"[ASYNC_ID_FAIL] Cámara {item.cam_code} | Bandeja #{item.tray_id} - Identificación fallida (result={result})")

        except Exception as e:
            import traceback
            logger.error(f"[ASYNC_ID_ERROR] Cámara {item.cam_code} | Bandeja #{item.tray_id} | Error: {e}")
            logger.debug(f"[ASYNC_ID_ERROR] Traceback:\n{traceback.format_exc()}")

            # Re-encolar para reintento (máximo 3 intentos)
            MAX_RETRIES = 3
            if item.retry_count < MAX_RETRIES:
                item.retry_count += 1
                try:
                    self.input_queue.put_nowait(item)
                    logger.info(f"[ASYNC_ID_RETRY] Cámara {item.cam_code} | Bandeja #{item.tray_id} | Reintento {item.retry_count}/{MAX_RETRIES}")
                except queue.Full:
                    logger.warning(f"[ASYNC_ID_RETRY] Cámara {item.cam_code} | Bandeja #{item.tray_id} | Cola llena, no se pudo re-encolar")
            else:
                # Máximo de reintentos alcanzado - marcar como ERROR
                from usecases.consumption_counter.tray_manager import DishIdManager
                DishIdManager.update_tray_identification(
                    cam_code=item.cam_code,
                    tray_id=item.tray_id,
                    dish_id=None,
                    dish_name="ERROR",
                    known_dish=False,
                    events_queue=self.events_queue,
                    frame_idx=item.frame_idx,
                    tracker_exposed_uuid=item.tracker_exposed_uuid
                )
                logger.error(f"[ASYNC_ID_ERROR] Cámara {item.cam_code} | Bandeja #{item.tray_id} | Máximo de reintentos alcanzado, marcando como ERROR")

        return None
