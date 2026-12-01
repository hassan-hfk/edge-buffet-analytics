from dataclasses import dataclass
from typing import Union
import numpy as np

from shared.logging_config import get_logger
logger = get_logger("mbo.usecase.consumption")
from shared.system.threading.worker_thread import WorkerThread

@dataclass
class RefreshItem:
    """Item para cola de refresh de bandejas."""
    cam_code: str
    tray_id: int
    tracker_exposed_uuid: str            # UUID único de la bandeja
    dish_id: Union[int, str]
    crop_bgr: np.ndarray                 # Crop BGR exacto (para embedding validation)
    crop_bgr_with_margin: np.ndarray     # Crop BGR con 25% margen (para image_url)
    embedding: np.ndarray                # Embedding DINOv3 del AnchorTracker

class TrayRefreshWorker(WorkerThread):
    """
    Worker thread que reemite el evento EXPOSED al backend cada refresh.

    El embedding ya viene actualizado por AnchorTracker; este worker se limita a
    enviar el EXPOSED periódico (fire-and-forget, la respuesta se ignora) para
    que el backend reciba el embedding refrescado y la imagen actual.
    """

    def __init__(self, input_queue, output_queue=None, waiting_time_if_empty=1):
        if output_queue is not None:
            logger.warning(f"[TrayRefreshWorker] output_queue proporcionada será ignorada")
        super().__init__(input_queue, None, waiting_time_if_empty)
        logger.info(f"[{self.__class__.__name__}] Started")

    def process(self, item: RefreshItem):
        if item is None:
            return None

        uuid_short = item.tracker_exposed_uuid[:8] if item.tracker_exposed_uuid else 'N/A'

        if item.crop_bgr is None or item.crop_bgr.size == 0:
            logger.warning(
                f"[REFRESH] Cámara {item.cam_code} | Bandeja #{item.tray_id} (UUID:{uuid_short}) | "
                f"Crop inválido/vacío, skipping"
            )
            return None

        item.crop_bgr = np.ascontiguousarray(item.crop_bgr)

        try:
            from usecases.consumption_counter.tray_manager import DishIdManager
            DishIdManager.identify_dish(
                tray_jpg=item.crop_bgr,
                cam_code=item.cam_code,
                tracker_exposed_uuid=item.tracker_exposed_uuid,
                embedding=item.embedding,
                dish_id=item.dish_id,
                tray_jpg_with_margin=item.crop_bgr_with_margin,
            )
            logger.debug(
                f"[REFRESH] Cámara {item.cam_code} | Bandeja #{item.tray_id} (UUID:{uuid_short}) | "
                f"EXPOSED enviado al backend"
            )
        except Exception as e:
            import traceback
            logger.error(f"[{item.cam_code}][REFRESH] Error reenviando EXPOSED: {e}")
            logger.debug(f"[{item.cam_code}][REFRESH] Traceback:\n{traceback.format_exc()}")

        return None
