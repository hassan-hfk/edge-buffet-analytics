"""
Worker thread para refresh de grupos de items.
Similar a TrayRefreshWorker pero para ItemGroupManager.
"""
from dataclasses import dataclass
from typing import Union
import numpy as np

from shared.logging_config import get_logger
logger = get_logger("mbo.usecase.consumption")
from shared.system.threading.worker_thread import WorkerThread

@dataclass
class ItemGroupRefreshItem:
    """Item para cola de refresh de grupos de items."""
    cam_code: str
    group_id: int                        # tracker_id del grupo
    tracker_exposed_uuid: str            # UUID unico del grupo
    dish_id: Union[int, str]
    crop_bgr: np.ndarray                 # Crop BGR exacto (para embedding validation)
    crop_bgr_with_margin: np.ndarray     # Crop BGR con 25% margen (para image_url)
    item_count: int                      # Cantidad de items en el grupo
    embedding: np.ndarray                # Embedding DINOv3 del AnchorTracker

class ItemGroupRefreshWorker(WorkerThread):
    """
    Worker thread que reemite el evento EXPOSED al backend cada refresh.

    El embedding ya viene actualizado por AnchorTracker; este worker reenvia el
    EXPOSED periodico (fire-and-forget) para que el backend reciba el embedding
    refrescado y la imagen actual del grupo.
    """

    def __init__(self, input_queue, output_queue=None, waiting_time_if_empty=1):
        if output_queue is not None:
            logger.warning(f"[ItemGroupRefreshWorker] output_queue proporcionada sera ignorada")
        super().__init__(input_queue, None, waiting_time_if_empty)
        logger.info(f"[{self.__class__.__name__}] Started")

    def process(self, item: ItemGroupRefreshItem):
        if item is None:
            return None

        uuid_short = item.tracker_exposed_uuid[:8] if item.tracker_exposed_uuid else 'N/A'

        if item.crop_bgr is None or item.crop_bgr.size == 0:
            logger.warning(
                f"[ITEM_GROUP_REFRESH] Camara {item.cam_code} | Grupo #{item.group_id} (UUID:{uuid_short}) | "
                f"Crop invalido/vacio, skipping"
            )
            return None

        item.crop_bgr = np.ascontiguousarray(item.crop_bgr)

        try:
            from usecases.consumption_counter.item_group_manager import ItemGroupManager
            ItemGroupManager.identify_group(
                group_jpg=item.crop_bgr,
                cam_code=item.cam_code,
                tracker_exposed_uuid=item.tracker_exposed_uuid,
                embedding=item.embedding,
                group_jpg_with_margin=item.crop_bgr_with_margin,
            )
            logger.debug(
                f"[ITEM_GROUP_REFRESH] Camara {item.cam_code} | Grupo #{item.group_id} ({item.item_count} items) "
                f"(UUID:{uuid_short}) | EXPOSED enviado al backend"
            )
        except Exception as e:
            import traceback
            logger.error(f"[{item.cam_code}][ITEM_GROUP_REFRESH] Error reenviando EXPOSED: {e}")
            logger.debug(f"[{item.cam_code}][ITEM_GROUP_REFRESH] Traceback:\n{traceback.format_exc()}")

        return None
