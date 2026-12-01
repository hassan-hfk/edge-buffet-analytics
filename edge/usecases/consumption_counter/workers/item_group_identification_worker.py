"""
Worker thread para registro asíncrono de grupos de items.
"""
from shared.logging_config import get_logger
logger = get_logger("mbo.usecase.consumption")
from shared.system.threading.worker_thread import WorkerThread
from usecases.consumption_counter.item_group_manager import ItemGroupIdentificationItem, ItemGroupManager

class ItemGroupIdentificationWorker(WorkerThread):
    """
    Worker thread que procesa registros de grupos de items de forma asíncrona.
    - Recibe ItemGroupIdentificationItem de la queue
    - Llama a identify_group() (envía EXPOSED para tracking)
    - Actualiza ItemGroupManager con el resultado

    NOTA: Ya NO se emite TRAY_REPLACEMENT. Solo se actualiza el estado local.
    """

    def __init__(self, input_queue, events_queue, output_queue=None, waiting_time_if_empty=0.1):
        if output_queue is not None:
            raise ValueError("ItemGroupIdentificationWorker no necesita output_queue")
        super().__init__(input_queue, None, waiting_time_if_empty)
        self.events_queue = events_queue  # Kept for interface compatibility
        logger.info(f"[{self.__class__.__name__}] Started")

    def process(self, item: ItemGroupIdentificationItem):
        if item is None:
            return None

        try:
            uuid_short = item.tracker_exposed_uuid[:8] if item.tracker_exposed_uuid else 'N/A'
            logger.debug(
                f"[ITEM_GROUP_ID] Cámara {item.cam_code} | Grupo #{item.group_id} "
                f"(UUID:{uuid_short}, {item.item_count} items) | Registrando grupo..."
            )

            # Registrar grupo (envía EXPOSED para tracking, ignora respuesta)
            result = ItemGroupManager.identify_group(
                group_jpg=item.crop_bgr,
                cam_code=item.cam_code,
                tracker_exposed_uuid=item.tracker_exposed_uuid,
                embedding=item.embedding,
                group_jpg_with_margin=item.crop_bgr_with_margin
            )

            if result:
                dish_id = result.get('ID')  # Siempre None
                dish_name = result.get('Dishname', 'UNKNOWN')  # Siempre 'UNKNOWN'
                embedding = result.get('embedding')

                # Actualizar estado del grupo
                ItemGroupManager.update_group_identification(
                    cam_code=item.cam_code,
                    group_id=item.group_id,
                    dish_id=dish_id,
                    dish_name=dish_name,
                    embedding=embedding
                )

                logger.info(
                    f"[ITEM_GROUP_ID_OK] Cámara {item.cam_code} | Grupo #{item.group_id}\n"
                    f"    → {item.item_count} items | UUID:{uuid_short}... (tracking only)"
                )
            else:
                # Registro fallido - marcar como ERROR
                ItemGroupManager.update_group_identification(
                    cam_code=item.cam_code,
                    group_id=item.group_id,
                    dish_id=None,
                    dish_name="ERROR"
                )
                logger.warning(
                    f"[ITEM_GROUP_ID_FAIL] Cámara {item.cam_code} | Grupo #{item.group_id} - Registro fallido"
                )

        except Exception as e:
            import traceback
            import queue
            logger.error(f"[ITEM_GROUP_ID_ERROR] Cámara {item.cam_code} | Grupo #{item.group_id} | Error: {e}")
            logger.debug(f"[ITEM_GROUP_ID_ERROR] Traceback:\n{traceback.format_exc()}")

            # Re-encolar para reintento (máximo 3 intentos)
            MAX_RETRIES = 3
            if item.retry_count < MAX_RETRIES:
                item.retry_count += 1
                try:
                    self.input_queue.put_nowait(item)
                    logger.info(f"[ITEM_GROUP_ID_RETRY] Cámara {item.cam_code} | Grupo #{item.group_id} | Reintento {item.retry_count}/{MAX_RETRIES}")
                except queue.Full:
                    logger.warning(f"[ITEM_GROUP_ID_RETRY] Cámara {item.cam_code} | Grupo #{item.group_id} | Cola llena, no se pudo re-encolar")
            else:
                # Máximo de reintentos alcanzado - marcar como ERROR
                ItemGroupManager.update_group_identification(
                    cam_code=item.cam_code,
                    group_id=item.group_id,
                    dish_id=None,
                    dish_name="ERROR"
                )
                logger.error(f"[ITEM_GROUP_ID_ERROR] Cámara {item.cam_code} | Grupo #{item.group_id} | Máximo de reintentos alcanzado, marcando como ERROR")

        return None
