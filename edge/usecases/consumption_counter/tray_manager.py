import os
import io
import cv2
import base64
import threading
import uuid
import numpy as np
from PIL import Image as PILImage
from typing import Dict, Optional, Any, Union, List

from shared.logging_config import get_logger
logger = get_logger("mbo.usecase.consumption")
from shared.embedding.dinov3_feature_extractor import Dinov3FeatureExtractor
from shared.events.event_sender_worker import EventType, Event
from shared.system.dish_logger import dish_logger

# Type alias para dish_id que puede ser int o UUID string
DishId = Union[int, str]

class DishIdManager:
    """
    Class used to manage dish IDs associated with trays in a camera's state. Every tray has a unique dish ID based on the menu.
    The dish ID is assigned when a tray is identified, and it can be retrieved later using the tray ID.

    Note: dish_id can be either an integer (e.g., 123) or a UUID string.
    Note: tracker_exposed_uuid is a persistent UUID (uuid4) for each physical tray, generated when first detected.

    ESTRUCTURA UNIFICADA (2026-02-10):
    _TRAY_STATE indexada por tracker_exposed_uuid con campo 'active' para distinguir bandejas visibles de históricas.
    Esto permite que refresh actualice el mismo embedding usado por RE-ID.
    """
    # Estructura unificada: { cam_code: { tracker_exposed_uuid: TrayEntry } }
    #   'tracker_exposed_uuid': str,           # Clave primaria (UUID persistente)
    #   'tray_id': int,             # ID de ByteTrack (cambia al re-trackear)
    #   'dish_id': int|str,         # ID del plato
    #   'dish_name': str,
    #   'known_dish': bool,
    #   'pending': bool,
    #   'active': bool,             # True=visible, False=desaparecida
    #   'last_seen_frame': int,
    #   'last_bbox': list,
    #   'embedding': np.ndarray,
    #   'disappeared_frame': int,   # Frame cuando active pasó a False (None si active)
    #   'asset_type': str,
    #   'color_hist': np.ndarray,   # Para swap detection
    #   'frames_since_refresh': int,# Para periodic refresh
    #   # --- Fast replacement fields ---
    #   'home_bbox': list,          # Posición estable/ancla (se actualiza cuando está quieta)
    #   'max_drift_from_home': float,  # Máxima distancia del centro desde home_bbox
    #   'moved_before_vanish': bool,   # True si se movió antes de desaparecer
    #   'stability_counter': int,      # Frames consecutivos sin movimiento (drift < 0.02)
    # }
    _TRAY_STATE: Dict[str, Dict[str, dict]] = {}
    # Cola de eventos pendientes por bandeja (para enviar cuando se complete identificación)
    # { cam_code: { tray_id: [Event, ...] } }
    _PENDING_EVENTS: Dict[str, Dict[int, List[Event]]] = {}
    # Cola de replacements completados que necesitan clear_replacement_pending en tracker
    # [(cam_code, anchor_id), ...]
    _COMPLETED_REPLACEMENTS: List[tuple] = []
    # Lock para thread-safety en accesos a _TRAY_STATE y _PENDING_EVENTS
    _STATE_LOCK = threading.RLock()
    extractor = None  # Lazy load - EmbeddingService handles DINOv3

    # --- HELPER FUNCTIONS ---

    @classmethod
    def _get_tray_by_uuid(cls, cam_code: str, tracker_exposed_uuid: str) -> Optional[dict]:
        """Retorna la entrada de bandeja por UUID, o None si no existe."""
        return cls._TRAY_STATE.get(str(cam_code), {}).get(tracker_exposed_uuid)

    @classmethod
    def _get_active_trays(cls, cam_code: str) -> List[dict]:
        """Retorna lista de bandejas activas (visibles) para una cámara."""
        return [e for e in cls._TRAY_STATE.get(str(cam_code), {}).values() if e.get('active')]

    @classmethod
    def _get_inactive_trays(cls, cam_code: str) -> List[dict]:
        """Retorna lista de bandejas inactivas (históricas) para una cámara."""
        return [e for e in cls._TRAY_STATE.get(str(cam_code), {}).values() if not e.get('active')]

    @classmethod
    def _get_active_tray_by_tray_id(cls, cam_code: str, tray_id: int) -> Optional[dict]:
        """Busca una bandeja por su tray_id (ID de AnchorTracker).

        Prioridad de búsqueda:
        1. Entrada activa con ese tray_id
        2. Entrada inactiva con ese tray_id (fallback para evitar 'tray#n')

        El fallback es necesario porque puede haber desincronización temporal
        entre el tracker (que devuelve el track) y DishIdManager (que marca
        la entrada como inactive por desaparición momentánea).
        """
        tid = int(tray_id)
        inactive_fallback = None
        for entry in cls._TRAY_STATE.get(str(cam_code), {}).values():
            if entry.get('tray_id') == tid:
                if entry.get('active'):
                    return entry
                # Guardar entrada inactiva como fallback
                if inactive_fallback is None:
                    inactive_fallback = entry
        return inactive_fallback

    @classmethod
    def _ensure_cam_state(cls, cam_code: str) -> Dict[str, dict]:
        """Asegura que existe el dict para una cámara y lo retorna."""
        cam_code = str(cam_code)
        if cam_code not in cls._TRAY_STATE:
            cls._TRAY_STATE[cam_code] = {}
        return cls._TRAY_STATE[cam_code]

    @classmethod
    def reset_all_state(cls):
        """Limpia todo el estado de todas las cámaras. Usado al cambiar de turno."""
        with cls._STATE_LOCK:
            cls._TRAY_STATE.clear()
            cls._PENDING_EVENTS.clear()
            cls._COMPLETED_REPLACEMENTS.clear()
        logger.info("[DishIdManager] All state cleared")

    @classmethod
    def drain_completed_replacements(cls) -> List[tuple]:
        """
        Obtiene y limpia la lista de replacements completados.
        Usado por UseCase para llamar a tracker.clear_replacement_pending().

        Returns
        -------
        List[tuple]
            Lista de (cam_code, anchor_id) que completaron re-identificación.
        """
        with cls._STATE_LOCK:
            completed = cls._COMPLETED_REPLACEMENTS.copy()
            cls._COMPLETED_REPLACEMENTS.clear()
        return completed

    @classmethod
    def sync_with_tracker(cls, tracker, cam_code: str, live_anchor_ids: set, frame_idx: int):
        """
        Synchronize _TRAY_STATE with the AnchorTracker state.
        Called every frame from _run_asset_pipeline().

        - Updates last_bbox of active entries from tracker's EMA bbox
        - Marks entries as inactive when their anchor becomes DORMANT or is destroyed
        """
        cam_code = str(cam_code)
        with cls._STATE_LOCK:
            cam_state = cls._TRAY_STATE.get(cam_code, {})

            # Skip deactivation if no live anchors (tracker warm-up or no detections)
            # This prevents mass deactivation during startup or frame drops
            if not live_anchor_ids:
                return

            for tracker_exposed_uuid, entry in list(cam_state.items()):
                aid = entry.get('tray_id')
                if aid is None:
                    continue

                if entry.get('active'):
                    # --- ACTIVE entry ---
                    if aid in live_anchor_ids:
                        # Anchor is CONFIRMED and matched this frame — update bbox
                        anchor_state = tracker.get_anchor_state(aid)
                        if anchor_state:
                            entry['last_bbox'] = anchor_state['bbox'].tolist()
                            entry['last_seen_frame'] = frame_idx
                    else:
                        # anchor_id not in live output → check if dormant or destroyed
                        anchor_state = tracker.get_anchor_state(aid)
                        if anchor_state is None or anchor_state['state'] == 'dormant':
                            entry['active'] = False
                            entry['disappeared_frame'] = (
                                anchor_state['disappeared_frame'] if anchor_state else frame_idx
                            )
                else:
                    # --- INACTIVE entry: check if anchor was reactivated (DORMANT→CONFIRMED) ---
                    if aid in live_anchor_ids:
                        anchor_state = tracker.get_anchor_state(aid)
                        if anchor_state and anchor_state['state'] == 'confirmed':
                            # Reactivar la entry
                            # NOTA: La decisión REPLACEMENT vs REACTIVATED ahora se hace en AnchorTracker
                            # DishIdManager solo actualiza estado básico
                            entry['active'] = True
                            entry['last_bbox'] = anchor_state['bbox'].tolist()
                            entry['last_seen_frame'] = frame_idx
                            entry['disappeared_frame'] = None

    @classmethod
    def update_tracker_exposed_uuid(cls, cam_code: str, anchor_id: int, new_uuid: str) -> bool:
        """
        Actualiza el tracker_exposed_uuid para un anchor cuando AnchorTracker detecta REPLACEMENT.

        Args:
            cam_code: Código de cámara
            anchor_id: ID del anchor en el tracker
            new_uuid: Nuevo UUID generado por AnchorTracker

        Returns:
            True si se actualizó, False si no se encontró el entry
        """
        cam_code = str(cam_code)
        with cls._STATE_LOCK:
            cam_state = cls._TRAY_STATE.get(cam_code, {})
            for old_uuid, entry in list(cam_state.items()):
                if entry.get('tray_id') == anchor_id:
                    # Mover entry al nuevo UUID
                    moved_entry = cam_state.pop(old_uuid)
                    moved_entry['tracker_exposed_uuid'] = new_uuid
                    moved_entry['replacement_emitted'] = True
                    cam_state[new_uuid] = moved_entry
                    logger.info(
                        f"[DishIdManager] Cámara {cam_code} | Anchor #{anchor_id} "
                        f"UUID actualizado: {old_uuid[:8]}... -> {new_uuid[:8]}..."
                    )
                    return True
        return False

    @classmethod
    def mark_for_reidentification(
        cls,
        cam_code: str,
        anchor_id: int,
        new_uuid: str,
        similarity: Optional[float] = None,
        frames_missing: int = 0,
        old_tracker_exposed_uuid: Optional[str] = None,
    ) -> bool:
        """
        Marca un anchor para re-identificación cuando hay LOW_SIMILARITY_REACTIVATION.

        NOTA: Ya NO se emite TRAY_REPLACEMENT. Solo se actualiza el estado local.

        Args:
            cam_code: Código de cámara
            anchor_id: ID del anchor en el tracker
            new_uuid: Nuevo UUID generado por AnchorTracker
            similarity: Similarity del AnchorTracker (para logging)
            frames_missing: Frames que estuvo DORMANT (para logging)
            old_tracker_exposed_uuid: UUID anterior (legacy, no longer used)

        Returns:
            True si se marcó para re-identificación, False si no se encontró el entry
        """
        cam_code = str(cam_code)
        with cls._STATE_LOCK:
            cam_state = cls._TRAY_STATE.get(cam_code, {})
            for old_uuid, entry in list(cam_state.items()):
                if entry.get('tray_id') == anchor_id:
                    old_dish_name = entry.get('dish_name')
                    old_bbox = entry.get('last_bbox')
                    last_seen_frame = entry.get('last_seen_frame', 0)

                    # Mantener la entrada antigua como INACTIVA
                    entry['active'] = False
                    entry['disappeared_frame'] = last_seen_frame
                    entry['tray_id'] = None  # Desasociar del anchor_id

                    # Crear NUEVA entrada para el nuevo UUID
                    new_entry = {
                        "tray_id": anchor_id,
                        "tracker_exposed_uuid": new_uuid,
                        "dish_id": None,
                        "dish_name": None,
                        "known_dish": False,
                        "pending": True,
                        "active": True,
                        "last_seen_frame": last_seen_frame,
                        "last_bbox": old_bbox,
                        "disappeared_frame": None,
                        "asset_type": entry.get('asset_type', 'tray'),
                        "frames_since_refresh": 0,
                        "needs_reident": True,  # Flag para re-encolar en _run_asset_pipeline
                        "embedding": None,  # Se generará nuevo embedding
                    }
                    cam_state[new_uuid] = new_entry

                    sim_str = f"{similarity:.3f}" if similarity is not None else "N/A"
                    logger.info(
                        f"[DishIdManager] Cámara {cam_code} | Anchor #{anchor_id} "
                        f"RE-IDENTIFICACIÓN: {old_dish_name} -> pending (sim={sim_str}, frames_missing={frames_missing})\n"
                        f"    → Entrada antigua {old_uuid[:8]}... marcada INACTIVA\n"
                        f"    → Nueva entrada {new_uuid[:8]}... creada como PENDING"
                    )
                    return True
        return False

    @classmethod
    def unload_extractor(cls):
        """Descarga el modelo DINOv3 de GPU."""
        if cls.extractor is not None:
            Dinov3FeatureExtractor._instance = None
            del cls.extractor
            cls.extractor = None
            logger.info("[DishIdManager] DINOv3 extractor unloaded")

    @classmethod
    def reload_extractor(cls):
        """Recarga el modelo DINOv3 en GPU."""
        if cls.extractor is None:
            cls.extractor = Dinov3FeatureExtractor()
            logger.info("[DishIdManager] DINOv3 extractor reloaded")

    @classmethod
    def get_dish_id_for_tray(cls, cam_code: str, tray_id: int) -> Optional[DishId]:
        """Devuelve el dish_id para tray_id en cam_code, o None si no existe."""
        entry = cls._get_active_tray_by_tray_id(str(cam_code), tray_id)
        return entry.get('dish_id') if entry else None

    @classmethod
    def get_dish_name_for_tray(cls, cam_code: str, tray_id: int) -> Optional[str]:
        """Devuelve el dish_name para tray_id en cam_code, o None si no existe."""
        entry = cls._get_active_tray_by_tray_id(str(cam_code), tray_id)
        return entry.get('dish_name') if entry else None

    @classmethod
    def get_dish_known_for_tray(cls, cam_code: str, tray_id: int) -> Optional[bool]:
        """Devuelve True si el plato fue identificado, False si no, None si no existe el tray."""
        entry = cls._get_active_tray_by_tray_id(str(cam_code), tray_id)
        return entry.get('known_dish', True) if entry else None

    @classmethod
    def get_tracker_exposed_uuid_for_tray(cls, cam_code: str, tray_id: int) -> Optional[str]:
        """Devuelve el tracker_exposed_uuid para tray_id en cam_code, o None si no existe."""
        entry = cls._get_active_tray_by_tray_id(str(cam_code), tray_id)
        return entry.get('tracker_exposed_uuid') if entry else None

    @classmethod
    def diagnose_tray_lookup(cls, cam_code: str, tray_id: int) -> str:
        """Por que no hay tracker_exposed_uuid para este anchor. Para el aviso del
        emisor de consumo: sin esto, la perdida solo se ve como un 400 del backend
        enterrado en una linea INFO, y no se sabe cual de los tres casos es.

        Devuelve: 'ok' | 'sin_entrada' | 'inactiva_sin_uuid' | 'activa_sin_uuid'
        """
        tid = int(tray_id)
        with cls._STATE_LOCK:
            entries = [e for e in cls._TRAY_STATE.get(str(cam_code), {}).values()
                       if e.get('tray_id') == tid]
        if not entries:
            return "sin_entrada"
        activa = next((e for e in entries if e.get('active')), None)
        elegida = activa or entries[0]
        if elegida.get('tracker_exposed_uuid'):
            return "ok"
        return "activa_sin_uuid" if activa else "inactiva_sin_uuid"

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Calcula similaridad coseno entre dos vectores."""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    @staticmethod
    def _calculate_iou(bbox1: list, bbox2: list) -> float:
        """Calcula IoU entre dos bounding boxes [x1, y1, x2, y2]."""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])

        if x2 <= x1 or y2 <= y1:
            return 0.0

        intersection = (x2 - x1) * (y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection

        if union <= 0:
            return 0.0
        return intersection / union

    @staticmethod
    def _center_distance_ratio(bbox1: list, bbox2: list) -> float:
        """
        Distancia entre centros normalizada por la diagonal promedio de ambos bboxes.
        Retorna un ratio: 0.0 = mismo centro, 1.0 = separados una diagonal de bbox.
        """
        cx1 = (bbox1[0] + bbox1[2]) / 2
        cy1 = (bbox1[1] + bbox1[3]) / 2
        cx2 = (bbox2[0] + bbox2[2]) / 2
        cy2 = (bbox2[1] + bbox2[3]) / 2
        dist = ((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2) ** 0.5

        d1 = ((bbox1[2] - bbox1[0]) ** 2 + (bbox1[3] - bbox1[1]) ** 2) ** 0.5
        d2 = ((bbox2[2] - bbox2[0]) ** 2 + (bbox2[3] - bbox2[1]) ** 2) ** 0.5
        avg_diag = (d1 + d2) / 2

        if avg_diag <= 0:
            return float('inf')
        return float(dist / avg_diag)

    # NOTA: _update_dish_position_history eliminada - ya no es necesaria con estructura unificada
    # NOTA: _mark_dish_position_disappeared eliminada - ahora se usa entry['active'] = False

    @classmethod
    def _check_for_active_duplicate(
        cls,
        cam_code: str,
        dish_id: Union[int, str],
        current_tracker_exposed_uuid: str,
        current_bbox: list,
        current_embedding: Optional[np.ndarray],
    ) -> Optional[str]:
        """
        Verifica si ya existe otra bandeja ACTIVA con el mismo dish_id y posición cercana.
        Esto detecta fragmentación de tracks donde el AnchorTracker creó múltiples
        anchors para la misma bandeja física.

        Si se detecta un duplicado, retorna el UUID del duplicado a eliminar.
        El criterio es: eliminar el que tiene tray_id más alto (más reciente).

        Returns
        -------
        str or None
            UUID de la bandeja duplicada a eliminar, o None si no hay duplicado.
        """
        from shared.system.env import env
        cam_code = str(cam_code)
        iou_threshold = env.TRACK_DEDUP_IOU_THRESHOLD

        if dish_id is None or current_bbox is None:
            return None

        with cls._STATE_LOCK:
            cam_state = cls._TRAY_STATE.get(cam_code, {})
            candidates = []

            for uuid_key, entry in cam_state.items():
                # Solo considerar otras bandejas ACTIVAS con el mismo dish_id
                if uuid_key == current_tracker_exposed_uuid:
                    continue
                if not entry.get('active'):
                    continue
                if entry.get('dish_id') != dish_id:
                    continue
                if entry.get('pending'):
                    continue  # No deduplicar contra bandejas pendientes

                other_bbox = entry.get('last_bbox')
                if not other_bbox:
                    continue

                # Verificar IoU
                iou = cls._calculate_iou(current_bbox, other_bbox)
                if iou >= iou_threshold:
                    candidates.append((uuid_key, entry, iou))

            if not candidates:
                return None

            # Si hay múltiples candidatos, elegir el de mayor IoU
            candidates.sort(key=lambda x: x[2], reverse=True)
            dup_uuid, dup_entry, dup_iou = candidates[0]

            # Decidir cuál eliminar: el que tiene tray_id más alto (más reciente)
            current_entry = cam_state.get(current_tracker_exposed_uuid, {})
            current_tray_id = current_entry.get('tray_id', float('inf'))
            dup_tray_id = dup_entry.get('tray_id', 0)

            if current_tray_id > dup_tray_id:
                # Eliminar el actual (más reciente)
                uuid_to_remove = current_tracker_exposed_uuid
                uuid_to_keep = dup_uuid
            else:
                # Eliminar el duplicado
                uuid_to_remove = dup_uuid
                uuid_to_keep = current_tracker_exposed_uuid

            logger.info(
                f"[DEDUP_ACTIVE] Cámara {cam_code} | Detectado duplicado activo\n"
                f"    → Eliminando: {uuid_to_remove[:8]} (tray_id={cam_state.get(uuid_to_remove, {}).get('tray_id')})\n"
                f"    → Manteniendo: {uuid_to_keep[:8]} (tray_id={cam_state.get(uuid_to_keep, {}).get('tray_id')})\n"
                f"    → dish_id={dish_id}, IoU={dup_iou:.3f}"
            )

            return uuid_to_remove

    # NOTE: _check_for_tray_replacement_or_reuse() REMOVED
    # AnchorTracker now handles REPLACEMENT detection via LOW_SIMILARITY_REACTIVATION event.
    # TRAY_REPLACEMENT is emitted by update_tray_identification() after dish_id is known.

    @classmethod
    def is_pending(cls, cam_code: str, tray_id: int) -> bool:
        """
        Verifica si una bandeja está pendiente de identificación.

        Returns
        -------
        bool
            True si la bandeja está en estado pendiente, False en caso contrario.
        """
        entry = cls._get_active_tray_by_tray_id(str(cam_code), tray_id)
        return entry.get('pending', False) if entry else False

    @classmethod
    def needs_reidentification(cls, cam_code: str, tray_id: int) -> bool:
        """
        Verifica si una bandeja necesita re-identificación.

        Una bandeja necesita re-identificación cuando:
        - pending=True (marcada para identificación)
        - dish_id=None (sin identificar)
        - needs_reident=True (flag específico de REPLACEMENT)

        Returns
        -------
        bool
            True si necesita re-identificación, False en caso contrario.
        """
        entry = cls._get_active_tray_by_tray_id(str(cam_code), tray_id)
        if entry is None:
            return False
        return entry.get('needs_reident', False)

    @classmethod
    def add_pending_event(cls, cam_code: str, tray_id: int, event: Event) -> None:
        """
        Añade un evento a la cola de pendientes para una bandeja.
        Se usará cuando la bandeja esté siendo identificada y ocurra un evento de consumo.

        Parameters
        ----------
        cam_code : str
            Código de cámara.
        tray_id : int
            ID de la bandeja.
        event : Event
            Evento a encolar (típicamente TOUCH).
        """
        cam_key = str(cam_code)
        tid = int(tray_id)
        with cls._STATE_LOCK:
            if cam_key not in cls._PENDING_EVENTS:
                cls._PENDING_EVENTS[cam_key] = {}
            if tid not in cls._PENDING_EVENTS[cam_key]:
                cls._PENDING_EVENTS[cam_key][tid] = []

            # Deduplication: Check if a similar event already exists
            pending_list = cls._PENDING_EVENTS[cam_key][tid]
            event_tracker_exposed_uuid = getattr(event, 'tracker_exposed_uuid', None)
            event_utensil_kind = getattr(event, 'utensil_kind', None)

            for existing_event in pending_list:
                # Compare by event_type, tracker_exposed_uuid, utensil_kind and position_id to detect duplicates
                existing_tracker_exposed_uuid = getattr(existing_event, 'tracker_exposed_uuid', None)
                existing_utensil_kind = getattr(existing_event, 'utensil_kind', None)
                existing_position_id = getattr(existing_event, 'position_id', None)
                event_position_id = getattr(event, 'position_id', None)

                if (existing_event.event_type == event.event_type and
                    existing_tracker_exposed_uuid == event_tracker_exposed_uuid and
                    existing_utensil_kind == event_utensil_kind and
                    existing_position_id == event_position_id):
                    return  # Skip duplicate

            # Not a duplicate - add to pending list
            pending_list.append(event)

    @classmethod
    def flush_pending_events(cls, cam_code: str, tray_id: int, dish_id: DishId, dish_name: str, events_queue) -> int:
        """
        Procesa y envía todos los eventos pendientes para una bandeja.
        Completa cada evento con el dish_id/dish_name recién identificado y lo envía a la cola.

        Parameters
        ----------
        cam_code : str
            Código de cámara.
        tray_id : int
            ID de la bandeja.
        dish_id : DishId
            ID del plato identificado.
        dish_name : str
            Nombre del plato identificado.
        events_queue : Queue
            Cola donde enviar los eventos.

        Returns
        -------
        int
            Número de eventos procesados.
        """
        cam_key = str(cam_code)
        tid = int(tray_id)
        processed = 0

        with cls._STATE_LOCK:
            if cam_key not in cls._PENDING_EVENTS:
                return 0
            if tid not in cls._PENDING_EVENTS[cam_key]:
                return 0
            pending_list = cls._PENDING_EVENTS[cam_key].pop(tid, [])

        # Procesar fuera del lock para evitar bloqueos
        for event in pending_list:
            # Actualizar el evento con el dish_id correcto, preservando utensil_kind y tracker_exposed_uuid
            updated_event = Event(
                event_type=event.event_type,
                position_id=event.position_id,
                tray_id=event.tray_id,
                tracker_exposed_uuid=event.tracker_exposed_uuid,
                dish_id=dish_id,
                extra_data=dict(event.extra_data) if event.extra_data else {}
            )
            try:
                events_queue.put_nowait(updated_event)
                processed += 1
                tracker_exposed_uuid_short = event.tracker_exposed_uuid[:8] if getattr(event, 'tracker_exposed_uuid', None) else 'N/A'
                logger.info(
                    f"[PENDING_EVENT_SENT] Cámara {cam_code} | Bandeja #{tray_id} (UUID:{tracker_exposed_uuid_short})\n"
                    f"    → Evento {event.event_type.value} enviado con dish_id={dish_id} \"{dish_name}\""
                )
            except Exception as e:
                logger.warning(f"[PENDING_EVENT_ERROR] Cámara {cam_code} | Error enviando evento pendiente: {e}")

        return processed

    @classmethod
    def enqueue_identification(
        cls,
        identification_queue,
        events_queue,
        frame_bgr,
        bbox_xyxy,
        tray_id: int,
        cam_code: str,
        frame_idx: int,
        embedding: np.ndarray,
        asset_type: str = "tray",
        tracker_exposed_uuid: Optional[str] = None
    ) -> bool:
        """
        Registra una bandeja/botella como pendiente y encola para identificación asíncrona.

        Con AnchorTracker, NO hay re-ID aquí. El tracker ya decidió si es ancla nueva
        o reactivada (DORMANT→CONFIRMED). Este método solo:
        1. Genera crop + image_url para el worker de identificación
        2. Registra la entrada como pending en _TRAY_STATE
        3. Encola IdentificationItem

        Parameters
        ----------
        identification_queue : Queue
            Cola donde encolar el IdentificationItem.
        events_queue : Queue
            Cola para emitir eventos (no usada aquí, mantenida por interfaz).
        frame_bgr : np.ndarray
            Frame BGR completo (fullres).
        bbox_xyxy : list
            Bounding box [x1, y1, x2, y2] en coordenadas YOLO.
        tray_id : int
            ID del tracker (anchor_id estable del AnchorTracker).
        cam_code : str
            Código de cámara.
        frame_idx : int
            Índice del frame actual.
        asset_type : str
            Tipo de asset ("tray" o "bottle").
        tracker_exposed_uuid : str or None
            UUID del tracker (si se provee, se usa en lugar de generar uno nuevo).

        Returns
        -------
        bool
            True si se encoló correctamente, False si hubo error.
        """
        from usecases.consumption_counter.workers.tray_identification_worker import IdentificationItem
        from shared.utils.crop_utils import crop_bbox_exact, crop_bbox_for_display

        cam_code = str(cam_code)
        tid = int(tray_id)

        # Constantes YOLO (definidas en yolo_wrapper.py)
        YOLO_W, YOLO_H = 576, 320

        # Generar DOS crops:
        # 1. Crop exacto (sin margen) - para embedding
        # 2. Crop con 25% margen - para image_url (contexto visual)
        if frame_bgr is None:
            logger.warning(f"[ASYNC_ENQUEUE] Cámara {cam_code} | Bandeja #{tid} - No hay frame disponible")
            return False

        crop = crop_bbox_exact(frame_bgr, list(bbox_xyxy), source_resolution=(YOLO_W, YOLO_H))
        crop_with_margin = crop_bbox_for_display(frame_bgr, list(bbox_xyxy), source_resolution=(YOLO_W, YOLO_H))

        if crop is None:
            logger.warning(f"[ASYNC_ENQUEUE] Cámara {cam_code} | Bandeja #{tid} - Crop inválido")
            return False

        # Use provided UUID or generate new one
        tracker_exposed_uuid_to_use = tracker_exposed_uuid if tracker_exposed_uuid else str(uuid.uuid4())

        # Registrar bandeja como pendiente en _TRAY_STATE
        with cls._STATE_LOCK:
            existing = cls._get_active_tray_by_tray_id(cam_code, tid)
            if existing:
                logger.debug(f"[ASYNC_ENQUEUE] Cámara {cam_code} | Bandeja #{tid} ya existe activa")
                return False

            cam_state = cls._ensure_cam_state(cam_code)
            cam_state[tracker_exposed_uuid_to_use] = {
                "tray_id": tid,
                "tracker_exposed_uuid": tracker_exposed_uuid_to_use,
                "dish_id": None,
                "dish_name": "IDENTIFICANDO...",
                "known_dish": False,
                "pending": True,
                "active": True,
                "last_seen_frame": frame_idx,
                "last_bbox": list(bbox_xyxy),
                "disappeared_frame": None,
                "asset_type": asset_type,
                "frames_since_refresh": 0,
                "replacement_emitted": False,
            }

        # Crear item y encolar
        item = IdentificationItem(
            cam_code=cam_code,
            tray_id=tid,
            tracker_exposed_uuid=tracker_exposed_uuid_to_use,
            crop_bgr=crop,
            crop_bgr_with_margin=crop_with_margin,
            bbox_xyxy=list(bbox_xyxy),
            frame_idx=frame_idx,
            embedding=embedding
        )

        try:
            identification_queue.put_nowait(item)
            logger.debug(f"[ASYNC_ENQUEUE] Cámara {cam_code} | Bandeja #{tid} (UUID:{tracker_exposed_uuid_to_use[:8]}...) encolada para identificación")
            return True
        except Exception as e:
            logger.warning(f"[ASYNC_ENQUEUE] Cámara {cam_code} | Error encolando bandeja #{tid}: {e}")
            with cls._STATE_LOCK:
                cam_st = cls._TRAY_STATE.get(cam_code, {})
                if tracker_exposed_uuid_to_use in cam_st:
                    del cam_st[tracker_exposed_uuid_to_use]
            return False

    @classmethod
    def enqueue_reidentification(
        cls,
        identification_queue,
        events_queue,
        frame_bgr,
        bbox_xyxy,
        tray_id: int,
        cam_code: str,
        frame_idx: int,
        embedding: np.ndarray,
        asset_type: str = "tray"
    ) -> bool:
        """
        Re-encola una bandeja para identificación después de un REPLACEMENT.

        Similar a enqueue_identification pero:
        - Usa la entrada existente en _TRAY_STATE (no crea nueva)
        - Limpia el flag needs_reident
        - Actualiza dish_name a "IDENTIFICANDO..."

        Returns
        -------
        bool
            True si se encoló correctamente, False si hubo error.
        """
        from usecases.consumption_counter.workers.tray_identification_worker import IdentificationItem
        from shared.utils.crop_utils import crop_bbox_exact, crop_bbox_for_display

        cam_code = str(cam_code)
        tid = int(tray_id)

        # Constantes YOLO
        YOLO_W, YOLO_H = 576, 320

        # Buscar entrada existente
        entry = cls._get_active_tray_by_tray_id(cam_code, tid)
        if entry is None:
            logger.warning(f"[REIDENT_ENQUEUE] Cámara {cam_code} | Bandeja #{tid} no encontrada")
            return False

        tracker_exposed_uuid = entry.get('tracker_exposed_uuid')
        if not tracker_exposed_uuid:
            logger.warning(f"[REIDENT_ENQUEUE] Cámara {cam_code} | Bandeja #{tid} sin UUID")
            return False

        # Generar DOS crops:
        # 1. Crop exacto (sin margen) - para embedding
        # 2. Crop con 25% margen - para image_url (contexto visual)
        if frame_bgr is None:
            logger.warning(f"[REIDENT_ENQUEUE] Cámara {cam_code} | Bandeja #{tid} - No hay frame disponible")
            return False

        crop = crop_bbox_exact(frame_bgr, list(bbox_xyxy), source_resolution=(YOLO_W, YOLO_H))
        crop_with_margin = crop_bbox_for_display(frame_bgr, list(bbox_xyxy), source_resolution=(YOLO_W, YOLO_H))

        if crop is None:
            logger.warning(f"[REIDENT_ENQUEUE] Cámara {cam_code} | Bandeja #{tid} - Crop inválido")
            return False

        # Actualizar estado de la entrada
        with cls._STATE_LOCK:
            entry['dish_name'] = "IDENTIFICANDO..."
            entry['needs_reident'] = False  # Limpiar flag
            entry['last_bbox'] = list(bbox_xyxy)
            entry['last_seen_frame'] = frame_idx

        # Crear item y encolar
        item = IdentificationItem(
            cam_code=cam_code,
            tray_id=tid,
            tracker_exposed_uuid=tracker_exposed_uuid,
            crop_bgr=crop,
            crop_bgr_with_margin=crop_with_margin,
            bbox_xyxy=list(bbox_xyxy),
            frame_idx=frame_idx,
            embedding=embedding
        )

        try:
            identification_queue.put_nowait(item)
            logger.debug(f"[REIDENT_ENQUEUE] Cámara {cam_code} | Bandeja #{tid} (UUID:{tracker_exposed_uuid[:8]}...) re-encolada para identificación")
            return True
        except Exception as e:
            logger.warning(f"[REIDENT_ENQUEUE] Cámara {cam_code} | Error encolando bandeja #{tid}: {e}")
            return False

    @classmethod
    def update_tray_identification(
        cls,
        cam_code: str,
        tray_id: int,
        dish_id: Optional[DishId],
        dish_name: str,
        known_dish: bool,
        events_queue,
        embedding: Optional[np.ndarray] = None,
        frame_idx: int = 0,
        tracker_exposed_uuid: Optional[str] = None,
        image_url: Optional[str] = None
    ) -> None:
        """
        Actualiza el estado de una bandeja cuando se completa el registro asíncrono.

        NOTA: Ya NO se emiten eventos TRAY_REPLACEMENT. Esta función solo actualiza
        el estado local de la bandeja.

        Parameters
        ----------
        cam_code : str
            Código de cámara.
        tray_id : int
            ID de la bandeja (volátil, puede haber cambiado).
        dish_id : DishId or None
            ID del plato (siempre None ahora - no se obtiene del backend).
        dish_name : str
            Nombre del plato ("UNKNOWN" siempre).
        known_dish : bool
            True si fue identificado (siempre False ahora).
        events_queue : Queue
            Cola para emitir eventos (ya no se usa para TRAY_REPLACEMENT).
        embedding : np.ndarray or None
            Embedding DINOv3 para tracking visual.
        frame_idx : int
            Índice del frame actual.
        tracker_exposed_uuid : str or None
            UUID persistente de la bandeja.
        image_url : str or None
            Legacy parameter, no longer used.
        """
        cam_code = str(cam_code)
        tid = int(tray_id)
        uuid_short = tracker_exposed_uuid[:8] if tracker_exposed_uuid else 'N/A'
        logger.debug(
            f"[UPDATE_TRAY_ID] Cámara {cam_code} | Bandeja #{tid} (UUID:{uuid_short}) | Actualizando estado...\n"
            f"    → dish_id={dish_id}, dish_name={dish_name}, known_dish={known_dish}"
        )

        with cls._STATE_LOCK:
            # Buscar primero por tracker_exposed_uuid (estable) y después por tray_id (volátil)
            tray_item = None
            if tracker_exposed_uuid:
                tray_item = cls._get_tray_by_uuid(cam_code, tracker_exposed_uuid)
            if tray_item is None:
                tray_item = cls._get_active_tray_by_tray_id(cam_code, tid)

            if tray_item:
                # Actualizar datos locales
                tray_item['dish_id'] = dish_id
                tray_item['dish_name'] = dish_name
                tray_item['known_dish'] = known_dish
                tray_item['pending'] = False
                tray_item['frames_since_refresh'] = 0
                if embedding is not None:
                    tray_item['embedding'] = embedding

                logger.debug(
                    f"[UPDATE_TRAY_ID] Cámara {cam_code} | Bandeja #{tid} (UUID:{uuid_short}) | "
                    f"Estado actualizado: dish_name={dish_name}"
                )
            else:
                # La bandeja ya no está en el estado (desapareció mientras se registraba)
                logger.warning(
                    f"[UPDATE_TRAY_ID] Cámara {cam_code} | Bandeja #{tid} no encontrada en estado\n"
                    f"    → Probablemente desapareció durante registro"
                )

    # NOTA: _get_tray_dish_list y _index_by_tray_id eliminadas - ahora usamos _TRAY_STATE con helpers

    @classmethod
    def log_active_dishes(cls, cam_code: str, frame_idx: int) -> None:
        """
        Loguea (DEBUG) el listado de platos activamente detectados en una cámara.
        Muestra tray_id, tracker_exposed_uuid, dish_id, dish_name, known_dish y pending status.
        """
        cam_code = str(cam_code)
        # log_active_dishes is intentionally a no-op; the per-frame DEBUG noise
        # it used to emit was removed in the logging refactor blacklist.
        return

    @classmethod
    def identify_dish(
        cls,
        tray_jpg: Any,
        cam_code: str,
        tracker_exposed_uuid: str,
        embedding: np.ndarray,
        dish_id: Optional[Union[int, str]] = None,
        tray_jpg_with_margin: Any = None
    ) -> Optional[Dict[str, Any]]:
        """
        Registra una bandeja enviando embedding DINOv3 + imagen al backend (solo tracking).

        NOTA: Ya NO se usa la respuesta del backend para obtener dish_id.
        El evento EXPOSED se envía para tracking/auditoría pero dish_id siempre es None.

        Parameters
        ----------
        tray_jpg : Any
            Imagen del crop exacto de la bandeja (para embedding validation).
        cam_code : str
            Código de cámara/posición (device_id para el backend).
        tracker_exposed_uuid : str
            UUID único de la bandeja (obligatorio).
        embedding : np.ndarray
            Embedding DINOv3 del AnchorTracker (REQUERIDO).
        dish_id : int | str | None
            Legacy parameter, no longer used.
        tray_jpg_with_margin : Any
            Imagen del crop con 25% margen (para image_url visual context).
            Si None, usa tray_jpg.

        Returns
        -------
        dict or None
            {"Dishname": "UNKNOWN", "ID": None, "known_dish": False, "tracker_exposed_uuid": str,
             "embedding": np.ndarray, "image_b64": str} siempre (dish_id ignorado).
        """
        import time
        from shared.services.backend import register_exposed_event, _generate_idempotency_key

        try:
            # Usar crop CON MARGEN para image_url (contexto visual)
            image_source = tray_jpg_with_margin if tray_jpg_with_margin is not None else tray_jpg

            # Convertir imagen a bytes JPEG
            jpg = cls._jpeg_bytes_fallback(image_source)

            # Imagen en base64 data URL
            image_b64 = cls._bytes_to_data_url(jpg)

            # Usar embedding del AnchorTracker (ya calculado con EMA smoothing)
            vec = embedding

            # Generar idempotency key
            idempotency_key = _generate_idempotency_key(cam_code, "exposed", tracker_exposed_uuid, time.time())

            # Enviar evento EXPOSED al backend (fire-and-forget para tracking)
            # La respuesta se ignora - ya no usamos dish_id del backend
            try:
                register_exposed_event(
                    device_id=cam_code,
                    embedding=vec.tolist(),
                    image_url=image_b64,
                    idempotency_key=idempotency_key,
                    tracker_exposed_uuid=tracker_exposed_uuid
                )
            except Exception as e:
                # No fallar si el backend no responde - solo es tracking
                logger.warning(f"[IDENTIFY_DISH] Cámara {cam_code} | Error enviando evento EXPOSED: {e}")

            logger.debug(
                f"[IDENTIFY_DISH] Cámara {cam_code} | Bandeja registrada: "
                f"tracker_exposed_uuid={tracker_exposed_uuid[:8]}... (dish_id=None, tracking only)"
            )

            # Retornar siempre con dish_id=None (ya no se obtiene del backend)
            return {
                'ID': None,
                'Dishname': 'UNKNOWN',
                'known_dish': False,
                'tracker_exposed_uuid': tracker_exposed_uuid,
                'embedding': vec,
                'image_b64': image_b64
            }

        except Exception as e:
            import traceback
            logger.error(f"[IDENTIFY_DISH] Cámara {cam_code} | Error registrando bandeja: {e}")
            logger.debug(f"[IDENTIFY_DISH] Cámara {cam_code} | Traceback:\n{traceback.format_exc()}")
            return None

    @classmethod
    def process_refresh_counters(
        cls,
        refresh_queue,
        frame_bgr,
        live_trays: list,
        cam_code: str,
        tray_tracks=None,
        bottle_tracks=None,
        ident_queue=None,
        tracker=None,
        **kwargs
    ) -> None:
        """
        Incrementa contadores de refresh para bandejas/botellas visibles.
        Cuando llegan al umbral, encola para refresh.

        Con AnchorTracker: no hay swap detection por histograma.
        Si el backend devuelve un dish_id diferente, se re-identifica.
        """
        if tray_tracks is None:
            tray_tracks = kwargs.get('bottle_tracks')

        from shared.system.env import env
        cam_code = str(cam_code)
        threshold = env.TRAY_REFRESH_FRAMES
        YOLO_W, YOLO_H = 576, 320

        active_trays = cls._get_active_trays(cam_code)

        for item in active_trays:
            tray_id = int(item['tray_id'])
            dish_id = item.get('dish_id')

            if tray_id not in live_trays:
                continue

            if 'frames_since_refresh' not in item:
                item['frames_since_refresh'] = 0

            item['frames_since_refresh'] += 1

            if item['frames_since_refresh'] >= threshold:
                if item.get('dish_id') in (0, "0"):
                    item['frames_since_refresh'] = 0
                    continue

                # Obtener embedding y home_bbox del tracker (consistentes)
                if tracker is None:
                    item['frames_since_refresh'] = 0
                    continue

                anchor_state = tracker.get_anchor_state(tray_id)
                if anchor_state is None:
                    item['frames_since_refresh'] = 0
                    continue

                embedding = anchor_state.get("embedding")
                home_bbox = anchor_state.get("home_bbox")

                if embedding is None:
                    logger.debug(f"[{cam_code}][REFRESH] Anchor #{tray_id} sin embedding, skipping")
                    item['frames_since_refresh'] = 0
                    continue

                if home_bbox is None:
                    logger.debug(f"[{cam_code}][REFRESH] Anchor #{tray_id} sin home_bbox, skipping")
                    item['frames_since_refresh'] = 0
                    continue

                # Usar home_bbox (consistente con embedding)
                # Generar DOS crops:
                # 1. Crop exacto (sin margen) - para embedding
                # 2. Crop con 25% margen - para image_url (contexto visual)
                if frame_bgr is not None:
                    from shared.utils.crop_utils import crop_bbox_exact, crop_bbox_for_display

                    home_bbox_list = home_bbox.tolist() if hasattr(home_bbox, 'tolist') else list(home_bbox)
                    crop = crop_bbox_exact(frame_bgr, home_bbox_list, source_resolution=(YOLO_W, YOLO_H))
                    crop_with_margin = crop_bbox_for_display(frame_bgr, home_bbox_list, source_resolution=(YOLO_W, YOLO_H))

                    if crop is not None:
                        from usecases.consumption_counter.workers.tray_refresh_worker import RefreshItem
                        refresh_item = RefreshItem(
                            cam_code=cam_code,
                            tray_id=tray_id,
                            tracker_exposed_uuid=item.get('tracker_exposed_uuid', ''),
                            dish_id=item.get('dish_id', dish_id),
                            crop_bgr=crop,
                            crop_bgr_with_margin=crop_with_margin,
                            embedding=embedding
                        )

                        try:
                            refresh_queue.put_nowait(refresh_item)
                            # Log REFRESH for per-dish logging
                            dish_logger.log_refresh(
                                cam_code=cam_code,
                                dish_id=item.get('dish_id', dish_id),
                                dish_name=item.get('dish_name', ''),
                                known_dish=item.get('known_dish', True),
                                anchor_id=tray_id,
                                tracker_exposed_uuid=item.get('tracker_exposed_uuid', ''),
                                frames_since_last=item['frames_since_refresh'],
                                dish_changed=False,  # Will be updated by refresh worker if changed
                                old_dish_id=None,
                            )
                        except Exception:
                            logger.warning(f"[{cam_code}][REFRESH] Queue full, skipping tray {tray_id}")

                item['frames_since_refresh'] = 0

    # --- Funciones auxiliares de imagen ---

    @staticmethod
    def _bytes_to_data_url(b: bytes, mime: str = "image/jpeg") -> str:
        """Convierte bytes a data URL base64."""
        if not isinstance(b, (bytes, bytearray)):
            raise TypeError("Se esperaban bytes.")
        b64 = base64.b64encode(b).decode("ascii")
        return f"data:{mime};base64,{b64}"

    @staticmethod
    def _jpeg_bytes_fallback(obj) -> bytes:
        """Convierte cualquier formato de imagen a bytes JPEG."""
        if isinstance(obj, (bytes, bytearray)):
            return bytes(obj)
        if isinstance(obj, PILImage.Image):
            buf = io.BytesIO()
            obj.convert("RGB").save(buf, format="JPEG", quality=90)
            return buf.getvalue()
        if isinstance(obj, str) and os.path.exists(obj):
            return open(obj, "rb").read()
        if isinstance(obj, np.ndarray):
            ok, buf = cv2.imencode(".jpg", obj)
            if not ok:
                raise ValueError("Could not encode numpy array to JPEG.")
            return buf.tobytes()
        raise ValueError("tray_jpg debe ser bytes, PIL.Image, ruta existente o np.ndarray.")

    @staticmethod
    def _pil_from_jpeg_bytes(b: bytes) -> PILImage.Image:
        """Convierte bytes JPEG a PIL Image."""
        return PILImage.open(io.BytesIO(b)).convert("RGB")
    
    @classmethod
    def _prune_history(cls, cam_code: str, current_frame: int) -> None:
        """
        Limpia entradas INACTIVAS antiguas para liberar memoria.
        Elimina entradas que desaparecieron hace más de RETENTION_FRAMES.
        Las entradas ACTIVAS nunca se eliminan aquí.
        """
        # Configuración: 1 hora a 30fps = 108,000 frames.
        cam_code = str(cam_code)
        RETENTION_FRAMES = 100000

        with cls._STATE_LOCK:
            cam_state = cls._TRAY_STATE.get(cam_code, {})
            if not cam_state:
                return

            uuids_to_remove = []

            for tracker_exposed_uuid, entry in cam_state.items():
                # Solo eliminar entradas INACTIVAS antiguas
                if entry.get('active'):
                    continue  # Nunca eliminar activas

                disappeared_frame = entry.get('disappeared_frame')
                if disappeared_frame is None:
                    continue  # Sin fecha de desaparición, mantener

                frames_since_disappeared = current_frame - disappeared_frame
                if frames_since_disappeared > RETENTION_FRAMES:
                    uuids_to_remove.append(tracker_exposed_uuid)
                    dish_name = entry.get('dish_name', 'N/A')
                    logger.debug(f"[PRUNE] Cámara {cam_code} | uuid={tracker_exposed_uuid[:8]}... \"{dish_name}\" | {frames_since_disappeared} frames inactivo")

            # Eliminar entradas antiguas
            for tracker_exposed_uuid in uuids_to_remove:
                del cam_state[tracker_exposed_uuid]

            if uuids_to_remove:
                logger.debug(f"[PRUNE] Cámara {cam_code} | Eliminadas {len(uuids_to_remove)} entrada(s) inactiva(s) antigua(s)")