"""
ItemGroupManager: Gestiona grupos de items como entidades identificables.

Cada grupo de items cercanos se trata como una única entidad (similar a tray):
- Se le asigna un group_id estable via AnchorTracker
- Se envía a identificación usando el crop del grupo completo
- Se muestra como "{Nombre plato} {N} Uds."

Integrado con AnchorTracker para tracking robusto:
- Estados TENTATIVE → CONFIRMED → DORMANT
- Re-identificación de grupos que desaparecen
- EMA smoothing + canonical shape voting
"""
import time
import uuid
import threading
import numpy as np
import cv2
import supervision as sv
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from PIL import Image as PILImage

from shared.logging_config import get_logger
logger = get_logger("mbo.usecase.consumption")
from shared.services.backend import register_exposed_event, _generate_idempotency_key
from shared.embedding.dinov3_feature_extractor import Dinov3FeatureExtractor
from shared.tracking.anchor_tracker import AnchorTracker
from shared.system.env import env
from shared.utils.crop_utils import crop_bbox_exact, crop_bbox_for_display

@dataclass
class ItemGroupIdentificationItem:
    """Item para cola de identificación de grupos de items."""
    cam_code: str
    group_id: int
    tracker_exposed_uuid: str
    crop_bgr: np.ndarray  # Crop exacto (para embedding)
    crop_bgr_with_margin: np.ndarray  # Crop con 25% margen (para image_url)
    bbox_xyxy: list  # Bounding box del grupo [x1, y1, x2, y2]
    item_count: int  # Cantidad de items en el grupo
    frame_idx: int
    embedding: np.ndarray  # Embedding DINOv3 del AnchorTracker
    retry_count: int = 0  # Contador de reintentos

class ItemGroupManager:
    """
    Gestiona grupos de items como entidades identificables.
    Similar a DishIdManager pero para grupos de items.

    Usa AnchorTracker para tracking robusto:
    - tracker_id se usa como group_id estable
    - Estados TENTATIVE → CONFIRMED → DORMANT
    - Re-identificación de grupos que desaparecen

    Filtrado de ruido:
    - Solo grupos con >= ITEM_GROUP_MIN_ITEMS items son validos
    - AnchorTracker filtra detecciones no confirmadas
    """
    # { cam_code: [ { 'tracker_id': int, 'tracker_exposed_uuid': str, 'dish_id': int|str, 'dish_name': str,
    #                 'item_count': int, 'pending': bool, 'last_bbox': list, 'last_seen_frame': int,
    #                 'embedding': np.ndarray|None, 'item_centroids': list } ] }
    _CAM_STATE: Dict[str, list] = {}
    _STATE_LOCK = threading.Lock()
    extractor = None  # Lazy-loaded, only if embedding_client not provided
    _embedding_client = None  # EmbeddingClient for GPU embeddings via main process

    # AnchorTracker por cámara para tracking robusto de grupos
    _TRACKERS: Dict[str, AnchorTracker] = {}

    @classmethod
    def reset_all_state(cls):
        """Limpia todo el estado de todas las cámaras. Usado al cambiar de turno."""
        with cls._STATE_LOCK:
            cls._CAM_STATE.clear()
            cls._TRACKERS.clear()
        logger.info("[ItemGroupManager] All state cleared")

    @classmethod
    def set_embedding_client(cls, client):
        """
        Set EmbeddingClient for GPU embeddings via main process.

        This replaces the need for reload_extractor() when using the new
        centralized EmbeddingService architecture.

        Args:
            client: EmbeddingClient instance from core.inference
        """
        cls._embedding_client = client
        logger.info("[ItemGroupManager] EmbeddingClient set (GPU via main process)")

    @classmethod
    def unload_extractor(cls):
        """Descarga el modelo DINOv3 de GPU."""
        if cls.extractor is not None:
            Dinov3FeatureExtractor._instance = None
            del cls.extractor
            cls.extractor = None
            logger.info("[ItemGroupManager] DINOv3 extractor unloaded")
        cls._embedding_client = None

    @classmethod
    def reload_extractor(cls):
        """Recarga el modelo DINOv3 en GPU (legacy mode)."""
        if cls._embedding_client is not None:
            # Using EmbeddingClient, no need for local extractor
            logger.debug("[ItemGroupManager] Using EmbeddingClient, skipping local extractor")
            return
        if cls.extractor is None:
            cls.extractor = Dinov3FeatureExtractor()
            logger.info("[ItemGroupManager] DINOv3 extractor reloaded")

    @classmethod
    def _get_or_create_tracker(cls, cam_code: str, frame_shape: Tuple[int, int] = (720, 1280)) -> AnchorTracker:
        """
        Obtiene o crea AnchorTracker para esta cámara.

        Parameters
        ----------
        cam_code : str
            Código de cámara.
        frame_shape : Tuple[int, int]
            (height, width) del frame fullres.
        """
        if cam_code not in cls._TRACKERS:
            h, w = frame_shape

            # Select embedding functions: prefer EmbeddingClient, fallback to local extractor
            if cls._embedding_client is not None:
                embed_fn = cls._embedding_client.embed
                embed_batch_fn = cls._embedding_client.embed_batch
            elif cls.extractor is not None:
                embed_fn = cls.extractor.embed_from_pil
                embed_batch_fn = cls.extractor.embed_batch_from_pil
            else:
                embed_fn = None
                embed_batch_fn = None

            cls._TRACKERS[cam_code] = AnchorTracker(
                # Matching para grupos (son más grandes que items individuales)
                spatial_weight=0.5,
                appearance_weight=0.5,
                match_threshold=0.35,
                max_distance_ratio=1.2,
                track_activation_threshold=0.3,

                # Confirmación rápida (grupos se establecen rápido)
                confirmation_min_hits=3,
                confirmation_window=30,

                # Lifecycle
                dormant_patience=1000,  # ~30s a 30fps

                # Embeddings: usar EmbeddingClient o extractor local
                embedding_fn=embed_fn,
                embedding_fn_batch=embed_batch_fn,
                embedding_refresh_interval=300,

                # Resolución fullres (grupos se procesan en fullres)
                yolo_resolution=(w, h),

                # Shape voting más tolerante para grupos
                shape_anomaly_threshold=0.5,
            )
            logger.info(f"[ITEM_GROUP] Cámara {cam_code} | AnchorTracker creado (res={w}x{h})")
        return cls._TRACKERS[cam_code]

    @classmethod
    def _groups_to_detections(
        cls,
        item_boxes: List[Tuple[int, int, int, int]],
        groups_indices: List[List[int]]
    ) -> sv.Detections:
        """Convierte grupos de items a sv.Detections para el tracker."""
        if not groups_indices:
            return sv.Detections.empty()

        bboxes = []
        for indices in groups_indices:
            bbox = cls._get_group_bbox(item_boxes, indices)
            bboxes.append(bbox)

        return sv.Detections(
            xyxy=np.array(bboxes, dtype=np.float32),
            confidence=np.ones(len(bboxes), dtype=np.float32),
            class_id=np.zeros(len(bboxes), dtype=int),  # Clase "item_group"
        )

    @classmethod
    def _find_state_by_tracker_id(cls, state_list: list, tracker_id: int) -> Optional[dict]:
        """Busca estado existente por tracker_id."""
        for state in state_list:
            if state.get('tracker_id') == tracker_id:
                return state
        return None

    @classmethod
    def _find_group_for_bbox(
        cls,
        tracked_bbox: np.ndarray,
        item_boxes: List[Tuple[int, int, int, int]],
        groups_indices: List[List[int]]
    ) -> Optional[int]:
        """Encuentra qué grupo de items corresponde a un bbox trackeado."""
        best_iou = 0.3
        best_idx = None

        for idx, indices in enumerate(groups_indices):
            group_bbox = cls._get_group_bbox(item_boxes, indices)
            iou = cls._calculate_iou(tracked_bbox.tolist(), group_bbox)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx

        return best_idx

    @classmethod
    def _calculate_iou(cls, box1: list, box2: list) -> float:
        """Calcula IoU entre dos bounding boxes [x1, y1, x2, y2]."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        if x2 <= x1 or y2 <= y1:
            return 0.0

        intersection = (x2 - x1) * (y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0

    @staticmethod
    def _compute_color_histogram(crop_bgr: np.ndarray, bins: int = 16) -> np.ndarray:
        """
        Calcula histograma de color normalizado para un crop.
        Rápido (~1ms) y suficiente para comparar similitud visual.

        Usa HSV para robustez a cambios de iluminación:
        - H (Hue): color principal
        - S (Saturation): intensidad del color
        - Ignora V (Value/brillo) para robustez

        Returns
        -------
        np.ndarray
            Histograma L2-normalizado de shape (bins*2,)
        """
        if crop_bgr is None or crop_bgr.size == 0:
            return np.zeros(bins * 2, dtype=np.float32)

        # Convertir a HSV
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)

        # Histograma de H (0-180 en OpenCV) y S (0-256)
        hist_h = cv2.calcHist([hsv], [0], None, [bins], [0, 180]).flatten()
        hist_s = cv2.calcHist([hsv], [1], None, [bins], [0, 256]).flatten()

        # Concatenar y normalizar L2 (como embeddings DINOv3)
        hist = np.concatenate([hist_h, hist_s])
        norm = np.linalg.norm(hist)
        if norm > 0:
            hist = hist / norm

        return hist.astype(np.float32)

    @classmethod
    def _compute_batch_histograms(cls, crops_bgr: List[np.ndarray], bins: int = 16) -> np.ndarray:
        """
        Calcula histogramas de color para múltiples crops en batch.

        Parameters
        ----------
        crops_bgr : List[np.ndarray]
            Lista de crops BGR
        bins : int
            Número de bins por canal (default 16)

        Returns
        -------
        np.ndarray
            Array de shape (N, bins*2) con histogramas L2-normalizados
        """
        if not crops_bgr:
            return np.empty((0, bins * 2), dtype=np.float32)

        histograms = []
        for crop in crops_bgr:
            hist = cls._compute_color_histogram(crop, bins=bins)
            histograms.append(hist)

        return np.array(histograms, dtype=np.float32)

    @classmethod
    def _group_items_by_proximity(
        cls,
        boxes: List[Tuple[int, int, int, int]],
        embeddings: Optional[np.ndarray] = None
    ) -> List[List[int]]:
        """
        Agrupa items por proximidad espacial Y similitud visual usando union-find.

        Dos items se agrupan solo si:
        1. Distancia de centroides <= ITEM_GROUP_DISTANCE
        2. Similitud coseno de embeddings >= ITEM_GROUP_SIMILARITY_THRESHOLD
           (si embeddings es None, solo se usa proximidad)

        Parameters
        ----------
        boxes : List[Tuple]
            Bounding boxes de items.
        embeddings : np.ndarray or None
            Array (N, dim) de embeddings DINOv3 por item. Si None, solo proximidad.
        """
        if len(boxes) == 0:
            return []

        n = len(boxes)
        centroids = []
        for box in boxes:
            cx = (box[0] + box[2]) / 2
            cy = (box[1] + box[3]) / 2
            centroids.append((cx, cy))

        # Pre-calcular similitudes coseno si hay embeddings
        cosine_sim = None
        if embeddings is not None and len(embeddings) == n:
            # embeddings ya están L2-normalizados, dot product = coseno
            cosine_sim = embeddings @ embeddings.T

        # Union-Find
        parent = list(range(n))

        def find(x):
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]

        def union(x, y):
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py

        # Agrupar items cercanos Y visualmente similares
        max_distance = env.ITEM_GROUP_DISTANCE
        sim_threshold = env.ITEM_GROUP_SIMILARITY_THRESHOLD
        for i in range(n):
            for j in range(i + 1, n):
                dx = centroids[i][0] - centroids[j][0]
                dy = centroids[i][1] - centroids[j][1]
                dist = (dx * dx + dy * dy) ** 0.5
                if dist <= max_distance:
                    if cosine_sim is not None:
                        if cosine_sim[i, j] < sim_threshold:
                            continue
                    union(i, j)

        # Construir grupos
        groups = {}
        for i in range(n):
            root = find(i)
            if root not in groups:
                groups[root] = []
            groups[root].append(i)

        return list(groups.values())

    @classmethod
    def _remove_nested_groups(
        cls,
        boxes: List[Tuple[int, int, int, int]],
        groups_indices: List[List[int]]
    ) -> List[List[int]]:
        """
        Elimina grupos que están contenidos dentro de otro grupo más grande.
        Si el bbox de un grupo está mayoritariamente dentro del bbox de otro,
        solo se conserva el grupo más grande.
        """
        if len(groups_indices) <= 1:
            return groups_indices

        # Calcular bbox de cada grupo
        group_bboxes = []
        for indices in groups_indices:
            x1 = min(boxes[i][0] for i in indices)
            y1 = min(boxes[i][1] for i in indices)
            x2 = max(boxes[i][2] for i in indices)
            y2 = max(boxes[i][3] for i in indices)
            group_bboxes.append([x1, y1, x2, y2])

        # Marcar grupos a eliminar (los contenidos dentro de otro mayor)
        to_remove = set()
        for i in range(len(groups_indices)):
            if i in to_remove:
                continue
            for j in range(len(groups_indices)):
                if i == j or j in to_remove:
                    continue
                # Comprobar si j está contenido dentro de i
                # Un grupo está "contenido" si la intersección cubre >= 80% de su área
                ix1 = max(group_bboxes[i][0], group_bboxes[j][0])
                iy1 = max(group_bboxes[i][1], group_bboxes[j][1])
                ix2 = min(group_bboxes[i][2], group_bboxes[j][2])
                iy2 = min(group_bboxes[i][3], group_bboxes[j][3])

                if ix2 <= ix1 or iy2 <= iy1:
                    continue

                intersection = (ix2 - ix1) * (iy2 - iy1)
                area_j = (group_bboxes[j][2] - group_bboxes[j][0]) * (group_bboxes[j][3] - group_bboxes[j][1])
                area_i = (group_bboxes[i][2] - group_bboxes[i][0]) * (group_bboxes[i][3] - group_bboxes[i][1])

                if area_j <= 0:
                    continue

                # Si j está mayoritariamente dentro de i, y i es mayor -> eliminar j
                containment = intersection / area_j
                if containment >= 0.8 and area_i > area_j:
                    to_remove.add(j)

        if to_remove:
            return [g for idx, g in enumerate(groups_indices) if idx not in to_remove]
        return groups_indices

    @classmethod
    def _get_group_bbox(cls, boxes: List[Tuple[int, int, int, int]], indices: List[int]) -> list:
        """Calcula el bounding box que engloba todos los items del grupo."""
        x1 = min(boxes[i][0] for i in indices)
        y1 = min(boxes[i][1] for i in indices)
        x2 = max(boxes[i][2] for i in indices)
        y2 = max(boxes[i][3] for i in indices)
        return [x1, y1, x2, y2]

    @classmethod
    def _get_group_centroids(cls, boxes: List[Tuple[int, int, int, int]], indices: List[int]) -> List[Tuple[int, int]]:
        """Retorna los centroides de cada item en el grupo."""
        centroids = []
        for i in indices:
            cx = (boxes[i][0] + boxes[i][2]) // 2
            cy = (boxes[i][1] + boxes[i][3]) // 2
            centroids.append((cx, cy))
        return centroids

    @classmethod
    def get_dish_name_for_group(cls, cam_code: str, tracker_id: int) -> Optional[str]:
        """Devuelve el dish_name para un grupo, o None si no existe."""
        cam_key = str(cam_code)
        with cls._STATE_LOCK:
            state_list = cls._CAM_STATE.get(cam_key, [])
            for g in state_list:
                if g.get('tracker_id') == tracker_id:
                    return g.get('dish_name')
        return None

    @classmethod
    def get_item_count_for_group(cls, cam_code: str, tracker_id: int) -> int:
        """Devuelve la cantidad de items en un grupo."""
        cam_key = str(cam_code)
        with cls._STATE_LOCK:
            state_list = cls._CAM_STATE.get(cam_key, [])
            for g in state_list:
                if g.get('tracker_id') == tracker_id:
                    return g.get('item_count', 0)
        return 0

    @classmethod
    def is_pending(cls, cam_code: str, tracker_id: int) -> bool:
        """Verifica si un grupo está pendiente de identificación."""
        cam_key = str(cam_code)
        with cls._STATE_LOCK:
            state_list = cls._CAM_STATE.get(cam_key, [])
            for g in state_list:
                if g.get('tracker_id') == tracker_id:
                    return g.get('pending', False)
        return False

    @classmethod
    def process_item_detections(
        cls,
        cam_code: str,
        item_boxes: List[Tuple[int, int, int, int]],
        frame_bgr: np.ndarray,
        frame_idx: int,
        identification_queue
    ) -> List[dict]:
        """
        Procesa detecciones de items, los agrupa y gestiona identificación.

        Usa AnchorTracker para tracking robusto:
        - Estados TENTATIVE → CONFIRMED → DORMANT
        - Re-identificación de grupos que desaparecen
        - EMA smoothing + canonical shape voting

        Filtrado de ruido:
        - Solo grupos con >= ITEM_GROUP_MIN_ITEMS items son validos
        - AnchorTracker filtra detecciones no confirmadas (TENTATIVE)

        Parameters
        ----------
        cam_code : str
            Código de cámara.
        item_boxes : List[Tuple]
            Lista de bounding boxes de items individuales.
        frame_bgr : np.ndarray
            Frame BGR completo.
        frame_idx : int
            Índice del frame actual.
        identification_queue : Queue
            Cola para encolar identificaciones.

        Returns
        -------
        List[dict]
            Lista de grupos con info para dibujo:
            [{'group_id': int, 'bbox': list, 'centroids': list, 'dish_name': str, 'item_count': int, 'pending': bool}]
        """
        if not item_boxes:
            return []

        cam_key = str(cam_code)
        min_items = env.ITEM_GROUP_MIN_ITEMS

        # Extraer crops y calcular histogramas de color (muy rápido, ~1-2ms vs ~400ms de DINOv3)
        item_histograms = None
        try:
            h, w = frame_bgr.shape[:2]
            crops_bgr = []
            for box in item_boxes:
                x1, y1, x2, y2 = max(0, int(box[0])), max(0, int(box[1])), min(w, int(box[2])), min(h, int(box[3]))
                crop = frame_bgr[y1:y2, x1:x2]
                if crop.size > 0:
                    crops_bgr.append(crop)
                else:
                    crops_bgr.append(np.zeros((32, 32, 3), dtype=np.uint8))  # fallback
            if crops_bgr:
                item_histograms = cls._compute_batch_histograms(crops_bgr)
        except Exception as e:
            logger.warning(f"[ITEM_GROUP] Cámara {cam_code} | Error calculando histogramas: {e}")
            item_histograms = None

        # Agrupar items por proximidad + similitud visual (usando histogramas de color)
        groups_indices = cls._group_items_by_proximity(item_boxes, embeddings=item_histograms)

        # Filtrar grupos solapados: si un grupo está contenido dentro de otro, solo queda el mayor
        groups_indices = cls._remove_nested_groups(item_boxes, groups_indices)

        # Filtrar grupos con < min_items
        valid_groups = [g for g in groups_indices if len(g) >= min_items]

        # Convertir grupos válidos a sv.Detections para el tracker
        group_detections = cls._groups_to_detections(item_boxes, valid_groups)

        # Obtener o crear tracker para esta cámara
        tracker = cls._get_or_create_tracker(cam_code, frame_bgr.shape[:2])

        # Trackear con AnchorTracker
        tracked = tracker.update_with_detections(group_detections, frame_bgr=frame_bgr)

        result_groups = []
        matched_tracker_ids = set()

        with cls._STATE_LOCK:
            if cam_key not in cls._CAM_STATE:
                cls._CAM_STATE[cam_key] = []
            state_list = cls._CAM_STATE[cam_key]

            # Procesar detecciones trackeadas (solo CONFIRMED)
            if tracked is not None and len(tracked) > 0:
                for i in range(len(tracked)):
                    tracker_id = int(tracked.tracker_id[i])
                    tracked_bbox = tracked.xyxy[i].tolist()

                    # Encontrar qué grupo de items corresponde a este bbox trackeado
                    group_idx = cls._find_group_for_bbox(tracked.xyxy[i], item_boxes, valid_groups)
                    if group_idx is None:
                        # Bbox trackeado sin grupo actual (puede ser DORMANT reactivado)
                        # Intentar encontrar en estado existente
                        existing = cls._find_state_by_tracker_id(state_list, tracker_id)
                        if existing:
                            matched_tracker_ids.add(tracker_id)
                            result_groups.append({
                                'group_id': tracker_id,
                                'bbox': tracked_bbox,
                                'centroids': existing.get('item_centroids', []),
                                'dish_name': existing.get('dish_name'),
                                'item_count': existing.get('item_count', 0),
                                'pending': existing.get('pending', False)
                            })
                        continue

                    indices = valid_groups[group_idx]
                    item_count = len(indices)
                    centroids = cls._get_group_centroids(item_boxes, indices)

                    # Buscar en estado existente por tracker_id
                    existing = cls._find_state_by_tracker_id(state_list, tracker_id)

                    if existing:
                        # Grupo ya existe -> actualizar
                        existing['last_bbox'] = tracked_bbox
                        existing['item_centroids'] = centroids
                        existing['item_count'] = item_count
                        existing['last_seen_frame'] = frame_idx
                        matched_tracker_ids.add(tracker_id)

                        result_groups.append({
                            'group_id': tracker_id,
                            'bbox': tracked_bbox,
                            'centroids': centroids,
                            'dish_name': existing.get('dish_name'),
                            'item_count': item_count,
                            'pending': existing.get('pending', False)
                        })
                    else:
                        # Nuevo grupo confirmado por tracker -> crear estado
                        tracker_exposed_uuid = str(uuid.uuid4())
                        new_state = {
                            'tracker_id': tracker_id,
                            'tracker_exposed_uuid': tracker_exposed_uuid,
                            'dish_id': None,
                            'dish_name': "IDENTIFICANDO...",
                            'item_count': item_count,
                            'pending': True,
                            'last_bbox': tracked_bbox,
                            'last_seen_frame': frame_idx,
                            'embedding': None,
                            'item_centroids': centroids
                        }
                        state_list.append(new_state)
                        matched_tracker_ids.add(tracker_id)

                        # Obtener embedding del AnchorTracker
                        anchor_state = tracker.get_anchor_state(tracker_id)
                        embedding = anchor_state.get("embedding") if anchor_state else None
                        if embedding is None:
                            logger.warning(f"[ITEM_GROUP] Cámara {cam_code} | Grupo #{tracker_id} sin embedding, skipping")
                            continue

                        # Encolar para identificación
                        cls._enqueue_group_identification(
                            identification_queue=identification_queue,
                            frame_bgr=frame_bgr,
                            group_bbox=tracked_bbox,
                            group_id=tracker_id,
                            tracker_exposed_uuid=tracker_exposed_uuid,
                            item_count=item_count,
                            cam_code=cam_code,
                            frame_idx=frame_idx,
                            embedding=embedding
                        )

                        logger.info(f"[ITEM_GROUP] Cámara {cam_code} | Nuevo grupo confirmado #{tracker_id} con {item_count} items")

                        result_groups.append({
                            'group_id': tracker_id,
                            'bbox': tracked_bbox,
                            'centroids': centroids,
                            'dish_name': "IDENTIFICANDO...",
                            'item_count': item_count,
                            'pending': True
                        })

            # Cleanup: eliminar grupos cuyos anchors fueron destruidos
            destroyed_ids = tracker.get_destroyed_anchor_ids()
            if destroyed_ids:
                state_list[:] = [
                    s for s in state_list
                    if s.get('tracker_id') not in destroyed_ids
                ]
                logger.debug(f"[ITEM_GROUP] Cámara {cam_code} | Eliminados {len(destroyed_ids)} grupos destruidos")

        return result_groups

    @classmethod
    def _enqueue_group_identification(
        cls,
        identification_queue,
        frame_bgr: np.ndarray,
        group_bbox: list,
        group_id: int,
        tracker_exposed_uuid: str,
        item_count: int,
        cam_code: str,
        frame_idx: int,
        embedding: np.ndarray
    ) -> bool:
        """Encola un grupo para identificación asíncrona."""
        try:
            # Generar crop exacto (para embedding) y crop con margen (para image_url)
            # group_bbox ya está en coords fullres, no necesita escalar
            crop = crop_bbox_exact(frame_bgr, group_bbox, source_resolution=None)
            crop_with_margin = crop_bbox_for_display(frame_bgr, group_bbox, source_resolution=None)

            if crop is None or crop.size == 0:
                logger.warning(f"[ITEM_GROUP] Cámara {cam_code} | Grupo #{group_id} - Crop inválido")
                return False

            item = ItemGroupIdentificationItem(
                cam_code=cam_code,
                group_id=group_id,
                tracker_exposed_uuid=tracker_exposed_uuid,
                crop_bgr=crop,
                crop_bgr_with_margin=crop_with_margin,
                bbox_xyxy=group_bbox,
                item_count=item_count,
                frame_idx=frame_idx,
                embedding=embedding
            )

            identification_queue.put_nowait(item)
            logger.debug(f"[ITEM_GROUP] Cámara {cam_code} | Grupo #{group_id} ({item_count} items) encolado para identificación")
            return True
        except Exception as e:
            logger.warning(f"[ITEM_GROUP] Cámara {cam_code} | Error encolando grupo #{group_id}: {e}")
            return False

    @classmethod
    def update_group_identification(
        cls,
        cam_code: str,
        group_id: int,  # This is now tracker_id
        dish_id: Optional[Union[int, str]],
        dish_name: str,
        embedding: Optional[np.ndarray] = None
    ) -> None:
        """Actualiza el estado de un grupo cuando se completa la identificación."""
        cam_key = str(cam_code)
        with cls._STATE_LOCK:
            state_list = cls._CAM_STATE.get(cam_key, [])
            for g in state_list:
                if g.get('tracker_id') == group_id:
                    g['dish_id'] = dish_id
                    g['dish_name'] = dish_name
                    g['pending'] = False
                    if embedding is not None:
                        g['embedding'] = embedding
                    logger.info(f"[ITEM_GROUP] Cámara {cam_code} | Grupo #{group_id} identificado: \"{dish_name}\"")
                    return

    @classmethod
    def identify_group(
        cls,
        group_jpg: np.ndarray,
        cam_code: str,
        tracker_exposed_uuid: str,
        embedding: np.ndarray,
        group_jpg_with_margin: np.ndarray = None
    ) -> Optional[dict]:
        """
        Registra un grupo de items enviando embedding al backend (solo tracking).

        NOTA: Ya NO se usa la respuesta del backend para obtener dish_id.
        El evento EXPOSED se envía para tracking/auditoría pero dish_id siempre es None.

        Parameters
        ----------
        group_jpg : np.ndarray
            Imagen BGR del crop exacto del grupo.
        cam_code : str
            Código de cámara.
        tracker_exposed_uuid : str
            UUID del grupo.
        embedding : np.ndarray
            Embedding DINOv3 del AnchorTracker (REQUERIDO).
        group_jpg_with_margin : np.ndarray
            Imagen BGR del crop con 25% margen (para image_url visual context).

        Returns
        -------
        dict or None
            {'ID': None, 'Dishname': 'UNKNOWN', 'known_dish': False, 'embedding': np.ndarray}
        """
        import io
        import base64
        from PIL import Image as PILImage

        if group_jpg is None or group_jpg.size == 0:
            logger.warning(f"[ITEM_GROUP] identify_group: crop inválido")
            return None

        try:
            # Usar crop CON MARGEN para image_url (contexto visual)
            image_source = group_jpg_with_margin if group_jpg_with_margin is not None else group_jpg

            # Convertir BGR -> RGB -> PIL para generar imagen base64
            img_rgb = image_source[:, :, ::-1]  # BGR -> RGB
            pil_image = PILImage.fromarray(img_rgb)

            # Convertir a base64
            buffer = io.BytesIO()
            pil_image.save(buffer, format='JPEG', quality=85)
            img_b64 = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode('utf-8')

            # Generate idempotency key for exposed event
            idempotency_key = _generate_idempotency_key(
                cam_code, "exposed", tracker_exposed_uuid, time.time()
            )

            # Send exposed event to backend (fire-and-forget for tracking)
            # La respuesta se ignora - ya no usamos dish_id del backend
            try:
                register_exposed_event(
                    device_id=cam_code,
                    embedding=embedding.tolist(),
                    image_url=img_b64,
                    idempotency_key=idempotency_key,
                    tracker_exposed_uuid=tracker_exposed_uuid
                )
            except Exception as e:
                # No fallar si el backend no responde - solo es tracking
                logger.warning(f"[ITEM_GROUP] Error enviando evento EXPOSED: {e}")

            logger.debug(
                f"[ITEM_GROUP] Grupo registrado: tracker_exposed_uuid={tracker_exposed_uuid[:8]}... "
                f"(dish_id=None, tracking only)"
            )

            # Retornar siempre con dish_id=None (ya no se obtiene del backend)
            return {
                'ID': None,
                'Dishname': 'UNKNOWN',
                'known_dish': False,
                'tracker_exposed_uuid': tracker_exposed_uuid,
                'embedding': embedding,
                'image_b64': img_b64
            }
        except Exception as e:
            logger.error(f"[ITEM_GROUP] identify_group error: {e}")
            return None

    @classmethod
    def refresh_group(
        cls,
        group_jpg: np.ndarray,
        cam_code: str,
        tracker_exposed_uuid: str,
        embedding: np.ndarray,
        dish_id: Union[int, str],
        group_jpg_with_margin: np.ndarray = None
    ) -> Optional[dict]:
        """
        Actualiza el embedding de un grupo de items.

        NOTA: Ya NO se llama al backend. El refresh solo actualiza el embedding local
        que ya fue calculado por AnchorTracker.

        Parameters
        ----------
        group_jpg : np.ndarray
            Legacy parameter, no longer used.
        cam_code : str
            Código de cámara.
        tracker_exposed_uuid : str
            UUID del grupo.
        embedding : np.ndarray
            Embedding DINOv3 del AnchorTracker (ya actualizado).
        dish_id : int | str
            Legacy parameter, no longer used.
        group_jpg_with_margin : np.ndarray
            Legacy parameter, no longer used.

        Returns
        -------
        dict or None
            {'ID': None, 'Dishname': 'UNKNOWN', 'known_dish': False, 'embedding': np.ndarray}
        """
        if embedding is None:
            logger.warning(f"[ITEM_GROUP] refresh_group: embedding inválido")
            return None

        # Retornar embedding actualizado sin llamar al backend
        return {
            'ID': None,
            'Dishname': 'UNKNOWN',
            'known_dish': False,
            'embedding': embedding,
        }

    @classmethod
    def process_refresh_counters(
        cls,
        refresh_queue,
        frame_bgr: np.ndarray,
        cam_code: str,
        frame_idx: int
    ) -> None:
        """
        Incrementa contadores de refresh para grupos de items visibles.
        Cuando llegan al umbral, encola para refresh.

        Parameters
        ----------
        refresh_queue : Queue
            Cola donde encolar ItemGroupRefreshItem.
        frame_bgr : np.ndarray
            Frame BGR completo (fullres).
        cam_code : str
            Código de cámara.
        frame_idx : int
            Índice del frame actual.
        """
        from usecases.consumption_counter.workers.item_group_refresh_worker import ItemGroupRefreshItem

        cam_key = str(cam_code)
        threshold = env.TRAY_REFRESH_FRAMES  # Usar mismo umbral que bandejas

        with cls._STATE_LOCK:
            state_list = cls._CAM_STATE.get(cam_key, [])

            for group_state in state_list:
                dish_id = group_state.get('dish_id')
                group_id = group_state.get('tracker_id')

                # Skip grupos pendientes (todavía en identificación inicial)
                if group_state.get('pending', False):
                    continue

                # Inicializar contador si no existe
                if 'frames_since_refresh' not in group_state:
                    group_state['frames_since_refresh'] = 0

                group_state['frames_since_refresh'] += 1

                if group_state['frames_since_refresh'] >= threshold:
                    # No refrescar grupos con dish_id=0
                    if dish_id in (0, "0"):
                        group_state['frames_since_refresh'] = 0
                        continue

                    # Obtener embedding y home_bbox del AnchorTracker (consistentes)
                    tracker = cls._TRACKERS.get(cam_key)
                    if tracker is None:
                        group_state['frames_since_refresh'] = 0
                        continue

                    anchor_state = tracker.get_anchor_state(group_id)
                    if anchor_state is None:
                        group_state['frames_since_refresh'] = 0
                        continue

                    embedding = anchor_state.get("embedding")
                    home_bbox = anchor_state.get("home_bbox")

                    if embedding is None:
                        logger.debug(f"[ITEM_GROUP_REFRESH] Cámara {cam_code} | Grupo #{group_id} sin embedding, skipping")
                        group_state['frames_since_refresh'] = 0
                        continue

                    if home_bbox is None:
                        logger.debug(f"[ITEM_GROUP_REFRESH] Cámara {cam_code} | Grupo #{group_id} sin home_bbox, skipping")
                        group_state['frames_since_refresh'] = 0
                        continue

                    # Usar home_bbox (consistente con embedding) - ya está en coords fullres
                    if frame_bgr is not None:
                        # Generar crop exacto (para embedding) y crop con margen (para image_url)
                        crop = crop_bbox_exact(frame_bgr, home_bbox, source_resolution=None)
                        crop_with_margin = crop_bbox_for_display(frame_bgr, home_bbox, source_resolution=None)

                        if crop is not None and crop.size > 0:
                            refresh_item = ItemGroupRefreshItem(
                                cam_code=cam_code,
                                group_id=group_id,
                                tracker_exposed_uuid=group_state.get('tracker_exposed_uuid', ''),
                                dish_id=dish_id,
                                crop_bgr=crop,
                                crop_bgr_with_margin=crop_with_margin,
                                item_count=group_state.get('item_count', 0),
                                embedding=embedding
                            )

                            try:
                                refresh_queue.put_nowait(refresh_item)
                                logger.debug(
                                    f"[ITEM_GROUP_REFRESH] Cámara {cam_code} | Grupo #{group_id} "
                                    f"encolado para refresh (dish_id={dish_id})"
                                )
                            except Exception:
                                logger.warning(
                                    f"[ITEM_GROUP_REFRESH] Cámara {cam_code} | Queue full, "
                                    f"skipping grupo #{group_id}"
                                )

                    group_state['frames_since_refresh'] = 0
