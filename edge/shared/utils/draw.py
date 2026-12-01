import cv2
import time
import numpy as np
from typing import Optional, List, Dict, Any, Tuple
from collections import deque
from usecases.consumption_counter.tray_manager import DishIdManager

# Colores por clase (BGR)
CLASS_COLORS = {
    "tray": (180, 230, 180),      # Verde suave
    "dispenser": (255, 56, 255),  # Magenta
    "spoon": (255, 165, 0),       # Naranja
    "tong": (0, 165, 255),        # Naranja oscuro
    "touch": (255, 0, 0),         # Azul
    "dish": (0, 255, 255),        # Amarillo
    "bottle": (255, 100, 100),    # Azul claro
    "item": (100, 255, 200),      # Verde agua
    "guest": (0, 200, 100),       # Verde oscuro (people_counter)
    "plate": (200, 150, 50),      # Azul dorado (showcooking)
}

# Color para errores de identificación (BGR - Rojo)
ERROR_COLOR = (0, 0, 255)

# Distancia máxima entre items para considerarlos del mismo grupo (pixels)
ITEM_GROUP_DISTANCE = 100

def draw_yolo_raw(image, detections) -> np.ndarray:
    """
    Dibuja detecciones crudas de YOLO con cajas finas y colores por clase.

    Modo simplificado que muestra solo las detecciones del modelo sin
    información del tracker ni anotaciones adicionales.

    Parameters
    ----------
    image : numpy.ndarray
        Imagen original.
    detections : supervision.Detections
        Detecciones crudas de YOLO con class_name en data.

    Returns
    -------
    annotated_image : numpy.ndarray
        Imagen con las detecciones dibujadas.
    """
    if image is None:
        return image

    annotated_image = image.copy()

    if detections is None or len(detections) == 0:
        return annotated_image

    class_names = detections.data.get("class_name", [])
    confidences = detections.confidence if detections.confidence is not None else []

    for i, cname in enumerate(class_names):
        box = detections.xyxy[i].astype(int)
        x1, y1, x2, y2 = box

        # Color según la clase
        color = CLASS_COLORS.get(cname, (200, 200, 200))

        # Dibujar caja fina
        cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 1)

        # Label con clase y confianza
        conf = confidences[i] if i < len(confidences) else 0.0
        label = f"{cname} {conf:.2f}"

        # Fondo del label
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.4
        thickness = 1
        (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)

        # Posición del label (arriba de la caja)
        label_y = max(y1 - 5, text_h + 5)
        cv2.rectangle(annotated_image, (x1, label_y - text_h - 4), (x1 + text_w + 4, label_y + 2), color, -1)
        cv2.putText(annotated_image, label, (x1 + 2, label_y - 2), font, font_scale, (0, 0, 0), thickness)

    return annotated_image

def _group_items_by_proximity(boxes: List[Tuple[int, int, int, int]], max_distance: int = ITEM_GROUP_DISTANCE) -> List[List[int]]:
    """
    Agrupa items por proximidad espacial usando union-find.

    Parameters
    ----------
    boxes : List[Tuple[int, int, int, int]]
        Lista de bounding boxes [x1, y1, x2, y2]
    max_distance : int
        Distancia máxima entre centroides para agrupar

    Returns
    -------
    List[List[int]]
        Lista de grupos, cada grupo contiene índices de boxes
    """
    if len(boxes) == 0:
        return []

    n = len(boxes)

    # Calcular centroides
    centroids = []
    for box in boxes:
        cx = (box[0] + box[2]) / 2
        cy = (box[1] + box[3]) / 2
        centroids.append((cx, cy))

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

    # Agrupar items cercanos
    for i in range(n):
        for j in range(i + 1, n):
            dx = centroids[i][0] - centroids[j][0]
            dy = centroids[i][1] - centroids[j][1]
            dist = (dx * dx + dy * dy) ** 0.5
            if dist <= max_distance:
                union(i, j)

    # Construir grupos
    groups = {}
    for i in range(n):
        root = find(i)
        if root not in groups:
            groups[root] = []
        groups[root].append(i)

    return list(groups.values())

class VisualEventManager:
    """Gestiona eventos visuales con TTL para mostrar en pantalla."""

    def __init__(self, max_events: int = 64):
        self._current_intersections: List[Dict] = []  # Intersecciones del frame actual
        self._previous_intersections: List[Dict] = []  # Intersecciones del frame anterior
        self._consumption_messages: deque = deque(maxlen=max_events)  # Mensajes "CONSUMIDO"
        self.MESSAGE_TTL_SECONDS = 3.0  # Segundos que dura el mensaje "CONSUMIDO"

    def set_frame_intersections(self, intersections: List[Dict]):
        """Establece las intersecciones del frame actual (guarda anterior por 1 frame más)."""
        self._previous_intersections = self._current_intersections
        self._current_intersections = intersections

    def add_consumption_event(self, event: Dict[str, Any]):
        """Añade un evento de consumo finalizado para mostrar mensaje."""
        event['expire_time'] = time.time() + self.MESSAGE_TTL_SECONDS
        self._consumption_messages.append(event)

    def get_active_intersections(self) -> List[Dict]:
        """Devuelve intersecciones activas (frame actual + anterior = 2 frames)."""
        return self._current_intersections + self._previous_intersections

    def get_active_messages(self) -> List[Dict]:
        """Devuelve los mensajes de consumo que aún deben mostrarse."""
        now = time.time()
        # Limpiar expirados
        while self._consumption_messages and self._consumption_messages[0].get('expire_time', 0) < now:
            self._consumption_messages.popleft()
        return list(self._consumption_messages)

# Singleton global para gestionar eventos visuales por cámara
_visual_managers: Dict[str, VisualEventManager] = {}

def get_visual_manager(cam_code: str) -> VisualEventManager:
    """Obtiene o crea el manager visual para una cámara."""
    if cam_code not in _visual_managers:
        _visual_managers[cam_code] = VisualEventManager()
    return _visual_managers[cam_code]

def draw_image_with_supervision(
    image,
    detections,
    cam_code: Optional[str] = None,
    current_frame: int = 0,
    item_groups: Optional[List[dict]] = None
):
    """
    Dibuja en la imagen los rectángulos de las detecciones con lógica avanzada:
    - Trays/Dispensers: box normal + label con nombre del plato
    - Item groups: bounding box del grupo + puntos verdes en centroides + "{dish_name} {N} Uds."
    - Otras clases: box fina con color por clase
    - Rectángulo amarillo en zona de intersección activa
    - Mensajes "CONSUMIDO {PLATO}" en la parte inferior

    Parameters
    ----------
    image : numpy.ndarray
        Imagen original.
    detections : supervision.Detections
        Detecciones o trackers de Supervision.
    cam_code : str, optional
        Código de cámara para obtener nombres de platos.
    current_frame : int
        Frame actual (no usado actualmente pero disponible).
    item_groups : List[dict], optional
        Lista de grupos de items con info para dibujo:
        [{'group_id': int, 'bbox': list, 'centroids': list, 'dish_name': str, 'item_count': int, 'pending': bool}]

    Returns
    -------
    annotated_image : numpy.ndarray
        Imagen con las detecciones dibujadas.
    """
    if image is None:
        return image

    annotated_image = image.copy()

    # Obtener manager visual si hay cam_code
    visual_manager = get_visual_manager(cam_code) if cam_code else None

    # --- 1. Dibujar votos de consumo como círculos amarillos ---
    if visual_manager:
        for inter in visual_manager.get_active_intersections():
            bbox = inter.get('bbox_intersection')
            if not bbox:
                continue
            x1, y1, x2, y2 = map(int, bbox)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            w, h = x2 - x1, y2 - y1
            radius = max(4, min(w, h) // 2)
            # Círculo amarillo relleno con borde
            cv2.circle(annotated_image, (cx, cy), radius, (0, 255, 255), -1)
            cv2.circle(annotated_image, (cx, cy), radius, (0, 180, 180), 2)

    # --- 2. Dibujar detecciones ---
    if detections is not None and len(detections) > 0:
        class_names = detections.data.get("class_name", [])
        tracker_ids = detections.tracker_id if detections.tracker_id is not None else []

        for i, cname in enumerate(class_names):
            box = detections.xyxy[i].astype(int)
            x1, y1, x2, y2 = box
            tid = int(tracker_ids[i]) if i < len(tracker_ids) and tracker_ids[i] is not None else -1

            # Items se manejan por separado via item_groups
            if cname == "item":
                continue

            # REINICIO DE VARIABLES: Importante para que cada objeto sea independiente
            label = f"#{tid} {cname}"
            is_pending = False
            color = _get_class_color(cname, tid)

            # Lógica de nombres y estado "pending"
            if cam_code is not None:
                if cname == "tray":
                    label = f"#{tid}"

                elif cname == "dispenser":
                    is_pending = DishIdManager.is_pending(cam_code, tid)
                    dish_name = DishIdManager.get_dish_name_for_tray(cam_code, tid)
                    if dish_name:
                        label = f"#{tid} {dish_name}"
                        if dish_name == "ERROR":
                            color = ERROR_COLOR

                elif cname == "bottle":
                    is_pending = DishIdManager.is_pending(cam_code, tid)
                    b_name = DishIdManager.get_dish_name_for_tray(cam_code, tid)
                    if b_name:
                        label = f"#{tid} {b_name}"
                        if b_name == "ERROR":
                            color = ERROR_COLOR

            # Si el Manager indica que está procesando la identificación, forzamos color naranja
            if is_pending:
                color = (0, 165, 255)  # Naranja (BGR)

            # --- DIBUJO FINAL ---
            if cname in ("tray", "dispenser", "bottle"):
                # Grosor 2 para objetos de interés
                cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 2)
                _draw_label_with_bg(annotated_image, label, (x1, y1 - 5), color)
            else:
                # Grosor 1 para objetos secundarios (cucharas, platos sueltos, etc.)
                cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 1)

    # --- 2b. Dibujar grupos de items (con identificación) ---
    if item_groups:
        item_color = CLASS_COLORS.get("item", (100, 255, 200))

        for group in item_groups:
            bbox = group.get('bbox', [])
            centroids = group.get('centroids', [])
            dish_name = group.get('dish_name', '')
            item_count = group.get('item_count', 0)
            is_pending = group.get('pending', False)

            if len(bbox) < 4:
                continue

            x1, y1, x2, y2 = map(int, bbox)

            # Determinar color: rojo si ERROR, naranja si pendiente, verde agua si ok
            if dish_name == "ERROR":
                color = ERROR_COLOR
            elif is_pending:
                color = (0, 165, 255)  # Naranja
            else:
                color = item_color

            # Dibujar bounding box del grupo
            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 2)

            # Label: "{dish_name} {N} Uds." o "IDENTIFICANDO... {N} Uds."
            if dish_name and dish_name not in ("", "IDENTIFICANDO...", "ERROR"):
                label = f"{dish_name} {item_count} Uds."
            elif dish_name == "ERROR":
                label = f"ERROR {item_count} Uds."
            else:
                label = f"IDENTIFICANDO... {item_count} Uds."
            _draw_label_with_bg(annotated_image, label, (x1, y1 - 5), color)

            # Dibujar punto verde en el centroide de cada item del grupo
            for cx, cy in centroids:
                cv2.circle(annotated_image, (int(cx), int(cy)), 5, (0, 255, 0), -1)
                
    # --- 3. Dibujar mensajes "CONSUMIDO" en la parte inferior ---
    if visual_manager:
        active_messages = visual_manager.get_active_messages()
        h, _ = annotated_image.shape[:2]
        y_offset = h - 30

        for ev in reversed(active_messages[-3:]):  # Máximo 3 mensajes visibles
            # Miramos si se trata de un evento de botella o de plato
            event_type = ev.get('dish_name') != ""
            if event_type:
                consumption_name = _get_dish_name_from_event(ev, cam_code)
            else:
                consumption_name = _get_bottle_type_name_from_event(ev,cam_code)

            msg = f"CONSUMIDO {consumption_name}"
            _draw_message_bar(annotated_image, msg, y_offset)
            y_offset -= 35
    return annotated_image

def _get_class_color(class_name: str, tracker_id: int = -1) -> tuple:
    """Obtiene el color para una clase. Si no está definido, genera uno basado en tracker_id."""
    if class_name in CLASS_COLORS:
        return CLASS_COLORS[class_name]
    # Fallback: color basado en tracker_id
    return _color_from_id(tracker_id)

def _color_from_id(tracker_id: int) -> tuple:
    """Genera un color consistente basado en el tracker_id."""
    palette = [
        (255, 56, 56), (56, 255, 56), (56, 56, 255),
        (255, 255, 56), (255, 56, 255), (56, 255, 255),
        (180, 105, 255), (80, 200, 120), (200, 80, 120),
        (128, 128, 255), (128, 255, 128), (255, 128, 128)
    ]
    if tracker_id is None or tracker_id < 0:
        return (200, 200, 200)
    return palette[tracker_id % len(palette)]

def _draw_label_with_bg(image, text: str, position: tuple, color: tuple):
    """Dibuja un label con fondo coloreado."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1

    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = position
    y = max(y, text_h + 5)

    cv2.rectangle(image, (x, y - text_h - 5), (x + text_w + 6, y + 2), color, -1)
    cv2.putText(image, text, (x + 3, y - 2), font, font_scale, (0, 0, 0), thickness)

def _draw_message_bar(image, text: str, y_position: int):
    """Dibuja una barra de mensaje en la parte inferior."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2

    (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)

    overlay = image.copy()
    cv2.rectangle(overlay, (10, y_position - text_h - 10), (text_w + 30, y_position + 5), (0, 200, 255), -1)
    cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)
    cv2.putText(image, text, (20, y_position - 5), font, font_scale, (0, 0, 0), thickness)

def _get_dish_name_from_event(event: Dict, cam_code: Optional[str]) -> str:
    """Obtiene el nombre del plato desde un evento de consumo."""
    # Primero intentar obtener del evento directamente
    dish_name = event.get('dish_name')
    if dish_name:
        return dish_name

    # Fallback: buscar por tray_id
    tray_id = event.get('tray_id')
    if tray_id is not None and cam_code:
        from usecases.consumption_counter.tray_manager import DishIdManager
        dish_name = DishIdManager.get_dish_name_for_tray(cam_code, tray_id)
        if dish_name:
            return dish_name

    # Último recurso: mostrar dish_id
    dish_id = event.get('dish_id')
    if dish_id is not None:
        return f"Plato #{dish_id}"

    return "Desconocido"

def _get_bottle_type_name_from_event(event: Dict, cam_code: Optional[str]) -> str:
    """Obtiene el nombre del tipo de botella desde un evento de consumo."""
    # Primero intentar obtener del evento directamente
    dish_name = event.get('dish_name')
    if dish_name:
        return dish_name

    # Fallback: buscar por bottle_id
    bottle_id = event.get('bottle_id')
    if bottle_id is not None and cam_code:
        name = DishIdManager.get_dish_name_for_tray(cam_code, bottle_id)
        if name:
            return name

    # Último recurso: mostrar dish_id
    dish_id = event.get('dish_id')
    if dish_id is not None:
        return f"Plato #{dish_id}"

    return "Desconocido"