"""
ItemGroupConsumptionTracker: Detecta consumo en item groups (postres individuales).

Logica basada en sesiones con baseline persistente:
- baseline = maximo item_count observado (se actualiza con reposiciones)
- Mano entra -> capturar baseline actual
- Mano sale -> esperar estabilizacion -> si count < baseline = consumo
- Si count sube sin mano = reposicion -> actualizar baseline
"""
from typing import Dict, List, Any

from shared.logging_config import get_logger
logger = get_logger("mbo.usecase.consumption")
from shared.events.event_sender_worker import Event, EventType
from shared.system.env import env

class ItemGroupConsumptionTracker:
    """
    Tracker de consumo para item groups.

    Mantiene un baseline persistente por grupo que representa el conteo
    "de referencia". Solo se emiten eventos cuando el conteo baja respecto
    al baseline. Si el conteo sube (reposicion), el baseline se actualiza.
    """

    def __init__(self, cam_code: str, events_queue):
        self.cam_code = cam_code
        self.events_queue = events_queue

        # Baseline persistente por grupo: { group_id: int }
        # Representa el ultimo conteo alto conocido (high watermark)
        self._baselines: Dict[int, int] = {}

        # Sesiones activas (mano sobre grupo): { group_id: session_dict }
        self._sessions: Dict[int, dict] = {}

        # Sesiones en estabilizacion: { group_id: session_dict + 'left_frame' }
        self._stabilizing: Dict[int, dict] = {}

        # Cooldowns: { group_id: last_event_frame }
        self._cooldowns: Dict[int, int] = {}

        logger.info(f"[ItemGroupConsumptionTracker] Initialized for cam {cam_code}")

    def step(
        self,
        touch_boxes_fullres: List[list],
        item_groups: List[dict],
        frame_idx: int
    ) -> None:
        """
        Procesa un frame de interacciones mano-grupo.

        Parameters
        ----------
        touch_boxes_fullres : List[list]
            Touch bboxes [x1,y1,x2,y2] en coordenadas fullres.
        item_groups : List[dict]
            Grupos con 'group_id', 'bbox' (fullres), 'item_count', 'dish_name', 'pending'.
        frame_idx : int
            Indice del frame actual.
        """
        # 1. Determinar que grupos tienen mano encima
        groups_with_hand = set()
        group_map = {g['group_id']: g for g in item_groups}

        overlap_min = env.ITEM_GROUP_HAND_OVERLAP_MIN

        for touch_box in touch_boxes_fullres:
            for group in item_groups:
                ratio = self._overlap_ratio(touch_box, group['bbox'])
                if ratio >= overlap_min:
                    groups_with_hand.add(group['group_id'])

        # 2. Actualizar baselines para grupos SIN mano encima
        #    Si item_count sube = reposicion -> actualizar baseline
        for group in item_groups:
            gid = group['group_id']
            count = group['item_count']

            if gid not in groups_with_hand and gid not in self._sessions and gid not in self._stabilizing:
                current_baseline = self._baselines.get(gid)
                if current_baseline is None:
                    # Primera vez que vemos este grupo
                    self._baselines[gid] = count
                elif count > current_baseline:
                    logger.info(
                        f"[ITEM_GROUP_CONSUMPTION] Cam {self.cam_code} | Grupo #{gid} | "
                        f"Reposicion detectada: {current_baseline} -> {count}"
                    )
                    self._baselines[gid] = count

        # 3. Actualizar sesiones activas
        for gid in groups_with_hand:
            group = group_map.get(gid)
            if group is None:
                continue

            if gid in self._stabilizing:
                # Mano volvio durante estabilizacion -> reactivar sesion
                session = self._stabilizing.pop(gid)
                del session['left_frame']
                session['last_active_frame'] = frame_idx
                session['active_frames'] += 1
                self._sessions[gid] = session
                logger.debug(f"[ITEM_GROUP_CONSUMPTION] Cam {self.cam_code} | Grupo #{gid} | Mano volvio, sesion reactivada")
            elif gid not in self._sessions:
                # Nueva sesion - usar baseline persistente
                baseline = self._baselines.get(gid, group['item_count'])
                self._sessions[gid] = {
                    'baseline_count': baseline,
                    'start_frame': frame_idx,
                    'last_active_frame': frame_idx,
                    'active_frames': 1,
                    'tracker_exposed_uuid': self._get_tracker_exposed_uuid(gid),
                    'dish_id': self._get_group_dish_id(gid),
                }
                logger.debug(
                    f"[ITEM_GROUP_CONSUMPTION] Cam {self.cam_code} | Grupo #{gid} | "
                    f"Mano detectada, baseline_count={baseline}"
                )
            else:
                # Sesion ya activa -> actualizar
                self._sessions[gid]['last_active_frame'] = frame_idx
                self._sessions[gid]['active_frames'] += 1

        # 4. Mover sesiones sin mano a estabilizacion
        to_stabilize = []
        for gid in list(self._sessions.keys()):
            if gid not in groups_with_hand:
                to_stabilize.append(gid)

        for gid in to_stabilize:
            session = self._sessions.pop(gid)
            session['left_frame'] = frame_idx
            self._stabilizing[gid] = session
            logger.debug(
                f"[ITEM_GROUP_CONSUMPTION] Cam {self.cam_code} | Grupo #{gid} | "
                f"Mano salio, esperando estabilizacion ({env.ITEM_GROUP_STABILIZATION_FRAMES} frames)"
            )

        # 5. Procesar estabilizaciones completadas
        stabilization_frames = env.ITEM_GROUP_STABILIZATION_FRAMES
        min_interaction = env.ITEM_GROUP_MIN_INTERACTION_FRAMES
        cooldown_frames = env.ITEM_GROUP_CONSUMPTION_COOLDOWN

        completed = []
        for gid, session in self._stabilizing.items():
            if frame_idx - session['left_frame'] >= stabilization_frames:
                completed.append(gid)

                # Obtener conteo actual
                current_count = group_map[gid]['item_count'] if gid in group_map else None

                if current_count is None:
                    logger.debug(
                        f"[ITEM_GROUP_CONSUMPTION] Cam {self.cam_code} | Grupo #{gid} | "
                        f"Grupo ya no existe, descartando sesion"
                    )
                    continue

                baseline = session['baseline_count']
                delta = baseline - current_count
                active_frames = session['active_frames']

                logger.debug(
                    f"[ITEM_GROUP_CONSUMPTION] Cam {self.cam_code} | Grupo #{gid} | "
                    f"Estabilizado: baseline={baseline}, "
                    f"current={current_count}, delta={delta}, active_frames={active_frames}"
                )

                # Actualizar baseline al conteo estabilizado
                # (si subio = reposicion, si bajo = consumo confirmado)
                self._baselines[gid] = current_count

                # Validar consumo
                if delta <= 0:
                    continue
                if active_frames < min_interaction:
                    logger.debug(
                        f"[ITEM_GROUP_CONSUMPTION] Cam {self.cam_code} | Grupo #{gid} | "
                        f"Descartado: active_frames={active_frames} < min={min_interaction}"
                    )
                    continue

                # Cooldown check
                last_event = self._cooldowns.get(gid, -999999)
                if frame_idx - last_event < cooldown_frames:
                    logger.debug(
                        f"[ITEM_GROUP_CONSUMPTION] Cam {self.cam_code} | Grupo #{gid} | "
                        f"En cooldown, descartando"
                    )
                    continue

                # Emitir eventos
                tracker_exposed_uuid = session.get('tracker_exposed_uuid', '')
                dish_id = session.get('dish_id')

                for i in range(delta):
                    event = Event(
                        event_type=EventType.TOUCH,
                        position_id=self.cam_code,
                        tray_id=None,
                        dish_id=dish_id,
                        tracker_exposed_uuid=tracker_exposed_uuid,
                        extra_data={'utensil_kind': 'hand', 'item_seq': i}
                    )
                    try:
                        self.events_queue.put_nowait(event)
                    except Exception:
                        logger.warning(f"[ITEM_GROUP_CONSUMPTION] Events queue full, dropping event")

                self._cooldowns[gid] = frame_idx
                logger.info(
                    f"[ITEM_GROUP_CONSUMPTION] Cam {self.cam_code} | Grupo #{gid} | "
                    f"Emitidos {delta} eventos de consumo (dish_id={dish_id})"
                )

        for gid in completed:
            self._stabilizing.pop(gid, None)

        # 6. Cleanup: eliminar baselines de grupos que ya no existen
        stale = [gid for gid in self._baselines if gid not in group_map]
        for gid in stale:
            del self._baselines[gid]

    def _get_tracker_exposed_uuid(self, tracker_id: int) -> str:
        """Obtiene tracker_exposed_uuid de ItemGroupManager por tracker_id."""
        from usecases.consumption_counter.item_group_manager import ItemGroupManager
        cam_key = str(self.cam_code)
        with ItemGroupManager._STATE_LOCK:
            for g in ItemGroupManager._CAM_STATE.get(cam_key, []):
                if g.get('tracker_id') == tracker_id:
                    return g.get('tracker_exposed_uuid', '')
        return ''

    def _get_group_dish_id(self, tracker_id: int) -> Any:
        """Obtiene dish_id de ItemGroupManager por tracker_id."""
        from usecases.consumption_counter.item_group_manager import ItemGroupManager
        cam_key = str(self.cam_code)
        with ItemGroupManager._STATE_LOCK:
            for g in ItemGroupManager._CAM_STATE.get(cam_key, []):
                if g.get('tracker_id') == tracker_id:
                    return g.get('dish_id')
        return None

    @staticmethod
    def _overlap_ratio(box_a: list, box_b: list) -> float:
        """
        Calcula overlap ratio: area_interseccion / area_box_a.

        Parameters
        ----------
        box_a : list
            [x1, y1, x2, y2] - touch box
        box_b : list
            [x1, y1, x2, y2] - group box

        Returns
        -------
        float
            Ratio de 0.0 a 1.0
        """
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)

        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0

        inter = (ix2 - ix1) * (iy2 - iy1)
        area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
        return inter / area_a
