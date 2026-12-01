import queue
import time
from typing import List, Dict, Tuple, Any

from shared.logging_config import get_logger
logger = get_logger("mbo.usecase.consumption")
from shared.events.event_sender_worker import Event, EventType
from usecases.consumption_counter.tray_manager import DishIdManager
from shared.utils.geometry import (
    calculate_overlap_ratio,
    calculate_box_center,
    calculate_box_center_int,
    calculate_iou,
    calculate_distance,
    point_in_box,
)

class TrayInteractionManager:
    """
    Detector de consumo en bandejas basado en votación, con filtrado por odómetro y fallback para manos.

    Arquitectura (Votación + Grace Period):
    - Cada TOUCH (detección de mano) abre una sesión que acumula votos frame a frame.
    - Los votos registran sobre qué bandeja se interactúa y con qué utensilio (cuchara, pinza o mano).
    - Si un TOUCH desaparece (pérdida de ID del tracker), arranca un "grace period" (tiempo de gracia).
    - Si el TOUCH reaparece antes de que expire, la sesión se recupera sin cortes.
    - Al cerrar la sesión, gana la bandeja con más votos (ponderados) y se lanza el evento si se valida.

    Mejora 1 - Odómetro (Anti-ruido):
    - Al crear la sesión, guardo el centro inicial de la mano.
    - En cada frame actualizo el max_displacement (distancia máxima desde el punto de entrada).
    - Al finalizar, el evento solo se dispara si el desplazamiento total supera un umbral dinámico.

    Mejora 2 - Fallback de mano sola:
    - Si no detecto ningún utensilio dentro del touch, el sistema revisa la zona de las yemas de los dedos 
      (esquina inferior-izquierda o derecha según la lateralidad).
    - Si esa región pisa una bandeja, se registra un voto de tipo 'hand'.

    Mejora 3 - Votos Ponderados por Quietud (Filtro de Tránsito):
    - No todos los votos valen "1". Se calcula un peso basado en la velocidad del utensilio/mano.
    - Si el movimiento es rápido (tránsito sobre bandejas), el voto pesa poco (0.5).
    - Si el movimiento es lento o nulo (acción de coger comida), el voto pesa mucho (2.0).
    - Esto evita que las bandejas "atravesadas" ganen a la bandeja donde realmente se detuvo la mano.

    Mejora 4 - Validación dinámica:
    - El umbral de movimiento se calcula como: diagonal de la bandeja * displacement_frac 
      (5% para manos, algo más relajado para utensilios).
    - Si un utensilio desaparece con suficientes votos, se lanza un "quick-fire" que se salta 
      el check de desplazamiento del odómetro.
    """

    def __init__(self,
                 events_queue,
                 TOUCH_ID,
                 TRAY_ID,
                 SPOON_ID,
                 TONG_ID,
                 DISPENSER_ID,
                 cam_code: str = "XX",
                 min_frames: int = 2,
                 min_touch_target_ratio: float = 0.05,
                 min_obj_in_touch_ratio: float = 0.05,
                 min_motion_px: float = 1,
                 utensil_quadrant_frac: float = 0.1,
                 touch_corner_frac: float = 0.15,
                 min_region_in_tray_ratio: float = 0.3,
                 hand_min_region_in_tray_ratio: float = 0.05,
                 min_intersection_area_px: float = 0.0,
                 touch_grace_frames: int = 6,
                 require_motion_for_utensil: bool = False,
                 count_first_as_motion: bool = True,
                 handedness_eps: float = 0.05,
                 hand_displacement_frac: float = 0.05,
                 utensil_displacement_frac: float = 0.02,
                 event_cooldown_frames: int = 45,
                 touch_cooldown_frames: int = 45,
                 quiet_threshold_px: float = 3.0,
                 max_speed_px: float = 50.0,
                 weight_min: float = 0.5,
                 weight_max: float = 2.0
                 ):
        self.events_queue = events_queue

        # Class IDs
        self.touch_id_cls = TOUCH_ID
        self.tray_id_cls = TRAY_ID
        self.spoon_id_cls = SPOON_ID
        self.tong_id_cls = TONG_ID
        self.dispenser_id_cls = DISPENSER_ID

        # Parameters
        self.min_frames = int(min_frames)
        self.min_touch_target_ratio = float(min_touch_target_ratio)
        self.min_obj_in_touch_ratio = float(min_obj_in_touch_ratio)
        self.min_motion_px = float(min_motion_px)
        self.utensil_quadrant_frac = float(utensil_quadrant_frac)
        self.touch_corner_frac = float(touch_corner_frac)
        self.min_region_in_tray_ratio = float(min_region_in_tray_ratio)
        self.hand_min_region_in_tray_ratio = float(hand_min_region_in_tray_ratio)
        self.min_intersection_area_px = float(min_intersection_area_px)
        self.touch_grace_frames = int(touch_grace_frames)
        self.require_motion_for_utensil = bool(require_motion_for_utensil)
        self.count_first_as_motion = bool(count_first_as_motion)
        self.handedness_eps = float(handedness_eps)
        self.hand_displacement_frac = float(hand_displacement_frac)
        self.utensil_displacement_frac = float(utensil_displacement_frac)
        self.event_cooldown_frames = int(event_cooldown_frames)
        self.touch_cooldown_frames = int(touch_cooldown_frames)
        self.quiet_threshold_px = float(quiet_threshold_px)
        self.max_speed_px = float(max_speed_px)
        self.weight_min = float(weight_min)
        self.weight_max = float(weight_max)

        # State
        self.cam_code = cam_code
        self._events: List[Dict] = []
        # AnchorTracker de las bandejas, inyectado en cada step(). Fuente de respaldo
        # del tracker_exposed_uuid cuando DishIdManager aun no tiene la bandeja.
        self._tray_tracker = None

        self._touch_count: Dict[int, int] = {}
        self._last_utensil_center: Dict[Tuple[str, int], Tuple[float, float]] = {}
        self._seen_utensils: set = set()
        self._seen_touches: set = set()

        # Sessions: touch_id -> session dict
        # Session structure:
        # {
        #   'start_frame', 'last_frame', 'active_frames',
        #   'votes': { key -> {'count': float, 'records': []} },  # count = sum of weights
        #   'handed': 'RIGHT'|'LEFT',
        #   'initial_center': (cx, cy),      # Odometer: entry point
        #   'max_displacement': float,        # Odometer: max distance from entry
        # }
        self._touch_sessions: Dict[int, dict] = {}

        # Pending grace: touch_id -> pending dict
        self._pending_end: Dict[int, dict] = {}

        # Tray cooldowns: tray_id -> last frame that fired an event
        self._tray_cooldowns: Dict[int, int] = {}

        # Touch cooldowns: touch_id -> last frame that fired an event
        self._touch_cooldowns: Dict[int, int] = {}

        logger.info("[INIT] TrayInteractionManager initialized (voting+odometer mode).")

    def pop_events(self):
        ev = self._events
        self._events = []
        return ev

    pop_spoon_over_tray_events = pop_events

    def reset(self):
        self._events.clear()
        self._touch_count.clear()
        self._last_utensil_center.clear()
        self._touch_sessions.clear()
        self._pending_end.clear()
        self._tray_cooldowns.clear()
        self._touch_cooldowns.clear()

    # ---------- Geometry helpers ----------

    @staticmethod
    def _intersect_box(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        if ix2 <= ix1 or iy2 <= iy1:
            return None
        return [ix1, iy1, ix2, iy2]

    @staticmethod
    def _area(box):
        if box is None:
            return 0.0
        x1, y1, x2, y2 = map(float, box)
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @staticmethod
    def _box_diagonal(box):
        x1, y1, x2, y2 = map(float, box)
        w, h = x2 - x1, y2 - y1
        return (w ** 2 + h ** 2) ** 0.5

    def _intersect_ratio(self, region_box, tray_box):
        inter = self._intersect_box(region_box, tray_box)
        if inter is None:
            return 0.0, None, 0.0
        inter_area = self._area(inter)
        region_area = max(1e-6, self._area(region_box))
        return inter_area / region_area, inter, inter_area

    @staticmethod
    def _bottom_right_region(box, frac_w, frac_h):
        x1, y1, x2, y2 = map(float, box)
        w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
        rx1 = x1 + (1.0 - frac_w) * w
        ry1 = y1 + (1.0 - frac_h) * h
        return [rx1, ry1, x2, y2]

    @staticmethod
    def _bottom_left_region(box, frac_w, frac_h):
        x1, y1, x2, y2 = map(float, box)
        w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
        rx2 = x1 + frac_w * w
        ry1 = y1 + (1.0 - frac_h) * h
        return [x1, ry1, rx2, y2]

    def _best_target_intersection_for_region(self, region_box, targets_dict, _cache=None):
        if not targets_dict:
            return 0.0, None, None
        if _cache is not None:
            key = (tuple(region_box), id(targets_dict))
            cached = _cache.get(key)
            if cached is not None:
                return cached
        best_r, best_id, best_inter = 0.0, None, None
        for rid, rbox in targets_dict.items():
            r, inter, _ = self._intersect_ratio(region_box, rbox)
            if r > best_r:
                best_r, best_id, best_inter = r, rid, inter
        result = (best_r, best_id, best_inter)
        if _cache is not None:
            _cache[key] = result
        return result

    # ---------- Session management ----------

    def _ensure_session(self, touch_id, frame_no, touch_box):
        ses = self._touch_sessions.get(touch_id)
        center = calculate_box_center(touch_box)
        if ses is None:
            ses = {
                'start_frame': frame_no,
                'last_frame': frame_no,
                'active_frames': 0,
                'votes': {},
                'handed': 'RIGHT',
                'initial_center': center,
                'max_displacement': 0.0,
                'prev_center': center,
                'dist_frame': self.max_speed_px,
            }
            self._touch_sessions[touch_id] = ses
        else:
            ses['last_frame'] = frame_no
            # Update odometer
            d = calculate_distance(center, ses['initial_center'])
            if d > ses['max_displacement']:
                ses['max_displacement'] = d
            # Update per-frame velocity
            ses['dist_frame'] = calculate_distance(center, ses['prev_center'])
            ses['prev_center'] = center
        return ses

    def _compute_vote_weight(self, dist_frame: float) -> float:
        """Non-linear weight: quiet hand -> high weight, fast transit -> low weight."""
        if dist_frame <= self.quiet_threshold_px:
            return self.weight_max
        if dist_frame >= self.max_speed_px:
            return self.weight_min
        # Linear interpolation between thresholds
        t = (dist_frame - self.quiet_threshold_px) / (self.max_speed_px - self.quiet_threshold_px)
        return self.weight_max + t * (self.weight_min - self.weight_max)

    def _add_vote(self, ses, key, record, weight: float = 1.0):
        bucket = ses['votes'].get(key)
        if bucket is None:
            bucket = {'count': 0.0, 'records': []}
            ses['votes'][key] = bucket
        bucket['count'] += weight
        record['weight'] = weight
        bucket['records'].append(record)

    def _pick_winner(self, ses):
        if not ses['votes']:
            return None, None, 0.0, -1.0
        best_key, best_count, best_score = None, -1.0, -1.0
        for key, bucket in ses['votes'].items():
            top_score = max((rec.get('score', 0.0) for rec in bucket['records']), default=-1.0)
            if (bucket['count'] > best_count) or (bucket['count'] == best_count and top_score > best_score):
                best_key, best_count, best_score = key, bucket['count'], top_score
        best_rec = max(ses['votes'][best_key]['records'], key=lambda r: (r.get('score', 0.0), r['frame_no']))
        return best_key, best_rec, best_count, best_score

    def _move_to_pending(self, touch_id, frame_no):
        ses = self._touch_sessions.pop(touch_id, None)
        if ses is None:
            return

        key, best_rec, count, best_score = self._pick_winner(ses)

        end_center = None
        dynamic_threshold = self.min_motion_px

        if best_rec is not None:
            kind_r = best_rec.get('kind', 'hand')
            uid_r  = best_rec.get('uid', -1)
            if kind_r != 'hand' and uid_r != -1:
                end_center = self._last_utensil_center.get((kind_r, uid_r))
            elif kind_r == 'hand':
                end_center = ses.get('prev_center')  # útil para debug

        # Compute dynamic threshold from tray diagonal
        bbox_tray = best_rec.get('bbox_tray') if best_rec else None
        kind = best_rec.get('kind') if best_rec else 'hand'

        if bbox_tray:
            tray_diag = self._box_diagonal(bbox_tray)
            if kind == 'hand':
                dynamic_threshold = max(0.4, tray_diag * self.hand_displacement_frac)
            else:
                dynamic_threshold = max(0.4, tray_diag * self.utensil_displacement_frac)

        # Count actual frames that voted for the winning bucket (not weighted sum)
        vote_records = 0
        if key and key[0] != 'none' and key in ses['votes']:
            vote_records = len(ses['votes'][key].get('records', []))

        self._pending_end[touch_id] = {
            'session': ses,
            'end_frame': frame_no,
            'expire_frame': frame_no + self.touch_grace_frames,
            'winner': None if best_rec is None else {
                'key': key,
                'record': best_rec,
                'count': count,
                'score': best_score,
                'vote_records': vote_records,
            },
            'end_center': end_center,
            'dynamic_threshold': dynamic_threshold,
        }

    def _finalize_pending_if_due(self, frame_no, names):
        for tid in list(self._pending_end.keys()):
            pen = self._pending_end[tid]
            win = pen['winner']

            # Quick fire: utensil disappeared and enough votes
            # Requires both weight sum AND actual frame count >= min_frames
            # (weight_max=2.0 means 1 quiet frame already gives count=2.0 >= min_frames=2,
            #  so without the records check a single frame triggers quick_fire on entry)
            quick_fire = False
            if win and win['key'][0] != 'none':
                kind = win['record']['kind']
                uid = win['record']['uid']
                vote_records = win.get('vote_records', 0)
                if (kind != 'hand'
                        and (kind, uid) not in self._seen_utensils
                        and win['count'] >= self.min_frames
                        and (vote_records >= self.min_frames or win['count'] >= self.min_frames * 1.5)):
                    quick_fire = True

            if pen['expire_frame'] > frame_no and not quick_fire:
                continue

            # Finalize
            pen = self._pending_end.pop(tid)
            ses = pen['session']
            life = ses['last_frame'] - ses['start_frame'] + 1

            if not win:
                continue

            key = win['key']
            if key[0] == 'none':
                continue

            best_tray = key[1]

            # --- Cooldown check (anti-bounce) ---
            last_fired = self._tray_cooldowns.get((best_tray, tid))
            if last_fired is not None and (frame_no - last_fired) < self.event_cooldown_frames:
                continue

            last_touch_fired = self._touch_cooldowns.get(tid)
            if last_touch_fired is not None and (frame_no - last_touch_fired) < self.touch_cooldown_frames:
                continue

            rec = win['record']
            kind = rec['kind']
            uid = rec['uid']
            end_center = pen['end_center']
            move_thr = pen.get('dynamic_threshold', self.min_motion_px)

            # --- Displacement validation (Odometer) ---
            fire = False

            if kind == 'hand':
                # For hand-only, use session max_displacement
                hand_disp = ses.get('max_displacement', 0.0)
                if hand_disp >= move_thr:
                    fire = True
                    reason = f"HAND MOVED {hand_disp:.1f}px (thr={move_thr:.1f})"
                else:
                    continue
            else:
                # For utensils: quick fire or movement check
                if quick_fire:
                    fire = True
                    reason = "QUICK FIRE (UTENSIL LEFT)"
                else:
                    exists_now = (kind, uid) in self._seen_utensils
                    if not exists_now:
                        fire = True
                        reason = "UTENSIL DISAPPEARED"
                    else:
                        now_center = self._last_utensil_center.get((kind, uid))
                        if end_center is None or now_center is None:
                            fire = True
                            reason = "NO_CENTER"
                        else:
                            dist = calculate_distance(now_center, end_center)
                            if dist >= move_thr:
                                fire = True
                                reason = f"UTENSIL MOVED {dist:.1f}px (thr={move_thr:.1f})"
                            else:
                                fire = False

            if fire:
                ev = self._register_consumption_event(
                    frame_no=pen['end_frame'],
                    touch_id=tid,
                    tray_id=best_tray,
                    duration_frames=life,
                    cam_id=self.cam_code,
                    names=names,
                    xy=rec.get('xy'),
                    bbox_region=rec.get('bbox_region'),
                    bbox_tray=rec.get('bbox_tray'),
                    utensil_kind=kind,
                    utensil_id=uid if uid != -1 else None,
                )
                self._events.append(ev)
                self._tray_cooldowns[best_tray] = frame_no
                self._touch_cooldowns[tid] = frame_no
    
    # ---------- Main step ----------

    def step(self, tracked_tray, tracked_other, frame_no: int, names=None, tray_tracker=None):
        # El tracker se guarda para _register_consumption_event: es la fuente de
        # verdad del tracker_exposed_uuid, que el AnchorTracker asigna al CREAR el
        # anchor (anchor_tracker.py, "Assign UUID at creation"), mucho antes de que
        # exista embedding o entrada en DishIdManager.
        self._tray_tracker = tray_tracker
        trays: Dict[int, list] = {}
        dispensers: Dict[int, list] = {}
        tray_thresholds: Dict[int, float] = {}
        # Memoize region→tray intersection results within this frame
        _region_cache: Dict[tuple, tuple] = {}

        def _index_container(batch):
            if batch is None or len(batch) == 0 or batch.tracker_id is None:
                return
            for i in range(len(batch)):
                cid = int(batch.class_id[i]) if batch.class_id is not None else -1
                tid_raw = batch.tracker_id[i]
                if tid_raw is None:
                    continue
                tid = int(tid_raw)
                box = batch.xyxy[i].astype(float).tolist()
                if cid == self.tray_id_cls:
                    # Usar home_bbox del tracker para consistencia con embeddings
                    if tray_tracker is not None:
                        anchor_state = tray_tracker.get_anchor_state(tid)
                        if anchor_state is not None and anchor_state.get("home_bbox") is not None:
                            home_bbox = anchor_state["home_bbox"]
                            box = home_bbox.tolist() if hasattr(home_bbox, 'tolist') else list(home_bbox)
                    trays[tid] = box
                    diag = self._box_diagonal(box)
                    tray_thresholds[tid] = max(0.4, diag * self.utensil_displacement_frac)
                elif cid == self.dispenser_id_cls:
                    dispensers[tid] = box

        _index_container(tracked_tray)
        _index_container(tracked_other)

        # Index touches and utensils
        touches: List[Tuple[int, list]] = []
        utensils: List[Tuple[Tuple[str, int], list]] = []

        if tracked_other is not None and len(tracked_other) > 0 and tracked_other.tracker_id is not None:
            for i in range(len(tracked_other)):
                tid_raw = tracked_other.tracker_id[i]
                if tid_raw is None:
                    continue
                tid = int(tid_raw)
                cid = int(tracked_other.class_id[i]) if tracked_other.class_id is not None else -1
                box = tracked_other.xyxy[i].astype(float).tolist()
                if cid == self.touch_id_cls:
                    touches.append((tid, box))
                elif cid == self.spoon_id_cls:
                    utensils.append((("spoon", tid), box))
                elif cid == self.tong_id_cls:
                    utensils.append((("tong", tid), box))

        self._seen_utensils = set(k for k, _ in utensils)
        self._seen_touches = set(t for t, _ in touches)

        # Recover sessions from grace period
        for tid, _ in touches:
            if tid in self._pending_end:
                pen = self._pending_end.pop(tid)
                self._touch_sessions[tid] = pen['session']
                self._touch_sessions[tid]['last_frame'] = frame_no

        # Inside-metrics helper
        def inside_metrics(tbox, ubox):
            r_obj = calculate_overlap_ratio(ubox, tbox)
            r_touch = calculate_overlap_ratio(tbox, ubox)
            iou = calculate_iou(ubox, tbox)
            cx, cy = calculate_box_center(ubox)
            center_in = point_in_box((cx, cy), tbox)
            score = max(r_obj, r_touch, iou)
            return {"r_obj": r_obj, "r_touch": r_touch, "iou": iou,
                    "center_in": center_in, "score": score, "center": (cx, cy)}

        # ---- Loop through each TOUCH ----
        for touch_id, touch_box in touches:
            ses = self._ensure_session(touch_id, frame_no, touch_box)

            corner_L = self._bottom_left_region(touch_box, self.touch_corner_frac, self.touch_corner_frac)
            corner_R = self._bottom_right_region(touch_box, self.touch_corner_frac, self.touch_corner_frac)

            # (A) Find utensil candidates and determine handedness
            cands = []
            for (kind, uid), ubox in utensils:
                m = inside_metrics(touch_box, ubox)
                qualifies = m["center_in"] or (m["score"] >= self.min_obj_in_touch_ratio)
                cands.append(((kind, uid), ubox, m, qualifies))
            cands.sort(key=lambda x: x[2]["score"], reverse=True)

            for (kind, uid), ubox, m, qualifies in cands:
                if not qualifies:
                    continue
                u_in_left = calculate_overlap_ratio(ubox, corner_L)
                u_in_right = calculate_overlap_ratio(ubox, corner_R)
                cx, cy = m["center"]
                center_in_L = point_in_box((cx, cy), corner_L)
                if center_in_L or (u_in_left >= self.min_obj_in_touch_ratio and (u_in_left - u_in_right) > self.handedness_eps):
                    ses['handed'] = 'LEFT'
                    break

            # (B) Activation: corner of touch must overlap tray or dispenser
            corner_touch = corner_L if ses['handed'] == 'LEFT' else corner_R
            tray_r_act, tray_rid_act, _ = self._best_target_intersection_for_region(corner_touch, trays, _cache=_region_cache)
            disp_r_act, _, _ = self._best_target_intersection_for_region(corner_touch, dispensers, _cache=_region_cache)

            active = (tray_r_act >= self.min_touch_target_ratio) or (disp_r_act >= self.min_touch_target_ratio)

            # Rescue: try utensil-corner if touch-corner didn't activate
            if not active:
                for (kind, uid), ubox, m, qualifies in cands:
                    if not qualifies:
                        continue
                    sub = (self._bottom_left_region(ubox, self.utensil_quadrant_frac, self.utensil_quadrant_frac)
                           if ses['handed'] == 'LEFT'
                           else self._bottom_right_region(ubox, self.utensil_quadrant_frac, self.utensil_quadrant_frac))
                    sub_ratio, tray_rid_sub, inter_sub = self._best_target_intersection_for_region(sub, trays, _cache=_region_cache)
                    if tray_rid_sub is not None and sub_ratio >= self.min_region_in_tray_ratio and self._area(inter_sub) >= self.min_intersection_area_px:
                        active = True
                        tray_rid_act = tray_rid_sub
                        break

            # Hand-only rescue: if still not active and no qualifying utensil,
            # try the opposite corner — handedness defaults to RIGHT but hands can
            # approach from either side, so the initial corner choice may be wrong.
            if not active:
                other_corner = corner_R if ses['handed'] == 'LEFT' else corner_L
                tray_r_other, tray_rid_other, _ = self._best_target_intersection_for_region(
                    other_corner, trays, _cache=_region_cache
                )
                disp_r_other, _, _ = self._best_target_intersection_for_region(
                    other_corner, dispensers, _cache=_region_cache
                )
                if tray_r_other >= self.min_touch_target_ratio or disp_r_other >= self.min_touch_target_ratio:
                    active = True
                    tray_rid_act = tray_rid_other
                    ses['handed'] = 'RIGHT' if ses['handed'] == 'LEFT' else 'LEFT'

            if not active:
                self._touch_count[touch_id] = 0
                continue

            ses['active_frames'] += 1
            self._touch_count[touch_id] = self._touch_count.get(touch_id, 0) + 1

            # (C) VOTING: Dual Tip Check for utensils
            voted_utensil = False
            for (kind, uid), ubox, m, qualifies in cands:
                if not qualifies:
                    continue

                target_tid = tray_rid_act if tray_rid_act else -1
                move_thr = tray_thresholds.get(target_tid, self.min_motion_px)

                cx, cy = m["center"]
                last = self._last_utensil_center.get((kind, uid))
                if last is None:
                    moved = bool(self.count_first_as_motion)
                else:
                    dist = calculate_distance((cx, cy), last)
                    moved = dist >= move_thr

                if self.require_motion_for_utensil and not moved:
                    continue

                # Dual tip check: test both sides
                sub_L = self._bottom_left_region(ubox, self.utensil_quadrant_frac, self.utensil_quadrant_frac)
                ratio_L, id_L, inter_L = self._best_target_intersection_for_region(sub_L, trays, _cache=_region_cache)

                sub_R = self._bottom_right_region(ubox, self.utensil_quadrant_frac, self.utensil_quadrant_frac)
                ratio_R, id_R, inter_R = self._best_target_intersection_for_region(sub_R, trays, _cache=_region_cache)

                valid_L = (id_L is not None) and (ratio_L >= self.min_region_in_tray_ratio) and (self._area(inter_L) >= self.min_intersection_area_px)
                valid_R = (id_R is not None) and (ratio_R >= self.min_region_in_tray_ratio) and (self._area(inter_R) >= self.min_intersection_area_px)

                best_sub, best_inter, best_ratio, best_rid, side_winner = None, None, 0.0, None, ses['handed']

                if valid_L and valid_R:
                    if ratio_L > ratio_R:
                        best_sub, best_inter, best_ratio, best_rid, side_winner = sub_L, inter_L, ratio_L, id_L, 'LEFT'
                    else:
                        best_sub, best_inter, best_ratio, best_rid, side_winner = sub_R, inter_R, ratio_R, id_R, 'RIGHT'
                elif valid_L:
                    best_sub, best_inter, best_ratio, best_rid, side_winner = sub_L, inter_L, ratio_L, id_L, 'LEFT'
                elif valid_R:
                    best_sub, best_inter, best_ratio, best_rid, side_winner = sub_R, inter_R, ratio_R, id_R, 'RIGHT'

                if best_rid is not None:
                    if ses['handed'] != side_winner:
                        ses['handed'] = side_winner

                    weight = self._compute_vote_weight(ses.get('dist_frame', 0.0))
                    self._add_vote(ses, ('tray', best_rid), {
                        'xy': calculate_box_center_int(best_inter),
                        'bbox_region': best_sub,
                        'bbox_tray': trays[best_rid],
                        'bbox_intersection': best_inter,
                        'score': float(best_ratio),
                        'kind': kind,
                        'uid': uid,
                        'frame_no': frame_no,
                        'side': side_winner,
                    }, weight=weight)
                    self._events.append({
                        "type": "vote", "subtype": "utensil",
                        "cam": self.cam_code, "frame_idx": frame_no,
                        "xy": calculate_box_center_int(best_inter),
                        "bbox": best_sub, "bbox_intersection": best_inter,
                        "bbox_tray": trays[best_rid],
                        "tray_id": best_rid, "touch_id": touch_id,
                        "utensil_kind": kind, "utensil_id": uid,
                        "color": (255, 0, 0), "thickness": 2,
                    })
                    voted_utensil = True
                    break

            # (D) HAND-ONLY FALLBACK: if no utensil voted, check hand fingertip region
            if not voted_utensil:
                # Try both corners — handedness may be unreliable without a visible utensil
                ratio_L_h, tid_L_h, inter_L_h = self._best_target_intersection_for_region(
                    corner_L, trays, _cache=_region_cache
                )
                ratio_R_h, tid_R_h, inter_R_h = self._best_target_intersection_for_region(
                    corner_R, trays, _cache=_region_cache
                )
                if ratio_L_h >= ratio_R_h:
                    hand_ratio, hand_tray_id, hand_inter, hand_side = ratio_L_h, tid_L_h, inter_L_h, 'LEFT'
                else:
                    hand_ratio, hand_tray_id, hand_inter, hand_side = ratio_R_h, tid_R_h, inter_R_h, 'RIGHT'
                hand_corner = corner_L if hand_side == 'LEFT' else corner_R

                if hand_tray_id is not None and hand_ratio >= self.hand_min_region_in_tray_ratio:
                    ses['handed'] = hand_side  # Update handedness based on best corner
                    hand_weight = self._compute_vote_weight(ses.get('dist_frame', 0.0))
                    self._add_vote(ses, ('tray', hand_tray_id), {
                        'xy': calculate_box_center_int(hand_inter) if hand_inter else calculate_box_center_int(hand_corner),
                        'bbox_region': hand_corner,
                        'bbox_tray': trays[hand_tray_id],
                        'bbox_intersection': hand_inter,
                        'score': float(hand_ratio),
                        'kind': 'hand',
                        'uid': touch_id,
                        'frame_no': frame_no,
                        'side': hand_side,
                    }, weight=hand_weight)
                    self._events.append({
                        "type": "vote", "subtype": "hand",
                        "cam": self.cam_code, "frame_idx": frame_no,
                        "xy": calculate_box_center_int(hand_inter) if hand_inter else calculate_box_center_int(hand_corner),
                        "bbox": hand_corner, "bbox_intersection": hand_inter,
                        "bbox_tray": trays[hand_tray_id],
                        "tray_id": hand_tray_id, "touch_id": touch_id,
                        "color": (0, 255, 0), "thickness": 2,
                    })

        # ---- End-of-frame bookkeeping ----
        for (kind, uid), ubox in utensils:
            self._last_utensil_center[(kind, uid)] = calculate_box_center(ubox)
        for key in list(self._last_utensil_center.keys()):
            if key not in self._seen_utensils:
                self._last_utensil_center.pop(key, None)

        alive = set(self._seen_touches)
        ended = [tid for tid in list(self._touch_sessions.keys()) if tid not in alive]
        for tid in ended:
            self._move_to_pending(tid, frame_no)

        self._finalize_pending_if_due(frame_no, names)

        for tid in list(self._touch_count.keys()):
            if tid not in alive:
                self._touch_count.pop(tid, None)

    # ---------- Event registration ----------

    def _register_consumption_event(self,
                                    frame_no: int,
                                    touch_id: int,
                                    tray_id: int,
                                    duration_frames: int,
                                    cam_id: str,
                                    names=None,
                                    xy=None,
                                    bbox_region=None,
                                    bbox_tray=None,
                                    utensil_kind=None,
                                    utensil_id=None,
                                    ) -> Dict[str, Any]:
        dish_id = None
        dish_name = None
        tracker_exposed_uuid = None
        try:
            if tray_id is not None and tray_id >= 0:
                dish_id = DishIdManager.get_dish_id_for_tray(cam_id, tray_id)
                dish_name = DishIdManager.get_dish_name_for_tray(cam_id, tray_id)
                tracker_exposed_uuid = DishIdManager.get_tracker_exposed_uuid_for_tray(cam_id, tray_id)
        except Exception as e:
            logger.debug(f"[{self.cam_code}] DishIdManager lookup failed for tray #{tray_id}: {e}")

        # DishIdManager no siempre tiene la bandeja. El bucle que la registra
        # (use_case._run_asset_pipeline) hace `continue` sin crear entrada cuando el
        # anchor todavia no tiene embedding u home_bbox — pero para entonces el anchor
        # YA esta vivo y esta funcion ya puede dispararse sobre el. Ese hueco es lo que
        # mandaba `tray_uuid: ""` y se comia el 34 % de los consumos con un 400.
        #
        # El AnchorTracker asigna el tracker_exposed_uuid al crear el anchor, asi que
        # lo tiene desde el primer frame. Se usa como respaldo: el UUID es el mismo que
        # llevara el EXPOSED cuando salga, de modo que el backend correlaciona despues
        # (buffet_service empareja por ConsumptionEvent.tray_uuid) y el consumo no se
        # pierde aunque llegue antes que la identificacion de su bandeja.
        if not tracker_exposed_uuid and self._tray_tracker is not None:
            try:
                estado = self._tray_tracker.get_anchor_state(tray_id)
                if estado:
                    tracker_exposed_uuid = estado.get("tracker_exposed_uuid")
                    if tracker_exposed_uuid:
                        logger.info(
                            f"[CONSUMO] Camara {cam_id} | anchor #{tray_id} aun sin "
                            f"entrada utilizable en DishIdManager; se usa el "
                            f"tracker_exposed_uuid del AnchorTracker"
                        )
            except Exception as exc:  # noqa: BLE001
                logger.debug(f"[{self.cam_code}] no se pudo leer el anchor #{tray_id}: {exc}")

        # Si ni el tracker lo tiene, el evento es irrecuperable: el backend exige
        # tray_uuid para scoop/pinch, y para touch exige tray_uuid o dish_id (que el
        # edge no manda a proposito). Enviarlo con "" es un 400 seguro, asi que no se
        # envia y se deja constancia con el motivo.
        if not tracker_exposed_uuid:
            try:
                motivo = DishIdManager.diagnose_tray_lookup(cam_id, tray_id)
            except Exception:
                motivo = "desconocido"
            logger.warning(
                f"[CONSUMO][DESCARTADO] Camara {cam_id} | anchor #{tray_id} sin "
                f"tracker_exposed_uuid ni en DishIdManager (motivo={motivo}) ni en el "
                f"AnchorTracker (utensilio={utensil_kind}) -> no se envia"
            )
            # OJO con el "type": NO puede ser "consumption". El unico consumidor de
            # pop_events() filtra por ese valor y se lo pasa a add_consumption_event(),
            # que espera el payload completo (frame_idx, dish_name, xy, bboxes...).
            # Con un tipo propio, el descarte se queda en la lista para quien quiera
            # contarlo y ningun filtro existente lo recoge.
            return {
                "type": "consumption_descartado",
                "subtype": "sin_bandeja",
                "cam": cam_id,
                "tray_id": tray_id,
                "utensil_kind": utensil_kind,
                "motivo": motivo,
            }

        bbox_intersection = self._intersect_box(bbox_region, bbox_tray) if (bbox_region and bbox_tray) else None

        anchor_xy = (0, 0)
        if bbox_intersection is not None:
            anchor_xy = calculate_box_center_int(bbox_intersection)
        elif xy is not None:
            anchor_xy = xy
        elif bbox_region is not None:
            anchor_xy = calculate_box_center_int(bbox_region)
        elif bbox_tray is not None:
            anchor_xy = calculate_box_center_int(bbox_tray)

        if anchor_xy is not None and len(anchor_xy) >= 2:
            anchor_xy = (int(anchor_xy[0]), int(anchor_xy[1]))
        else:
            anchor_xy = (0, 0)

        event = Event(
            event_type=EventType.TOUCH,
            position_id=cam_id,
            tray_id=tray_id,
            tracker_exposed_uuid=tracker_exposed_uuid,
            dish_id=dish_id,
            extra_data={"utensil_kind": utensil_kind},
        )

        try:
            self.events_queue.put_nowait(event)
            logger.info(f"[BACKEND] Event sent: dish_id={dish_id}, tray_id={tray_id}, cam={cam_id}")
        except queue.Full:
            logger.warning(f"[EVENTS] Queue full, event discarded for tray #{tray_id}")

        subtype = "hand_direct" if utensil_kind == "hand" else "consumption"
        payload = {
            "type": "consumption",
            "subtype": subtype,
            "cam": cam_id,
            "frame_idx": frame_no,
            "when": time.time(),
            "touch_id": touch_id,
            "tray_id": tray_id,
            "dish_id": dish_id,
            "dish_name": dish_name,
            "xy": anchor_xy,
            "bbox_spoon": bbox_region,
            "bbox_region": bbox_region,
            "bbox_tray": bbox_tray,
            "bbox_intersection": bbox_intersection,
            "duration_frames": duration_frames,
            "utensil_kind": utensil_kind,
        }
        if utensil_id is not None:
            payload["utensil_id"] = utensil_id
        return payload