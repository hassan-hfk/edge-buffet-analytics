import queue
import time
import math
import numpy as np

from shared.logging_config import get_logger
logger = get_logger("mbo.usecase.consumption")
from shared.events.event_sender_worker import Event, EventType
from usecases.consumption_counter.tray_manager import DishIdManager
from shared.utils.geometry import (
    calculate_overlap_ratio,
    calculate_box_center,
    calculate_box_center_int,
    calculate_distance
)

class BottleTiltAnalyzer:
    """
    Analizador de consumo de bebidas HÍBRIDO (Geometría + Interacción).
    
    LOGICA:
    1. Detecta Botellas y Manos (TOUCH).
    2. Asocia Botella <-> Mano mediante IoU/Overlap.
    3. Solo si la botella está "HELD" (sostenida), evalúa el TILT (inclinación).
    4. Genera evento solo si: Held + Tilted + Stable.
    """

    def __init__(self,
                 events_queue,
                 BOTTLE_ID,
                 TOUCH_ID,                   
                 cam_code: str = "XX",
                 min_frames: int = 15,
                 tilt_threshold: float = 0.20,
                 motion_threshold: float = 2.0,
                 stability_threshold: float = 3.0,
                 grace_frames: int = 10,
                 min_touch_overlap: float = 0.10
                 ):
        
        self.events_queue = events_queue
        self.bottle_id_cls = BOTTLE_ID
        self.touch_id_cls = TOUCH_ID
        self.cam_code = cam_code
        
        # Parámetros físicos
        self.min_frames = min_frames
        self.tilt_threshold = tilt_threshold
        self.motion_threshold = motion_threshold
        self.stability_threshold = stability_threshold
        self.grace_frames = grace_frames
        self.min_touch_overlap = min_touch_overlap

        # Estado
        self._events = []
        self._bottle_states = {} 
        self._pending_end = {}   
        
        # Cache visual
        self._last_bottle_center = {}
        self._seen_bottles = set()

        logger.info("[INIT] BottleAnalyzer initialized (Tilt + Touch Validation).")

    # ---------- Helpers Geométricos ----------
    @staticmethod
    def _get_aspect_ratio(box):
        w = box[2] - box[0]
        h = box[3] - box[1]
        return w / (h + 1e-6)

    # ---------- Pipeline Principal ----------
    def step(self, tracked_objects, frame_no: int):
        # 1. Indexar Botellas y Touches actuales
        current_bottles = {}
        current_touches = []

        if tracked_objects is not None and tracked_objects.tracker_id is not None:
            for i, cid in enumerate(tracked_objects.class_id):
                tid = int(tracked_objects.tracker_id[i])
                bbox = tracked_objects.xyxy[i].tolist()
                cid = int(cid)

                if cid == self.bottle_id_cls:
                    current_bottles[tid] = bbox
                elif cid == self.touch_id_cls:
                    current_touches.append((tid, bbox))

        self._seen_bottles = set(current_bottles.keys())

        # 2. Recuperación tiempo de gracia
        for bid in list(current_bottles.keys()):
            if bid in self._pending_end:
                del self._pending_end[bid]

        # 3. Lógica Cinemática (Por botella)
        for bid, bbox in current_bottles.items():
            # Buscar si hay una mano tocando esta botella
            holding_touch_id = self._find_holding_touch(bbox, current_touches)
            self._process_bottle_logic(bid, bbox, holding_touch_id, frame_no)

        # 4. Gestión de Desapariciones (con persistencia anti-flickering)
        active_ids = set(self._bottle_states.keys())
        visible_ids = set(current_bottles.keys())
        lost_ids = active_ids - visible_ids

        for bid in lost_ids:
            state = self._bottle_states[bid]
            state['missing_frames'] = state.get('missing_frames', 0) + 1

            # Solo eliminar si lleva más de 30 frames desaparecida (~1 segundo)
            if state['missing_frames'] > 30:
                if state['state'] == 'POURING':
                    self._move_to_pending(bid, state, frame_no)
                del self._bottle_states[bid]

        # Resetear missing_frames para botellas que siguen visibles
        for bid in visible_ids:
            if bid in self._bottle_states:
                self._bottle_states[bid]['missing_frames'] = 0

        # 5. Finalizar eventos expirados
        self._finalize_pending(frame_no)

    def _find_holding_touch(self, bottle_box, touches):
        """
        Retorna el ID del touch que mejor sostiene la botella, o None.
        Criterio: Mayor overlap relativo a la mano (Hand Overlap).
        """
        best_tid = None
        best_score = 0.0
        
        for tid, tbox in touches:
            # Usamos overlap_ratio(touch, bottle) porque la mano suele ser más pequeña o igual
            score = calculate_overlap_ratio(tbox, bottle_box)
            
            if score > self.min_touch_overlap and score > best_score:
                best_score = score
                best_tid = tid
        
        return best_tid
    
    def _process_bottle_logic(self, bid, bbox, touch_id, frame_no):
        if bid not in self._bottle_states:
            self._bottle_states[bid] = {
                'state': 'CALIBRATING',
                'baseline_ar': None,
                'ar_buffer': [],
                'last_center': calculate_box_center(bbox),
                'pour_frames': 0,
                'last_touch_id': None,
                'missing_hand_patience': 0,  # Cuántos frames aguantamos sin mano
                'missing_tilt_patience': 0,  # Cuántos frames aguantamos si endereza un poco
                'missing_frames': 0          # Frames consecutivos sin detección (anti-flickering)
            }
        
        b = self._bottle_states[bid]
        
        # Datos actuales
        curr_center = calculate_box_center(bbox)
        curr_ar = self._get_aspect_ratio(bbox)
        bbox_w = bbox[2] - bbox[0]
        
        # Umbrales Dinámicos
        dynamic_motion_thr = max(2.0, bbox_w * 0.10)
        # Relajamos estabilidad si ya estamos sirviendo (histéresis)
        if b['state'] == 'POURING':
            dynamic_stable_thr = max(4.0, bbox_w * 0.15) # Más tolerante durante la acción
        else:
            dynamic_stable_thr = max(2.0, bbox_w * 0.05) # Estricto para empezar

        # Cálculo de velocidad
        prev_center = b['last_center']
        velocity = calculate_distance(curr_center, prev_center)
        b['last_center'] = curr_center
        self._last_bottle_center[bid] = calculate_box_center_int(bbox)

        # Booleanos de Estado
        is_held = (touch_id is not None)
        
        # --- LÓGICA DE CALIBRACIÓN ---
        if b['state'] == 'CALIBRATING':
            # Si se mueve mucho, reset buffer
            if velocity > dynamic_motion_thr:
                b['ar_buffer'] = []
                return

            # ESTRATEGIA "FORCE CALIBRATE":
            # Incluso si hay mano, si está muy quieta y acumulamos buffer, calibramos.
            b['ar_buffer'].append(curr_ar)
            
            # Necesitamos más muestras si hay mano (para asegurar que no es una pose rara)
            samples_needed = 20 if is_held else 10 
            
            if len(b['ar_buffer']) > samples_needed:
                b['baseline_ar'] = float(np.median(b['ar_buffer']))
                b['state'] = 'IDLE'
            return

        if b['baseline_ar'] is None:
            return # Esto no tendriá que pasar nunca pero por si acaso

        # --- DETECCIÓN TILT ---
        ar_change = abs(curr_ar - b['baseline_ar']) / b['baseline_ar']
        is_tilted = ar_change > self.tilt_threshold
        is_stable = velocity < dynamic_stable_thr

        # --- MÁQUINA DE ESTADOS PRINCIPAL ---
        if b['state'] == 'IDLE':
            # Para ENTRAR a Pouring, somos ESTRICTOS:
            # Tiene que haber Tilt + Estabilidad + Mano
            if is_tilted and is_stable and is_held:
                b['state'] = 'POURING'
                b['pour_frames'] = 1
                b['last_touch_id'] = touch_id
                
                # Reset paciencia al iniciar evento
                b['missing_hand_patience'] = 0 
                b['missing_tilt_patience'] = 0 
                
            else:
                # Drift fix MEJORADO
                ar_variation = abs(curr_ar - b['baseline_ar']) / (b['baseline_ar'] + 1e-6)

                # Solo actualizamos si la variación es menor al 5% (ruido), no si es un tilt real
                if not is_tilted and velocity < 0.5 and not is_held and ar_variation < 0.05:
                    b['baseline_ar'] = 0.99 * b['baseline_ar'] + 0.01 * curr_ar # Hacemos la actualización más lenta (1%)
        elif b['state'] == 'POURING':
            # Para MANTENER Pouring, somos TOLERANTES (Hysteresis):
            
            # 1. Gestión de la Mano Perdida (Debounce Hand)
            if is_held:
                b['last_touch_id'] = touch_id # Actualizamos con la mano actual
                b['missing_hand_patience'] = 0 # Reset
            else:
                b['missing_hand_patience'] += 1 # Contamos frame sin mano

            # 2. Gestión del Tilt (Debounce Tilt)
            if is_tilted:
                b['missing_tilt_patience'] = 0
            else:
                b['missing_tilt_patience'] += 1
            
            # CONDICIÓN DE RUPTURA:
            # Se rompe si la mano O el tilt desaparecen por más de X frames
            hand_lost_too_long = b['missing_hand_patience'] > 5 
            tilt_lost_too_long = b['missing_tilt_patience'] > 5 
            
            if not hand_lost_too_long and not tilt_lost_too_long:
                # SEGUIMOS SIRVIENDO
                b['pour_frames'] += 1
                
                # Debug Overlay visual
                self._events.append({
                    "type": "debug", "msg": f"POUR {b['pour_frames']}f", 
                    "cam": self.cam_code, "xy": calculate_box_center_int(bbox), "color": (0, 255, 0)
                })
            else:
                # FINALIZAMOS EVENTO                
                self._move_to_pending(bid, b, frame_no)
                
                # Reset a IDLE y limpiar contadores
                b['state'] = 'IDLE'
                b['pour_frames'] = 0
                b['missing_hand_patience'] = 0
                b['missing_tilt_patience'] = 0

    # ---------- Gestión de Eventos y Backend ----------
    def _move_to_pending(self, bid, state, frame_no):
        if state['pour_frames'] < self.min_frames:
            return 
        
        xy = self._last_bottle_center.get(bid, (0,0))
        
        self._pending_end[bid] = {
            'end_frame': frame_no,
            'expire_frame': frame_no + self.grace_frames,
            'duration': state['pour_frames'],
            'xy': xy,
            'touch_id': state['last_touch_id']
        }

    def _finalize_pending(self, frame_no):
        for bid in list(self._pending_end.keys()):
            pen = self._pending_end[bid]
            if frame_no >= pen['expire_frame']:
                self._emit_event(bid, pen, frame_no)
                del self._pending_end[bid]

    def _emit_event(self, bid, data, frame_no):
        duration = data['duration']
        xy = data['xy']
        touch_id = data['touch_id']

        dish_id = None
        dish_name = "Desconocida"
        tracker_exposed_uuid = None

        try:
            dish_id = DishIdManager.get_dish_id_for_tray(self.cam_code, bid)
            dish_name = DishIdManager.get_dish_name_for_tray(self.cam_code, bid) or "Desconocida"
            tracker_exposed_uuid = DishIdManager.get_tracker_exposed_uuid_for_tray(self.cam_code, bid)
        except Exception as e:
            logger.error(f"Manager Error: {e}")

        # Filtrar botellas NOISE (dish_id=0 o None) - no enviar eventos
        if dish_id in (0, "0", None):
            logger.debug(f"[{self.cam_code}] Skipping NOISE/unidentified bottle event (dish_id={dish_id}): bottle_id={bid}")
            return

        event = Event(
            event_type=EventType.BOTTLE_POUR,
            position_id=self.cam_code,
            tray_id=bid,
            tracker_exposed_uuid=tracker_exposed_uuid,
            dish_id=dish_id
        )

        try:
            if DishIdManager.is_pending(self.cam_code, bid):
                DishIdManager.add_pending_event(self.cam_code, bid, event)
            else:
                try:
                    self.events_queue.put_nowait(event)
                except queue.Full:
                    logger.warning(f"[{self.cam_code}][BOTTLE] Events queue full, discarding event for bottle #{bid}")
        except Exception as e:
            logger.warning(f"[{self.cam_code}][BOTTLE] Error enqueuing event for bottle #{bid}: {e}")

        # Overlay Visualization
        self._events.append({
            "type": "consumption",
            "subtype": "bottle_pour",
            "cam": self.cam_code,
            "frame_idx": frame_no,
            "when": time.time(),
            "bottle_id": bid,
            "touch_id": touch_id,
            "dish_name": dish_name,
            "xy": xy,
            "duration_frames": duration,
        })

    def pop_events(self):
        ev_copy = self._events
        self._events = []
        return ev_copy

    def reset(self):
        self._bottle_states.clear()
        self._pending_end.clear()
        self._events.clear()
        self._seen_bottles.clear()
