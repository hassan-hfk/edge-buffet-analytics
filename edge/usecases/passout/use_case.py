#!/usr/bin/env python3
"""
Passout UseCase — Tray state machine (1 bandeja física = 1 evento backend).

Lógica:
  - Se ABRE una `ActiveTray` cuando llega un sample SIRU con peso >= MIN.
    La cámara NO abre bandejas; solo aporta frames mientras hay bandeja viva.
  - Se CIERRA una `ActiveTray` por una de estas señales:
      a) PRINT recibido → emite KITCHEN_OUT con peso del PRINT, fin.
      b) Peso < MIN durante WEIGHT_DROP_HYSTERESIS_S consecutivos →
         entra en `PendingKitchenIn` esperando LATE_PRINT_GRACE_S.
         - Si llega PRINT en ese grace → convierte a KITCHEN_OUT.
         - Si llega una nueva bandeja (peso re-sube) → emite la pending
           como KITCHEN_IN y abre la nueva.
         - Si expira el grace sin PRINT → emite KITCHEN_IN con la moda.
  - PRINT huérfano (sin bandeja activa ni pending) → emite KITCHEN_OUT con
    peso del PRINT y la imagen más reciente del buffer (≤ ORPHAN_FRAME_AGE).
    Si no hay frame reciente → drop con warning.
  - PRINTs separados por < PRINT_DEBOUNCE_S son ruido firmware (se ignoran).
  - Vision-only (restaurant, sin báscula): cuando la bandeja se estabiliza en
    zona NO se emite en caliente. Se esperan PASSOUT_SETTLE_DELAY_S (3s por
    defecto, configurable por estación) y se recorta un frame FRESCO: el plato
    ya está posado, sin manos ni motion blur, y el embedding DINOv3 se calcula
    sobre esa misma imagen. Si al vencer el retardo la bandeja ya no está en
    zona, se cae al crop acumulado de siempre para no perder el evento.
  - El tracker ByteTrack se usa SOLO para asociar imagen y dedup contra
    re-detecciones del mismo objeto físico — nunca define la bandeja.

Peso emitido:
  - KITCHEN_OUT (cualquier sub-caso): peso del PRINT.
  - KITCHEN_IN: moda de muestras SIRU acumuladas durante la bandeja.

Callers (interfaz preservada):
  process_detections(frame_yolo, frame_fullres, detections, frame_idx)
  on_weight_update(weight_kg, unit, stable, connected)
  on_print_block(weight_kg)
"""
import base64
import hashlib
import json
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from io import BytesIO
from typing import Deque, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import supervision as sv
from PIL import Image as PILImage

from shared.logging_config import get_logger
logger = get_logger("mbo.usecase.passout")
from shared.camera.preprocess import unproject_letterbox
from shared.events.event_sender_worker import Event as SenderEvent, EventType as SenderEventType
from shared.system.env import env


@dataclass
class TrayFrameRecord:
    """Frame con tray detectada en zona, almacenado JPEG-encoded para no
    explotar memoria durante periodos largos (~100 KB vs ~6 MB raw a 1080p)."""
    ts: float
    jpeg_bytes: bytes
    bbox_fullres: Tuple[int, int, int, int]
    confidence: float
    tracker_id: int


@dataclass
class ActiveTray:
    """Bandeja viva en la báscula: hay peso >= MIN sostenido. Se cierra por
    weight-drop sostenido (→ PendingKitchenIn), por llegada de PRINT
    (→ KITCHEN_OUT directo) o por cambio sostenido de tracker_id (→ KITCHEN_IN
    de la tray actual + apertura de una nueva)."""
    started_ts: float
    last_weight_above_min_ts: float
    weights: List[float] = field(default_factory=list)
    tray_frames: List[TrayFrameRecord] = field(default_factory=list)
    tracker_ids: Set[int] = field(default_factory=set)
    fallback_frame: Optional[np.ndarray] = None
    # tracker_id que abrió la tray. Sirve de referencia para detectar
    # cambios sostenidos a una bandeja nueva sin que el peso caiga < MIN.
    opening_tid: Optional[int] = None
    # Buffer rolling de tids vistos en los últimos K frames. Cuando todos
    # apuntan a un tid != opening_tid de forma consistente, hay cambio en
    # caliente y cerramos la tray. maxlen se fija en _vision_check_tid_change.
    recent_tids: Deque[int] = field(default_factory=lambda: deque(maxlen=32))


@dataclass
class PendingKitchenIn:
    """Bandeja cerrada por weight-drop sin PRINT. Espera LATE_PRINT_GRACE_S
    por un PRINT tardío que la convierta en KITCHEN_OUT. Si vence sin PRINT
    o entra una nueva bandeja por peso, se emite como KITCHEN_IN."""
    tray: ActiveTray
    closed_ts: float
    pending_until: float


@dataclass(eq=False)
class VisionSettlePending:
    """Bandeja de restaurant ya estabilizada esperando el retardo de asentado
    antes de recortar el frame que viaja al backend. `expires_at` acota la
    espera: si la bandeja desaparece de zona, el evento sale igual con el crop
    acumulado en vez de perderse."""
    tray: ActiveTray
    capture_at: float
    expires_at: float


@dataclass
class DeferredZeroPrint:
    """PRINT recibido con peso ~0 que esperamos sea un retraso del firmware
    sobre una bandeja que aún no se ha estabilizado en el stream. Si dentro
    de la ventana de gracia llega un peso útil del stream → adoptarlo como
    peso del PRINT. Si vence sin peso → descartar (ghost del firmware)."""
    ts: float
    original_weight_g: float
    expires_at: float


def _crop_to_base64(crop_bgr: np.ndarray, quality: int = 85) -> str:
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = PILImage.fromarray(rgb)
    buffer = BytesIO()
    pil_img.save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _idempotency_key(
    embedding: Optional[np.ndarray],
    weight_grams: float,
    period_started_ts: float,
) -> str:
    emb_snippet = embedding[:10].tolist() if embedding is not None else []
    data = json.dumps(
        {
            "embedding": emb_snippet,
            "weight": weight_grams,
            "ts": int(period_started_ts * 1000),
        },
        sort_keys=True,
    )
    return hashlib.sha256(data.encode()).hexdigest()[:32]


def _bbox_area(b: Tuple[int, int, int, int]) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1); ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = _bbox_area(a) + _bbox_area(b) - inter
    if union <= 0:
        return 0.0
    return inter / union


class PassoutUseCase:
    """Listen Period state machine para mesa de pase con báscula."""

    def __init__(
        self,
        station_id: str,
        frame_width: int = 1920,
        frame_height: int = 1080,
        debug_show: bool = False,
        events_queue=None,
        embedding_client=None,
        model_names: Optional[Dict[int, str]] = None,
        vision_only: bool = False,
    ):
        self.station_id = station_id
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.debug_show = debug_show
        self.events_queue = events_queue
        self._embedding_client = embedding_client
        self._debug_frame: Optional[np.ndarray] = None
        self._local_extractor = None
        # Vision-only: ignora báscula y dispara KITCHEN_OUT cuando la bandeja
        # se mantiene quieta en zona STABILITY_FRAMES frames con IoU consistente.
        # Sin báscula → on_weight_update / on_print_block no-op; FSM visual paralela.
        self._vision_only = vision_only
        self._vision_stable_frames = 0
        self._vision_last_bbox: Optional[Tuple[int, int, int, int]] = None
        # Retardo de asentado (solo vision-only) y bandejas esperándolo.
        # El valor se resuelve por estación: env global con override
        # PASSOUT_SETTLE_DELAY_S_<STATION_ID>.
        self._settle_delay_s: float = env.passout_settle_delay_s(station_id)
        self._vision_settle_pending: List[VisionSettlePending] = []

        self._tray_class_id, self._dish_class_id = self._resolve_class_ids(model_names)

        # ByteTrack mínimo: confirm a 1 frame, IoU matching laxo (0.4), sin
        # reID. Solo asigna tracker_ids estables a las detecciones para que
        # el dedup posterior distinga "misma bandeja re-detectada por flicker"
        # de "bandeja nueva". ByteTrack supervision asigna ids monotonic
        # increasing → nunca reusa, dedup permanente sin ventana temporal.
        # lost_buffer = 2× WEIGHT_DROP_HYSTERESIS_S × FPS (cubre flickers
        # cortos durante una bandeja apoyada).
        self._tracker_fps = 30
        self._tracker_lost_buffer = max(
            30, int(env.PASSOUT_WEIGHT_DROP_HYSTERESIS_S * self._tracker_fps * 2)
        )
        self._tracker = sv.ByteTrack(
            track_activation_threshold=0.25,
            lost_track_buffer=self._tracker_lost_buffer,
            minimum_matching_threshold=0.4,
            frame_rate=self._tracker_fps,
            minimum_consecutive_frames=1,
        )

        self._lock = threading.Lock()
        self._active_tray: Optional[ActiveTray] = None
        self._pending_kitchen_in: Optional[PendingKitchenIn] = None
        self._last_print_ts: float = 0.0
        # Buffer circular de frames recientes con tray detectada en zona.
        # Sirve para asociar imagen a PRINTs huérfanos (sin bandeja activa
        # ni pending). 60 frames ≈ 2s a 30fps, suficiente para encontrar un
        # frame válido dentro de ORPHAN_PRINT_FRAME_AGE_S=5s.
        self._recent_frame_buffer: Deque[TrayFrameRecord] = deque(maxlen=60)

        self._scale_zone: Optional[Tuple[int, int, int, int]] = None
        self._fullres_w: int = 0
        self._fullres_h: int = 0
        self._frame_idx: int = 0

        self._current_weight_grams: float = 0.0
        self._weight_stable: bool = True
        self._scale_connected: bool = False

        # Dedup por tracker_id, SIN ventana temporal. ByteTrack no reusa ids
        # → cualquier re-aparición ES la misma bandeja física. deque acotado
        # solo para liberar memoria de ids antiguos.
        self._emitted_tracker_ids: Deque[int] = deque(maxlen=512)
        self._last_dedup_hit_ts: float = 0.0
        self._last_dedup_reason: str = ""

        # Último evento emitido al backend — sirve para mostrar un banner
        # sostenido en el debug frame durante _EMIT_BANNER_TTL_S segundos.
        self._last_emit_ts: float = 0.0
        self._last_emit_type: Optional[str] = None
        self._last_emit_weight_g: float = 0.0
        self._last_emit_print_received: bool = False

        # Post-emit gate: tras emitir KITCHEN_IN o KITCHEN_OUT, bloquear la
        # apertura de una nueva ActiveTray hasta detectar evidencia de que
        # la bandeja física anterior fue retirada. Dos señales aceptables:
        #   1) Peso cruza por debajo de MIN (retirada limpia).
        #   2) Caída brusca desde el peso emitido (swap rápido sin pasar
        #      por 0: weight_emit − min(weight desde emit) ≥ REARM_DROP_G).
        # Sin esto, una bandeja que sigue en la báscula tras el emit abre
        # un nuevo periodo cuyo cierre por weight-drop al retirarla genera
        # un KITCHEN_IN espurio (= misma bandeja contada como entrante).
        self._require_weight_drop_before_rearm: bool = False
        self._min_weight_since_emit_g: float = 0.0

        # PRINT con peso ~0 diferido a la espera de peso útil del stream.
        # Ver DeferredZeroPrint y _PRINT_ZERO_WEIGHT_THRESHOLD_G.
        self._deferred_zero_print: Optional[DeferredZeroPrint] = None

        logger.info(
            f"[PASSOUT] Initialized station={station_id}, "
            f"frame={frame_width}x{frame_height}, "
            f"tray_id={self._tray_class_id}, dish_id={self._dish_class_id}, "
            f"vision_only={vision_only}, "
            f"min_weight={env.PASSOUT_MIN_WEIGHT_GRAMS}g, "
            f"weight_drop_hyst={env.PASSOUT_WEIGHT_DROP_HYSTERESIS_S}s, "
            f"late_print_grace={env.PASSOUT_LATE_PRINT_GRACE_S}s, "
            f"print_debounce={env.PASSOUT_PRINT_DEBOUNCE_S}s, "
            f"orphan_frame_age={env.PASSOUT_ORPHAN_PRINT_FRAME_AGE_S}s, "
            f"zone_side_pct={env.PASSOUT_SCALE_ZONE_SIDE_PCT}, "
            f"iou_cluster={env.PASSOUT_IOU_CLUSTER_THRESHOLD}, "
            f"vision_stability_frames={env.PASSOUT_VISION_STABILITY_FRAMES}, "
            f"vision_stability_iou={env.PASSOUT_VISION_STABILITY_IOU}, "
            f"settle_delay={self._settle_delay_s}s, "
            f"invert_in_out={env.PASSOUT_INVERT_IN_OUT}, "
            f"tracker_lost_buffer={self._tracker_lost_buffer}, "
            f"debug_show={debug_show}"
        )

    @staticmethod
    def _resolve_class_ids(model_names: Optional[Dict[int, str]]) -> Tuple[int, int]:
        if not model_names:
            logger.warning("[PASSOUT] model_names no provisto; usando fallback tray=7 dish=1")
            return 7, 1
        ids: Dict[str, int] = {}
        for cid, cname in model_names.items():
            lname = str(cname).lower()
            if lname == "tray":
                ids["tray"] = int(cid)
            elif lname == "dish":
                ids["dish"] = int(cid)
        tray_id = ids.get("tray", -1)
        dish_id = ids.get("dish", -1)
        if tray_id < 0:
            logger.error(f"[PASSOUT] Clase 'tray' no encontrada en model_names={model_names}")
        return tray_id, dish_id

    @property
    def current_weight_grams(self) -> float:
        return self._current_weight_grams

    # ─────────────────────────── Public callbacks ─────────────────────────────

    def on_weight_update(self, weight_kg: float, unit: str, stable: bool, connected: bool = True) -> None:
        if self._vision_only:
            return
        self._scale_connected = connected
        u = unit.lower()
        if u == "kg":
            grams = weight_kg * 1000.0
        elif u == "g":
            grams = weight_kg
        elif u == "lb":
            grams = weight_kg * 453.592
        else:
            grams = weight_kg * 1000.0
        self._current_weight_grams = grams
        self._weight_stable = stable

        now = time.time()
        # Acciones que ejecutar fuera del lock (envío al events_queue / log
        # ruidoso). Cada entrada es ("event_type", tray, weight_g_or_None).
        pending_emits: List[Tuple[str, ActiveTray, Optional[float]]] = []
        # Acción de PRINT rescatado (de un Zero-weight PRINT diferido).
        # Se ejecuta fuera del lock al final.
        rescued_print_action: Optional[Tuple[str, Optional[ActiveTray], float]] = None

        with self._lock:
            # Rescate de Zero-weight PRINT diferido: si hay uno vivo y este
            # sample del stream trae peso útil, lo adoptamos como peso del
            # PRINT y lo procesamos AHORA. Si la ventana de gracia expiró
            # sin peso útil, descartamos (era un ghost del firmware).
            if self._deferred_zero_print is not None:
                if now > self._deferred_zero_print.expires_at:
                    elapsed = now - self._deferred_zero_print.ts
                    logger.info(
                        f"[PASSOUT] Zero-weight PRINT grace expired "
                        f"(elapsed={elapsed:.2f}s) — dropping "
                        f"(likely firmware ghost)"
                    )
                    self._deferred_zero_print = None
                elif grams >= env.PASSOUT_MIN_WEIGHT_GRAMS:
                    elapsed = now - self._deferred_zero_print.ts
                    logger.info(
                        f"[PASSOUT] Zero-weight PRINT rescued by stream "
                        f"weight={grams:.0f}g (elapsed={elapsed:.2f}s, "
                        f"stable={stable})"
                    )
                    self._deferred_zero_print = None
                    rescued_print_action = self._process_print_locked(grams, now)

            # Post-emit gate: actualizar min-since-emit y comprobar si las
            # dos señales de re-arme se han disparado (cruce de MIN o caída
            # brusca desde el peso emitido).
            if self._require_weight_drop_before_rearm:
                if grams < self._min_weight_since_emit_g:
                    self._min_weight_since_emit_g = grams
                delta_from_emit = (
                    self._last_emit_weight_g - self._min_weight_since_emit_g
                )
                crossed_min = grams < env.PASSOUT_MIN_WEIGHT_GRAMS
                sharp_drop = delta_from_emit >= self._REARM_DROP_GRAMS
                if crossed_min or sharp_drop:
                    reason = (
                        f"weight < MIN ({grams:.0f}g < "
                        f"{env.PASSOUT_MIN_WEIGHT_GRAMS:.0f}g)"
                        if crossed_min
                        else (
                            f"sharp drop {delta_from_emit:.0f}g "
                            f"(emit={self._last_emit_weight_g:.0f}g, "
                            f"min_since={self._min_weight_since_emit_g:.0f}g, "
                            f"thresh={self._REARM_DROP_GRAMS:.0f}g)"
                        )
                    )
                    logger.info(f"[PASSOUT] Post-emit gate cleared: {reason}")
                    self._require_weight_drop_before_rearm = False

            if grams >= env.PASSOUT_MIN_WEIGHT_GRAMS:
                # Peso significativo: sostén la bandeja activa o abre una nueva.
                # La pending PREVIA (si existe) NO se emite aquí: vive en
                # paralelo a la nueva active. Esto es clave para el caso
                # del "rebote" post-retirada de báscula/cast — un sample
                # fugaz no debe matar la pending antes de que llegue el PRINT.
                if self._active_tray is None:
                    if self._require_weight_drop_before_rearm:
                        # Bandeja todavía en báscula tras un emit anterior y
                        # sin caída brusca aún — es el mismo objeto físico.
                        pass
                    else:
                        self._active_tray = ActiveTray(
                            started_ts=now,
                            last_weight_above_min_ts=now,
                        )
                        logger.info(
                            f"[PASSOUT] Tray started (weight={grams:.0f}g, "
                            f"trigger=weight)"
                        )
                if self._active_tray is not None:
                    self._active_tray.weights.append(grams)
                    self._active_tray.last_weight_above_min_ts = now
            else:
                # Peso < MIN. Si hay bandeja activa y la última muestra >= MIN
                # fue hace WEIGHT_DROP_HYSTERESIS_S, el operario retiró → pasa
                # a pending esperando PRINT tardío.
                if (
                    self._active_tray is not None
                    and (now - self._active_tray.last_weight_above_min_ts)
                    >= env.PASSOUT_WEIGHT_DROP_HYSTERESIS_S
                ):
                    drop_age = now - self._active_tray.last_weight_above_min_ts
                    # Si ya había una pending previa, esa bandeja ANTERIOR ya
                    # no va a recibir PRINT (el operario pasó a la siguiente).
                    # La emitimos como kitchen_in y dejamos sitio a la nueva.
                    if self._pending_kitchen_in is not None:
                        logger.info(
                            f"[PASSOUT] Previous pending superseded by new "
                            f"weight-drop — emit as KITCHEN_IN"
                        )
                        pending_emits.append(
                            ("kitchen_in", self._pending_kitchen_in.tray, None)
                        )
                        self._pending_kitchen_in = None
                    self._pending_kitchen_in = PendingKitchenIn(
                        tray=self._active_tray,
                        closed_ts=now,
                        pending_until=now + env.PASSOUT_LATE_PRINT_GRACE_S,
                    )
                    logger.info(
                        f"[PASSOUT] Tray closed by weight-drop "
                        f"(duration={now - self._active_tray.started_ts:.1f}s, "
                        f"samples={len(self._active_tray.weights)}, "
                        f"last_above_min={drop_age:.2f}s ago) → "
                        f"pending KITCHEN_IN for {env.PASSOUT_LATE_PRINT_GRACE_S:.1f}s"
                    )
                    self._active_tray = None

            # Tick: revisa expiración de pending → kitchen_in.
            expired_pending = self._tick_locked(now)
            if expired_pending is not None:
                pending_emits.append(("kitchen_in", expired_pending, None))

        for event_type, tray, weight_g in pending_emits:
            if event_type == "kitchen_in":
                self._emit_kitchen_in(tray)

        if rescued_print_action is not None:
            self._dispatch_print_action(rescued_print_action, now)

    def on_print_block(self, weight_kg: float) -> None:
        if self._vision_only:
            return
        now = time.time()
        weight_g = weight_kg * 1000.0
        # Acciones a ejecutar fuera del lock.
        action: Optional[Tuple[str, Optional[ActiveTray], float]] = None

        with self._lock:
            dt = now - self._last_print_ts if self._last_print_ts > 0 else float("inf")
            self._last_print_ts = now
            if dt < env.PASSOUT_PRINT_DEBOUNCE_S:
                logger.info(
                    f"[PASSOUT] PRINT debounced (firmware noise, "
                    f"dt={dt * 1000:.0f}ms, weight={weight_g:.0f}g)"
                )
                return

            # PRINT con peso ~0: probable retraso del firmware. Si la báscula
            # ya está reportando un peso útil en el stream, rescatamos en
            # caliente; si no, diferimos hasta que llegue uno (o expire).
            if weight_g < self._PRINT_ZERO_WEIGHT_THRESHOLD_G:
                if (
                    self._current_weight_grams >= env.PASSOUT_MIN_WEIGHT_GRAMS
                    and self._weight_stable
                ):
                    rescued = self._current_weight_grams
                    logger.info(
                        f"[PASSOUT] Zero-weight PRINT rescued immediately by "
                        f"current stream weight={rescued:.0f}g "
                        f"(orig={weight_g:.0f}g)"
                    )
                    weight_g = rescued
                else:
                    self._deferred_zero_print = DeferredZeroPrint(
                        ts=now,
                        original_weight_g=weight_g,
                        expires_at=now + self._PRINT_ZERO_RESCUE_WINDOW_S,
                    )
                    logger.info(
                        f"[PASSOUT] Zero-weight PRINT deferred "
                        f"(orig={weight_g:.0f}g, current_stream="
                        f"{self._current_weight_grams:.0f}g "
                        f"stable={self._weight_stable}, window="
                        f"{self._PRINT_ZERO_RESCUE_WINDOW_S:.1f}s)"
                    )
                    return

            action = self._process_print_locked(weight_g, now)

        if action is not None:
            self._dispatch_print_action(action, now)

    def _process_print_locked(
        self, weight_g: float, now: float
    ) -> Optional[Tuple[str, Optional[ActiveTray], float]]:
        """Decide la atribución de un PRINT según el estado actual. Asume
        que el lock ya está tomado. Devuelve la acción a despachar fuera
        del lock, o None si no hay nada que emitir.

        Prioridad:
          1. active_tray CON frames acumulados → attached (caso normal).
          2. pending_kitchen_in CON frames → convertir pending (rescata
             casos donde un rebote post-PRINT abre una active fantasma
             DENTRO del grace; la bandeja real es la pending).
          3. active_tray sin frames (fantasma) → fallback a orphan
             con _recent_frame_buffer.
          4. pending sin frames (raro) → convertir igualmente.
          5. nada → orphan puro.
        """
        active_has_frames = (
            self._active_tray is not None
            and len(self._active_tray.tray_frames) > 0
        )
        pending_has_frames = (
            self._pending_kitchen_in is not None
            and len(self._pending_kitchen_in.tray.tray_frames) > 0
        )

        if active_has_frames:
            logger.info(
                f"[PASSOUT] PRINT attached to active tray → KITCHEN_OUT "
                f"weight={weight_g:.0f}g (tray_duration="
                f"{now - self._active_tray.started_ts:.1f}s, "
                f"samples={len(self._active_tray.weights)})"
            )
            action = ("kitchen_out", self._active_tray, weight_g)
            self._active_tray = None
            return action
        if pending_has_frames:
            pending_age = now - self._pending_kitchen_in.closed_ts
            ghost_marker = " [discarded fresh active]" if self._active_tray is not None else ""
            logger.info(
                f"[PASSOUT] PRINT converted pending to KITCHEN_OUT "
                f"(late PRINT, pending_age={pending_age:.2f}s, "
                f"weight={weight_g:.0f}g{ghost_marker})"
            )
            action = ("kitchen_out", self._pending_kitchen_in.tray, weight_g)
            self._pending_kitchen_in = None
            self._active_tray = None
            return action
        if self._active_tray is not None:
            logger.info(
                f"[PASSOUT] PRINT on fresh active (no frames yet) → "
                f"fallback orphan (weight={weight_g:.0f}g)"
            )
            self._active_tray = None
            return ("orphan", None, weight_g)
        if self._pending_kitchen_in is not None:
            pending_age = now - self._pending_kitchen_in.closed_ts
            logger.info(
                f"[PASSOUT] PRINT converted pending to KITCHEN_OUT "
                f"(late PRINT, pending_age={pending_age:.2f}s) "
                f"weight={weight_g:.0f}g"
            )
            action = ("kitchen_out", self._pending_kitchen_in.tray, weight_g)
            self._pending_kitchen_in = None
            return action
        logger.info(
            f"[PASSOUT] PRINT orphan (no active tray, no pending) → "
            f"KITCHEN_OUT weight={weight_g:.0f}g"
        )
        return ("orphan", None, weight_g)

    def _dispatch_print_action(
        self,
        action: Tuple[str, Optional[ActiveTray], float],
        now: float,
    ) -> None:
        """Ejecuta el emit correspondiente a la acción devuelta por
        _process_print_locked. Debe llamarse SIEMPRE fuera del lock."""
        kind, tray, w_g = action
        if kind == "kitchen_out" and tray is not None:
            self._emit_kitchen_out(tray, weight_g=w_g, anchor_ts=now)
        elif kind == "orphan":
            self._emit_orphan_print(weight_g=w_g, anchor_ts=now)

    def _check_tid_change_locked(self, tray: ActiveTray) -> bool:
        """True si los últimos K frames del tray apuntan TODOS a un tracker_id
        distinto del opening_tid (cambio sostenido). K = PASSOUT_TID_CHANGE_MIN_FRAMES.
        Requiere que `recent_tids` tenga al menos K entradas y que las K últimas
        sean el mismo tid (filtra flicker)."""
        if tray.opening_tid is None:
            return False
        n = env.PASSOUT_TID_CHANGE_MIN_FRAMES
        if len(tray.recent_tids) < n:
            return False
        last_n = list(tray.recent_tids)[-n:]
        if len(set(last_n)) != 1:
            return False
        return last_n[0] != tray.opening_tid

    def _tick_locked(self, now: float) -> Optional[ActiveTray]:
        """Comprueba si la pending expiró. Devuelve la tray a emitir como
        KITCHEN_IN o None. Debe llamarse con _lock adquirido."""
        if (
            self._pending_kitchen_in is not None
            and now >= self._pending_kitchen_in.pending_until
        ):
            tray = self._pending_kitchen_in.tray
            logger.info(
                f"[PASSOUT] Pending grace expired → KITCHEN_IN "
                f"(pending_age={now - self._pending_kitchen_in.closed_ts:.2f}s, "
                f"samples={len(tray.weights)})"
            )
            self._pending_kitchen_in = None
            return tray
        return None

    def _vision_only_step_locked(
        self,
        now: float,
        main_tray: Optional[Tuple[Tuple[int, int, int, int], float, int]],
    ) -> Optional[ActiveTray]:
        """FSM vision-only: abre tray al ver una bandeja no-dedup en zona, cuenta
        frames consecutivos con IoU >= STABILITY_IOU contra el bbox previo, y al
        alcanzar STABILITY_FRAMES devuelve la tray cerrada para emitir KITCHEN_OUT.
        Debe llamarse con _lock adquirido. No emite; solo decide.

        Si no hay tray en zona, resetea el contador pero mantiene la tray abierta
        (un frame perdido por flicker no debe matar la acumulación)."""
        if main_tray is None:
            self._vision_stable_frames = 0
            return None

        bbox, _conf, tid = main_tray

        # Hard dedup: si ya emitimos para este tid, no abrir ni contar.
        # El dedup posterior en process_detections ya logueará el hit.
        if tid >= 0 and tid in self._emitted_tracker_ids:
            return None

        if self._active_tray is None:
            # Apertura: el append del frame ocurre después de salir de este método.
            self._active_tray = ActiveTray(
                started_ts=now,
                last_weight_above_min_ts=now,
                opening_tid=tid if tid >= 0 else None,
            )
            self._vision_stable_frames = 1
            self._vision_last_bbox = bbox
            logger.info(
                f"[PASSOUT vision_only] Tray opened (tid={tid}, bbox={bbox})"
            )
            return None

        # Tray ya abierta: estabilidad por IoU consecutivo con el bbox previo.
        if self._vision_last_bbox is None:
            self._vision_stable_frames = 1
        else:
            iou = _iou(bbox, self._vision_last_bbox)
            if iou >= env.PASSOUT_VISION_STABILITY_IOU:
                self._vision_stable_frames += 1
            else:
                self._vision_stable_frames = 1
        self._vision_last_bbox = bbox

        if self._vision_stable_frames >= env.PASSOUT_VISION_STABILITY_FRAMES:
            tray = self._active_tray
            self._active_tray = None
            self._vision_stable_frames = 0
            self._vision_last_bbox = None
            logger.info(
                f"[PASSOUT vision_only] Tray stabilized → KITCHEN_OUT "
                f"(stable_frames={env.PASSOUT_VISION_STABILITY_FRAMES}, "
                f"tray_frames={len(tray.tray_frames)}, "
                f"duration={now - tray.started_ts:.2f}s, "
                f"tracker_ids={sorted(tray.tracker_ids)})"
            )
            return tray
        return None

    # ─────────────── Settle delay (asentado, solo vision-only) ────────────────

    def _arm_vision_settle_locked(self, tray: ActiveTray, now: float) -> None:
        """La bandeja se estabilizó: en vez de emitir en caliente, se apunta a
        la cola de asentado y se marca su tracker_id como ya despachado, para
        que la FSM visual no vuelva a abrirla (y duplicar el evento) durante
        la espera. Debe llamarse con _lock adquirido."""
        tid = self._dominant_tid(tray)
        if tid is not None and tid not in self._emitted_tracker_ids:
            self._emitted_tracker_ids.append(tid)
        pending = VisionSettlePending(
            tray=tray,
            capture_at=now + self._settle_delay_s,
            expires_at=now + self._settle_delay_s + self._SETTLE_CAPTURE_TIMEOUT_S,
        )
        self._vision_settle_pending.append(pending)
        logger.info(
            f"[PASSOUT vision_only] Settle armed — capture in "
            f"{self._settle_delay_s:.1f}s (tid={tid}, "
            f"tray_frames={len(tray.tray_frames)})"
        )

    def _vision_settle_step_locked(
        self,
        now: float,
        frame_fullres: Optional[np.ndarray],
        main_tray: Optional[Tuple[Tuple[int, int, int, int], float, int]],
    ) -> Optional[Tuple[ActiveTray, Optional[np.ndarray], Optional[Tuple[int, int, int, int]], Optional[int]]]:
        """Devuelve la bandeja a emitir cuando vence su retardo de asentado,
        junto con el crop del frame FRESCO de este ciclo. Si al vencer no hay
        bandeja visible en zona, espera hasta `expires_at` y entonces devuelve
        crop=None para que el caller caiga al crop acumulado. Debe llamarse con
        _lock adquirido; no emite."""
        if not self._vision_settle_pending:
            return None
        pending = self._vision_settle_pending[0]
        if now < pending.capture_at:
            return None

        if frame_fullres is not None and main_tray is not None:
            bbox, _conf, tid = main_tray
            crop = self._crop(frame_fullres, bbox)
            if crop is not None and crop.size > 0:
                self._vision_settle_pending.pop(0)
                return pending.tray, crop, bbox, tid

        if now >= pending.expires_at:
            self._vision_settle_pending.pop(0)
            return pending.tray, None, None, None
        return None

    @staticmethod
    def _dominant_tid(tray: ActiveTray) -> Optional[int]:
        """tracker_id más frecuente entre los frames de la bandeja; identifica
        el objeto físico para el dedup."""
        tids = [f.tracker_id for f in tray.tray_frames if f.tracker_id >= 0]
        if tids:
            return Counter(tids).most_common(1)[0][0]
        if tray.opening_tid is not None and tray.opening_tid >= 0:
            return tray.opening_tid
        return None

    def process_detections(
        self,
        frame_yolo: np.ndarray,
        frame_fullres: np.ndarray,
        detections: sv.Detections,
        frame_idx: int = 0,
    ) -> None:
        self._frame_idx = frame_idx
        if frame_yolo is None:
            return

        h, w = frame_yolo.shape[:2]
        if w != self.frame_width or h != self.frame_height:
            self.frame_width = w
            self.frame_height = h

        if frame_fullres is not None:
            fh, fw = frame_fullres.shape[:2]
            if self._scale_zone is None or fw != self._fullres_w or fh != self._fullres_h:
                self._fullres_w = fw
                self._fullres_h = fh
                self._scale_zone = self._compute_zone(fw, fh)
                logger.info(
                    f"[PASSOUT] Scale zone computed: {self._scale_zone} "
                    f"(fullres={fw}x{fh}, side_pct={env.PASSOUT_SCALE_ZONE_SIDE_PCT})"
                )

        # 1) Filtra detecciones de clase tray; 2) pásalas por el tracker para
        # asignar tracker_ids estables; 3) reproyecta a fullres y comprueba
        # qué bboxes caen dentro de la zona de báscula.
        tray_detections = self._filter_trays(detections)
        tracked = self._tracker.update_with_detections(tray_detections)
        trays_in_zone = self._trays_in_zone(tracked, frame_fullres)
        tray_in_zone = len(trays_in_zone) > 0

        now = time.time()
        pending_emits: List[ActiveTray] = []
        # (tray, crop_fresco, bbox, tracker_id) de la bandeja cuyo retardo de
        # asentado ha vencido en este ciclo. crop=None → sin bandeja en zona al
        # vencer: se cae al crop acumulado.
        settle_ready: Optional[
            Tuple[ActiveTray, Optional[np.ndarray], Optional[Tuple[int, int, int, int]], Optional[int]]
        ] = None

        # Pick una sola vez para compartir entre la FSM visual y el bloque de
        # acumulación de frames. Sin tray en zona, main_tray = None.
        main_tray: Optional[Tuple[Tuple[int, int, int, int], float, int]] = (
            self._pick_main_tray(trays_in_zone) if tray_in_zone else None
        )

        with self._lock:
            # Si hay bandeja activa, mantén su fallback_frame fresco.
            if frame_fullres is not None and self._active_tray is not None:
                self._active_tray.fallback_frame = frame_fullres

            # Vision-only: abrir/tick ANTES del append a tray_frames para que
            # el primer frame que abre la tray quede acumulado en este mismo
            # ciclo. Devuelve la tray a emitir o None.
            if self._vision_only:
                stabilized = self._vision_only_step_locked(now, main_tray)
                if stabilized is not None:
                    # Nada de emitir en caliente: el crop de este instante es
                    # el del plato aterrizando. Se arranca el retardo de
                    # asentado y se recorta después, de un frame fresco.
                    self._arm_vision_settle_locked(stabilized, now)
                settle_ready = self._vision_settle_step_locked(
                    now, frame_fullres, main_tray
                )

            if tray_in_zone and main_tray is not None:
                bbox, conf, tid = main_tray
                # Dedup por tracker_id sin ventana: si el id ya emitió y
                # ahora no hay bandeja activa (ya cerramos), es la misma
                # bandeja re-detectada por flicker — ignorar.
                is_dedup = (
                    self._active_tray is None
                    and tid >= 0
                    and tid in self._emitted_tracker_ids
                )
                if is_dedup:
                    self._last_dedup_hit_ts = now
                    self._last_dedup_reason = f"tracker_id={tid} (emitted before)"
                    logger.info(
                        f"[PASSOUT] Dedup hit ({self._last_dedup_reason}): "
                        f"bbox={bbox} — drop frame"
                    )
                elif frame_fullres is not None:
                    ok, jpeg = cv2.imencode(
                        ".jpg", frame_fullres, [int(cv2.IMWRITE_JPEG_QUALITY), 85]
                    )
                    if ok:
                        record = TrayFrameRecord(
                            ts=now,
                            jpeg_bytes=jpeg.tobytes(),
                            bbox_fullres=bbox,
                            confidence=conf,
                            tracker_id=tid,
                        )
                        # Frame siempre va al buffer reciente (para PRINTs
                        # huérfanos). Si hay bandeja activa, también a sus
                        # frames acumulados.
                        self._recent_frame_buffer.append(record)
                        if self._active_tray is not None:
                            self._active_tray.tray_frames.append(record)
                            if tid >= 0:
                                self._active_tray.tracker_ids.add(tid)
                                # Detección de cambio en caliente: si el tid
                                # dominante de los últimos K frames es uno
                                # nuevo (operario apila/sustituye sin retirar),
                                # cerrar la tray vieja como KITCHEN_IN y abrir
                                # una nueva. Resuelve el patrón en que el peso
                                # nunca cae < MIN y la FSM por-peso no cierra.
                                if self._active_tray.opening_tid is None:
                                    self._active_tray.opening_tid = tid
                                self._active_tray.recent_tids.append(tid)
                                if self._check_tid_change_locked(self._active_tray):
                                    old_tray = self._active_tray
                                    # El record actual pertenece a la bandeja
                                    # nueva, no a la vieja: lo movemos.
                                    if old_tray.tray_frames and old_tray.tray_frames[-1] is record:
                                        old_tray.tray_frames.pop()
                                    # weights=[] (no current_weight_grams):
                                    # en el instante del cambio el peso puede
                                    # ser un valor de transición o auto-tare
                                    # residual (vimos 18g / 0g). Dejamos que
                                    # los samples SIRU posteriores rellenen
                                    # — si nunca llega un sample ≥ MIN, la
                                    # tray morirá con moda=0 y _emit_kitchen_in
                                    # la descartará por el guard de Fix D.
                                    new_tray = ActiveTray(
                                        started_ts=now,
                                        last_weight_above_min_ts=now,
                                        weights=[],
                                        tray_frames=[record],
                                        tracker_ids={tid},
                                        opening_tid=tid,
                                        recent_tids=deque(
                                            [tid] * env.PASSOUT_TID_CHANGE_MIN_FRAMES,
                                            maxlen=32,
                                        ),
                                    )
                                    self._active_tray = new_tray
                                    logger.info(
                                        f"[PASSOUT] Tray closed by tid-change "
                                        f"(opening_tid={old_tray.opening_tid} → "
                                        f"new_tid={tid}, "
                                        f"samples={len(old_tray.weights)}, "
                                        f"frames={len(old_tray.tray_frames)}, "
                                        f"duration={now - old_tray.started_ts:.1f}s)"
                                        f" → KITCHEN_IN"
                                    )
                                    pending_emits.append(old_tray)

            # Tick: revisa expiración de pending.
            expired_pending = self._tick_locked(now)
            if expired_pending is not None:
                pending_emits.append(expired_pending)

        for tray in pending_emits:
            self._emit_kitchen_in(tray)
        if settle_ready is not None:
            # Vision-only KITCHEN_OUT: no hay peso, no hay PRINT — el evento
            # se identifica por embedding del crop en el backend.
            self._emit_vision_kitchen_out(settle_ready, now)

        if self.debug_show:
            self._debug_frame = self._visualize(frame_yolo, trays_in_zone)

    # ───────────────────────────── Emit helpers ──────────────────────────────

    def _pick_crop_for_tray(
        self, tray: ActiveTray, anchor_ts: Optional[float] = None
    ) -> Tuple[Optional[np.ndarray], str, Optional[Tuple[int, int, int, int]], Optional[int]]:
        """Devuelve (crop, source_label, bbox, dominant_tid) usando los frames
        acumulados de la tray. Si anchor_ts está dado, preferir frames cercanos
        a ese instante (útil para PRINTs que llegan al final de la bandeja).

        Sin tray_frames devuelve (None, "no_frames", ...). El fallback
        scale_zone_synthetic anterior se eliminó: emitir sin haber visto
        bandeja en cámara producía falsos positivos (mano limpiando báscula,
        objetos pequeños, ruido de transición de peso)."""
        if tray.tray_frames:
            if anchor_ts is not None:
                # Reordena los frames poniendo los más cercanos a anchor_ts
                # primero, para que _pick_representative pueda elegir cluster
                # que incluya el frame del momento del PRINT.
                tray_frames = sorted(
                    tray.tray_frames, key=lambda f: abs(f.ts - anchor_ts)
                )
            else:
                tray_frames = tray.tray_frames
            bbox_rep, frame_rep, dominant_tid = self._pick_representative(tray_frames)
            crop = self._crop(frame_rep, bbox_rep)
            return crop, f"bbox_cluster(n={len(tray.tray_frames)})", bbox_rep, dominant_tid
        return None, "no_frames", None, None

    def _emit_kitchen_out(
        self, tray: ActiveTray, weight_g: float, anchor_ts: float
    ) -> None:
        """Emite KITCHEN_OUT con el peso del PRINT (no la moda) y la mejor
        imagen disponible de la tray."""
        crop, crop_source, bbox_rep, dominant_tid = self._pick_crop_for_tray(
            tray, anchor_ts=anchor_ts
        )
        self._emit_event(
            tray=tray,
            event_type=self._resolve_event_type(print_received=True),
            weight_g=weight_g,
            crop=crop,
            crop_source=crop_source,
            bbox_rep=bbox_rep,
            dominant_tid=dominant_tid,
            print_received=True,
        )

    def _emit_vision_kitchen_out(
        self,
        settle_ready: Tuple[ActiveTray, Optional[np.ndarray], Optional[Tuple[int, int, int, int]], Optional[int]],
        now: float,
    ) -> None:
        """KITCHEN_OUT de restaurant con el crop del frame fresco tomado tras
        el retardo de asentado. Si la bandeja ya no estaba en zona al vencer,
        cae al crop acumulado de la bandeja para no perder el evento."""
        tray, crop, bbox, tid = settle_ready
        if crop is None:
            logger.warning(
                f"[PASSOUT vision_only] No tray in zone {self._settle_delay_s:.1f}s "
                f"after stabilization — falling back to buffered crop "
                f"(tray_frames={len(tray.tray_frames)}, "
                f"age={now - tray.started_ts:.1f}s)"
            )
            self._emit_kitchen_out(tray, weight_g=0.0, anchor_ts=now)
            return
        self._emit_event(
            tray=tray,
            event_type=self._resolve_event_type(print_received=True),
            weight_g=0.0,
            crop=crop,
            crop_source=f"settled_fresh(delay={self._settle_delay_s:.1f}s)",
            bbox_rep=bbox,
            dominant_tid=tid,
            print_received=True,
        )

    def _emit_kitchen_in(self, tray: ActiveTray) -> None:
        """Emite KITCHEN_IN con la moda de muestras SIRU (no hubo PRINT) y la
        mejor imagen disponible. Drops:
        - sin frames de cámara (pulso de peso sin bandeja: mano limpia
          báscula, objeto pequeño, ruido de transición)
        - todos los tracker_ids ya emitidos (residuo de la tray anterior:
          su decay vuelve a cruzar MIN y abre tray fantasma con los
          mismos tids del evento ya emitido)
        - moda < MIN_WEIGHT_GRAMS (samples residuales de auto-tare)
        """
        if len(tray.tray_frames) == 0:
            logger.warning(
                f"[PASSOUT] KITCHEN_IN dropped — no camera frames "
                f"(weight_samples={len(tray.weights)}, "
                f"duration={time.time() - tray.started_ts:.1f}s)"
            )
            return
        emitted = set(self._emitted_tracker_ids)
        if tray.tracker_ids and tray.tracker_ids.issubset(emitted):
            logger.warning(
                f"[PASSOUT] KITCHEN_IN dropped — all tracker_ids already emitted "
                f"(tids={sorted(tray.tracker_ids)}, frames={len(tray.tray_frames)}, "
                f"weight_samples={len(tray.weights)})"
            )
            return
        weight_g = self._mode_weight(tray.weights)
        if weight_g < env.PASSOUT_MIN_WEIGHT_GRAMS:
            logger.warning(
                f"[PASSOUT] KITCHEN_IN dropped — weight below min "
                f"(mode={weight_g:.0f}g, min={env.PASSOUT_MIN_WEIGHT_GRAMS:.0f}g, "
                f"samples={len(tray.weights)}, frames={len(tray.tray_frames)}, "
                f"duration={time.time() - tray.started_ts:.1f}s)"
            )
            return
        crop, crop_source, bbox_rep, dominant_tid = self._pick_crop_for_tray(tray)
        self._emit_event(
            tray=tray,
            event_type=self._resolve_event_type(print_received=False),
            weight_g=weight_g,
            crop=crop,
            crop_source=crop_source,
            bbox_rep=bbox_rep,
            dominant_tid=dominant_tid,
            print_received=False,
        )

    def _emit_orphan_print(self, weight_g: float, anchor_ts: float) -> None:
        """Emite KITCHEN_OUT para un PRINT sin bandeja activa ni pending,
        usando el frame más reciente del buffer si está dentro de la ventana
        ORPHAN_PRINT_FRAME_AGE_S. Sin frame válido reciente → drop."""
        with self._lock:
            recent: List[TrayFrameRecord] = [
                f for f in self._recent_frame_buffer
                if (anchor_ts - f.ts) <= env.PASSOUT_ORPHAN_PRINT_FRAME_AGE_S
            ]
        if not recent:
            logger.warning(
                f"[PASSOUT] Orphan PRINT dropped (no frame within "
                f"{env.PASSOUT_ORPHAN_PRINT_FRAME_AGE_S:.1f}s) weight={weight_g:.0f}g"
            )
            return
        # Construye una "tray sintética" solo con los frames recientes para
        # reutilizar _pick_representative y la pipeline de envío.
        synthetic = ActiveTray(
            started_ts=recent[0].ts,
            last_weight_above_min_ts=anchor_ts,
            tray_frames=recent,
            tracker_ids={f.tracker_id for f in recent if f.tracker_id >= 0},
        )
        crop, crop_source, bbox_rep, dominant_tid = self._pick_crop_for_tray(
            synthetic, anchor_ts=anchor_ts
        )
        crop_source = f"orphan({crop_source}, age={anchor_ts - recent[0].ts:.1f}s)"
        self._emit_event(
            tray=synthetic,
            event_type=self._resolve_event_type(print_received=True),
            weight_g=weight_g,
            crop=crop,
            crop_source=crop_source,
            bbox_rep=bbox_rep,
            dominant_tid=dominant_tid,
            print_received=True,
        )

    @staticmethod
    def _resolve_event_type(print_received: bool) -> "SenderEventType":
        if env.PASSOUT_INVERT_IN_OUT:
            return SenderEventType.KITCHEN_IN if print_received else SenderEventType.KITCHEN_OUT
        return SenderEventType.KITCHEN_OUT if print_received else SenderEventType.KITCHEN_IN

    def _emit_event(
        self,
        tray: ActiveTray,
        event_type: "SenderEventType",
        weight_g: float,
        crop: Optional[np.ndarray],
        crop_source: str,
        bbox_rep: Optional[Tuple[int, int, int, int]],
        dominant_tid: Optional[int],
        print_received: bool,
    ) -> None:
        if crop is None or crop.size == 0:
            logger.warning(
                f"[PASSOUT] {event_type.value.upper()} dropped — empty crop "
                f"(weight={weight_g:.0f}g, samples={len(tray.weights)}, "
                f"frames={len(tray.tray_frames)})"
            )
            return

        embedding = self._compute_embedding(crop)
        try:
            image_b64 = _crop_to_base64(crop)
        except Exception as e:
            logger.error(f"[PASSOUT] Crop encode failed: {e}")
            image_b64 = ""

        event = SenderEvent(
            event_type=event_type,
            position_id=self.station_id,
            extra_data={
                "weight_grams": weight_g,
                "embedding": embedding.tolist() if embedding is not None else [],
                "image_url": f"data:image/jpeg;base64,{image_b64}" if image_b64 else "",
                "idempotency_key": _idempotency_key(embedding, weight_g, tray.started_ts),
            },
        )

        if self.events_queue is None:
            logger.error("[PASSOUT] No events_queue, event dropped")
            return
        try:
            self.events_queue.put_nowait(event)
            now = time.time()
            with self._lock:
                # Solo el dominant_tid del cluster ganador va al deque de dedup.
                # Meter TODOS los tids vistos en la tray (como hacíamos antes)
                # contaminaba el dedup con flickers transitorios de ByteTrack:
                # cuando un tid auxiliar reaparecía en la MISMA bandeja física
                # tras un tid-change falso positivo, sus frames se descartaban
                # como "dedup hit" y la bandeja viva quedaba huérfana → PRINT
                # subsiguiente caía en active fantasma → drop.
                if dominant_tid is not None and dominant_tid >= 0:
                    self._emitted_tracker_ids.append(dominant_tid)
                self._last_emit_ts = now
                self._last_emit_type = event_type.value.upper()
                self._last_emit_weight_g = weight_g
                self._last_emit_print_received = print_received
                # Post-emit gate: no abrir nueva ActiveTray hasta detectar
                # evidencia de que la bandeja anterior fue retirada
                # (peso < MIN o caída brusca desde weight_g). Evita el
                # KITCHEN_IN espurio cuando la misma bandeja sigue en la
                # báscula y luego se retira.
                self._require_weight_drop_before_rearm = True
                self._min_weight_since_emit_g = self._current_weight_grams
            logger.info(
                f"[PASSOUT] Event emitted: {event_type.value.upper()} "
                f"weight={weight_g:.0f}g crop_source={crop_source} "
                f"frames_tray={len(tray.tray_frames)} weights={len(tray.weights)} "
                f"print={print_received} dominant_tid={dominant_tid} "
                f"tracker_ids={sorted(tray.tracker_ids)} "
                f"bbox={bbox_rep} duration={now - tray.started_ts:.1f}s"
            )
        except Exception as e:
            logger.warning(f"[PASSOUT] Failed to queue event: {e}")

    # ─────────────────────────────── Helpers ──────────────────────────────────

    @staticmethod
    def _compute_zone(frame_w: int, frame_h: int) -> Tuple[int, int, int, int]:
        side = frame_w * env.PASSOUT_SCALE_ZONE_SIDE_PCT
        cx = frame_w / 2.0
        cy = frame_h / 2.0
        x1 = int(round(cx - side / 2))
        x2 = int(round(cx + side / 2))
        y1 = int(round(cy - side / 2))
        y2 = int(round(cy + side / 2))
        x1 = max(0, x1); x2 = min(frame_w, x2)
        y1 = max(0, y1); y2 = min(frame_h, y2)
        return (x1, y1, x2, y2)

    def _filter_trays(self, detections: Optional[sv.Detections]) -> sv.Detections:
        if detections is None or len(detections) == 0 or self._tray_class_id < 0:
            return sv.Detections.empty()
        mask = (detections.class_id == self._tray_class_id)
        return detections[mask]

    def _trays_in_zone(
        self,
        tracked: sv.Detections,
        frame_fullres: Optional[np.ndarray],
    ) -> List[Tuple[Tuple[int, int, int, int], float, int]]:
        """Lista [(bbox_fullres, conf, tracker_id), ...] de detecciones tracked
        cuyo centro cae dentro de self._scale_zone."""
        if (
            tracked is None
            or len(tracked) == 0
            or frame_fullres is None
            or self._scale_zone is None
        ):
            return []
        confs = tracked.confidence if tracked.confidence is not None else None
        tids = tracked.tracker_id if tracked.tracker_id is not None else None
        h_full, w_full = frame_fullres.shape[:2]
        zx1, zy1, zx2, zy2 = self._scale_zone
        result: List[Tuple[Tuple[int, int, int, int], float, int]] = []
        for i in range(len(tracked)):
            x1y, y1y, x2y, y2y = tracked.xyxy[i]
            x1, y1, x2, y2 = unproject_letterbox(
                (int(x1y), int(y1y), int(x2y), int(y2y)),
                w_full, h_full, self.frame_width, self.frame_height,
            )
            if x2 <= x1 or y2 <= y1:
                continue
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            if zx1 <= cx <= zx2 and zy1 <= cy <= zy2:
                conf = float(confs[i]) if confs is not None else 1.0
                tid = -1
                if tids is not None and tids[i] is not None:
                    try:
                        tid = int(tids[i])
                    except (TypeError, ValueError):
                        tid = -1
                result.append(((x1, y1, x2, y2), conf, tid))
        return result

    @staticmethod
    def _pick_main_tray(
        candidates: List[Tuple[Tuple[int, int, int, int], float, int]],
    ) -> Tuple[Tuple[int, int, int, int], float, int]:
        """Mayor área (heurística: reposo > falsos positivos pequeños)."""
        return max(candidates, key=lambda c: _bbox_area(c[0]))

    def _pick_representative(
        self,
        frames: List[TrayFrameRecord],
    ) -> Tuple[Tuple[int, int, int, int], np.ndarray, Optional[int]]:
        """Selecciona el frame que mejor representa la bandeja:
          1. Cluster bboxes por IoU (>= PASSOUT_IOU_CLUSTER_THRESHOLD).
          2. Picar el cluster con mayor área media de bbox — gana la entera
             frente a la parcial aunque la parcial tenga más miembros (caso
             real: YOLO arranca con bbox parcial y luego refina a entera; sin
             este criterio el cluster parcial gana por frecuencia → crop pobre).
          3. Dentro del cluster ganador, picar el frame con la bbox de mayor
             área (la bandeja vista al máximo).
        Devuelve también el tracker_id dominante del cluster ganador."""
        threshold = env.PASSOUT_IOU_CLUSTER_THRESHOLD
        clusters: List[List[int]] = []
        for i, f in enumerate(frames):
            placed = False
            for cluster in clusters:
                rep = frames[cluster[0]].bbox_fullres
                if _iou(f.bbox_fullres, rep) > threshold:
                    cluster.append(i)
                    placed = True
                    break
            if not placed:
                clusters.append([i])

        def cluster_mean_area(idxs: List[int]) -> float:
            return sum(_bbox_area(frames[i].bbox_fullres) for i in idxs) / max(1, len(idxs))

        winner = max(clusters, key=cluster_mean_area)
        # Dentro del cluster, el frame con bbox de mayor área (bandeja completa)
        best_idx = max(winner, key=lambda i: _bbox_area(frames[i].bbox_fullres))
        chosen = frames[best_idx]
        arr = np.frombuffer(chosen.jpeg_bytes, dtype=np.uint8)
        frame_rep = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        cluster_tids = [frames[i].tracker_id for i in winner if frames[i].tracker_id >= 0]
        dominant_tid: Optional[int] = None
        if cluster_tids:
            dominant_tid = Counter(cluster_tids).most_common(1)[0][0]
        logger.info(
            f"[PASSOUT] _pick_representative: clusters={len(clusters)} "
            f"winner_size={len(winner)} winner_mean_area={cluster_mean_area(winner):.0f} "
            f"chosen_area={_bbox_area(chosen.bbox_fullres)} dominant_tid={dominant_tid}"
        )
        return chosen.bbox_fullres, frame_rep, dominant_tid

    @staticmethod
    def _mode_weight(weights: List[float]) -> float:
        if not weights:
            return 0.0
        counter = Counter(int(round(w)) for w in weights)
        most_common_grams, _ = counter.most_common(1)[0]
        return float(most_common_grams)

    @staticmethod
    def _crop(frame: Optional[np.ndarray], bbox: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        if frame is None:
            return None
        x1, y1, x2, y2 = bbox
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(frame.shape[1], x2); y2 = min(frame.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2].copy()

    def _compute_embedding(self, crop: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if crop is None or crop.size == 0:
            return None
        try:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            pil_image = PILImage.fromarray(rgb)
            if self._embedding_client is not None:
                return self._embedding_client.embed(pil_image)
            if self._local_extractor is None:
                from shared.embedding.dinov3_feature_extractor import Dinov3FeatureExtractor
                self._local_extractor = Dinov3FeatureExtractor()
                logger.info("[PASSOUT] Loaded local DINOv3 extractor (fallback)")
            return self._local_extractor.embed_from_pil(pil_image)
        except Exception as e:
            logger.error(f"[PASSOUT] Embedding failed: {e}")
            return None

    # ─────────────────────────── Visualization ────────────────────────────────

    _COL_OK = (90, 220, 80)        # verde
    _COL_WARN = (40, 200, 240)     # amarillo
    _COL_BAD = (60, 60, 240)       # rojo
    _COL_INFO = (220, 220, 220)    # gris claro
    _COL_DIM = (140, 140, 140)     # gris medio
    _COL_ZONE = (220, 220, 60)     # cian-amarillento
    _COL_TRAY = (90, 220, 80)      # verde
    _COL_PANEL_BG = (0, 0, 0)      # negro (con alpha)
    _COL_PANEL_BORDER = (180, 180, 180)

    _EMIT_BANNER_TTL_S = 10.0
    _PRINT_FLAG_TTL_S = 5.0
    # Caída mínima de peso desde el último emit para liberar el post-emit
    # gate cuando el peso NO cruza MIN (swap rápido bandeja-por-bandeja).
    # Hardcodeado: tunear requiere entender el FSM, no es config operativa.
    _REARM_DROP_GRAMS = 150.0
    # PRINTs con peso por debajo de este umbral se tratan como "PRINT con
    # peso cero" — el firmware a veces envía la línea N: tras un retraso
    # de cola, con el peso actual de la báscula en vez del peso original
    # del PRINT (bandeja ya retirada o aún no aterrizada → reporta 0).
    # Se difiere y se intenta rescatar con el siguiente peso útil del
    # stream dentro de _PRINT_ZERO_RESCUE_WINDOW_S.
    _PRINT_ZERO_WEIGHT_THRESHOLD_G = 50.0
    _PRINT_ZERO_RESCUE_WINDOW_S = 2.5
    # Margen extra sobre el retardo de asentado antes de renunciar al frame
    # fresco. Cubre el hueco hasta el siguiente frame con bandeja en zona;
    # pasado esto, el plato ya se retiró y se emite con el crop acumulado.
    _SETTLE_CAPTURE_TIMEOUT_S = 2.0

    def _visualize(
        self,
        frame_yolo: np.ndarray,
        trays_in_zone: List[Tuple[Tuple[int, int, int, int], float, int]],
    ) -> Optional[np.ndarray]:
        if frame_yolo is None:
            return None
        draw = frame_yolo.copy()
        h_y, w_y = draw.shape[:2]
        self._draw_zone_overlay(draw, w_y, h_y)
        self._draw_tray_overlays(draw, trays_in_zone, w_y, h_y)
        self._draw_info_panel(draw, w_y, h_y, n_in_zone=len(trays_in_zone))
        self._draw_emit_banner(draw, w_y, h_y)
        return draw

    def _draw_zone_overlay(self, draw: np.ndarray, w: int, h: int) -> None:
        """Dibuja la zona de báscula en coords YOLO (mismo SIDE_PCT)."""
        side = w * env.PASSOUT_SCALE_ZONE_SIDE_PCT
        cx = w / 2.0
        cy = h / 2.0
        x1 = max(0, int(round(cx - side / 2)))
        x2 = min(w, int(round(cx + side / 2)))
        y1 = max(0, int(round(cy - side / 2)))
        y2 = min(h, int(round(cy + side / 2)))
        col = self._COL_ZONE
        # Outline fino
        cv2.rectangle(draw, (x1, y1), (x2, y2), col, 1)
        # Marcas de esquina más visibles
        L = max(8, int(0.025 * w))
        for (cx0, cy0, dx, dy) in [
            (x1, y1, +L, +L),
            (x2, y1, -L, +L),
            (x1, y2, +L, -L),
            (x2, y2, -L, -L),
        ]:
            cv2.line(draw, (cx0, cy0), (cx0 + dx, cy0), col, 2)
            cv2.line(draw, (cx0, cy0), (cx0, cy0 + dy), col, 2)
        cv2.putText(
            draw, "ZONA BASCULA", (x1 + 6, y1 + 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA,
        )

    def _draw_tray_overlays(
        self,
        draw: np.ndarray,
        trays_in_zone: List[Tuple[Tuple[int, int, int, int], float, int]],
        w_y: int,
        h_y: int,
    ) -> None:
        """Dibuja cada tray detectada en zona, con su tracker_id y conf.
        Convierte bbox fullres → YOLO coords (proporción simple por dims)."""
        if not trays_in_zone or self._fullres_w == 0 or self._fullres_h == 0:
            return
        sx = w_y / float(self._fullres_w)
        sy = h_y / float(self._fullres_h)
        for (bbox, conf, tid) in trays_in_zone:
            x1 = int(round(bbox[0] * sx))
            y1 = int(round(bbox[1] * sy))
            x2 = int(round(bbox[2] * sx))
            y2 = int(round(bbox[3] * sy))
            x1 = max(0, min(w_y - 1, x1)); x2 = max(0, min(w_y - 1, x2))
            y1 = max(0, min(h_y - 1, y1)); y2 = max(0, min(h_y - 1, y2))
            cv2.rectangle(draw, (x1, y1), (x2, y2), self._COL_TRAY, 2)
            label = f"#{tid} {conf:.2f}" if tid >= 0 else f"? {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(
                draw, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1),
                self._COL_TRAY, -1,
            )
            cv2.putText(
                draw, label, (x1 + 3, max(10, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA,
            )

    def _draw_info_panel(
        self,
        draw: np.ndarray,
        w: int,
        h: int,
        n_in_zone: int,
    ) -> None:
        """Panel top-left con peso grande + estado de báscula + estado del periodo."""
        # Snapshot bajo lock
        with self._lock:
            in_period = self._active_tray is not None
            pending = self._pending_kitchen_in is not None
            tray_for_display = self._active_tray or (
                self._pending_kitchen_in.tray if pending else None
            )
            age_s = (time.time() - tray_for_display.started_ts) if tray_for_display else 0.0
            n_frames = len(tray_for_display.tray_frames) if tray_for_display else 0
            n_weights = len(tray_for_display.weights) if tray_for_display else 0
            trigger = ("active" if in_period else "pending") if tray_for_display else "-"
            period_tids = sorted(tray_for_display.tracker_ids) if tray_for_display else []
            dedup_active = len(self._emitted_tracker_ids) > 0
            settle_remaining = (
                max(0.0, self._vision_settle_pending[0].capture_at - time.time())
                if self._vision_settle_pending else None
            )
            recently_dedup = (time.time() - self._last_dedup_hit_ts) < 1.5
            last_print_ts = self._last_print_ts
            last_emit_ts = self._last_emit_ts
            last_emit_type = self._last_emit_type
            last_emit_weight = self._last_emit_weight_g
            last_emit_print = self._last_emit_print_received
        now_panel = time.time()
        # Cuando llega un bloque PRINT TCP, _last_print_ts se actualiza en
        # on_print_block. Mostramos PRINT: SI durante _PRINT_FLAG_TTL_S para
        # que el operario vea la transición aunque el PRINT cierre y emita.
        print_flag = (
            last_print_ts > 0.0
            and (now_panel - last_print_ts) < self._PRINT_FLAG_TTL_S
        )

        weight = self._current_weight_grams
        stable = self._weight_stable
        connected = self._scale_connected

        pw = max(280, int(w * 0.42))
        ph = 150
        x0, y0 = 8, 8
        # Fondo semi-transparente
        overlay = draw.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + pw, y0 + ph), self._COL_PANEL_BG, -1)
        cv2.addWeighted(overlay, 0.55, draw, 0.45, 0, draw)
        cv2.rectangle(draw, (x0, y0), (x0 + pw, y0 + ph), self._COL_PANEL_BORDER, 1)

        # Header
        cv2.putText(
            draw, "PASSOUT", (x0 + 10, y0 + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
        )
        cv2.line(draw, (x0 + 8, y0 + 26), (x0 + pw - 8, y0 + 26), self._COL_PANEL_BORDER, 1)

        # Peso grande + badges
        weight_col = self._COL_OK if (stable and connected) else (self._COL_WARN if connected else self._COL_BAD)
        cv2.putText(
            draw, f"{weight:.0f} g", (x0 + 10, y0 + 60),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, weight_col, 2, cv2.LINE_AA,
        )
        badge_x = x0 + 150
        self._draw_badge(
            draw, "ESTABLE" if stable else "movim.",
            badge_x, y0 + 42,
            self._COL_OK if stable else self._COL_WARN,
        )
        self._draw_badge(
            draw, "CONECT" if connected else "OFFLINE",
            badge_x, y0 + 62,
            self._COL_OK if connected else self._COL_BAD,
        )

        # Periodo
        period_y = y0 + 82
        period_col = self._COL_OK if in_period else self._COL_DIM
        period_label = f"PERIODO {'ACTIVO' if in_period else 'IDLE'}"
        cv2.putText(
            draw, period_label, (x0 + 10, period_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, period_col, 1, cv2.LINE_AA,
        )
        if in_period:
            cv2.putText(
                draw, f"(trigger: {trigger}, {age_s:.1f}s)",
                (x0 + 130, period_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, self._COL_INFO, 1, cv2.LINE_AA,
            )

        stats_y = y0 + 100
        stats = f"frames {n_frames} | weights {n_weights} | in_zone {n_in_zone}"
        cv2.putText(
            draw, stats, (x0 + 10, stats_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, self._COL_INFO, 1, cv2.LINE_AA,
        )

        # Cuenta atrás del asentado: la foto que se manda sale de ahí.
        if settle_remaining is not None:
            cv2.putText(
                draw, f"SETTLE: {settle_remaining:.1f}s", (x0 + pw - 110, stats_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, self._COL_WARN, 1, cv2.LINE_AA,
            )

        flags_y = y0 + 118
        # PRINT
        print_col = self._COL_OK if print_flag else self._COL_DIM
        cv2.putText(
            draw, f"PRINT: {'SI' if print_flag else 'no'}",
            (x0 + 10, flags_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, print_col, 1, cv2.LINE_AA,
        )
        # Tracker ids del periodo
        if period_tids:
            ids_str = ",".join(str(t) for t in period_tids[:5])
            if len(period_tids) > 5:
                ids_str += "..."
            cv2.putText(
                draw, f"ids: {ids_str}",
                (x0 + 110, flags_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, self._COL_INFO, 1, cv2.LINE_AA,
            )
        # Dedup status
        if recently_dedup:
            cv2.putText(
                draw, "[DEDUP HIT]",
                (x0 + pw - 95, flags_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, self._COL_WARN, 1, cv2.LINE_AA,
            )
        elif dedup_active:
            cv2.putText(
                draw, "[dedup armed]",
                (x0 + pw - 110, flags_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, self._COL_DIM, 1, cv2.LINE_AA,
            )

        # Last emit (persistente, sin TTL — complementa al banner verde/amarillo)
        last_y = y0 + 138
        if last_emit_type is not None:
            age_emit = now_panel - last_emit_ts
            last_col = self._COL_OK if last_emit_print else self._COL_WARN
            last_text = (
                f"Last: {last_emit_type} {last_emit_weight:.0f}g "
                f"({age_emit:.0f}s ago, print={'SI' if last_emit_print else 'no'})"
            )
            cv2.putText(
                draw, last_text, (x0 + 10, last_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, last_col, 1, cv2.LINE_AA,
            )
        else:
            cv2.putText(
                draw, "Last: (no events yet)", (x0 + 10, last_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, self._COL_DIM, 1, cv2.LINE_AA,
            )

    def _draw_emit_banner(self, draw: np.ndarray, w: int, h: int) -> None:
        """Banner inferior-centrado sostenido _EMIT_BANNER_TTL_S segundos tras
        un emit. Verde si hubo PRINT (KITCHEN_OUT real), amarillo si fue
        KITCHEN_IN (fallback sin PRINT). Se desvanece con la edad."""
        with self._lock:
            emit_ts = self._last_emit_ts
            emit_type = self._last_emit_type
            emit_weight = self._last_emit_weight_g
            print_recv = self._last_emit_print_received
        if emit_type is None:
            return
        age = time.time() - emit_ts
        if age > self._EMIT_BANNER_TTL_S:
            return

        color = self._COL_OK if print_recv else self._COL_WARN
        text = f"EVENT SENT: {emit_type}  {emit_weight:.0f} g"
        font_scale = 0.8
        thickness = 2
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        pad = 12
        bw = tw + pad * 2
        bh = th + pad * 2
        x0 = max(0, (w - bw) // 2)
        y0 = max(0, h - bh - 14)

        overlay = draw.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + bw, y0 + bh), color, -1)
        alpha = max(0.35, 1.0 - age / self._EMIT_BANNER_TTL_S)
        cv2.addWeighted(overlay, alpha, draw, 1 - alpha, 0, draw)
        cv2.rectangle(draw, (x0, y0), (x0 + bw, y0 + bh), (0, 0, 0), 2)
        cv2.putText(
            draw, text, (x0 + pad, y0 + pad + th),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness, cv2.LINE_AA,
        )

    @staticmethod
    def _draw_badge(
        draw: np.ndarray,
        text: str,
        x: int,
        y: int,
        color: Tuple[int, int, int],
    ) -> None:
        """Chip pequeño de color con texto, anclado a (x, y)."""
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        pad = 4
        cv2.rectangle(
            draw, (x, y - th - pad), (x + tw + pad * 2, y + pad), color, -1,
        )
        cv2.putText(
            draw, text, (x + pad, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA,
        )

    def get_debug_frame(self) -> Optional[np.ndarray]:
        frame = self._debug_frame
        self._debug_frame = None
        return frame

    def get_status(self) -> Dict:
        with self._lock:
            active = self._active_tray
            pending = self._pending_kitchen_in
            tray = active or (pending.tray if pending else None)
            return {
                "station_id": self.station_id,
                "current_weight_grams": self._current_weight_grams,
                "weight_stable": self._weight_stable,
                "scale_connected": self._scale_connected,
                "in_period": active is not None,
                "pending_kitchen_in": pending is not None,
                "pending_grace_remaining_s": (
                    max(0.0, pending.pending_until - time.time()) if pending else 0.0
                ),
                "period_age_s": (time.time() - tray.started_ts) if tray else 0.0,
                "period_frames": len(tray.tray_frames) if tray else 0,
                "period_weights": len(tray.weights) if tray else 0,
                "period_tracker_ids": sorted(tray.tracker_ids) if tray else [],
                "emitted_tracker_ids_recent": list(self._emitted_tracker_ids)[-10:],
                "emitted_tracker_ids_total": len(self._emitted_tracker_ids),
                "settle_delay_s": self._settle_delay_s,
                "settle_pending": len(self._vision_settle_pending),
                "settle_remaining_s": (
                    max(0.0, self._vision_settle_pending[0].capture_at - time.time())
                    if self._vision_settle_pending else 0.0
                ),
                "frame_idx": self._frame_idx,
            }

    def reset(self) -> None:
        with self._lock:
            self._active_tray = None
            self._pending_kitchen_in = None
            self._last_print_ts = 0.0
            self._recent_frame_buffer.clear()
            self._emitted_tracker_ids.clear()
            self._vision_stable_frames = 0
            self._vision_last_bbox = None
            self._vision_settle_pending.clear()
        self._tracker.reset()
        self._frame_idx = 0
        logger.info("[PASSOUT] Reset")
