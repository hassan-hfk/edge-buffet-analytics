"""Gating de escaneo del kiosco — transcrito del caso de uso passout.

Calca la maquina de estados de src/usecases/passout/use_case.py (mesa de pase),
adaptada a: bascula JSJ local, salida por fases al frontend (no KITCHEN_IN/OUT),
y sin la complejidad de PRINT/dedup/backend-events que el kiosco no necesita.

Flujo (identico al passout):
  IDLE        peso < MIN_WEIGHT_GRAMS
  WEIGHING    peso >= MIN: hay objeto; se acumulan frames de estabilidad visual
              (IoU >= STABILITY_IOU consecutivos, calcado de _vision_only_step)
  STABILIZING alcanzados STABILITY_FRAMES: arranca el settle (SETTLE_DELAY_S,
              calcado de _arm_vision_settle) — el frontend muestra progreso
  CAPTURED    vencido el settle: se congela el screenshot (calcado de
              _vision_settle_step) hasta que el peso cae

Auto-tara (calcado de _check_auto_tare): peso negativo o < TARE_THRESHOLD_GRAMS
=> se pide tara a la bascula (cooldown TARE_COOLDOWN_S).

Tara por DERIVA: un peso que no se mueve ni un gramo durante minutos no es una
bandeja, es el cero de la bascula desplazado. Y es letal, porque la puerta solo
sale de CAPTURED cuando el peso cae por debajo del minimo: con una deriva por
encima de ese umbral el kiosco se queda capturado **para siempre**, sin un log,
sin aviso en pantalla y con todo lo demas en verde (camara, backend, cola). Paso
en produccion el 25/09: 944 g clavados durante dos dias y medio y ni un solo
escaneo registrado. Si el peso lleva DRIFT_TARE_AFTER_S estable y sin variar mas
de DRIFT_TOLERANCE_GRAMS, se tara y se reinicia la puerta.

Session trace (ticket #30): a weight session runs from the moment the weight
reaches MIN_WEIGHT_GRAMS until the gate returns to IDLE. While it is open the gate
keeps a few facts about it, and when it ends it hands one `SessionEnd` to the
`on_session_end` callback, captured or not. This only observes: no decision below
reads those facts, so what gets captured and when is exactly what it was without
them. The gate still does no I/O; the journal line is written by `capture_log`.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional, Tuple

BBox = Tuple[float, float, float, float]  # x, y, w, h (px)


def _env_f(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, str(default)))
    except ValueError:
        return default


def _env_i(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except ValueError:
        return default


def _iou(a: BBox, b: BBox) -> float:
    # IoU de dos cajas [x,y,w,h] — calcado de use_case._iou (alli en x1y1x2y2).
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


class Phase(str, Enum):
    IDLE = "idle"
    WEIGHING = "weighing"
    STABILIZING = "stabilizing"
    CAPTURED = "captured"


@dataclass
class GateConfig:
    # Umbrales calcados de PASSOUT_* (env.py), con prefijo KIOSK_ y defaults iguales.
    min_weight_g: float = field(default_factory=lambda: _env_f("KIOSK_MIN_WEIGHT_GRAMS", 150.0))
    weight_drop_hysteresis_s: float = field(default_factory=lambda: _env_f("KIOSK_WEIGHT_DROP_HYSTERESIS_S", 0.8))
    settle_delay_s: float = field(default_factory=lambda: _env_f("KIOSK_SETTLE_DELAY_S", 3.0))
    vision_stability_frames: int = field(default_factory=lambda: _env_i("KIOSK_VISION_STABILITY_FRAMES", 20))
    vision_stability_iou: float = field(default_factory=lambda: _env_f("KIOSK_VISION_STABILITY_IOU", 0.85))
    tare_threshold_g: float = field(default_factory=lambda: _env_f("KIOSK_TARE_THRESHOLD_GRAMS", 3.0))
    tare_cooldown_s: float = field(default_factory=lambda: _env_f("KIOSK_TARE_COOLDOWN_S", 5.0))
    # Deriva: cuanto aguanta un peso inmovil antes de considerarse cero desplazado.
    drift_tare_after_s: float = field(default_factory=lambda: _env_f("KIOSK_DRIFT_TARE_SECONDS", 180.0))
    drift_tolerance_g: float = field(default_factory=lambda: _env_f("KIOSK_DRIFT_TOLERANCE_GRAMS", 2.0))


@dataclass
class GateState:
    phase: Phase = Phase.IDLE
    progress: float = 0.0          # 0..1 durante STABILIZING (avance del settle)
    weight_g: float = 0.0
    weight_stable: bool = False
    captured: bool = False         # flag de flanco: True el ciclo en que se captura


# How a session that captured nothing ended. The first four separate a scale that
# would not settle from a camera that would not lock on, which is what ticket #30
# could not tell on 02/11.
REASON_VISION = "vision_not_stable"            # enough stable frames never came, weight was stable
REASON_WEIGHT = "weight_not_stable"            # enough stable frames came, the scale never said stable
REASON_VISION_AND_WEIGHT = "vision_and_weight_not_stable"   # neither happened
REASON_NOT_TOGETHER = "not_stable_together"    # each happened, but never at the same instant
REASON_SETTLE = "removed_during_settle"        # armed, and the tray left before the settle ended
REASON_NO_FRAMES = "no_vision_frames"          # the pipeline processed no frame during the session
REASON_DRIFT = "drift_tare"                    # the drift tare closed the session

OUTCOME_CAPTURED = "captured"      # the gate captured and the daemon went on to register it
OUTCOME_NO_CAPTURE = "no_capture"  # the gate never reached CAPTURED
OUTCOME_DISCARDED = "discarded"    # the gate captured, but the daemon registered nothing

ENDED_BY_WEIGHT_DROP = "weight_drop"
ENDED_BY_DRIFT_TARE = "drift_tare"


@dataclass
class _Session:
    """What the gate remembers about the open session. Written by the scale and
    pipeline threads, read once when the session ends, and never used to decide."""
    opened_at: float
    peak_g: float = 0.0
    weight_stable_seen: bool = False
    vision_ticks: int = 0
    max_stable_frames: int = 0
    armed: bool = False
    captured: bool = False
    discard_reason: Optional[str] = None


@dataclass(frozen=True)
class SessionEnd:
    """One weight session, as it is reported when it ends."""
    outcome: str
    reason: Optional[str]       # None when the session captured
    weight_g: float             # highest reading during the session
    duration_s: float           # includes the weight drop hysteresis
    phase: str                  # phase the session ended in
    vision_frames: int          # most consecutive stable frames reached
    vision_frames_needed: int
    weight_stable_seen: bool
    ended_by: str


class ScanGate:
    """Maquina de estados del escaneo. No hace I/O: recibe peso y bbox principal,
    devuelve la fase. Los efectos (tara, screenshot) salen por callbacks."""

    def __init__(
        self,
        config: Optional[GateConfig] = None,
        on_tare: Optional[Callable[[str], None]] = None,   # (motivo)
        on_capture: Optional[Callable[[], Optional[str]]] = None,   # -> why it was dropped
        on_session_end: Optional[Callable[[SessionEnd], None]] = None,
    ):
        self.cfg = config or GateConfig()
        self._on_tare = on_tare
        self._on_capture = on_capture
        self._on_session_end = on_session_end

        self._phase = Phase.IDLE
        self._weight_g = 0.0
        self._weight_stable = False
        self._last_above_min_ts = 0.0
        self._session_open = False        # equivalente a ActiveTray != None
        self._session: Optional[_Session] = None   # trace only, see the module docstring

        # estabilidad visual (calcado de _vision_only_step)
        self._vision_stable_frames = 0
        self._vision_last_bbox: Optional[BBox] = None

        # settle (calcado de _arm_vision_settle / _vision_settle_step)
        self._settle_capture_at: Optional[float] = None

        self._last_tare_ts = 0.0

        # deteccion de deriva: peso de referencia y desde cuando lleva inmovil
        self._drift_ref_g: Optional[float] = None
        self._drift_since_ts = 0.0
        self.drift_tares = 0               # cuantas veces se ha limpiado una deriva
        self.last_drift_tare_ts = 0.0      # para que el daemon lo cuente en el log

    # ---- peso (calcado de on_weight_update + _check_auto_tare) ----
    def on_weight(self, grams: float, stable: bool, now: Optional[float] = None) -> None:
        now = now or time.time()
        self._weight_g = grams
        self._weight_stable = stable
        self._check_auto_tare(grams, now)
        if self._check_drift(grams, stable, now):
            # Se acaba de pedir la tara: la bascula tardara unas tramas en
            # devolver el cero. No se sigue procesando este peso ya obsoleto.
            return

        if grams >= self.cfg.min_weight_g:
            self._last_above_min_ts = now
            if not self._session_open:
                # Before _session_open: the pipeline thread reads them in this order.
                self._session = _Session(opened_at=now)
                self._session_open = True
                self._enter(Phase.WEIGHING)
            # Only readings with the tray on the scale: the scale settling on zero as
            # the tray leaves says nothing about whether it ever settled under the tray.
            session = self._session
            if session is not None:
                session.peak_g = max(session.peak_g, grams)
                session.weight_stable_seen = session.weight_stable_seen or stable
        else:
            # peso bajo el minimo durante la histeresis => sesion cerrada -> IDLE
            if self._session_open and (now - self._last_above_min_ts) >= self.cfg.weight_drop_hysteresis_s:
                self._reset(now, ENDED_BY_WEIGHT_DROP)

    def _check_drift(self, grams: float, stable: bool, now: float) -> bool:
        """¿Es esto una deriva del cero? Si lo es, tarar y soltar la puerta.

        Criterio: peso por encima del residuo, marcado ESTABLE por la bascula y
        sin variar mas de `drift_tolerance_g` durante `drift_tare_after_s`. Una
        bandeja de verdad no se queda inmovil al gramo tres minutos: se pone, se
        pesa y se retira. Un cero desplazado si.

        Devuelve True si ha pedido la tara.
        """
        if grams <= self.cfg.tare_threshold_g or not stable:
            # Nada que vigilar (o peso moviendose): se rearma la referencia.
            self._drift_ref_g = None
            self._drift_since_ts = 0.0
            return False

        if self._drift_ref_g is None or abs(grams - self._drift_ref_g) > self.cfg.drift_tolerance_g:
            self._drift_ref_g = grams
            self._drift_since_ts = now
            return False

        if (now - self._drift_since_ts) < self.cfg.drift_tare_after_s:
            return False
        if now - self._last_tare_ts < self.cfg.tare_cooldown_s:
            return False

        # Deriva confirmada: tarar y devolver la puerta a IDLE. Sin el reset, la
        # sesion seguiria abierta en CAPTURED y el kiosco igual de muerto aunque
        # la bascula ya marcase cero.
        if self._on_tare:
            self._on_tare(f"deriva: {grams:.0f} g inmoviles {now - self._drift_since_ts:.0f} s")
        self._last_tare_ts = now
        self.drift_tares += 1
        self.last_drift_tare_ts = now
        self._drift_ref_g = None
        self._drift_since_ts = 0.0
        self._weight_g = 0.0
        self._reset(now, ENDED_BY_DRIFT_TARE)
        return True

    def _check_auto_tare(self, grams: float, now: float) -> None:
        if now - self._last_tare_ts < self.cfg.tare_cooldown_s:
            return
        if grams < 0 or (0 < grams < self.cfg.tare_threshold_g):
            if self._on_tare:
                self._on_tare("residuo" if grams > 0 else "peso negativo")
            self._last_tare_ts = now

    # ---- vision (calcado de _vision_only_step + settle) ----
    def on_vision(self, main_bbox: Optional[BBox], now: Optional[float] = None) -> None:
        now = now or time.time()
        if not self._session_open:
            return

        # ya capturado: mantener hasta que el peso lo resetee
        if self._phase == Phase.CAPTURED:
            return

        # The scale thread can close the session at any point from here on.
        session = self._session
        if session is not None:
            session.vision_ticks += 1

        # en settle: avanzar el temporizador (calcado de _vision_settle_step)
        if self._settle_capture_at is not None:
            self._phase = Phase.STABILIZING
            if now >= self._settle_capture_at:
                self._settle_capture_at = None
                if session is not None:
                    session.captured = True
                self._enter(Phase.CAPTURED)
                if self._on_capture:
                    # The daemon says why when it will register nothing for this capture.
                    # If the tray left while it was deciding, the session has already been
                    # reported as captured; that needs the callback to outlast the rest of
                    # the hysteresis, and only that one line is affected.
                    dropped = self._on_capture()
                    if session is not None and isinstance(dropped, str):
                        session.discard_reason = dropped
            return

        # contar estabilidad visual por IoU consecutivo (calcado de _vision_only_step)
        if main_bbox is None:
            self._vision_stable_frames = 0
            self._phase = Phase.WEIGHING
            return
        if self._vision_last_bbox is None:
            self._vision_stable_frames = 1
        elif _iou(main_bbox, self._vision_last_bbox) >= self.cfg.vision_stability_iou:
            self._vision_stable_frames += 1
        else:
            self._vision_stable_frames = 1
        self._vision_last_bbox = main_bbox
        if session is not None:
            session.max_stable_frames = max(session.max_stable_frames, self._vision_stable_frames)

        # el peso tambien debe estar estable para armar el settle
        if self._vision_stable_frames >= self.cfg.vision_stability_frames and self._weight_stable:
            self._settle_capture_at = now + self.cfg.settle_delay_s   # _arm_vision_settle
            if session is not None:
                session.armed = True
            self._enter(Phase.STABILIZING)
        else:
            self._phase = Phase.WEIGHING

    # ---- salida ----
    def state(self, now: Optional[float] = None) -> GateState:
        now = now or time.time()
        progress = 0.0
        if self._phase == Phase.STABILIZING and self._settle_capture_at is not None:
            remaining = self._settle_capture_at - now
            progress = max(0.0, min(1.0, 1.0 - remaining / max(self.cfg.settle_delay_s, 1e-3)))
        elif self._phase == Phase.CAPTURED:
            progress = 1.0
        cap = self._phase == Phase.CAPTURED
        return GateState(phase=self._phase, progress=progress, weight_g=self._weight_g,
                         weight_stable=self._weight_stable, captured=cap)

    @property
    def infer_enabled(self) -> bool:
        """Gating de CPU: solo inferir YOLO cuando hay sesion de peso abierta."""
        return self._session_open

    # ---- internos ----
    def _enter(self, phase: Phase) -> None:
        self._phase = phase

    def _reset(self, now: float, ended_by: str) -> None:
        session, self._session = self._session, None
        phase = self._phase
        self._session_open = False
        self._vision_stable_frames = 0
        self._vision_last_bbox = None
        self._settle_capture_at = None
        self._enter(Phase.IDLE)
        # Last, once the gate is already consistent: reporting a session must never
        # be able to change what happens to the next one.
        if session is not None and self._on_session_end:
            try:
                self._on_session_end(self._session_end(session, phase, now, ended_by))
            except Exception:
                pass

    def _session_end(self, session: _Session, phase: Phase, now: float, ended_by: str) -> SessionEnd:
        needed = self.cfg.vision_stability_frames
        if session.captured and session.discard_reason is None:
            outcome, reason = OUTCOME_CAPTURED, None
        elif session.captured:
            outcome, reason = OUTCOME_DISCARDED, session.discard_reason
        else:
            outcome = OUTCOME_NO_CAPTURE
            vision_ok = session.max_stable_frames >= needed
            if ended_by == ENDED_BY_DRIFT_TARE:
                reason = REASON_DRIFT
            elif session.armed:
                reason = REASON_SETTLE
            elif session.vision_ticks == 0:
                reason = REASON_NO_FRAMES
            elif vision_ok and session.weight_stable_seen:
                reason = REASON_NOT_TOGETHER
            elif vision_ok:
                reason = REASON_WEIGHT
            elif session.weight_stable_seen:
                reason = REASON_VISION
            else:
                reason = REASON_VISION_AND_WEIGHT
        return SessionEnd(
            outcome=outcome, reason=reason, weight_g=session.peak_g,
            duration_s=max(0.0, now - session.opened_at), phase=phase.value,
            vision_frames=session.max_stable_frames, vision_frames_needed=needed,
            weight_stable_seen=session.weight_stable_seen, ended_by=ended_by,
        )
