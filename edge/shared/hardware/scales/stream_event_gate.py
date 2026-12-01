"""Stream Event Gate — infiere eventos de pesada a partir del stream SICS continuo.

Contexto: las básculas de basuras están conectadas por TCP y mandan un stream
SIRU/SICS continuo (`SU S 12.345 lb`) a ~4 Hz. El firmware **no** está enviando
bloques PRINT en este despliegue (el operario nunca "imprime" — solo coloca la
bolsa y la retira). Este gate reemplaza el gating por PRINT: identifica la
ventana de una pesada en el stream (baseline → subida → meseta → retorno a
baseline) y emite un evento sintético equivalente a un PRINT estable.

Diseño:
- Máquina de estados IDLE → ARMED → ACTIVE → CLOSING → IDLE.
- Umbrales configurables por env (ver `env.WEIGHING_STREAM_*`).
- Plateau: se busca la ventana estable más ANCHA dentro del evento
  (rolling std ≤ tol). La media de esa ventana es el peso emitido. Si no hay
  ventana estable, fallback a mediana trimmed de samples > umbral.
- Unidad: mayoría simple entre los samples del plateau seleccionado.
  Determina waste_type aguas abajo (kg → kitchen, lb → diner).

Pura lógica sin I/O; el caller alimenta samples con `push()` y recibe el evento
por callback. Diseñado para ser tesreable con streams sintéticos y replayable
contra el CSV audit de disco.
"""
from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class StreamEventGateConfig:
    start_kg: float = 0.10
    start_hold_samples: int = 2
    end_kg: float = 0.05
    end_hold_samples: int = 4
    end_close_s: float = 2.0            # tiempo sin peso > end_kg → cierre por tiempo
    min_event_ms: int = 2000
    min_event_samples: int = 8
    max_event_s: float = 120.0
    plateau_tol_kg: float = 0.3
    plateau_window: int = 5
    trim_ms: int = 500
    post_event_cooldown_s: float = 3.0


@dataclass
class _Sample:
    ts: float           # monotonic seconds (or absolute — solo comparamos deltas)
    weight_kg: float
    unit: str           # "kg" | "lb" (lowercase)
    stability: str      # "S" | "D" | "I"


@dataclass
class EmittedEvent:
    weight_original: float     # peso en unidad original (para dispatch)
    weight_kg: float           # peso ya convertido a kg (para logs/audit)
    unit: str                  # "kg" | "lb"
    n_samples: int
    duration_s: float
    plateau_std_kg: float
    plateau_n: int
    plateau_source: str        # "stable_window" | "trimmed_median"
    started_at: float
    ended_at: float


State_IDLE = "IDLE"
State_ARMED = "ARMED"
State_ACTIVE = "ACTIVE"
State_CLOSING = "CLOSING"


class StreamEventGate:
    """State machine + plateau detector para stream SICS.

    Uso:
        gate = StreamEventGate("bascula_basuras", on_event=my_callback)
        for ts, w_kg, unit, stab in stream:
            gate.push(ts, w_kg, unit, stab)

    El callback recibe un `EmittedEvent` cuando el gate cierra un evento válido.
    Es responsabilidad del caller descartar samples con drift negativo si su
    lógica de auto-tare no los ha filtrado ya (aquí los aceptamos pero no
    disparan cambio de estado; ver `push()`).
    """

    def __init__(
        self,
        scale_id: str,
        on_event: Callable[[EmittedEvent], None],
        config: Optional[StreamEventGateConfig] = None,
    ):
        self.scale_id = scale_id
        self.on_event = on_event
        self.cfg = config or StreamEventGateConfig()

        self._state = State_IDLE
        self._samples: list[_Sample] = []
        self._armed_hits = 0
        self._end_hits = 0
        self._event_start_ts: float = 0.0
        self._last_above_end_ts: float = 0.0
        self._last_emit_ts: float = 0.0

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    @property
    def state(self) -> str:
        return self._state

    def in_cooldown(self, now: float) -> bool:
        return (now - self._last_emit_ts) < self.cfg.post_event_cooldown_s

    def push(self, ts: float, weight_kg: float, unit: str, stability: str) -> None:
        """Alimentar el gate con un sample del stream SICS.

        Puede disparar `on_event` sincrónicamente si el evento se cierra.
        """
        unit = (unit or "").lower()
        stability = (stability or "").upper()
        s = _Sample(ts=ts, weight_kg=weight_kg, unit=unit, stability=stability)

        if self._state == State_IDLE:
            self._handle_idle(s)
        elif self._state == State_ARMED:
            self._handle_armed(s)
        elif self._state == State_ACTIVE:
            self._handle_active(s)
        elif self._state == State_CLOSING:
            # No debería quedarse en CLOSING; emit() lo mueve a IDLE.
            self._reset()

    # ------------------------------------------------------------------
    # State handlers
    # ------------------------------------------------------------------

    def _handle_idle(self, s: _Sample) -> None:
        if self.in_cooldown(s.ts):
            return
        if s.weight_kg >= self.cfg.start_kg:
            self._armed_hits = 1
            self._event_start_ts = s.ts
            self._last_above_end_ts = s.ts
            self._samples = [s]
            self._state = State_ARMED

    def _handle_armed(self, s: _Sample) -> None:
        self._samples.append(s)
        if s.weight_kg >= self.cfg.start_kg:
            self._armed_hits += 1
            self._last_above_end_ts = s.ts
            if self._armed_hits >= self.cfg.start_hold_samples:
                self._state = State_ACTIVE
                self._end_hits = 0
        else:
            # Chispazo — retornó bajo umbral antes de confirmarse. Descarta.
            self._reset()

    def _handle_active(self, s: _Sample) -> None:
        self._samples.append(s)

        # Safety cutoff: evento demasiado largo → forzar cierre.
        if (s.ts - self._event_start_ts) >= self.cfg.max_event_s:
            self._close_and_emit(reason="max_event_s")
            return

        if s.weight_kg >= self.cfg.end_kg:
            self._end_hits = 0
            self._last_above_end_ts = s.ts
            return

        self._end_hits += 1
        # Cierre por count de samples consecutivas bajas O por tiempo transcurrido
        # desde la última muestra con peso significativo. El segundo protege contra
        # streams con dedup (audit CSV) o con rate variable donde llegan pocas
        # muestras de baseline antes de que el operario retire el contenedor.
        elapsed_since_positive = s.ts - self._last_above_end_ts
        if (
            self._end_hits >= self.cfg.end_hold_samples
            or elapsed_since_positive >= self.cfg.end_close_s
        ):
            self._close_and_emit(reason="baseline_return")

    # ------------------------------------------------------------------
    # Emit / plateau
    # ------------------------------------------------------------------

    def _close_and_emit(self, reason: str) -> None:
        self._state = State_CLOSING

        duration_s = self._samples[-1].ts - self._samples[0].ts
        duration_ms = duration_s * 1000.0

        # Filtros de validez: sin duración/samples mínimos → descartar.
        if (
            duration_ms < self.cfg.min_event_ms
            or len(self._samples) < self.cfg.min_event_samples
        ):
            self._reset()
            return

        plateau_kg, plateau_std, plateau_n, plateau_src = self._compute_plateau()
        if plateau_kg is None or plateau_kg < self.cfg.start_kg:
            self._reset()
            return

        unit = self._majority_unit_in_plateau(plateau_kg)
        if unit == "lb":
            # Vuelta a la unidad original (para que _dispatch_block la reconvierta)
            weight_original = plateau_kg / 0.453592
        else:
            weight_original = plateau_kg

        event = EmittedEvent(
            weight_original=weight_original,
            weight_kg=plateau_kg,
            unit=unit,
            n_samples=len(self._samples),
            duration_s=duration_s,
            plateau_std_kg=plateau_std,
            plateau_n=plateau_n,
            plateau_source=plateau_src,
            started_at=self._samples[0].ts,
            ended_at=self._samples[-1].ts,
        )
        self._last_emit_ts = self._samples[-1].ts
        try:
            self.on_event(event)
        finally:
            self._reset()

    def _compute_plateau(self) -> tuple[Optional[float], float, int, str]:
        """Devuelve (peso_kg, std, n_samples, source) del plateau elegido.

        Estrategia:
        1. Recortar `trim_ms` inicial y final (rampa de subida y bajada).
        2. Sobre los core samples, buscar la ventana estable más ANCHA
           (rolling window de tamaño `plateau_window` con std ≤ tolerance).
           Extender la ventana hacia ambos lados mientras la std siga bajo tol.
           Devolver la media de la ventana más ancha.
        3. Fallback: trimmed-median sobre samples > start_kg.
        """
        core = self._trim_transients(self._samples)
        if not core:
            return None, 0.0, 0, "empty"

        tol = self.cfg.plateau_tol_kg
        window = self.cfg.plateau_window
        weights = [s.weight_kg for s in core]

        # Buscar todas las ventanas estables y quedarnos con la más ancha.
        best_start, best_end = -1, -1  # inclusive
        i = 0
        while i <= len(weights) - window:
            w = weights[i:i + window]
            if _std(w) <= tol:
                # Extender hacia la derecha
                j = i + window
                while j < len(weights):
                    trial = weights[i:j + 1]
                    if _std(trial) <= tol:
                        j += 1
                    else:
                        break
                end = j - 1
                if (end - i) > (best_end - best_start):
                    best_start, best_end = i, end
                i = end + 1
            else:
                i += 1

        if best_start >= 0:
            plateau = weights[best_start:best_end + 1]
            return (
                statistics.fmean(plateau),
                _std(plateau),
                len(plateau),
                "stable_window",
            )

        # Fallback: trimmed median sobre samples con peso significativo.
        positive = [w for w in weights if w >= self.cfg.start_kg]
        if len(positive) < 3:
            return None, 0.0, 0, "insufficient"
        positive.sort()
        trim = max(1, len(positive) // 10)
        core_positive = positive[trim:-trim] if len(positive) > 2 * trim else positive
        return (
            statistics.median(core_positive),
            _std(core_positive),
            len(core_positive),
            "trimmed_median",
        )

    def _majority_unit_in_plateau(self, plateau_kg: float) -> str:
        """Unidad mayoritaria entre los samples cercanos al plateau."""
        tol = max(self.cfg.plateau_tol_kg, plateau_kg * 0.10)
        near = [s.unit for s in self._samples if abs(s.weight_kg - plateau_kg) <= tol]
        if not near:
            near = [s.unit for s in self._samples if s.unit in ("kg", "lb")]
        if not near:
            return "kg"
        kg = sum(1 for u in near if u == "kg")
        lb = sum(1 for u in near if u == "lb")
        return "lb" if lb > kg else "kg"

    def _trim_transients(self, samples: list[_Sample]) -> list[_Sample]:
        """Descarta rampa de subida y de bajada (trim_ms cada lado)."""
        if not samples:
            return []
        trim_s = self.cfg.trim_ms / 1000.0
        first_ts = samples[0].ts
        last_ts = samples[-1].ts
        return [
            s for s in samples
            if (s.ts - first_ts) >= trim_s and (last_ts - s.ts) >= trim_s
        ]

    # ------------------------------------------------------------------

    def _reset(self) -> None:
        self._state = State_IDLE
        self._samples = []
        self._armed_hits = 0
        self._end_hits = 0
        self._event_start_ts = 0.0
        self._last_above_end_ts = 0.0


def _std(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    return statistics.pstdev(xs)
