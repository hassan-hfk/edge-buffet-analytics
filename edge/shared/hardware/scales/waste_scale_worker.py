"""
Waste Scale Worker — processes weight events from waste scales.

Connects to a scale at host:port via TCP and listens for weighing blocks
using the KCP multi-line block protocol. Includes auto-tare for drift correction.

Block format example:
    No. =     3
    N:    S S    0.594 lb
    T:           0.000 lb
    G:           0.594 lb
    TOTAL =      0.594 lb

Only the net weight (N: line) is used:
    - Unit kg  → waste_type "type_1" (kitchen waste), weight unchanged
    - Unit lb  → waste_type "type_2" (diner waste), weight converted to kg
    - Stability S S → stable → event sent
    - Stability S I → unstable → block discarded (scale will re-send when stable)

Auto-tare triggers when:
    - weight < 0g (negative drift)
    - 0g < weight < threshold (small residue)

Usage:
    from shared.hardware.scales import WasteScaleWorker

    scale = WasteScaleWorker(host="192.168.1.100", scale_id="scale-01")
    scale.connect()
    scale.listen(lambda weight_kg, waste_type: print(f"Weight: {weight_kg} kg"))
"""
import re
import socket
import threading
import time

from shared.logging_config import get_logger
logger = get_logger("mbo.hardware")
from shared.system.env import env
from shared.hardware.scales import weight_audit_log as weight_audit
from shared.hardware.scales.stream_event_gate import (
    EmittedEvent,
    StreamEventGate,
    StreamEventGateConfig,
)

_LBS_TO_KG = 0.453592

# Línea N: del bloque PRINT. Aceptamos los tres flags de estabilidad
# (S S=stable, S D=dynamic, S I=in motion) y peso negativo. Solo `S S`
# dispara evento — el resto se descarta al cerrar el bloque, pero
# queremos parsearlos para no marcar warnings espurios.
_NET_RE = re.compile(
    r"^N:\s+(S [SDI])\s+(-?\d+(?:\.\d+)?)\s+(kg|lb)\s*$",
    re.IGNORECASE,
)

# Línea SICS suelta fuera de bloque PRINT.
# Formato SIR legacy: "S D    1.037 kg"
# Formato SIRU (tras enviar SIRU\r\n en connect): "SU S     -0.667 kg"
# Capturamos (stability, weight, unit) para que el caller pueda hacer
# auto-tare reactivo al stream y no solo a los bloques PRINT.
_SICS_RE = re.compile(
    r"^S[U]?\s+([SDI])(?:\s+(-?\d+(?:\.\d+)?)\s+(kg|lb))?\s*$",
    re.IGNORECASE,
)

_CONNECT_TIMEOUT_S = 10.0
_RECV_TIMEOUT_S = 5.0
_DEFAULT_RECONNECT_INTERVAL_S = 60.0


class WasteScaleWorker:
    """
    Reads weight data from an IP-connected scale using the KCP multi-line block protocol.

    This is a high-level wrapper that provides:
    - Automatic reconnection with exponential backoff
    - Block parsing and stability filtering
    - Unit conversion (lb → kg)

    Parameters
    ----------
    host : str
        Scale IP address or hostname.
    port : int
        TCP port (default: 23).
    scale_id : str
        Unique identifier for this scale (e.g., "scale-01").
    """

    @classmethod
    def from_config(cls, cfg: dict) -> "WasteScaleWorker":
        """
        Instantiate from a device-config dict.

        Expected keys: scale_host, scale_id.
        Optional: scale_port (defaults to 23), reconnect_interval (60s).
        """
        return cls(
            host=cfg["scale_host"],
            scale_id=cfg["scale_id"],
            port=cfg.get("scale_port", 23),
            reconnect_interval=float(
                cfg.get("reconnect_interval", _DEFAULT_RECONNECT_INTERVAL_S)
            ),
        )

    def __init__(
        self,
        host: str,
        scale_id: str,
        port: int = 23,
        reconnect_interval: float = _DEFAULT_RECONNECT_INTERVAL_S,
    ):
        self.host = host
        self.port = port
        self.scale_id = scale_id
        # Quirk del firmware Mettler-Toledo/Kern: aunque el TCP siga ESTAB,
        # el subsistema de enrutado de bloques PRINT se desincroniza con el
        # cliente conectado. Cerrar+reabrir cada `reconnect_interval` segundos
        # fuerza al firmware a re-enganchar PRINT al socket vivo. La rama
        # `only-waste` del repo legacy hacía exactamente esto y los PRINTs
        # entraban; sin esto, segs_in se queda en 1 toda la sesión.
        self.reconnect_interval = float(reconnect_interval)
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._running = False
        self._connected = False
        self._connected_at: float = 0.0
        self._last_tare_time: float = 0.0
        # Stuck-positive auto-tare: una carga real dejada sobre la báscula (no
        # retirada) mantiene el peso > END_KG, así que el StreamEventGate reabre
        # ventana cada MAX_EVENT_S y reemite el mismo evento (~123s → duplicados).
        # Rastreamos desde cuándo el stream lleva pegado al mismo peso positivo;
        # pasado WEIGHING_STUCK_TARE_S forzamos tare para devolver la báscula a 0.
        self._stuck_weight_kg: float | None = None
        self._stuck_since_ts: float = 0.0
        # Throttle de log "Unknown line" — copia del patrón de PassoutScaleWorker
        # para detectar PRINTs con formato distinto del esperado sin inundar logs.
        self._unknown_log_count = 0
        self._unknown_log_window_ts: float = 0.0

        # Stream event gating: reemplaza el PRINT como trigger cuando el firmware
        # no emite bloques (caso actual). El gate se alimenta desde el handler
        # SICS y emite eventos sintéticos vía `_on_stream_event`.
        self._callback = None  # set en listen(); usado por _on_stream_event
        self._last_print_ts: float = 0.0
        self._stream_gate: StreamEventGate | None = None
        if env.WEIGHING_STREAM_GATING_ENABLED:
            self._stream_gate = StreamEventGate(
                scale_id=self.scale_id,
                on_event=self._on_stream_event,
                config=StreamEventGateConfig(
                    start_kg=env.WEIGHING_STREAM_START_KG,
                    start_hold_samples=env.WEIGHING_STREAM_START_HOLD_SAMPLES,
                    end_kg=env.WEIGHING_STREAM_END_KG,
                    end_hold_samples=env.WEIGHING_STREAM_END_HOLD_SAMPLES,
                    end_close_s=env.WEIGHING_STREAM_END_CLOSE_S,
                    min_event_ms=env.WEIGHING_STREAM_MIN_EVENT_MS,
                    min_event_samples=env.WEIGHING_STREAM_MIN_EVENT_SAMPLES,
                    max_event_s=env.WEIGHING_STREAM_MAX_EVENT_S,
                    plateau_tol_kg=env.WEIGHING_STREAM_PLATEAU_TOL_KG,
                    plateau_window=env.WEIGHING_STREAM_PLATEAU_WINDOW,
                    trim_ms=env.WEIGHING_STREAM_TRIM_MS,
                    post_event_cooldown_s=env.WEIGHING_STREAM_POST_EVENT_COOLDOWN_S,
                ),
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def connect(self):
        """Establish TCP connection to the scale.

        `settimeout(_RECV_TIMEOUT_S)` es crítico para que el recv del
        `_recv_loop` no bloquee indefinidamente — sin él la condición de
        reconexión periódica no se evaluaría nunca.
        """
        self._sock = socket.create_connection(
            (self.host, self.port), timeout=_CONNECT_TIMEOUT_S
        )
        self._sock.settimeout(_RECV_TIMEOUT_S)
        self._connected = True
        self._connected_at = time.monotonic()
        # Mismo patrón que PassoutScaleWorker: registrar este socket como
        # destino de los bloques PRINT en el firmware. Sin este comando el
        # firmware "se olvida" del cliente y los PRINTs no llegan. El stream
        # SICS continuo que añade SIRU se descarta en _recv_loop (_SICS_RE).
        try:
            self._sock.sendall(b"SIRU\r\n")
        except Exception as e:
            logger.warning(
                f"[SCALE] {self.scale_id} failed to send SIRU init: {e}"
            )
        logger.info(f"[SCALE] {self.scale_id} connected to {self.host}:{self.port}")

    def listen(self, callback):
        """
        Start a background thread that reads KCP blocks from the scale.

        The callback is fired for every **stable** completed block:
            callback(weight_kg: float, waste_type: str)

        Unstable readings (S I) are silently discarded — the scale will
        re-send when the weight stabilises.

        NOTE: Does NOT require connect() to be called first. The background
        thread will handle initial connection and automatic reconnection.

        Parameters
        ----------
        callback : callable
            Function called with (weight_kg: float, waste_type: str).
        """
        self._callback = callback
        self._running = True
        self._thread = threading.Thread(
            target=self._recv_loop,
            args=(callback,),
            name=f"scale-{self.scale_id}",
            daemon=True,
        )
        self._thread.start()
        gate_note = "with stream-gating" if self._stream_gate else "PRINT-only"
        logger.info(
            f"[SCALE] {self.scale_id} KCP listener started ({gate_note}, will auto-connect)"
        )

    def disconnect(self):
        """Stop the listener thread and close the TCP connection."""
        self._running = False
        self._connected = False
        if self._sock:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2)
        logger.info(f"[SCALE] {self.scale_id} disconnected")

    def is_connected(self) -> bool:
        return self._connected

    # ------------------------------------------------------------------
    # Auto-tare
    # ------------------------------------------------------------------

    def _check_auto_tare(self, weight_kg: float) -> bool:
        """
        Auto-tare if weight reading doesn't make sense:
        - weight <= 0 (negative drift / spurious zero)
        - 0 < weight < threshold (small residue/drift)

        Returns True si se disparó tare → el caller debe descartar el bloque
        (no emitir callback al backend) porque la lectura es ruido.
        """
        weight_grams = weight_kg * 1000.0
        now = time.time()

        needs_tare = False
        reason = ""

        if weight_grams <= 0:
            needs_tare = True
            reason = f"non-positive drift ({weight_grams:.1f}g)"
        elif weight_grams < env.WEIGHING_TARE_THRESHOLD_GRAMS:
            needs_tare = True
            reason = f"small residue ({weight_grams:.1f}g)"

        if not needs_tare:
            return False

        # Cooldown between tares — no reemita comando, pero igual descarta
        # el bloque porque sigue siendo ruido (no hay nada útil que enviar).
        if now - self._last_tare_time >= env.WEIGHING_TARE_COOLDOWN:
            logger.info(f"[SCALE] {self.scale_id} Auto-tare triggered: {reason}")
            self._send_tare()
            self._last_tare_time = now
        else:
            logger.debug(
                f"[SCALE] {self.scale_id} discarding noise block ({reason}), "
                f"tare cooldown active"
            )
        return True

    def _maybe_tare_stuck_positive(self, weight_kg: float, stability: str) -> None:
        """Fuerza tare si una carga positiva estable lleva pegada demasiado tiempo.

        Complementa a `_check_auto_tare` (que solo tara peso ≤ 0 o < umbral). Aquí
        atacamos el caso contrario: una carga REAL (≥ umbral) que el operario no
        retira. El StreamEventGate ya habrá emitido su evento único de la pesada;
        pasado `WEIGHING_STUCK_TARE_S` devolvemos la báscula a cero para que el gate
        no reabra ventana y reemita (la fuente de los duplicados de 123s).

        Solo cuenta el tiempo con muestras ESTABLES (`S`); una lectura inestable o
        por debajo del umbral reinicia el rastreo (peso cambió o carga retirada).
        """
        if env.WEIGHING_STUCK_TARE_S <= 0:
            return

        weight_grams = weight_kg * 1000.0
        # Carga retirada / ruido / inestable → reset del rastreo.
        if weight_grams < env.WEIGHING_TARE_THRESHOLD_GRAMS or stability != "S":
            self._stuck_weight_kg = None
            return

        now = time.time()
        # ¿Sigue en el mismo peso que veníamos rastreando?
        if (
            self._stuck_weight_kg is None
            or abs(weight_kg - self._stuck_weight_kg) > env.WEIGHING_STUCK_TARE_TOL_KG
        ):
            # Peso nuevo (o primera vez): empieza a contar desde ahora.
            self._stuck_weight_kg = weight_kg
            self._stuck_since_ts = now
            return

        # Mismo peso pegado: ¿ha superado el tiempo permitido?
        if now - self._stuck_since_ts < env.WEIGHING_STUCK_TARE_S:
            return

        # Cooldown compartido con el resto de auto-tares para no spamear Z.
        if now - self._last_tare_time >= env.WEIGHING_TARE_COOLDOWN:
            logger.info(
                f"[SCALE] {self.scale_id} Auto-tare triggered: stuck positive "
                f"({weight_grams:.1f}g estable {now - self._stuck_since_ts:.0f}s)"
            )
            self._send_tare()
            self._last_tare_time = now
        # Reinicia el rastreo: tras el tare esperamos que baje a cero; si por lo
        # que sea sigue pegado, volverá a acumular tiempo desde cero.
        self._stuck_weight_kg = None

    def _dispatch_block(
        self,
        net_weight: float,
        net_unit: str,
        stable: bool,
        raw_block: str,
        callback,
        source: str = "print",
    ) -> None:
        """Convierte a kg, audita el PRINT, dispara auto-tare si toca y emite callback.

        Aceptamos PRINTs inestables (S I) — misma lógica que PassoutScaleWorker.
        La intención del operario al pulsar PRINT es la señal; descartar por
        microvibración pierde eventos reales. Si el firmware reporta S I y el
        peso supera el filtro de ruido, se emite igual.

        `source` controla si audita como PRINT y marca dedup timestamp. En modo
        "stream" el llamador ya escribió una línea STREAM_EVENT en el audit y
        no debe marcarse `_last_print_ts` (o cada evento se auto-suprimiría).
        """
        if net_unit == "kg":
            weight_kg = net_weight
            waste_type = "type_1"
        else:  # lb
            weight_kg = round(net_weight * _LBS_TO_KG, 6)
            waste_type = "type_2"

        if source == "print":
            # Audit SIEMPRE — antes del filtro de ruido — para que el
            # post-mortem distinga "no llegó PRINT" de "llegó pero se filtró".
            weight_audit.log_print(
                self.scale_id, weight_kg, net_unit, stable, raw_block
            )
            # Marca de dedup para el stream gate: si acaba de llegar un PRINT
            # real, el stream gate suprime el evento sintético que cerraría en
            # breve.
            self._last_print_ts = time.time()

        is_noise = self._check_auto_tare(weight_kg)
        if is_noise:
            logger.info(
                f"[SCALE] {self.scale_id} noise block discarded: "
                f"{net_weight} {net_unit} → {weight_kg:.6f} kg waste_type={waste_type} stable={stable}"
            )
            return

        logger.info(
            f"[SCALE] {self.scale_id} stable block: "
            f"{net_weight} {net_unit} → {weight_kg:.6f} kg waste_type={waste_type} stable={stable}"
        )
        try:
            callback(weight_kg, waste_type)
        except Exception as e:
            logger.error(f"[SCALE] {self.scale_id} callback error: {e}")

    def _on_stream_event(self, event: EmittedEvent) -> None:
        """Emitido por el StreamEventGate al cerrar una ventana de pesada.

        Se comporta como si acabara de llegar un PRINT estable: audita, aplica
        dedup con PRINTs reales recientes, y dispara `_dispatch_block` para que
        el pipeline downstream (waste_type, callback al backend) sea idéntico.
        """
        # Audit sintético a disco — SIEMPRE, antes del dedup, para que el
        # post-mortem vea también los eventos que fueron dedup-eados.
        weight_audit.log_stream_event(
            self.scale_id,
            event.weight_kg,
            event.unit,
            event.duration_s,
            event.n_samples,
            event.plateau_n,
            event.plateau_std_kg,
            event.plateau_source,
        )

        # Dedup con PRINT real reciente: si acaba de llegar un PRINT, el
        # firmware sí está mandando bloques y el evento sintético sería duplicado.
        if (time.time() - self._last_print_ts) < env.WEIGHING_STREAM_PRINT_DEDUP_S:
            logger.info(
                f"[SCALE] {self.scale_id} stream event suppressed: "
                f"recent PRINT within {env.WEIGHING_STREAM_PRINT_DEDUP_S}s"
            )
            return

        if self._callback is None:
            logger.warning(
                f"[SCALE] {self.scale_id} stream event ready but no callback set"
            )
            return

        logger.info(
            f"[SCALE] {self.scale_id} stream event emit: "
            f"{event.weight_kg:.3f} kg unit={event.unit} "
            f"dur={event.duration_s:.1f}s n={event.n_samples} "
            f"plateau=({event.plateau_n},{event.plateau_source},std={event.plateau_std_kg:.3f}kg)"
        )
        # Reusa el pipeline del PRINT: convierte unidad, aplica _check_auto_tare
        # (ignorable en este caso porque el gate ya filtró ruido), y dispara el
        # callback al backend con el waste_type inferido de la unidad.
        raw_summary = (
            f"STREAM: dur={event.duration_s:.2f}s samples={event.n_samples} "
            f"plateau_n={event.plateau_n} plateau_std={event.plateau_std_kg:.3f}kg "
            f"src={event.plateau_source}"
        )
        self._dispatch_block(
            event.weight_original,
            event.unit,
            stable=True,
            raw_block=raw_summary,
            callback=self._callback,
            source="stream",
        )

    def _log_unknown_line(self, line: str) -> None:
        """Throttle 5/min — copia del patrón en PassoutScaleWorker. Sin esto,
        un firmware que envíe PRINTs en formato no esperado se descarta sin
        dejar rastro alguno."""
        now = time.time()
        if now - self._unknown_log_window_ts > 60.0:
            if self._unknown_log_count > 5:
                logger.info(
                    f"[SCALE] {self.scale_id} ({self._unknown_log_count - 5} more "
                    f"unknown lines suppressed in last min)"
                )
            self._unknown_log_count = 0
            self._unknown_log_window_ts = now
        if self._unknown_log_count < 5:
            logger.info(f"[SCALE] {self.scale_id} Unknown line: {line!r}")
        self._unknown_log_count += 1
        # Audit a disco SIN throttle — todos para diagnóstico forense.
        weight_audit.log_raw_line(self.scale_id, line)

    def _send_tare(self) -> None:
        """Send tare command (Z) to the scale."""
        if not self._connected or self._sock is None:
            return

        try:
            self._sock.sendall(b"Z\r\n")
            logger.debug(f"[SCALE] {self.scale_id} Tare command sent (Z)")
        except Exception as e:
            logger.error(f"[SCALE] {self.scale_id} Error sending tare: {e}")

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _recv_loop(self, callback):
        """Background thread: receive lines, accumulate blocks, fire callback on completion."""
        backoff = 1
        buf = ""
        block_lines: list[str] = []
        net_weight: float | None = None
        net_unit: str | None = None
        net_stable: bool = False

        while self._running:
            # Ensure we have a socket
            if not self._connected or self._sock is None:
                try:
                    self.connect()
                    backoff = 1
                    buf = ""
                    block_lines = []
                    net_weight = None
                    net_unit = None
                    net_stable = False
                except Exception as e:
                    self._connected = False
                    logger.warning(
                        f"[SCALE] {self.scale_id} reconnect failed: {e} — retrying in {backoff}s"
                    )
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 30)
                    continue

            # Reconexión proactiva: tras `reconnect_interval` segundos cerramos
            # y reabrimos el socket aunque siga ESTAB, para refrescar el print
            # routing del firmware (ver comentario en __init__).
            if (
                self.reconnect_interval > 0
                and (time.monotonic() - self._connected_at) >= self.reconnect_interval
            ):
                logger.info(
                    f"[SCALE] {self.scale_id} periodic reconnect after "
                    f"{self.reconnect_interval:.0f}s to refresh print routing"
                )
                self._connected = False
                if self._sock:
                    try:
                        self._sock.close()
                    except Exception:
                        pass
                    self._sock = None
                buf = ""
                block_lines = []
                net_weight = None
                net_unit = None
                net_stable = False
                continue

            # Read data
            try:
                chunk = self._sock.recv(4096)
                if not chunk:
                    raise ConnectionResetError("remote end closed connection")
                buf += chunk.decode("utf-8", errors="ignore")
            except socket.timeout:
                # Esperado por el settimeout(_RECV_TIMEOUT_S) del connect:
                # devuelve el control al loop para evaluar reconnect_interval.
                continue
            except Exception as e:
                if self._running:
                    logger.warning(
                        f"[SCALE] {self.scale_id} connection lost: {e} — reconnecting in {backoff}s"
                    )
                self._connected = False
                if self._sock:
                    try:
                        self._sock.close()
                    except Exception:
                        pass
                    self._sock = None
                block_lines = []
                net_weight = None
                if self._running:
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 30)
                continue

            # Process complete lines (\r\n terminated)
            while "\n" in buf:
                raw_line, buf = buf.split("\n", 1)
                line = raw_line.rstrip("\r").strip()
                if not line:
                    continue

                # La báscula escupe stream SICS continuo fuera de bloques PRINT
                # ("SU S -0.667 kg"). No lo procesamos como bloque, pero antes de
                # descartarlo aprovechamos para disparar auto-tare reactivo
                # (cooldown interno evita reenvío masivo del comando Z) y auditar
                # el peso a disco — el log de docker silencia lecturas >=5g.
                sics_m = _SICS_RE.match(line)
                if sics_m:
                    sics_stability = sics_m.group(1).upper()
                    sics_weight = sics_m.group(2)
                    sics_unit = sics_m.group(3)
                    if sics_weight is not None and sics_unit is not None:
                        raw_unit = sics_unit.lower()
                        w_kg = float(sics_weight)
                        if raw_unit == "lb":
                            w_kg = round(w_kg * _LBS_TO_KG, 6)
                        weight_audit.log_sample(
                            self.scale_id, w_kg, sics_stability, source="siru"
                        )
                        # Alimentar el gate ANTES de cualquier auto-tare: así el
                        # StreamEventGate ya ha emitido el evento único de la pesada
                        # antes de que `_maybe_tare_stuck_positive` fuerce el cero.
                        # El gate cierra su ventana al ver el peso caer tras el tare.
                        if self._stream_gate is not None:
                            self._stream_gate.push(
                                time.time(), w_kg, raw_unit, sics_stability
                            )
                        self._check_auto_tare(w_kg)
                        self._maybe_tare_stuck_positive(w_kg, sics_stability)
                    continue

                block_lines.append(line)

                # Parse N: line (net weight + stability). En las basculas SIRU
                # actuales del despliegue, los bloques PRINT llegan en formato
                # ABREVIADO (solo N:/T:/G:, sin No.= ni TOTAL=). Tratamos la
                # N: como trigger implícito de bloque completo —
                # mismo patrón ya probado en PassoutScaleWorker (commit 923ba6a).
                # Aceptamos inestables (S I) — la intención del PRINT del operario
                # es la señal, descartar por microvibración pierde eventos.
                if line.startswith("N:"):
                    m = _NET_RE.match(line)
                    if m:
                        stability = m.group(1).upper()
                        net_stable = (stability == "S S")
                        net_weight = float(m.group(2))
                        net_unit = m.group(3).lower()
                        self._dispatch_block(
                            net_weight, net_unit, net_stable,
                            "\n".join(block_lines), callback,
                        )
                        # Reset estado para que el TOTAL= que pueda llegar
                        # después (formato legacy) no re-emita.
                        block_lines = []
                        net_weight = None
                        net_unit = None
                        net_stable = False
                        continue
                    else:
                        logger.warning(f"[SCALE] {self.scale_id} unrecognised N: line: {line!r}")
                        weight_audit.log_raw_line(self.scale_id, line, tag="BADNET")
                        net_weight = None
                        continue

                # Block complete when TOTAL = line arrives (formato legacy).
                # Solo se usa si todavía no se emitió por la N: (p.ej. la N: era
                # inestable y el firmware envia TOTAL = igualmente).
                if line.startswith("TOTAL ="):
                    if net_weight is None:
                        logger.debug(
                            f"[SCALE] {self.scale_id} TOTAL = without pending N: — already emitted or noise, ignored"
                        )
                    else:
                        self._dispatch_block(
                            net_weight, net_unit, net_stable,
                            "\n".join(block_lines), callback,
                        )

                    # Reset block state
                    block_lines = []
                    net_weight = None
                    net_unit = None
                    net_stable = False
                    continue

                # Líneas esperadas dentro de un bloque PRINT (T:, G:, No. =).
                # No-op pero NO desconocidas — ya acumuladas en block_lines.
                if line.startswith(("No. =", "T:", "G:")):
                    continue

                # Cualquier otra cosa es desconocida — log + audit a disco para
                # detectar formatos de PRINT no contemplados.
                self._log_unknown_line(line)

    def __repr__(self):
        return f"WasteScaleWorker(scale_id={self.scale_id!r}, host={self.host!r}, port={self.port})"
