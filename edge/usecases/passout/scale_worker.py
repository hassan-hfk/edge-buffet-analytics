#!/usr/bin/env python3
"""
Passout Scale Worker - Híbrido que combina streaming SIRU + detección de bloques PRINT.

Funcionalidades:
  1. Streaming continuo de peso usando comando SIRU (peso inestable incluido)
  2. Detección de bloques PRINT (cuando el usuario presiona el botón PRINT en la báscula)
  3. Auto-tare si peso < 0g OR (0 < peso < threshold)
  4. Callbacks separados:
     - on_weight_update: Peso continuo frame-by-frame
     - on_print_block: Cuando se presiona PRINT (bloque completo)

Formato del bloque PRINT (5 líneas):
    No. =     3
    N:    S S    0.594 lb      ← Peso neto (extrae este)
    T:           0.000 lb      (Tara)
    G:           0.594 lb      (Bruto)
    TOTAL =      0.594 lb
"""
import re
import socket
import threading
import time
from typing import Callable, Optional

from shared.hardware.scales import weight_audit_log as weight_audit
from shared.logging_config import get_logger
logger = get_logger("mbo.usecase.passout")
from shared.system.env import env


# Regex para parsear línea N: (peso neto)
# N:    S S    0.594 lb   |   N:    S I    0.594 kg   |   N:    S S    2706 g
# La unidad la fija el display de la báscula y se cambia en campo. Tiene que
# aceptar las mismas que el stream (_SIRU_RE): el 2026-09-05 alguien puso la
# báscula del pase en gramos y, como aquí solo estaban kg|lb, TODAS las líneas
# N: cayeron a "Unknown line" — cero PRINTs procesados durante días, con el
# peso llegando bien por el stream. Sin PRINT, cada bandeja se clasifica por
# la rama "sin PRINT" y desaparecen los KITCHEN_OUT.
_NET_RE = re.compile(
    r"^N:\s+(S [SI])\s+(\d+(?:\.\d+)?)\s+(kg|g|lb)\s*$",
    re.IGNORECASE,
)

# Regex para parsear línea SIRU de streaming
# "SU S      0.027 kg"  (SIRU: unstable cmd, stable weight)
# "SU I      0.027 kg"  (SIRU: unstable cmd, unstable weight)
# "SU D      0.027 kg"  (SIRU: unstable cmd, dynamic = peso oscilando)
# "S S      0.027 kg"   (SIR: stable weight - legacy)
# "SU S     -0.001 kg"  (drift negativo tras retirar peso — debe destrabar
#                        _current_weight_kg para que el display vuelva a 0
#                        y _check_auto_tare pueda lanzar Z\r\n)
# Solo `S` (stable) cuenta como estable; `I` (inestable) y `D` (dynamic =
# peso cambiando rápidamente) cuentan como no-estables y se procesan igual.
_SIRU_RE = re.compile(
    r"^S[U]?\s+([SID])\s+(-?\d+(?:\.\d+)?)\s+(kg|g|lb)\s*$",
    re.IGNORECASE,
)

_LBS_TO_KG = 0.453592

# Tras un PRINT implícito (disparado por N: aislado), suprimimos las líneas
# T:/G: que vendrán inmediatamente después dentro de esta ventana.
_IMPLICIT_PRINT_SUPPRESS_S = 1.0


class _PeriodicReconnect(ConnectionResetError):
    """Reconexion programada, no un fallo.

    El bucle de recepcion la lanza a proposito cada `reconnect_interval` para
    re-enganchar el routing de bloques PRINT. Existe como tipo propio para que
    el `run()` la distinga de una caida real: la programada se loguea a INFO,
    cualquier otra sigue siendo ERROR. Antes las dos salian como
    `[ERROR] Error in recv loop` una vez por minuto, y eso enmascara una
    desconexion de verdad.
    """


class PassoutScaleWorker(threading.Thread):
    """
    Worker híbrido para passout:
    - Streaming SIRU continuo → on_weight_update(weight_kg, unit, stable, connected)
    - Detección de bloque PRINT → on_print_block(weight_kg)
    """

    def __init__(
        self,
        scale_host: str,
        scale_port: int = 23,
        on_weight_update: Optional[Callable[[float, str, bool, bool], None]] = None,
        on_print_block: Optional[Callable[[float], None]] = None,
        on_print_event: Optional[Callable[[float, str], None]] = None,
        timeout: float = 5.0,
        reconnect_interval: Optional[float] = None,
    ):
        """
        Args:
            scale_host: IP de la báscula
            scale_port: Puerto TCP (default 23 para Kern)
            on_weight_update: Callback(weight_kg, unit, stable, connected) para peso continuo
            on_print_block: Callback(weight_kg) cuando se presiona PRINT (consumido por
                el use case vía polling del _pending_print_weight en el packet metadata)
            on_print_event: Callback(weight_kg, unit) IDÉNTICO en timing a on_print_block
                pero pensado para el IoT tap (log_print). Separado para que el cast
                pueda reproducir PRINTs sin inferirlos por huecos.
            timeout: Timeout de conexión/lectura
        """
        super().__init__(daemon=True, name=f"PassoutScale-{scale_host}")
        self.scale_host = scale_host
        self.scale_port = scale_port
        # Fallback hasta que InferenceCoordinator lo sobreescriba. Evita
        # AttributeError si el worker logguea antes de que se asigne.
        self.scale_id = f"passout-{scale_host}"
        self.station_id: Optional[str] = None
        self.on_weight_update = on_weight_update
        self.on_print_block = on_print_block
        self.on_print_event = on_print_event
        self.timeout = timeout
        self.running = False

        # Quirk del firmware Mettler-Toledo/Kern: aunque el TCP siga ESTAB,
        # el subsistema de enrutado de bloques PRINT se desincroniza con el
        # cliente conectado. Cerrar+reabrir cada `reconnect_interval` segundos
        # fuerza al firmware a re-enganchar PRINT al socket vivo. Mismo patrón
        # que waste_scale_worker. Sin esto los pesos llegan correctamente
        # pero los bloques PRINT desaparecen del socket tras unos minutos.
        self.reconnect_interval = (
            float(reconnect_interval)
            if reconnect_interval is not None
            else env.PASSOUT_SCALE_RECONNECT_INTERVAL_S
        )
        self._connected_at: float = 0.0

        # Thread-safe access to current weight
        self._lock = threading.Lock()
        self._current_weight_kg: float = 0.0
        self._current_stable: bool = True
        self._connected: bool = False

        # Socket directo (no usamos KCPScaleDriver para tener control del parsing)
        self._sock: Optional[socket.socket] = None

        # Auto-tare config from env
        self._tare_threshold = env.PASSOUT_TARE_THRESHOLD_GRAMS
        self._tare_cooldown = env.PASSOUT_TARE_COOLDOWN
        self._last_tare_time = 0.0

        # Estado del bloque PRINT
        self._in_print_block = False
        self._block_lines: list[str] = []
        self._net_weight: Optional[float] = None
        self._net_unit: Optional[str] = None
        self._net_stable: bool = False
        # Algunos firmwares Kern/Mettler envían el "bloque PRINT" sin la
        # cabecera `No. =` ni el footer `TOTAL =` — solo N:/T:/G:. Para no
        # perder esos PRINTs, tratamos una línea N: aislada como trigger
        # implícito. Tras emitir, suprimimos T:/G: subsiguientes durante
        # _IMPLICIT_PRINT_SUPPRESS_S para no contaminar los Unknown logs.
        self._last_implicit_print_ts: float = 0.0

        # Diagnóstico: throttle de líneas no reconocidas para detectar PRINT
        # con formato distinto del esperado (No.=/N:/T:/G:/TOTAL=). Sin esto,
        # si la báscula manda PRINTs en otro formato se descartan en silencio.
        self._unknown_log_count = 0
        self._unknown_log_window_ts = 0.0

        # Pending PRINT event (thread-safe, read by InferenceCoordinator)
        self._pending_print_weight: Optional[float] = None

    @property
    def current_weight_kg(self) -> float:
        """Peso actual en kg (thread-safe)."""
        with self._lock:
            return self._current_weight_kg

    @property
    def current_weight_grams(self) -> float:
        """Peso actual en gramos (thread-safe)."""
        with self._lock:
            return self._current_weight_kg * 1000.0

    @property
    def is_stable(self) -> bool:
        """True si el peso actual es estable (thread-safe)."""
        with self._lock:
            return self._current_stable

    @property
    def is_connected(self) -> bool:
        """True si está conectado a la báscula (thread-safe)."""
        with self._lock:
            return self._connected

    def get_and_clear_pending_print(self) -> Optional[float]:
        """Get pending PRINT weight and clear it (thread-safe).

        Returns the weight_kg from the last PRINT block, or None if no pending PRINT.
        Clears the pending state after reading.
        """
        with self._lock:
            weight = self._pending_print_weight
            self._pending_print_weight = None
            return weight

    def restore_pending_print(self, weight_kg: float) -> None:
        """Re-insert a PRINT weight that failed to ship downstream.

        Used by the InferenceCoordinator when a DetectionPacket carrying a
        PRINT gets dropped because the worker queue is full — without this
        the PRINT would be lost forever. If a NEW PRINT arrived in the
        meantime we keep the newer one (operator's latest button press is
        the most relevant).
        """
        with self._lock:
            if self._pending_print_weight is None:
                self._pending_print_weight = weight_kg

    def run(self):
        """Hilo principal de polling."""
        logger.info(f"[PASSOUT-SCALE] Starting hybrid worker for {self.scale_host}:{self.scale_port}")
        self.running = True
        backoff = 1

        while self.running:
            # Intentar conectar
            if not self._connect_and_start_stream():
                logger.warning(f"[PASSOUT-SCALE] Connection failed, retrying in {backoff}s...")
                time.sleep(backoff)
                backoff = min(backoff * 2, 30)
                continue

            backoff = 1  # Reset backoff on successful connection

            # Recv loop
            scheduled = False
            try:
                self._recv_loop()
            except _PeriodicReconnect:
                scheduled = True
            except Exception as e:
                if self.running:
                    logger.error(f"[PASSOUT-SCALE] Error in recv loop: {e}")

            # Desconectado, limpiar estado
            self._disconnect()

            if self.running:
                # La reconexion programada es operacion normal (una por minuto):
                # va a INFO. Una caida inesperada sigue siendo WARNING, que es lo
                # que de verdad hay que mirar cuando la bascula da problemas.
                if scheduled:
                    logger.info("[PASSOUT-SCALE] Reconnecting in 3s (programada)")
                else:
                    logger.warning("[PASSOUT-SCALE] Disconnected, reconnecting in 3s...")
                time.sleep(3)

        self._disconnect()
        logger.info("[PASSOUT-SCALE] Stopped")

    def _connect_and_start_stream(self) -> bool:
        """Conecta y empieza streaming SIRU. Retorna True si exitoso."""
        try:
            self._sock = socket.create_connection(
                (self.scale_host, self.scale_port),
                timeout=self.timeout
            )
            # Timeout corto para que recv() vuelva con frecuencia y el loop
            # pueda evaluar la condición de reconexión periódica. Si fuese
            # largo (10s anterior), un periodic_interval=60s podría retrasarse
            # hasta varios timeouts sin datos antes de dispararse.
            self._sock.settimeout(5.0)

            with self._lock:
                self._connected = True
            self._connected_at = time.monotonic()

            # Enviar comando SIRU para streaming continuo (incluye peso inestable)
            self._sock.sendall(b"SIRU\r\n")
            logger.info(
                f"[PASSOUT-SCALE] Connected and streaming (SIRU), "
                f"periodic reconnect every {self.reconnect_interval:.0f}s"
            )
            return True

        except Exception as e:
            logger.warning(f"[PASSOUT-SCALE] Connection error: {e}")
            self._disconnect()
            return False

    def _disconnect(self):
        """Cierra la conexión."""
        with self._lock:
            self._connected = False

        if self._sock:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

        # Reset estado del bloque PRINT
        self._reset_print_block()

    def _recv_loop(self):
        """Loop principal: lee líneas y las procesa."""
        buf = ""

        while self.running and self._sock:
            # Reconexión periódica forzada: aunque el TCP siga ESTAB y los
            # pesos sigan llegando, el firmware de la báscula desincroniza
            # el routing de bloques PRINT al socket. Cerrar+reabrir cada
            # `reconnect_interval` segundos lo re-engancha. Sin esto los
            # PRINTs desaparecen del socket aunque el operario los pulse.
            if (
                self.reconnect_interval > 0
                and self._connected_at > 0
                and (time.monotonic() - self._connected_at) >= self.reconnect_interval
            ):
                logger.info(
                    f"[PASSOUT-SCALE] periodic reconnect after "
                    f"{self.reconnect_interval:.0f}s to refresh print routing"
                )
                raise _PeriodicReconnect("periodic reconnect")
            try:
                chunk = self._sock.recv(4096)
                if not chunk:
                    raise ConnectionResetError("remote end closed connection")
                buf += chunk.decode("utf-8", errors="ignore")
            except socket.timeout:
                # Timeout es normal, continuar esperando
                continue
            except Exception as e:
                if self.running:
                    logger.warning(f"[PASSOUT-SCALE] Recv error: {e}")
                break

            # Procesar líneas completas
            while "\n" in buf:
                raw_line, buf = buf.split("\n", 1)
                line = raw_line.rstrip("\r").strip()
                if not line:
                    continue

                self._process_line(line)

    def _process_line(self, line: str):
        """Procesa una línea del socket. Detecta SIRU o bloque PRINT."""

        # Detectar inicio de bloque PRINT
        if line.startswith("No. ="):
            logger.info(f"[PASSOUT-SCALE] PRINT block start detected: {line!r}")
            self._in_print_block = True
            self._block_lines = [line]
            self._net_weight = None
            self._net_unit = None
            self._net_stable = False
            return

        # Acumular líneas del bloque PRINT
        if self._in_print_block:
            self._block_lines.append(line)

            # Parsear línea N: (peso neto)
            if line.startswith("N:"):
                m = _NET_RE.match(line)
                if m:
                    stability = m.group(1).upper()
                    self._net_stable = (stability == "S S")
                    self._net_weight = float(m.group(2))
                    self._net_unit = m.group(3).lower()
                else:
                    logger.warning(f"[PASSOUT-SCALE] Unrecognised N: line: {line!r}")
                return

            # Bloque completo cuando llega TOTAL =
            if line.startswith("TOTAL ="):
                self._handle_print_block_complete()
                self._reset_print_block()
                return

            return

        # Streaming SIRU normal (fuera de bloque PRINT)
        m = _SIRU_RE.match(line)
        if m:
            stability_char = m.group(1).upper()
            stable = (stability_char == "S")
            weight = float(m.group(2))
            unit = m.group(3).lower()

            # Convertir a kg
            weight_kg = self._convert_to_kg(weight, unit)

            # Audit a disco (filtra ruido sub-gramo internamente)
            weight_audit.log_sample(
                self.scale_id, weight_kg, stability_char, source="siru"
            )

            # Actualizar estado
            with self._lock:
                self._current_weight_kg = weight_kg
                self._current_stable = stable

            # Auto-tare
            self._check_auto_tare(weight_kg * 1000.0)

            # Callback
            if self.on_weight_update:
                try:
                    self.on_weight_update(weight_kg, "kg", stable, True)
                except Exception as e:
                    logger.error(f"[PASSOUT-SCALE] Error in on_weight_update: {e}")
            return

        # PRINT implícito: algunos firmwares envían el ticket sin la cabecera
        # `No. =` ni el footer `TOTAL =`, solo N:/T:/G:. Si llega una N: válida
        # fuera de un bloque, la tratamos como PRINT inmediato.
        if line.startswith("N:"):
            m_net = _NET_RE.match(line)
            if m_net:
                stability = m_net.group(1).upper()
                self._net_stable = (stability == "S S")
                self._net_weight = float(m_net.group(2))
                self._net_unit = m_net.group(3).lower()
                self._last_implicit_print_ts = time.time()
                logger.info(
                    f"[PASSOUT-SCALE] Implicit PRINT detected (no header/footer): "
                    f"{line!r}"
                )
                self._handle_print_block_complete()
                self._reset_print_block()
                return

        # Suprimir T:/G: que vienen inmediatamente tras un PRINT implícito.
        # Forman parte del bloque pero el firmware no los enmarca con `No. =`/
        # `TOTAL =`, así que sin esta ventana llenarían los logs de Unknown.
        if (
            (line.startswith("T:") or line.startswith("G:"))
            and (time.time() - self._last_implicit_print_ts) < _IMPLICIT_PRINT_SUPPRESS_S
        ):
            return

        # Línea no reconocida — diagnóstico crítico cuando la báscula envía
        # PRINTs con formato distinto del esperado (`No. =` / `N:` / `TOTAL =`).
        # Antes se descartaban en silencio. Throttle: hasta 5 líneas/min para
        # no inundar si la báscula manda continuamente algo no-SIRU.
        self._log_unknown_line(line)

    def _log_unknown_line(self, line: str) -> None:
        now = time.time()
        if now - self._unknown_log_window_ts > 60.0:
            if self._unknown_log_count > 5:
                logger.info(
                    f"[PASSOUT-SCALE] ({self._unknown_log_count - 5} more unknown "
                    f"lines suppressed in last min)"
                )
            self._unknown_log_count = 0
            self._unknown_log_window_ts = now
        if self._unknown_log_count < 5:
            logger.info(f"[PASSOUT-SCALE] Unknown line: {line!r}")
        self._unknown_log_count += 1
        # Audit a disco SIN throttle — todas para diagnóstico forense.
        weight_audit.log_raw_line(self.scale_id, line)

    def _handle_print_block_complete(self):
        """Maneja la llegada de un bloque PRINT completo.

        Aceptamos PRINTs inestables (S I). La intención del operario al pulsar
        PRINT es la señal — el flag de stability de la báscula es información
        secundaria. Si el operario pulsa antes de que la báscula estabilice
        (operación rápida), descartar el PRINT pierde el evento por completo.
        El peso del bloque PRINT es el que veía el operario en el display.
        """
        if self._net_weight is None:
            logger.warning(
                f"[PASSOUT-SCALE] PRINT block without parseable N: line — "
                f"discarding. Raw block ({len(self._block_lines)} lines): "
                f"{self._block_lines!r}"
            )
            # Audit a disco también los PRINTs malparseados, para diagnóstico.
            weight_audit.log_print(
                self.scale_id, 0.0, "?", False,
                raw_block="\n".join(self._block_lines),
            )
            return

        # Convertir a kg
        weight_kg = self._convert_to_kg(self._net_weight, self._net_unit or "kg")

        stability_tag = "stable" if self._net_stable else "unstable (accepted)"
        logger.info(
            f"[PASSOUT-SCALE] PRINT block received: {self._net_weight} {self._net_unit} "
            f"→ {weight_kg:.3f} kg [{stability_tag}]"
        )
        # Audit a disco SIEMPRE — independiente del backend, post-mortem fiable.
        weight_audit.log_print(
            self.scale_id, weight_kg, self._net_unit or "kg", self._net_stable,
            raw_block="\n".join(self._block_lines),
        )

        # Update current weight state (thread-safe)
        with self._lock:
            self._current_weight_kg = weight_kg
            self._current_stable = True
            self._pending_print_weight = weight_kg

        # Call on_weight_update for IoT publishing (same callback as SIRU streaming)
        if self.on_weight_update:
            try:
                self.on_weight_update(weight_kg, "kg", True, True)
            except Exception as e:
                logger.error(f"[PASSOUT-SCALE] Error in on_weight_update (PRINT): {e}")

        # PRINT event para el IoT tap (canal /print del MCAP) — distinto del
        # callback de uso operativo on_print_block.
        if self.on_print_event:
            try:
                self.on_print_event(weight_kg, "kg")
            except Exception as e:
                logger.error(f"[PASSOUT-SCALE] Error in on_print_event: {e}")

        # Callback (if provided)
        if self.on_print_block:
            try:
                self.on_print_block(weight_kg)
            except Exception as e:
                logger.error(f"[PASSOUT-SCALE] Error in on_print_block: {e}")

    def _reset_print_block(self):
        """Reset estado del bloque PRINT."""
        self._in_print_block = False
        self._block_lines = []
        self._net_weight = None
        self._net_unit = None
        self._net_stable = False

    def _convert_to_kg(self, weight: float, unit: str) -> float:
        """Convierte peso a kg."""
        if unit == "g":
            return weight / 1000.0
        elif unit == "lb":
            return weight * _LBS_TO_KG
        return weight  # ya es kg

    def _check_auto_tare(self, weight_grams: float):
        """Auto-tare si peso < 0g o pequeño drift positivo."""
        now = time.time()

        # Cooldown entre tares
        if now - self._last_tare_time < self._tare_cooldown:
            return

        needs_tare = False
        reason = ""

        if weight_grams < 0:
            needs_tare = True
            reason = f"negative drift ({weight_grams:.1f}g)"
        elif 0 < weight_grams < self._tare_threshold:
            needs_tare = True
            reason = f"small residue ({weight_grams:.1f}g)"

        if needs_tare:
            logger.info(f"[PASSOUT-SCALE] Auto-tare triggered: {reason}")
            self._send_tare()
            self._last_tare_time = now

    def _send_tare(self):
        """Envía comando de tare (Z) a la báscula."""
        if not self._sock:
            return

        try:
            self._sock.sendall(b"Z\r\n")
            logger.debug("[PASSOUT-SCALE] Tare command sent (Z)")
        except Exception as e:
            logger.error(f"[PASSOUT-SCALE] Error sending tare: {e}")

    def stop(self):
        """Detiene el worker."""
        self.running = False
        logger.info("[PASSOUT-SCALE] Stop requested")

    def send_command(self, cmd: str):
        """Envía un comando arbitrario a la báscula (para debug)."""
        if not self._sock:
            logger.warning("[PASSOUT-SCALE] Cannot send command: not connected")
            return

        try:
            self._sock.sendall(f"{cmd}\r\n".encode())
            logger.debug(f"[PASSOUT-SCALE] Sent command: {cmd}")
        except Exception as e:
            logger.error(f"[PASSOUT-SCALE] Error sending command: {e}")
