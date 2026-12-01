#!/usr/bin/env python3
"""
KCP Scale Driver - Maneja comunicación TCP con básculas KCP (Kern).

Protocolo KCP v1.1.5:
  - Comando: "SIRU\r\n" para streaming continuo con peso inestable
  - Comando: "SIR\r\n" para streaming solo con peso estable
  - Respuesta: "SU S      0.027 kg\r\n" (SU=unstable, S=stable/I=inestable)
  - Parse: weight float, unit (kg/lb/g)
"""
import socket
import time
from dataclasses import dataclass
from typing import Optional, Callable

from shared.logging_config import get_logger
logger = get_logger("mbo.hardware")


@dataclass
class ScaleReading:
    """Una lectura de la báscula."""
    weight: float  # en la unidad original (kg, lb, g)
    unit: str     # "kg", "lb", "g"
    stable: bool  # True si el peso está estable
    timestamp: float  # time.time()
    raw: str      # línea original

    def __repr__(self):
        status = "S" if self.stable else "I"
        return f"ScaleReading({self.weight:.3f}{self.unit}[{status}])"


class KCPScaleDriver:
    """Driver para comunicación TCP con básculas KCP."""

    def __init__(self, host: str, port: int = 23, timeout: float = 5.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.socket = None
        self.connected = False
        self.buffer = ""

    def connect(self) -> bool:
        """Conecta a la báscula."""
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.settimeout(self.timeout)
            logger.debug(f"[SCALE] Conectando a {self.host}:{self.port}...")
            self.socket.connect((self.host, self.port))
            self.connected = True
            logger.info(f"[SCALE] Conectado a {self.host}:{self.port}")
            return True
        except Exception as e:
            logger.error(f"[SCALE] Error conectando: {e}")
            self.connected = False
            return False

    def start_streaming(self, include_unstable: bool = True) -> bool:
        """Inicia streaming continuo de peso.

        Args:
            include_unstable: Si True, usa SIRU (incluye pesos inestables).
                              Si False, usa SIR (solo pesos estables).
        """
        if not self.connected:
            return False
        try:
            cmd = "SIRU" if include_unstable else "SIR"
            logger.debug(f"[SCALE] Enviando comando {cmd}...")
            self.socket.sendall(f"{cmd}\r\n".encode())
            return True
        except Exception as e:
            logger.error(f"[SCALE] Error enviando comando: {e}")
            return False

    def read_one(self) -> Optional[ScaleReading]:
        """Lee una línea de la báscula. Retorna ScaleReading o None si error."""
        if not self.connected:
            return None

        try:
            # Leer datos hasta conseguir una línea completa "\r\n"
            while "\r\n" not in self.buffer:
                chunk = self.socket.recv(1024)
                if not chunk:
                    logger.warning("[SCALE] Conexión cerrada por servidor")
                    self.connected = False
                    return None
                self.buffer += chunk.decode("ascii", errors="ignore")

            # REALTIME: Discard old lines, keep only the most recent
            # If multiple complete lines accumulated, skip to the latest
            lines = self.buffer.split("\r\n")
            if len(lines) > 2:
                # Keep only last complete line + any partial residue
                self.buffer = lines[-2] + "\r\n" + lines[-1]

            # Extraer primera línea
            line, self.buffer = self.buffer.split("\r\n", 1)
            line = line.strip()

            if not line:
                return None

            return self._parse_line(line)

        except socket.timeout:
            return None
        except Exception as e:
            logger.error(f"[SCALE] Error leyendo: {e}")
            self.connected = False
            return None

    def _parse_line(self, line: str) -> Optional[ScaleReading]:
        """Parsea línea KCP. Formatos soportados:

        - "SU S      0.027 kg" (SIRU response: unstable command, stable weight)
        - "SU I      0.027 kg" (SIRU response: unstable command, unstable weight)
        - "S S      0.027 kg"  (SIR response: stable weight)
        - "S I"                (SIR response: weight unstable, no value)
        """
        try:
            parts = line.split()

            # Formato: CMD STATUS [WEIGHT UNIT]
            # Ej: "SU S 0.027 kg" o "S I"
            if len(parts) < 2:
                return None

            cmd = parts[0].upper()  # "SU", "S", "SI", etc.
            status = parts[1].upper()  # "S" (stable) o "I" (inestable)

            # Si solo hay CMD STATUS sin peso (ej: "S I")
            if len(parts) == 2:
                return None

            # Formato con peso: CMD STATUS WEIGHT UNIT
            if len(parts) >= 4:
                weight_str = parts[2]
                unit = parts[3].lower()
            elif len(parts) == 3:
                # Podría ser "S 0.027 kg" sin status separado
                weight_str = parts[1]
                unit = parts[2].lower()
                status = "S"
            else:
                logger.debug(f"[SCALE] Formato inesperado: '{line}'")
                return None

            weight = float(weight_str)
            stable = (status == "S")

            # Normalizar unidad
            if unit not in ("kg", "lb", "g"):
                logger.warning(f"[SCALE] Unidad desconocida: {unit}")
                return None

            return ScaleReading(
                weight=weight,
                unit=unit,
                stable=stable,
                timestamp=time.time(),
                raw=line,
            )
        except ValueError:
            return None

    def disconnect(self):
        """Desconecta la báscula."""
        if self.socket:
            try:
                self.socket.close()
            except Exception:
                pass
        self.connected = False
        logger.info("[SCALE] Desconectado")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.disconnect()
