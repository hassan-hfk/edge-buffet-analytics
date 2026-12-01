#!/usr/bin/env python3
"""
Passout Scale Driver - Driver KCP específico para mesa de pase.
Comunicación TCP con báscula para detectar cambios de peso.

Protocolo KCP:
  - Comando: "SIR\r\n" para iniciar streaming
  - Respuesta: Bloque de 5 líneas con líneas terminadas en \r\n:
      No. =     N
      N:    S S    WEIGHT unit
      T:           TARA unit
      G:           BRUTO unit
      TOTAL =      WEIGHT unit

  Extrae peso de líneas "N:" o "TOTAL =" (últimas 2 partes: weight unit)
"""
import socket
import time
from dataclasses import dataclass
from typing import Optional

from shared.logging_config import get_logger
logger = get_logger("mbo.hardware")


@dataclass
class PassoutScaleReading:
    """Lectura de peso para passout."""
    weight: float       # peso en la unidad original (KG o LB)
    unit: str          # "KG" o "LB"
    timestamp: float   # time.time()
    raw: str           # línea raw "2.350 KG"


class PassoutScaleDriver:
    """Driver TCP para báscula en mesa de pase (passout)."""

    def __init__(self, host: str, port: int = 23, timeout: float = 5.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.socket = None
        self.connected = False
        self.buffer = ""

    def connect(self) -> bool:
        """Conecta a la báscula del passout."""
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.settimeout(self.timeout)
            logger.debug(f"[PASSOUT-SCALE] Conectando a {self.host}:{self.port}...")
            self.socket.connect((self.host, self.port))
            self.connected = True
            logger.info(f"[PASSOUT-SCALE] Conectado")
            return True
        except Exception as e:
            logger.error(f"[PASSOUT-SCALE] Error conectando: {e}")
            self.connected = False
            return False

    def start_streaming(self) -> bool:
        """Inicia streaming con comando SIR."""
        if not self.connected:
            return False
        try:
            logger.debug("[PASSOUT-SCALE] Iniciando streaming (SIR)...")
            self.socket.sendall(b"SIR\r\n")
            return True
        except Exception as e:
            logger.error(f"[PASSOUT-SCALE] Error en SIR: {e}")
            return False

    def read_one(self) -> Optional[PassoutScaleReading]:
        """Lee una lectura de la báscula. Retorna None si error."""
        if not self.connected:
            return None

        try:
            # Leer hasta conseguir línea completa "\r\n"
            while "\r\n" not in self.buffer:
                chunk = self.socket.recv(1024)
                if not chunk:
                    logger.warning("[PASSOUT-SCALE] Conexión cerrada")
                    self.connected = False
                    return None
                self.buffer += chunk.decode("ascii", errors="ignore")

            # REALTIME: Discard old lines, keep only the most recent
            # If multiple complete lines accumulated, skip to the latest
            lines = self.buffer.split("\r\n")
            if len(lines) > 2:
                # Keep only last complete line + any partial residue
                self.buffer = lines[-2] + "\r\n" + lines[-1]

            # Extraer línea
            line, self.buffer = self.buffer.split("\r\n", 1)
            line = line.strip()

            if not line:
                return None

            return self._parse_line(line)

        except socket.timeout:
            # Timeout es normal, no es error
            return None
        except Exception as e:
            logger.error(f"[PASSOUT-SCALE] Error leyendo: {e}")
            self.connected = False
            return None

    def _parse_line(self, line: str) -> Optional[PassoutScaleReading]:
        """Parsea línea KCP o simple 'WEIGHT UNIT'."""
        try:
            line = line.strip()

            # Filtrar líneas que no sean de peso
            if line.startswith(("No.", "T:", "G:")) or not line:
                return None

            # Formato KCP: "N:    S S    0.594 kb" o "TOTAL =      0.594 kg"
            if ":" in line:
                # Línea con peso (N: o TOTAL =)
                if line.startswith(("N:", "TOTAL")):
                    parts = line.split()
                    # Extrae última y penúltima parte: [weight, unit]
                    if len(parts) >= 2:
                        weight_str = parts[-2]
                        unit = parts[-1].upper()
                        weight = float(weight_str)

                        if unit not in ("KG", "LB"):
                            return None

                        return PassoutScaleReading(
                            weight=weight,
                            unit=unit,
                            timestamp=time.time(),
                            raw=line,
                        )
                return None

            # Formato simple: "2.350 KG"
            parts = line.split()
            if len(parts) != 2:
                return None

            weight_str, unit = parts
            weight = float(weight_str)
            unit = unit.upper()

            if unit not in ("KG", "LB"):
                return None

            return PassoutScaleReading(
                weight=weight,
                unit=unit,
                timestamp=time.time(),
                raw=line,
            )
        except (ValueError, IndexError) as e:
            # Silenciosamente ignorar líneas malformadas (noise del protocolo KCP)
            return None

    def disconnect(self):
        """Desconecta la báscula."""
        if self.socket:
            try:
                self.socket.close()
            except Exception:
                pass
        self.connected = False
        logger.info("[PASSOUT-SCALE] Desconectado")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.disconnect()
