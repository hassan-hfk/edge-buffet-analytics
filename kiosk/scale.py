"""Lector de la bascula JSJ del kiosco (RS-232 serie).

Protocolo (ver memoria jsj-scale-serial-protocol): 9600 8N1, trama de 16 bytes
en continuo:  SOH STX <estado> <signo> <peso 6c> <unidad 2c> <XOR> ETX EOT (+NUL)
  estado: 'S' estable · 'F' sobrecarga · otro inestable
  XOR de los 10 bytes de payload valida la trama (el fabricante no lo hace; nosotros si)
Tara / puesta a cero: enviar  "<TK>" + TAB(0x09).

Equivale al PassoutScaleWorker (SIRU/TCP) pero para nuestra bascula serie: mismo
rol (stream de peso + auto-tara), distinto medio.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable, Optional

import serial

STX, ETX = 0x02, 0x03
_TARE_CMD = b"<TK>\t"

# Ventana de la mediana movil. El hilo serie refresca `weight_g` en continuo, asi
# que las lecturas ya estan ahi: quien quiera un peso estable NO tiene que dormir
# muestreando (ticket #691: `_refine_weight()` gastaba 640 ms en 8 x sleep(0.08)
# releyendo el mismo valor en memoria).
WEIGHT_WINDOW_S = 1.0
WEIGHT_SAMPLES_MAX = 64


class JSJScale(threading.Thread):
    def __init__(self, port: str = "/dev/ttyS1", baud: int = 9600,
                 on_weight: Optional[Callable[[float, bool, bool], None]] = None):
        super().__init__(daemon=True, name=f"JSJScale-{port}")
        self.port, self.baud = port, baud
        self.on_weight = on_weight            # (grams, stable, overload)
        self.weight_g: Optional[float] = None
        self.stable = False
        self.overload = False
        self.updated = 0.0
        self.frames_ok = 0
        self.frames_bad = 0
        self.error: Optional[str] = None
        self._running = True
        self._sp: Optional[serial.Serial] = None
        self._lock = threading.Lock()
        # ultimas lecturas (ts, gramos) para la mediana movil
        self._samples: deque = deque(maxlen=WEIGHT_SAMPLES_MAX)

    @property
    def online(self) -> bool:
        return self.updated > 0 and (time.time() - self.updated) < 2.0

    def tare(self) -> None:
        """Tara / puesta a cero (llamado por el gating en peso negativo/residuo)."""
        try:
            if self._sp and self._sp.is_open:
                self._sp.write(_TARE_CMD)
        except Exception as exc:
            self.error = str(exc)

    def _parse(self, payload: bytes, chk: int) -> bool:
        x = 0
        for b in payload:
            x ^= b
        if x != chk:
            return False
        try:
            txt = payload.decode("ascii")
        except UnicodeDecodeError:
            return False
        try:
            value = float(txt[2:8])
        except ValueError:
            return False
        st = txt[0].upper()
        self.stable = st == "S"
        self.overload = st == "F"
        kg = -value if txt[1] == "-" else value
        self.weight_g = kg * 1000.0
        self.updated = time.time()
        with self._lock:
            self._samples.append((self.updated, self.weight_g))
        return True

    def median(self, window_s: float = WEIGHT_WINDOW_S) -> Optional[float]:
        """Mediana de las lecturas de la ultima ventana (peso estabilizado, ya).

        Equivale a lo que hacia `_refine_weight()` muestreando, pero sin esperar:
        las muestras las pone el hilo serie segun llegan de la bascula. Si en la
        ventana no cabe nada (bascula recien arrancada o desconectada), cae a la
        ultima lectura conocida.
        """
        now = time.time()
        with self._lock:
            vals = [g for ts, g in self._samples if now - ts <= window_s]
            if not vals and self._samples:
                vals = [self._samples[-1][1]]
        if not vals:
            return self.weight_g
        vals.sort()
        return vals[len(vals) // 2]

    def run(self):
        buf = bytearray()
        while self._running:
            try:
                self._sp = serial.Serial(self.port, self.baud, timeout=1)
                self.error = None
                while self._running:
                    chunk = self._sp.read(64) or b""
                    if not chunk:
                        continue
                    buf.extend(chunk)
                    del buf[:-256]
                    i = 0
                    while i < len(buf) - 12:
                        if buf[i] != STX:
                            i += 1
                            continue
                        if buf[i + 12] != ETX:
                            i += 1
                            continue
                        if self._parse(bytes(buf[i + 1:i + 11]), buf[i + 11]):
                            self.frames_ok += 1
                            if self.on_weight:
                                try:
                                    self.on_weight(self.weight_g, self.stable, self.overload)
                                except Exception:
                                    pass
                        else:
                            self.frames_bad += 1
                        i += 13
                    del buf[:i]
            except Exception as exc:
                self.error = str(exc)
                time.sleep(2)

    def stop(self):
        self._running = False
