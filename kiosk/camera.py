"""Captura de camara en hilo propio (siempre activa; el video se ve aunque no
haya inferencia). read() devuelve el frame mas reciente.

Cada frame nuevo lleva un numero de secuencia (`seq`). El consumidor lo usa para
no volver a procesar un frame que ya proceso: `cap.read()` de OpenCV devuelve el
ultimo frame haya cambiado o no, asi que sin secuencia el bucle del pipeline
re-encodea el mismo frame decenas de veces por segundo (ticket #691: 155 fps de
pipeline con una camara de 30 fps, 136 % de CPU en reposo).
"""
from __future__ import annotations

import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np


class Camera(threading.Thread):
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, backend: str = "v4l2"):
        super().__init__(daemon=True, name=f"Camera-{index}")
        api = {"v4l2": cv2.CAP_V4L2, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}.get(backend, cv2.CAP_ANY)
        self.cap = cv2.VideoCapture(index, api)
        if not self.cap.isOpened():
            raise RuntimeError(f"no se pudo abrir la camara {index} ({backend})")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._new_frame = threading.Condition(self._lock)
        self._running = True
        self.grabbed = 0
        self.seq = 0          # numero de secuencia del frame vigente (0 = ninguno)
        self.fps = 0.0        # ritmo real de la camara, medido

    def run(self):
        n, t0 = 0, time.time()
        while self._running:
            ok, fr = self.cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            with self._new_frame:
                self._frame = fr
                self.grabbed += 1
                self.seq += 1
                self._new_frame.notify_all()
            n += 1
            dt = time.time() - t0
            if dt >= 1.0:
                self.fps = n / dt
                n, t0 = 0, time.time()

    def read(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def read_new(self, since: int, timeout: float = 1.0) -> Tuple[Optional[np.ndarray], int]:
        """Espera a que llegue un frame MAS NUEVO que `since` y lo devuelve junto a
        su numero de secuencia. Devuelve (None, since) si vence el timeout.

        Bloquea en lugar de sondear: el consumidor no quema CPU esperando y nunca
        procesa dos veces el mismo frame.
        """
        with self._new_frame:
            if self.seq <= since:
                self._new_frame.wait(timeout)
            if self._frame is None or self.seq <= since:
                return None, since
            return self._frame.copy(), self.seq

    def stop(self):
        self._running = False
        with self._new_frame:
            self._new_frame.notify_all()
        time.sleep(0.05)
        self.cap.release()
