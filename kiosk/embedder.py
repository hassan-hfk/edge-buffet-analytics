"""Embeddings DINOv3 (ViT-S/16) en OpenVINO -> vector CLS 384 L2-normalizado.
Mismo modelo/semantica que src/shared/embedding en el Jetson, pero en OpenVINO
(especifico del kiosco). Entrada 224x224 con normalizacion ImageNet.
"""
from __future__ import annotations

import threading
from typing import List, Optional

import cv2
import numpy as np
import openvino as ov

_MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
_STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)


class Embedder:
    """One compiled model, and **one inference at a time** (ticket #26).

    `CompiledModel.__call__` lazily creates a SINGLE `InferRequest` and reuses it on
    every call (openvino 2026.3.1, `_ov_api.py:468-475`). It is not reentrant: when
    two threads call at once, the second one finds the first one's request in flight
    and OpenVINO raises `RuntimeError: Infer Request is busy`. That happens for real
    on the kiosk -- the speculative embedding runs on its own thread while the
    capture thread may embed inline -- and on 16/10/2026 it cost a whole capture on
    the kitchen kiosk: the tray ended as a red screen, with no outbox row and
    nothing to retry.

    The lock lives **here and not in the daemon** because here it cannot be
    bypassed: three call sites reach `embed()` from three different threads, and a
    fourth one added tomorrow inherits the mutual exclusion for free.

    The alternative was one `InferRequest` per thread (`create_infer_request()`).
    Rejected: the model is compiled with `PERFORMANCE_HINT: LATENCY`, which asks for
    a single request in flight, and every extra request costs its own activation
    memory on a Celeron. Serialising costs nothing on the path that matters -- on the
    happy path (219 of the 229 captures of 16/10) only one embedding is running and
    the lock is taken uncontended.
    """

    def __init__(self, model: str, device: str = "GPU", cache: str = ""):
        core = ov.Core()
        if cache:
            core.set_property({"CACHE_DIR": cache})
        cfg = {"PERFORMANCE_HINT": "LATENCY"}
        if device != "CPU":
            cfg["INFERENCE_PRECISION_HINT"] = "f16"
        self.compiled = core.compile_model(core.read_model(model), device, cfg)
        self.out = self.compiled.output(0)
        self.dim = int(self.compiled.output(0).shape[1])
        # Guards the inference, NOT the preprocessing: the resize and the
        # normalisation are numpy/OpenCV over local data and may overlap freely.
        self._infer_lock = threading.Lock()

    def embed(self, bgr: np.ndarray) -> List[float]:
        img = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_LINEAR)
        x = img[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        x = ((x - _MEAN) / _STD)[None]
        with self._infer_lock:
            v = self.compiled([x])[self.out][0]
        return [round(float(f), 6) for f in v]
