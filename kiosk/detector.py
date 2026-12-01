"""Deteccion YOLO (OpenVINO iGPU) + identidad ByteTrack.

La inferencia es OpenVINO (especifica del kiosco, como TensorRT en Jetson o MPS
en apple-silicon). El tracking usa supervision.ByteTrack con los MISMOS parametros
que el passout (track_activation_threshold=0.25, minimum_matching_threshold=0.4).
"""
from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np
import openvino as ov
import supervision as sv

COCO = ("person bicycle car motorcycle airplane bus train truck boat traffic_light "
        "fire_hydrant stop_sign parking_meter bench bird cat dog horse sheep cow "
        "elephant bear zebra giraffe backpack umbrella handbag tie suitcase frisbee "
        "skis snowboard sports_ball kite baseball_bat baseball_glove skateboard "
        "surfboard tennis_racket bottle wine_glass cup fork knife spoon bowl banana "
        "apple sandwich orange broccoli carrot hot_dog pizza donut cake chair couch "
        "potted_plant bed dining_table toilet tv laptop mouse remote keyboard "
        "cell_phone microwave oven toaster sink refrigerator book clock vase "
        "scissors teddy_bear hair_drier toothbrush").split()
# Clases del modelo custom (yolo26n reentrenado). OJO: el dataset de entrenamiento
# metio una clase espuria "0" en el indice 0, corriendo el resto (bottle=1..worker=9).
# Mantener este orden alineado con m.names del .pt; si se re-entrena limpio (9 clases),
# volver a la lista sin "0". La captura depende de que "tray" caiga en su indice real.
CUSTOM = ["0", "bottle", "dish", "dispenser", "guest", "item", "tong", "touch", "tray", "worker"]


class Track:
    __slots__ = ("id", "cls", "name", "box", "conf")

    def __init__(self, tid: int, cls: int, name: str, box, conf: float):
        self.id, self.cls, self.name, self.box, self.conf = tid, cls, name, box, conf


class Detector:
    def __init__(self, model: str, device: str, cache: str, classes: str = "coco",
                 conf_th: float = 0.35, iou_th: float = 0.45, frame_rate: int = 6):
        core = ov.Core()
        if cache:
            core.set_property({"CACHE_DIR": cache})
        cfg = {"PERFORMANCE_HINT": "LATENCY"}
        if device != "CPU":
            cfg["INFERENCE_PRECISION_HINT"] = "f16"
        self.compiled = core.compile_model(core.read_model(model), device, cfg)
        self.out = self.compiled.output(0)
        self.imgsz = self.compiled.input(0).shape[2]
        self.names = COCO if classes == "coco" else CUSTOM
        self.conf_th, self.iou_th = conf_th, iou_th
        # ByteTrack — mismos parametros que el passout use_case
        # frame_rate DEBE reflejar el FPS real del pipeline: si no, el filtro de
        # Kalman de ByteTrack predice el movimiento con el reloj equivocado y
        # pierde la identidad cada pocos frames (churn de track_id). El modelo
        # real corre ~5 FPS, no 15. lost_track_buffer generoso para no soltar
        # el track del objeto quieto entre frames lentos.
        self.tracker = sv.ByteTrack(
            track_activation_threshold=0.25,
            minimum_matching_threshold=0.4,
            lost_track_buffer=max(30, frame_rate * 3),
            frame_rate=frame_rate,
        )

    def reset_tracker(self) -> None:
        """Reiniciar identidades (al cerrar una sesion de escaneo)."""
        self.tracker.reset()

    def _infer_raw(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        r = min(self.imgsz / h, self.imgsz / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, np.uint8)
        dy, dx = (self.imgsz - nh) // 2, (self.imgsz - nw) // 2
        canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(frame, (nw, nh))
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        pred = self.compiled([blob])[self.out][0].T
        scores = pred[:, 4:]
        cls = scores.argmax(1)
        conf = scores[np.arange(len(scores)), cls]
        keep = conf > self.conf_th
        if not keep.any():
            return np.empty((0, 4)), np.empty((0,)), np.empty((0,), int)
        pred, cls, conf = pred[keep], cls[keep], conf[keep]
        cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        # xyxy en coords del frame original (deshaciendo letterbox)
        x1 = (cx - bw / 2 - dx) / r
        y1 = (cy - bh / 2 - dy) / r
        x2 = (cx + bw / 2 - dx) / r
        y2 = (cy + bh / 2 - dy) / r
        xyxy = np.stack([x1, y1, x2, y2], 1)
        idx = cv2.dnn.NMSBoxes(
            np.stack([x1, y1, x2 - x1, y2 - y1], 1).tolist(), conf.tolist(), self.conf_th, self.iou_th)
        if len(idx) == 0:
            return np.empty((0, 4)), np.empty((0,)), np.empty((0,), int)
        idx = np.array(idx).flatten()
        return xyxy[idx], conf[idx], cls[idx].astype(int)

    def detect(self, frame: np.ndarray, norm_w: int, norm_h: int) -> List[Track]:
        """Devuelve tracks con box NORMALIZADO 0..1 (para el frontend)."""
        xyxy, conf, cls = self._infer_raw(frame)
        if len(xyxy) == 0:
            self.tracker.update_with_detections(sv.Detections.empty())
            return []
        dets = sv.Detections(xyxy=xyxy.astype(np.float32), confidence=conf.astype(np.float32),
                             class_id=cls.astype(int))
        tracked = self.tracker.update_with_detections(dets)
        out: List[Track] = []
        for i in range(len(tracked)):
            x1, y1, x2, y2 = tracked.xyxy[i]
            tid = int(tracked.tracker_id[i]) if tracked.tracker_id is not None else -1
            c = int(tracked.class_id[i])
            box = [round(float(x1) / norm_w, 4), round(float(y1) / norm_h, 4),
                   round(float(x2 - x1) / norm_w, 4), round(float(y2 - y1) / norm_h, 4)]
            out.append(Track(tid, c, self.names[c] if c < len(self.names) else str(c),
                             box, round(float(tracked.confidence[i]), 3)))
        return out
