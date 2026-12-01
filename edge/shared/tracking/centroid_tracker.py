"""
CentroidTracker — tracker por asociación de DISTANCIA (centroide), no IoU.

Motivación (medido en el Thor leyendo la fuente de supervision 0.26.1):
ByteTrack asocia por IoU y solo devuelve tracks `is_activated`, lo que exige que
la MISMA caja se matchee por solape en ≥2 frames consecutivos. A 5-8 FPS una
persona andando NO solapa su bbox entre frames (IoU≈0) → el track nunca se activa
→ caja gris aunque la detección tenga conf 0.91, y los ids saltan sin parar.

La asociación por distancia SÍ enlaza cajas que no se solapan: empareja cada
detección con el track más cercano dentro de un radio, con predicción por
velocidad. Así el id es estable a través del cruce de zonas → el conteo funciona.

Drop-in para el uso actual en people_counter:
    tracker = CentroidTracker(frame_width=576, frame_height=320)
    tracked = tracker.update_with_detections(detections)   # sv.Detections in/out
    # tracked.xyxy, tracked.tracker_id  (solo tracks confirmados)

Portable: numpy puro + supervision, sin GPU → corre en el Mac del developer igual
que en el Jetson. No comparte contador de ids global (a diferencia de sv.ByteTrack).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import supervision as sv


@dataclass
class _Track:
    id: int
    centroid: np.ndarray   # (2,) EMA-suavizado [cx, cy]
    velocity: np.ndarray   # (2,) desplazamiento EMA por frame (para predecir)
    bbox: np.ndarray       # (4,) EMA-suavizado [x1,y1,x2,y2]
    hits: int = 1          # nº de frames en que se ha matcheado
    disappeared: int = 0   # nº de frames consecutivos sin match


class CentroidTracker:
    def __init__(
        self,
        frame_width: int = 576,
        frame_height: int = 320,
        max_distance_ratio: float = 0.2,   # radio de asociación = ratio × diagonal del frame
        max_disappeared: int = 20,         # frames sin verse antes de borrar el track
        min_hits: int = 1,                 # frames matcheados para confirmar (dar id)
        smoothing_alpha: float = 0.5,      # EMA de centroide y bbox
        velocity_alpha: float = 0.6,       # EMA de la velocidad (predicción)
    ):
        self._diag = float(np.hypot(frame_width, frame_height))
        self.max_distance = max_distance_ratio * self._diag
        self.max_disappeared = max_disappeared
        self.min_hits = min_hits
        self.a = smoothing_alpha
        self.va = velocity_alpha

        self._tracks: Dict[int, _Track] = {}
        self._next_id = 1

    @staticmethod
    def _centroids(xyxy: np.ndarray) -> np.ndarray:
        return np.column_stack((
            (xyxy[:, 0] + xyxy[:, 2]) * 0.5,
            (xyxy[:, 1] + xyxy[:, 3]) * 0.5,
        ))

    def update_with_detections(self, detections: sv.Detections) -> sv.Detections:
        xyxy = np.asarray(detections.xyxy, dtype=np.float32).reshape(-1, 4)
        n = len(xyxy)
        det_cent = self._centroids(xyxy) if n else np.empty((0, 2), dtype=np.float32)

        track_ids: List[int] = list(self._tracks.keys())
        # Predicción: posición actual + velocidad (movimiento constante).
        if track_ids:
            preds = np.array(
                [self._tracks[t].centroid + self._tracks[t].velocity for t in track_ids],
                dtype=np.float32,
            )
        else:
            preds = np.empty((0, 2), dtype=np.float32)

        assigned_trk: set = set()
        assigned_det: set = set()

        # --- Asociación greedy por distancia (pares más cercanos primero) ---
        if len(track_ids) and n:
            dist = np.linalg.norm(preds[:, None, :] - det_cent[None, :, :], axis=2)  # (T, N)
            pairs = sorted(
                ((dist[i, j], i, j) for i in range(len(track_ids)) for j in range(n)),
                key=lambda p: p[0],
            )
            for d, i, j in pairs:
                if d > self.max_distance:
                    break  # el resto son aún más lejanos
                if i in assigned_trk or j in assigned_det:
                    continue
                assigned_trk.add(i)
                assigned_det.add(j)
                self._update_track(track_ids[i], xyxy[j], det_cent[j])

        # --- Tracks no matcheados: envejecen y avanzan por inercia (predicción) ---
        for i, tid in enumerate(track_ids):
            if i not in assigned_trk:
                tr = self._tracks[tid]
                tr.disappeared += 1
                tr.centroid = tr.centroid + tr.velocity  # sigue moviéndose donde iba

        # Borrar tracks muertos
        for tid in [t for t, tr in self._tracks.items() if tr.disappeared > self.max_disappeared]:
            del self._tracks[tid]

        # --- Detecciones no matcheadas: nuevos tracks ---
        for j in range(n):
            if j not in assigned_det:
                self._register(xyxy[j], det_cent[j])

        # --- Salida: tracks confirmados y vistos ESTE frame ---
        out_xyxy: List[np.ndarray] = []
        out_ids: List[int] = []
        for tid, tr in self._tracks.items():
            if tr.hits >= self.min_hits and tr.disappeared == 0:
                out_xyxy.append(tr.bbox)
                out_ids.append(tid)

        if not out_ids:
            return sv.Detections.empty()
        return sv.Detections(
            xyxy=np.array(out_xyxy, dtype=np.float32),
            tracker_id=np.array(out_ids, dtype=int),
        )

    def _register(self, bbox: np.ndarray, cent: np.ndarray) -> None:
        self._tracks[self._next_id] = _Track(
            id=self._next_id,
            centroid=cent.astype(np.float32).copy(),
            velocity=np.zeros(2, dtype=np.float32),
            bbox=bbox.astype(np.float32).copy(),
            hits=1,
            disappeared=0,
        )
        self._next_id += 1

    def _update_track(self, tid: int, bbox: np.ndarray, cent: np.ndarray) -> None:
        tr = self._tracks[tid]
        new_vel = cent - tr.centroid                       # desplazamiento observado
        tr.velocity = self.va * new_vel + (1 - self.va) * tr.velocity
        tr.centroid = self.a * cent + (1 - self.a) * tr.centroid
        tr.bbox = self.a * bbox.astype(np.float32) + (1 - self.a) * tr.bbox
        tr.hits += 1
        tr.disappeared = 0
