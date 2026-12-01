"""
Detector de anomalías en detecciones - detecta cruce entre cámaras.

Cuando detecta que las bounding boxes no corresponden a la cámara,
guarda un snapshot del estado a disco para análisis posterior.
"""
import os
import json
import time
import threading
import numpy as np
from collections import deque
from dataclasses import dataclass, asdict
from typing import Dict, Optional, List, Tuple

from shared.logging_config import get_logger
from shared.timeutils import local_stamp
logger = get_logger("mbo.runtime")


@dataclass
class DetectionSignature:
    """Firma de detecciones típicas de una cámara."""
    cam_name: str
    # Rango de coordenadas X (min, max) - normalizado a 0-1
    x_range: Tuple[float, float] = (0.0, 1.0)
    # Rango de coordenadas Y (min, max) - normalizado a 0-1
    y_range: Tuple[float, float] = (0.0, 1.0)
    # Centroide promedio de detecciones
    avg_centroid: Tuple[float, float] = (0.5, 0.5)
    # Número de samples usados para calcular
    sample_count: int = 0
    # Último frame procesado
    last_frame: int = 0


class CrossCameraAnomalyDetector:
    """
    Detecta cuando detecciones de una cámara aparecen incorrectamente en otra.

    Mantiene una firma de las posiciones típicas de cada cámara y detecta
    cuando las detecciones actuales no corresponden a esa firma.
    """

    # Directorio para guardar snapshots de anomalías
    SNAPSHOT_DIR = "/tmp/cv_anomaly_snapshots"

    # Umbral: si el centroide está fuera de este ratio del rango esperado, es anomalía
    CENTROID_DEVIATION_THRESHOLD = 0.5

    # Mínimo de samples para confiar en la firma
    MIN_SAMPLES_FOR_DETECTION = 100

    # Máximo de anomalías a guardar por cámara
    MAX_SNAPSHOTS_PER_CAM = 10

    def __init__(self):
        self._signatures: Dict[str, DetectionSignature] = {}
        self._anomaly_count: Dict[str, int] = {}
        self._last_anomaly_frame: Dict[str, int] = {}
        self._lock = threading.Lock()

        # Crear directorio para snapshots
        os.makedirs(self.SNAPSHOT_DIR, exist_ok=True)

        logger.info(f"[AnomalyDetector] Initialized. Snapshots dir: {self.SNAPSHOT_DIR}")

    def update_signature(
        self,
        cam_name: str,
        detections_xyxy: np.ndarray,
        frame_shape: Tuple[int, int],
        frame_idx: int
    ):
        """
        Actualiza la firma de detecciones típicas de una cámara.

        Args:
            cam_name: Nombre de la cámara
            detections_xyxy: Array de detecciones [N, 4] en formato xyxy
            frame_shape: (height, width) del frame
            frame_idx: Índice del frame actual
        """
        if len(detections_xyxy) == 0:
            return

        h, w = frame_shape

        # Normalizar coordenadas a 0-1
        norm_boxes = detections_xyxy.copy()
        norm_boxes[:, [0, 2]] /= w
        norm_boxes[:, [1, 3]] /= h

        # Calcular centroide promedio de todas las detecciones
        centroids_x = (norm_boxes[:, 0] + norm_boxes[:, 2]) / 2
        centroids_y = (norm_boxes[:, 1] + norm_boxes[:, 3]) / 2
        avg_cx = float(np.mean(centroids_x))
        avg_cy = float(np.mean(centroids_y))

        x_min, x_max = float(np.min(norm_boxes[:, 0])), float(np.max(norm_boxes[:, 2]))
        y_min, y_max = float(np.min(norm_boxes[:, 1])), float(np.max(norm_boxes[:, 3]))

        with self._lock:
            if cam_name not in self._signatures:
                self._signatures[cam_name] = DetectionSignature(
                    cam_name=cam_name,
                    x_range=(x_min, x_max),
                    y_range=(y_min, y_max),
                    avg_centroid=(avg_cx, avg_cy),
                    sample_count=1,
                    last_frame=frame_idx
                )
            else:
                sig = self._signatures[cam_name]
                # EMA para actualizar la firma gradualmente
                alpha = 0.01  # Muy lento para mantener estabilidad

                # Expandir rangos (nunca contraer)
                new_x_min = min(sig.x_range[0], x_min)
                new_x_max = max(sig.x_range[1], x_max)
                new_y_min = min(sig.y_range[0], y_min)
                new_y_max = max(sig.y_range[1], y_max)

                # EMA para centroide
                new_cx = alpha * avg_cx + (1 - alpha) * sig.avg_centroid[0]
                new_cy = alpha * avg_cy + (1 - alpha) * sig.avg_centroid[1]

                self._signatures[cam_name] = DetectionSignature(
                    cam_name=cam_name,
                    x_range=(new_x_min, new_x_max),
                    y_range=(new_y_min, new_y_max),
                    avg_centroid=(new_cx, new_cy),
                    sample_count=sig.sample_count + 1,
                    last_frame=frame_idx
                )

    def check_for_anomaly(
        self,
        cam_name: str,
        detections_xyxy: np.ndarray,
        frame_shape: Tuple[int, int],
        frame_idx: int,
        frame_yolo: Optional[np.ndarray] = None,
        extra_state: Optional[dict] = None
    ) -> bool:
        """
        Verifica si las detecciones actuales son anómalas (posiblemente de otra cámara).

        Args:
            cam_name: Nombre de la cámara
            detections_xyxy: Array de detecciones [N, 4]
            frame_shape: (height, width)
            frame_idx: Índice del frame
            frame_yolo: Frame YOLO para guardar en snapshot (opcional)
            extra_state: Estado adicional para guardar (opcional)

        Returns:
            True si se detectó anomalía
        """
        if len(detections_xyxy) == 0:
            return False

        with self._lock:
            sig = self._signatures.get(cam_name)

            # No tenemos suficientes samples para detectar
            if sig is None or sig.sample_count < self.MIN_SAMPLES_FOR_DETECTION:
                return False

            h, w = frame_shape

            # Normalizar detecciones
            norm_boxes = detections_xyxy.copy()
            norm_boxes[:, [0, 2]] /= w
            norm_boxes[:, [1, 3]] /= h

            # Calcular centroide actual
            centroids_x = (norm_boxes[:, 0] + norm_boxes[:, 2]) / 2
            centroids_y = (norm_boxes[:, 1] + norm_boxes[:, 3]) / 2
            curr_cx = float(np.mean(centroids_x))
            curr_cy = float(np.mean(centroids_y))

            # Verificar si el centroide está dentro del rango esperado
            x_range_size = sig.x_range[1] - sig.x_range[0]
            y_range_size = sig.y_range[1] - sig.y_range[0]

            # Calcular desviación del centroide esperado
            cx_dev = abs(curr_cx - sig.avg_centroid[0])
            cy_dev = abs(curr_cy - sig.avg_centroid[1])

            # Normalizar desviación por el tamaño del rango
            x_dev_ratio = cx_dev / max(x_range_size, 0.1)
            y_dev_ratio = cy_dev / max(y_range_size, 0.1)

            is_anomaly = (x_dev_ratio > self.CENTROID_DEVIATION_THRESHOLD or
                          y_dev_ratio > self.CENTROID_DEVIATION_THRESHOLD)

            if is_anomaly:
                # Evitar spam de anomalías consecutivas
                last_anomaly = self._last_anomaly_frame.get(cam_name, -1000)
                if frame_idx - last_anomaly < 50:  # Cooldown de 50 frames
                    return True  # Es anomalía pero no guardar snapshot

                self._last_anomaly_frame[cam_name] = frame_idx
                self._anomaly_count[cam_name] = self._anomaly_count.get(cam_name, 0) + 1

                logger.warning(
                    f"[ANOMALY_DETECTED][{cam_name}] frame={frame_idx} "
                    f"centroid=({curr_cx:.3f},{curr_cy:.3f}) "
                    f"expected=({sig.avg_centroid[0]:.3f},{sig.avg_centroid[1]:.3f}) "
                    f"deviation=(x:{x_dev_ratio:.2f}, y:{y_dev_ratio:.2f})"
                )

                # Guardar snapshot
                self._save_anomaly_snapshot(
                    cam_name=cam_name,
                    frame_idx=frame_idx,
                    detections_xyxy=detections_xyxy,
                    frame_shape=frame_shape,
                    signature=sig,
                    current_centroid=(curr_cx, curr_cy),
                    deviation=(x_dev_ratio, y_dev_ratio),
                    frame_yolo=frame_yolo,
                    extra_state=extra_state
                )

                return True

        return False

    def _save_anomaly_snapshot(
        self,
        cam_name: str,
        frame_idx: int,
        detections_xyxy: np.ndarray,
        frame_shape: Tuple[int, int],
        signature: DetectionSignature,
        current_centroid: Tuple[float, float],
        deviation: Tuple[float, float],
        frame_yolo: Optional[np.ndarray] = None,
        extra_state: Optional[dict] = None
    ):
        """Guarda un snapshot de la anomalía para análisis posterior."""
        timestamp = local_stamp("%Y%m%d_%H%M%S")
        filename = f"anomaly_{cam_name}_{timestamp}_frame{frame_idx}"

        # Limpiar snapshots antiguos si hay demasiados
        self._cleanup_old_snapshots(cam_name)

        # Guardar metadata JSON
        metadata = {
            "timestamp": timestamp,
            "cam_name": cam_name,
            "frame_idx": frame_idx,
            "frame_shape": list(frame_shape),
            "detections_xyxy": detections_xyxy.tolist(),
            "n_detections": len(detections_xyxy),
            "signature": {
                "x_range": signature.x_range,
                "y_range": signature.y_range,
                "avg_centroid": signature.avg_centroid,
                "sample_count": signature.sample_count,
            },
            "current_centroid": current_centroid,
            "deviation": deviation,
            "anomaly_count_total": self._anomaly_count.get(cam_name, 0),
        }

        if extra_state:
            metadata["extra_state"] = extra_state

        json_path = os.path.join(self.SNAPSHOT_DIR, f"{filename}.json")
        with open(json_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        # Guardar frame como imagen si está disponible
        if frame_yolo is not None:
            try:
                import cv2
                img_path = os.path.join(self.SNAPSHOT_DIR, f"{filename}.jpg")
                # Dibujar detecciones en la imagen
                annotated = frame_yolo.copy()
                for box in detections_xyxy.astype(int):
                    cv2.rectangle(annotated, (box[0], box[1]), (box[2], box[3]), (0, 0, 255), 2)
                cv2.putText(
                    annotated,
                    f"ANOMALY {cam_name} frame={frame_idx}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )
                cv2.imwrite(img_path, annotated)
                logger.debug(f"[AnomalyDetector] Snapshot saved: {img_path}")
            except Exception as e:
                logger.warning(f"[AnomalyDetector] Failed to save image: {e}")

        logger.info(f"[AnomalyDetector] Snapshot saved: {json_path}")

    def _cleanup_old_snapshots(self, cam_name: str):
        """Elimina snapshots antiguos si hay demasiados."""
        try:
            prefix = f"anomaly_{cam_name}_"
            files = sorted([
                f for f in os.listdir(self.SNAPSHOT_DIR)
                if f.startswith(prefix) and f.endswith('.json')
            ])

            while len(files) > self.MAX_SNAPSHOTS_PER_CAM:
                old_file = files.pop(0)
                os.remove(os.path.join(self.SNAPSHOT_DIR, old_file))
                # También eliminar imagen asociada si existe
                img_file = old_file.replace('.json', '.jpg')
                img_path = os.path.join(self.SNAPSHOT_DIR, img_file)
                if os.path.exists(img_path):
                    os.remove(img_path)
        except Exception as e:
            logger.warning(f"[AnomalyDetector] Cleanup error: {e}")

    def get_all_signatures(self) -> Dict[str, dict]:
        """Retorna todas las firmas para debugging."""
        with self._lock:
            return {
                name: asdict(sig) for name, sig in self._signatures.items()
            }

    def get_stats(self) -> dict:
        """Retorna estadísticas del detector."""
        with self._lock:
            return {
                "cameras_tracked": len(self._signatures),
                "anomaly_counts": dict(self._anomaly_count),
                "signatures": {
                    name: {"sample_count": sig.sample_count, "avg_centroid": sig.avg_centroid}
                    for name, sig in self._signatures.items()
                }
            }


# Singleton global
_detector: Optional[CrossCameraAnomalyDetector] = None
_detector_lock = threading.Lock()


def get_anomaly_detector() -> CrossCameraAnomalyDetector:
    """Obtiene el detector de anomalías singleton."""
    global _detector
    if _detector is None:
        with _detector_lock:
            if _detector is None:
                _detector = CrossCameraAnomalyDetector()
    return _detector
