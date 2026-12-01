"""
Preprocesado del frame antes de YOLO. Letterbox (gray padding 114) a la resolución
de inferencia, igual que el training del modelo. Reemplaza el stretch directo que
deformaba el aspect ratio y bajaba la confianza del modelo.
"""
from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

# Color que usa Ultralytics LetterBox por defecto y con el que se entrenó el modelo.
_GRAY_PAD = (114, 114, 114)


def letterbox_params(src_w: int, src_h: int, dst_w: int, dst_h: int) -> Tuple[float, int, int]:
    """Devuelve (scale, padx, pady) para encajar (src_w, src_h) dentro de (dst_w, dst_h)
    preservando aspect ratio. padx/pady son los píxeles de padding *por lado*.
    """
    scale = min(dst_w / src_w, dst_h / src_h)
    new_w = int(round(src_w * scale))
    new_h = int(round(src_h * scale))
    padx = (dst_w - new_w) // 2
    pady = (dst_h - new_h) // 2
    return scale, padx, pady


def letterbox_gray(img: np.ndarray, dst_w: int = 576, dst_h: int = 320) -> np.ndarray:
    """Resize aspect-correct + padding gris (114,114,114). Match exacto con la
    preprocesadora de Ultralytics y con el preprocess usado durante el training.
    """
    h, w = img.shape[:2]
    if w == dst_w and h == dst_h:
        return img
    scale, padx, pady = letterbox_params(w, h, dst_w, dst_h)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((dst_h, dst_w, 3), _GRAY_PAD, dtype=np.uint8)
    canvas[pady:pady + new_h, padx:padx + new_w] = resized
    return canvas


def unproject_letterbox(
    xyxy_yolo: Tuple[float, float, float, float],
    src_w: int,
    src_h: int,
    dst_w: int = 576,
    dst_h: int = 320,
) -> Tuple[int, int, int, int]:
    """Inversa de `letterbox_gray`: bbox en coords del frame YOLO (dst_w × dst_h
    con padding gris) → bbox en coords del frame original (src_w × src_h).

    El stretch ingenuo `x * src_w / dst_w` deforma cuando el aspect ratio del
    original no coincide con dst (1.8:1 para 576×320), arrastrando el offset
    del padding hacia dentro de la imagen y produciendo crops sesgados.
    """
    scale, padx, pady = letterbox_params(src_w, src_h, dst_w, dst_h)
    if scale <= 0:
        return (0, 0, src_w, src_h)
    x1, y1, x2, y2 = xyxy_yolo
    x1f = max(0, min(src_w, int(round((x1 - padx) / scale))))
    y1f = max(0, min(src_h, int(round((y1 - pady) / scale))))
    x2f = max(0, min(src_w, int(round((x2 - padx) / scale))))
    y2f = max(0, min(src_h, int(round((y2 - pady) / scale))))
    return x1f, y1f, x2f, y2f
