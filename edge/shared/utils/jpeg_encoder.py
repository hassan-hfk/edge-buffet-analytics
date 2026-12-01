"""Codificacion JPEG por hardware en Jetson (NVJPEG / motor IEP), con respaldo a CPU.

El bucle de inferencia publica frames a Foxglove codificandolos con `cv2.imencode`,
que es CPU pura: con 20 camaras son ~300 JPEG/s robados al proceso principal, y ese
era el techo real de fps por camara (la GPU iba al 20 % y YOLO a 5 ms por imagen).

El Thor trae motor de JPEG por hardware — `nvidia-smi -q` publica su contador y
estaba al 0 % — expuesto en GStreamer como `nvjpegenc`. Aqui se usa ese, y si por
lo que sea no esta disponible se cae a OpenCV sin que el llamante se entere: en un
dispositivo de produccion es preferible perder la aceleracion que perder el servicio.

La eleccion se decide una vez por proceso y se loguea, para que en el arranque se
vea cual de los dos caminos quedo activo.
"""
from __future__ import annotations

import threading
from typing import Optional

import cv2
import numpy as np

from shared.logging_config import get_logger

logger = get_logger("mbo.runtime")

_LOCK = threading.Lock()
_BACKEND: Optional[str] = None      # None = sin decidir, "nvjpeg" o "cpu"
_PIPELINES: dict = {}               # (w, h, calidad) -> elementos de la tuberia


def _try_init_gst() -> bool:
    """True si GStreamer y nvjpegenc estan disponibles en este proceso."""
    try:
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        if not Gst.is_initialized():
            Gst.init(None)
        if Gst.ElementFactory.find("nvjpegenc") is None:
            logger.info("[JPEG] nvjpegenc no disponible; se codificara en CPU")
            return False
        return True
    except Exception as exc:  # noqa: BLE001
        logger.info(f"[JPEG] GStreamer no utilizable ({str(exc)[:80]}); se codificara en CPU")
        return False


def _build_pipeline(w: int, h: int, quality: int):
    """appsrc -> nvvidconv -> nvjpegenc -> appsink, una por resolucion y calidad."""
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    desc = (
        f"appsrc name=src is-live=true block=true format=time "
        f"caps=video/x-raw,format=BGR,width={w},height={h},framerate=0/1 "
        f"! videoconvert ! nvvidconv ! nvjpegenc quality={quality} "
        f"! appsink name=sink sync=false max-buffers=1 drop=true emit-signals=false"
    )
    pipe = Gst.parse_launch(desc)
    src = pipe.get_by_name("src")
    sink = pipe.get_by_name("sink")
    pipe.set_state(Gst.State.PLAYING)
    return pipe, src, sink


def encode_jpeg(frame: np.ndarray, quality: int = 70) -> Optional[bytes]:
    """JPEG del frame BGR. Usa el motor de hardware si lo hay; si no, OpenCV.

    Nunca lanza: ante cualquier fallo del camino acelerado se degrada a CPU de
    forma permanente para no reintentar en cada frame.
    """
    global _BACKEND

    if _BACKEND is None:
        with _LOCK:
            if _BACKEND is None:
                _BACKEND = "nvjpeg" if _try_init_gst() else "cpu"
                logger.info(f"[JPEG] codificacion por '{_BACKEND}'")

    if _BACKEND == "nvjpeg":
        try:
            return _encode_nvjpeg(frame, quality)
        except Exception as exc:  # noqa: BLE001
            with _LOCK:
                _BACKEND = "cpu"
            logger.warning(
                f"[JPEG] fallo el encoder por hardware ({str(exc)[:80]}); "
                f"se pasa a CPU durante el resto de la ejecucion"
            )

    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else None


def _encode_nvjpeg(frame: np.ndarray, quality: int) -> Optional[bytes]:
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    h, w = frame.shape[:2]
    clave = (w, h, quality)
    with _LOCK:
        elems = _PIPELINES.get(clave)
        if elems is None:
            elems = _build_pipeline(w, h, quality)
            _PIPELINES[clave] = elems
    _pipe, src, sink = elems

    datos = np.ascontiguousarray(frame).tobytes()
    buf = Gst.Buffer.new_allocate(None, len(datos), None)
    buf.fill(0, datos)
    if src.emit("push-buffer", buf) != Gst.FlowReturn.OK:
        raise RuntimeError("push-buffer rechazado")

    muestra = sink.emit("try-pull-sample", Gst.SECOND)
    if muestra is None:
        raise RuntimeError("sin muestra del encoder")
    salida = muestra.get_buffer()
    ok, info = salida.map(Gst.MapFlags.READ)
    if not ok:
        raise RuntimeError("no se pudo mapear la salida")
    try:
        return bytes(info.data)
    finally:
        salida.unmap(info)


def backend_actual() -> Optional[str]:
    """'nvjpeg' | 'cpu' | None (aun sin decidir). Para diagnostico."""
    return _BACKEND
