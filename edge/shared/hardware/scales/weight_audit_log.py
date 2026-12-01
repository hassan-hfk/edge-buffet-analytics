"""Append-only audit log of every scale weight change and PRINT event.

Purpose: prueba fehaciente — independiente del flujo backend — de qué pesos
reporta cada báscula y cuándo llegan los PRINTs. Los logs normales del
contenedor solo registran ruido <=0g (auto-tare debug) y desaparecen al
relanzar; esto persiste en disco bind-mounted del host.

Ruta default: /workspace/recordings/scale_audit/{scale_id}_{YYYY-MM-DD}.txt
(override con SCALE_AUDIT_DIR).

Formato CSV: timestamp_iso,event,scale_id,weight_kg,stability,source,raw

Horas (ticket #687): el fichero rota en la **medianoche espanola** y cada fila
lleva un ISO *con offset* (`2026-09-18T14:57:15.789+02:00`), no un naive que el
consumidor tenga que adivinar. Antes ambos salian de `datetime.now()` sin zona,
que dentro del contenedor era UTC: un evento de las 00:30 CEST se archivaba en
el fichero del dia anterior.
"""
import os
import threading
from pathlib import Path
from typing import Optional

from shared.timeutils import local_date_str, local_iso

_DEFAULT_DIR = os.environ.get(
    "SCALE_AUDIT_DIR", "/workspace/recordings/scale_audit"
)
# Solo escribir SAMPLE si el peso cambia >= este delta respecto al último
# loggeado (filtra ruido sub-gramo del ADC sin perder transiciones reales).
_SAMPLE_DELTA_KG = float(os.environ.get("SCALE_AUDIT_SAMPLE_DELTA_KG", "0.001"))

_locks: dict[str, threading.Lock] = {}
_last_weight: dict[str, float] = {}
_global_lock = threading.Lock()


def _lock_for(scale_id: str) -> threading.Lock:
    with _global_lock:
        if scale_id not in _locks:
            _locks[scale_id] = threading.Lock()
        return _locks[scale_id]


def _file_for(scale_id: str) -> Path:
    today = local_date_str()
    p = Path(_DEFAULT_DIR) / f"{scale_id}_{today}.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _escape(s: str) -> str:
    return s.replace(",", ";").replace("\n", "\\n").replace("\r", "\\r")


def _write(scale_id: str, line: str) -> None:
    try:
        path = _file_for(scale_id)
        with _lock_for(scale_id):
            with open(path, "a") as f:
                f.write(line + "\n")
    except Exception:
        pass


def log_sample(
    scale_id: str,
    weight_kg: float,
    stability: str,
    source: str = "siru",
) -> None:
    """Log a streaming sample iff weight delta vs last logged >= threshold."""
    last = _last_weight.get(scale_id)
    if last is not None and abs(weight_kg - last) < _SAMPLE_DELTA_KG:
        return
    _last_weight[scale_id] = weight_kg
    ts = local_iso()
    _write(
        scale_id,
        f"{ts},SAMPLE,{scale_id},{weight_kg:.4f},{stability},{source},",
    )


def log_print(
    scale_id: str,
    weight_kg: float,
    unit: str,
    stable: bool,
    raw_block: Optional[str] = None,
) -> None:
    """Log a PRINT event (always — incluye estable/inestable, válido/inválido)."""
    ts = local_iso()
    stability = "S S" if stable else "S I"
    raw = _escape(raw_block or "")
    _write(
        scale_id,
        f"{ts},PRINT,{scale_id},{weight_kg:.4f},{stability},{unit},{raw}",
    )


def log_raw_line(scale_id: str, line: str, tag: str = "UNKNOWN") -> None:
    """Log a raw socket line not matching any known pattern (for post-mortem)."""
    ts = local_iso()
    _write(
        scale_id,
        f"{ts},{tag},{scale_id},,,raw,{_escape(line)}",
    )


def log_stream_event(
    scale_id: str,
    weight_kg: float,
    unit: str,
    duration_s: float,
    n_samples: int,
    plateau_n: int,
    plateau_std_kg: float,
    plateau_source: str,
) -> None:
    """Log evento sintético emitido por el stream event gate.

    Formato coherente con log_print (peso ya en kg + unit original) para poder
    diff-ar STREAM_EVENT vs PRINT en el mismo CSV.
    """
    ts = local_iso()
    detail = (
        f"dur={duration_s:.2f}s;n={n_samples};plateau_n={plateau_n};"
        f"plateau_std={plateau_std_kg:.3f}kg;src={plateau_source}"
    )
    _write(
        scale_id,
        f"{ts},STREAM_EVENT,{scale_id},{weight_kg:.4f},S S,{unit},{detail}",
    )
