"""Compat shim: get_logger('mbo.*') + configure_logging().

Los módulos migrados al patrón nominal `logger = get_logger('mbo.x')`
necesitan que el árbol mbo.* tenga un handler real y un nivel acorde al
entorno (LOG_LEVEL). Sin esto, los Info/Debug se silencian porque el root
no tiene handler (shared.system.logging instala el suyo en el logger
nominal "buffet_inteligente", no en root).

API expuesta:
  - configure_logging(): idempotente. main.py la llama al arrancar.
  - get_logger(name): wrapper alrededor de logging.getLogger.
"""
import logging as _logging
import os as _os

# Importar shared.system.logging dispara el setup de su handler.
from shared.system import logging as _shared_logging  # noqa: F401


_CONFIGURED = False


def configure_logging() -> _logging.Logger:
    """Configura el logger raíz 'mbo' una sola vez. Reutiliza el handler de
    shared.system.logging para que el formato sea el mismo (timestamp +
    nivel) y aplica LOG_LEVEL del entorno (default INFO).

    Idempotente: invocaciones sucesivas no duplican handlers ni cambian
    el nivel si ya estaba configurado.
    """
    global _CONFIGURED
    mbo = _logging.getLogger("mbo")
    if _CONFIGURED:
        return mbo

    source = _logging.getLogger("buffet_inteligente")
    for h in source.handlers:
        if h not in mbo.handlers:
            mbo.addHandler(h)

    level_name = _os.getenv("LOG_LEVEL", "INFO").upper()
    mbo.setLevel(getattr(_logging, level_name, _logging.INFO))
    mbo.propagate = False

    _CONFIGURED = True
    return mbo


# Auto-configurar al importar para que los módulos que sólo usan
# get_logger() (sin llamar configure_logging) también funcionen.
configure_logging()


def get_logger(name: str) -> _logging.Logger:
    """Devuelve un Logger nominal heredado de 'mbo'."""
    return _logging.getLogger(name)
