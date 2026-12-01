"""RTSP re-streaming helper (MediaMTX in the deployed system): only the path sanitiser is needed here."""
import re
def sanitize_path_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(name)).strip("_") or "cam"
