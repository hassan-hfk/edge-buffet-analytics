"""
Per-dish debug logging system.

Creates separate log files for each dish (by camera and dish_id) when LOG_LEVEL=DEBUG.
This allows detailed diagnosis of tracking/identification issues for specific dishes.

Structure:
  logs/debug/
  ├── cam101/
  │   ├── MINI_NAPOLITANA_CHOCOLATE_106.log
  │   └── UNKNOWN.log
  └── cam102/
      └── ...
"""

import logging as _logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

from shared.logging_config import get_logger
from shared.system.env import env

logger = get_logger("mbo.runtime")

class _DishFormatter(_logging.Formatter):
    """Custom formatter for dish logs with millisecond precision."""

    def format(self, record):
        dt_raw = self.formatTime(record, datefmt="%Y-%m-%d %H:%M:%S")
        ms = int(record.created * 1000) % 1000
        dt = f"[{dt_raw}.{ms:03d}]"
        msg = super().format(record)
        return f"{dt} {msg}"

def _sanitize_filename(name: str) -> str:
    """Sanitize dish name for use as filename."""
    # Replace spaces and special chars with underscore
    sanitized = re.sub(r'[^\w\-]', '_', name)
    # Remove consecutive underscores
    sanitized = re.sub(r'_+', '_', sanitized)
    # Trim underscores from ends
    sanitized = sanitized.strip('_')
    # Limit length
    return sanitized[:50] if sanitized else "UNNAMED"

class DishLogger:
    """
    Logger dedicado para tracking detallado de platos individuales.
    Solo activo cuando LOG_LEVEL=DEBUG.

    Cada plato conocido tiene su propio archivo de log.
    Platos desconocidos van a UNKNOWN.log por cámara.

    Al iniciar, elimina todos los logs anteriores para tener solo logs del run actual.
    """

    def __init__(self, base_dir: str = "logs/debug"):
        self.base_dir = Path(base_dir)
        self._loggers: Dict[str, _logging.Logger] = {}  # key: "cam/filename" -> logger
        self._initialized = False
        if self._check_enabled():
            self._clear_old_logs()
            self._initialized = True

    def _clear_old_logs(self) -> None:
        """Clear all previous log files on startup."""
        import shutil
        if self.base_dir.exists():
            try:
                shutil.rmtree(self.base_dir)
                logger.info(f"[DishLogger] Cleared previous logs from {self.base_dir}")
            except Exception as e:
                logger.warning(f"[DishLogger] Warning: Could not clear old logs: {e}")

    def _check_enabled(self) -> bool:
        """Check if debug logging is enabled."""
        return env.LOG_LEVEL.upper() == "DEBUG"

    @property
    def enabled(self) -> bool:
        return self._check_enabled()

    def _get_logger(
        self,
        cam_code: str,
        dish_id: Optional[int],
        dish_name: Optional[str],
        known_dish: bool
    ) -> Optional[_logging.Logger]:
        """
        Get or create logger for a specific dish.

        Args:
            cam_code: Camera identifier (e.g., "cam101")
            dish_id: Dish ID (integer or None)
            dish_name: Dish name (string or None)
            known_dish: True if dish was identified by backend

        Returns:
            Logger instance or None if disabled
        """
        if not self.enabled:
            return None

        # Determine filename
        if known_dish and dish_name and dish_id:
            filename = f"{_sanitize_filename(dish_name)}_{dish_id}.log"
        else:
            filename = "UNKNOWN.log"

        key = f"{cam_code}/{filename}"

        if key not in self._loggers:
            # Create directory if needed
            cam_dir = self.base_dir / cam_code
            cam_dir.mkdir(parents=True, exist_ok=True)

            # Create logger
            logger_name = f"dish_logger.{cam_code}.{filename}"
            logger = _logging.getLogger(logger_name)
            logger.setLevel(_logging.DEBUG)
            logger.handlers.clear()
            logger.propagate = False

            # Create file handler
            file_path = cam_dir / filename
            handler = _logging.FileHandler(file_path, mode='a', encoding='utf-8')
            handler.setFormatter(_DishFormatter("%(message)s"))
            logger.addHandler(handler)

            self._loggers[key] = logger

        return self._loggers[key]

    def _format_bbox(self, bbox) -> str:
        """Format bbox for logging."""
        if bbox is None:
            return "None"
        try:
            return f"[{int(bbox[0])},{int(bbox[1])},{int(bbox[2])},{int(bbox[3])}]"
        except (TypeError, IndexError):
            return str(bbox)

    # -------------------------------------------------------------------------
    # Logging methods
    # -------------------------------------------------------------------------

    def log_created(
        self,
        cam_code: str,
        dish_id: Optional[int],
        dish_name: Optional[str],
        known_dish: bool,
        anchor_id: int,
        tracker_exposed_uuid: str,
        bbox,
        confidence: float,
        frame: int,
        pending_id: Optional[int] = None,
    ):
        """Log when a new anchor is created."""
        logger = self._get_logger(cam_code, dish_id, dish_name, known_dish)
        if not logger:
            return

        pending_info = f", pending_id={pending_id}" if pending_id else ""
        logger.info(
            f"[CREATED] anchor_id={anchor_id}, tracker_exposed_uuid={tracker_exposed_uuid[:8]}..., "
            f"bbox={self._format_bbox(bbox)}, conf={confidence:.2f}, frame={frame}{pending_info}"
        )

    def log_identified(
        self,
        cam_code: str,
        dish_id: int,
        dish_name: str,
        known_dish: bool,
        method: str,
        similarity: Optional[float],
        tracker_exposed_uuid: str,
        anchor_id: int,
    ):
        """Log when a dish is identified (Qdrant/OpenAI/backend)."""
        logger = self._get_logger(cam_code, dish_id, dish_name, known_dish)
        if not logger:
            return

        sim_str = f", similarity={similarity:.3f}" if similarity else ""
        logger.info(
            f"[IDENTIFIED] dish_id={dish_id}, dish_name={dish_name}, "
            f"known_dish={known_dish}, method={method}{sim_str}, "
            f"tracker_exposed_uuid={tracker_exposed_uuid[:8]}..., anchor_id={anchor_id}"
        )

    def log_dormant(
        self,
        cam_code: str,
        dish_id: Optional[int],
        dish_name: Optional[str],
        known_dish: bool,
        anchor_id: int,
        tracker_exposed_uuid: str,
        last_frame: int,
        bbox,
        home_bbox,
        moved_before: bool,
        total_visible_frames: int,
    ):
        """Log when an anchor transitions to DORMANT."""
        logger = self._get_logger(cam_code, dish_id, dish_name, known_dish)
        if not logger:
            return

        logger.info(
            f"[DORMANT] anchor_id={anchor_id}, tracker_exposed_uuid={tracker_exposed_uuid[:8]}..., "
            f"last_seen_frame={last_frame}, bbox={self._format_bbox(bbox)}, "
            f"home_bbox={self._format_bbox(home_bbox)}, moved_before={moved_before}, "
            f"total_visible_frames={total_visible_frames}"
        )

    def log_reactivation_attempt(
        self,
        cam_code: str,
        dish_id: Optional[int],
        dish_name: Optional[str],
        known_dish: bool,
        anchor_id: int,
        tracker_exposed_uuid: str,
        det_bbox,
        spatial_score: float,
        embedding_similarity: Optional[float],
        combined_score: Optional[float],
        threshold: float,
        result: str,  # "MATCHED" | "REJECTED"
        reason: str,
    ):
        """Log each reactivation attempt (successful or failed)."""
        logger = self._get_logger(cam_code, dish_id, dish_name, known_dish)
        if not logger:
            return

        sim_str = f"{embedding_similarity:.3f}" if embedding_similarity is not None else "N/A"
        combined_str = f"{combined_score:.3f}" if combined_score is not None else "N/A"

        logger.info(
            f"[REACTIVATION_ATTEMPT] anchor_id={anchor_id}, tracker_exposed_uuid={tracker_exposed_uuid[:8]}..., "
            f"det_bbox={self._format_bbox(det_bbox)}, spatial={spatial_score:.3f}, "
            f"similarity={sim_str}, combined={combined_str}, threshold={threshold:.3f}, "
            f"result={result}, reason={reason}"
        )

    def log_reactivated(
        self,
        cam_code: str,
        dish_id: Optional[int],
        dish_name: Optional[str],
        known_dish: bool,
        anchor_id: int,
        tracker_exposed_uuid: str,
        frames_missing: int,
        embedding_similarity: Optional[float],
        same_tray: bool,
    ):
        """Log when a DORMANT anchor is successfully reactivated."""
        logger = self._get_logger(cam_code, dish_id, dish_name, known_dish)
        if not logger:
            return

        sim_str = f"{embedding_similarity:.3f}" if embedding_similarity is not None else "N/A"
        logger.info(
            f"[REACTIVATED] anchor_id={anchor_id}, tracker_exposed_uuid={tracker_exposed_uuid[:8]}..., "
            f"frames_missing={frames_missing}, similarity={sim_str}, same_tray={same_tray}"
        )

    def log_replacement(
        self,
        cam_code: str,
        dish_id: Optional[int],
        dish_name: Optional[str],
        known_dish: bool,
        old_tracker_exposed_uuid: Optional[str],
        new_tracker_exposed_uuid: str,
        frames_missing: int,
        similarity: Optional[float],
        reason: str,
    ):
        """Log when a tray replacement is detected."""
        logger = self._get_logger(cam_code, dish_id, dish_name, known_dish)
        if not logger:
            return

        old_uuid = f"{old_tracker_exposed_uuid[:8]}..." if old_tracker_exposed_uuid else "None"
        sim_str = f"{similarity:.3f}" if similarity is not None else "N/A"

        logger.info(
            f"[REPLACEMENT] old_tracker_exposed_uuid={old_uuid}, new_tracker_exposed_uuid={new_tracker_exposed_uuid[:8]}..., "
            f"frames_missing={frames_missing}, similarity={sim_str}, reason={reason}"
        )

    def log_pending_attempt(
        self,
        cam_code: str,
        pending_id: int,
        retry_count: int,
        hits: int,
        dormant_candidates: List[Dict[str, Any]],
        best_match: Optional[int],  # anchor_id or None
        result: str,  # "MATCHED" | "RETRY_SCHEDULED" | "CREATE_NEW_ANCHOR"
    ):
        """
        Log pending system's attempt to match against DORMANT anchors.

        Args:
            dormant_candidates: List of dicts with {anchor_id, spatial, sim, combined}
        """
        # For pending attempts, we log to UNKNOWN since we don't know dish yet
        logger = self._get_logger(cam_code, None, None, False)
        if not logger:
            return

        lines = [
            f"[PENDING_MATCH_ATTEMPT] pending_id={pending_id}, retry={retry_count}, "
            f"hits={hits}, dormant_checked={len(dormant_candidates)}"
        ]

        for candidate in dormant_candidates[:5]:  # Limit to top 5
            anchor_id = candidate.get('anchor_id', '?')
            spatial = candidate.get('spatial', 0)
            sim = candidate.get('sim')
            combined = candidate.get('combined')

            sim_str = f"{sim:.3f}" if sim is not None else "N/A"
            combined_str = f"{combined:.3f}" if combined is not None else "N/A"

            lines.append(
                f"  - anchor_id={anchor_id}: spatial={spatial:.3f}, sim={sim_str}, combined={combined_str}"
            )

        lines.append(f"  best_match={best_match}, result={result}")

        logger.info("\n".join(lines))

    def log_refresh(
        self,
        cam_code: str,
        dish_id: int,
        dish_name: str,
        known_dish: bool,
        anchor_id: int,
        tracker_exposed_uuid: str,
        frames_since_last: int,
        dish_changed: bool,
        old_dish_id: Optional[int] = None,
    ):
        """Log periodic refresh event."""
        logger = self._get_logger(cam_code, dish_id, dish_name, known_dish)
        if not logger:
            return

        change_info = ""
        if dish_changed:
            change_info = f", dish_changed=True, old_dish_id={old_dish_id}"

        logger.info(
            f"[REFRESH] anchor_id={anchor_id}, tracker_exposed_uuid={tracker_exposed_uuid[:8]}..., "
            f"frames_since_last={frames_since_last}{change_info}"
        )

    def log_event_sent(
        self,
        cam_code: str,
        dish_id: Optional[int],
        dish_name: Optional[str],
        known_dish: bool,
        event_type: str,
        tracker_exposed_uuid: str,
        idempotency_key: str,
    ):
        """Log when an event is sent to the backend."""
        logger = self._get_logger(cam_code, dish_id, dish_name, known_dish)
        if not logger:
            return

        logger.info(
            f"[EVENT_SENT] event_type={event_type}, tracker_exposed_uuid={tracker_exposed_uuid[:8]}..., "
            f"idempotency_key={idempotency_key[:16]}..."
        )

# Singleton instance
dish_logger = DishLogger()
