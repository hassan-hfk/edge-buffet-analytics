"""Event sink for the edge use cases.

In the deployed system this worker posts each event to the platform backend (with an outbox for offline
periods). This public version keeps the same Event / EventType / EventsSenderWorker interface but writes
events as JSON lines to EVENTS_JSONL (default: events.jsonl), with the same 5-second de-duplication.
"""
import json
import os
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, Optional

from shared.logging_config import get_logger
from shared.system.threading.worker_thread import WorkerThread

logger = get_logger("edge.events")


class EventType(Enum):
    TOUCH = "touch"
    BOTTLE_POUR = "bottle_pour"
    VISITOR_IN = "visitor_in"
    VISITOR_OUT = "visitor_out"
    SHOWCOOKING_PLATE_OUT = "showcooking_plate_out"
    TRAY_REPLACEMENT = "tray_replacement"
    EXPOSED = "exposed"
    KITCHEN_OUT = "kitchen_out"
    KITCHEN_IN = "kitchen_in"


@dataclass
class Event:
    event_type: EventType
    position_id: Any                      # camera code
    tray_id: Optional[int] = None
    dish_id: Optional[Any] = None
    tracker_exposed_uuid: Optional[str] = None
    extra_data: Dict[str, Any] = field(default_factory=dict)


class EventsSenderWorker(WorkerThread):
    def __init__(self, input_queue, output_queue=None, waiting_time_if_empty=5, iot_logger=None):
        if output_queue is not None:
            raise ValueError("Output queue should be None for EventsSenderWorker")
        super().__init__(input_queue=input_queue, output_queue=output_queue, waiting_time_if_empty=waiting_time_if_empty)
        self._path = os.getenv("EVENTS_JSONL", "events.jsonl")
        self._recent: Dict[str, float] = {}
        self._dedup_s = 5.0

    def process(self, item):
        if item is None:
            return None
        key = f"{item.event_type.value}:{item.position_id}:{item.tray_id}:{item.dish_id}"
        now = time.time()
        if now - self._recent.get(key, 0.0) < self._dedup_s:
            return None
        self._recent[key] = now
        rec = asdict(item); rec["event_type"] = item.event_type.value; rec["ts"] = now
        with open(self._path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        logger.info(f"[event] {rec['event_type']} cam={item.position_id} tray={item.tray_id} dish={item.dish_id}")
        return None
