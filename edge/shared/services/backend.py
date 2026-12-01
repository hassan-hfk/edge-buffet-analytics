"""Backend adapter (public stub).

The deployed edge posts events to the platform's REST API with an idempotency key and an offline outbox.
This stub keeps the call signatures used by the use cases and appends every call to EVENTS_JSONL
(default: events.jsonl), so the pipeline runs stand-alone."""
import hashlib, json, os, time, uuid


def _generate_idempotency_key(*parts) -> str:
    raw = ":".join(str(p) for p in parts) if parts else uuid.uuid4().hex
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def _sink(kind: str, **payload):
    with open(os.getenv("EVENTS_JSONL", "events.jsonl"), "a") as f:
        f.write(json.dumps({"kind": kind, "ts": time.time(), **payload}, default=str) + "\n")
    return {"ok": True}


def register_exposed_event(*args, **kwargs):           return _sink("exposed", args=args, **kwargs)
def register_consumption_event(*args, **kwargs):       return _sink("consumption", args=args, **kwargs)
def register_person_count(*args, **kwargs):            return _sink("person_count", args=args, **kwargs)
def register_showcooking_event(*args, **kwargs):       return _sink("showcooking", args=args, **kwargs)
def register_bottle_pour_event(*args, **kwargs):       return _sink("bottle_pour", args=args, **kwargs)
def register_tray_replacement_event(*args, **kwargs):  return _sink("tray_replacement", args=args, **kwargs)
def register_passout_meal_event(*args, **kwargs):      return _sink("passout_meal", args=args, **kwargs)
def register_weight_event(*args, **kwargs):            return _sink("weight", args=args, **kwargs)
