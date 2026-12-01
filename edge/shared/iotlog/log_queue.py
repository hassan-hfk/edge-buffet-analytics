"""Telemetry recorder hook (MCAP debug logger in the deployed system). No-op in the public version."""
def attach_to_mbo(*args, **kwargs):
    return None
