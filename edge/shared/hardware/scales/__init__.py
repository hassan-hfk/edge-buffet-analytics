"""
Hardware scale drivers and workers.

Provides TCP-based communication with IP scales:
- WasteScaleWorker: Waste scale reader with auto-tare (KCP block protocol)
- KCPScaleDriver: Low-level TCP driver for SIRU streaming (passout)
- ScaleFactory: Automatic selection based on scale type

Usage:
    from shared.hardware.scales import ScaleFactory, WasteScaleWorker

    # Using factory (recommended)
    scale = ScaleFactory.create({"scale_host": "192.168.1.100", "scale_id": "scale-01"})

    # Direct instantiation
    scale = WasteScaleWorker(host="192.168.1.100", scale_id="scale-01")
    scale.connect()
    scale.listen(lambda weight_kg, waste_type: print(f"Weight: {weight_kg} kg"))
"""
from shared.hardware.scales.waste_scale_worker import WasteScaleWorker
from shared.hardware.scales.scale_factory import ScaleFactory

__all__ = ["WasteScaleWorker", "ScaleFactory"]
