"""
Factory for creating scale readers based on scale type.

Provides a unified way to create the appropriate scale reader
for both weighing (stable weight) and passout (SIRU streaming) use cases.

Usage:
    from shared.hardware.scales import ScaleFactory

    # Create single scale
    scale = ScaleFactory.create(scale_config)
    scale.connect()
    scale.listen(callback)

    # Create all scales from config list
    scales = ScaleFactory.create_all(scales_config)
"""
from typing import Optional

from shared.logging_config import get_logger
logger = get_logger("mbo.hardware")


class ScaleFactory:
    """
    Factory for creating scale readers.

    Automatically selects the appropriate scale implementation based on type:
    - "kcp" or "weighing": WasteScaleWorker for stable weight readings
    - "kcp_siru" or "passout": KCPScaleDriver for SIRU streaming (continuous)

    Both scale types connect via TCP and implement:
    - connect() / disconnect()
    - listen(callback) or read_one()
    - is_connected()
    """

    @classmethod
    def create(
        cls,
        scale_config: dict,
        scale_type: Optional[str] = None,
    ):
        """
        Create a scale reader from configuration.

        Args:
            scale_config: Scale configuration dict.
                Required keys: scale_host, scale_id
                Optional keys: scale_port, scale_type
            scale_type: Override scale type. If None, uses scale_config["scale_type"]
                or defaults to "kcp".

        Returns:
            Scale reader instance (WasteScaleWorker or KCPScaleDriver).
        """
        # Determine scale type
        stype = scale_type or scale_config.get("scale_type", "kcp")
        stype = stype.lower()

        # Extract common config
        host = scale_config.get("scale_host")
        port = scale_config.get("scale_port", 23)
        scale_id = scale_config.get("scale_id", "scale_unknown")

        if not host:
            raise ValueError(f"Scale config missing 'scale_host': {scale_config}")

        if stype in ("kcp", "weighing"):
            # KCP multi-line block protocol for stable weight readings
            from shared.hardware.scales.waste_scale_worker import WasteScaleWorker
            logger.debug(f"[ScaleFactory] Creating WasteScaleWorker for {scale_id} ({host}:{port})")
            return WasteScaleWorker(host=host, scale_id=scale_id, port=port)

        elif stype in ("kcp_siru", "passout", "siru"):
            # KCP SIRU protocol for continuous streaming (passout)
            from shared.hardware.scales.kcp_scale_driver import KCPScaleDriver
            logger.debug(f"[ScaleFactory] Creating KCPScaleDriver (SIRU) for {scale_id} ({host}:{port})")
            return KCPScaleDriver(host=host, port=port, mode="SIRU")

        else:
            raise ValueError(f"Unknown scale type: {stype}. Supported: kcp, weighing, kcp_siru, passout")

    @classmethod
    def create_all(
        cls,
        scales_config: list[dict],
        scale_type: Optional[str] = None,
        auto_connect: bool = False,
    ) -> dict:
        """
        Create scale readers for all scales in configuration.

        Args:
            scales_config: List of scale config dicts.
            scale_type: Override scale type for all scales.
            auto_connect: If True, automatically connect() each scale.

        Returns:
            Dict mapping scale_id -> scale reader instance.
        """
        scales = {}

        for scale_cfg in scales_config:
            scale_id = scale_cfg.get("scale_id", f"scale_{len(scales)}")

            try:
                scale = cls.create(scale_cfg, scale_type=scale_type)

                if auto_connect:
                    scale.connect()

                scales[scale_id] = scale

            except Exception as e:
                logger.error(f"[ScaleFactory] Failed to create scale {scale_id}: {e}")
                continue

        logger.info(f"[ScaleFactory] Created {len(scales)} scales: {list(scales.keys())}")
        return scales
