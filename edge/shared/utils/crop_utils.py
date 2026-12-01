"""
Utility functions for cropping bounding boxes from frames.

Provides functions for generating crops with and without margin,
used for embedding generation (exact) and visual display (with margin).
"""
import numpy as np
from typing import Tuple, Optional


def crop_bbox_with_margin(
    frame_bgr: np.ndarray,
    bbox_xyxy: list,
    margin_ratio: float = 0.25,
    source_resolution: Optional[Tuple[int, int]] = (576, 320),
) -> Optional[np.ndarray]:
    """
    Extract a crop from frame with optional margin around bbox.

    Parameters
    ----------
    frame_bgr : np.ndarray
        Full resolution BGR frame.
    bbox_xyxy : list
        Bounding box [x1, y1, x2, y2] in source_resolution coordinates.
    margin_ratio : float
        Margin to add as ratio of bbox dimensions (0.25 = 25% margin).
        Use 0.0 for exact bbox (embedding crop).
    source_resolution : Tuple[int, int] or None
        (width, height) of the coordinate system for bbox_xyxy.
        Default is YOLO resolution (576, 320).
        If None, bbox_xyxy is assumed to be in full-res coordinates (no scaling).

    Returns
    -------
    np.ndarray or None
        Cropped region, or None if invalid.
    """
    if frame_bgr is None or len(bbox_xyxy) != 4:
        return None

    h_full, w_full = frame_bgr.shape[:2]

    # If source_resolution is None, bbox is already in full-res coords
    if source_resolution is None:
        scale_x = 1.0
        scale_y = 1.0
    else:
        src_w, src_h = source_resolution
        scale_x = w_full / src_w
        scale_y = h_full / src_h

    # Scale bbox to full-res
    x1 = bbox_xyxy[0] * scale_x
    y1 = bbox_xyxy[1] * scale_y
    x2 = bbox_xyxy[2] * scale_x
    y2 = bbox_xyxy[3] * scale_y

    # Calculate margin in pixels
    bbox_w = x2 - x1
    bbox_h = y2 - y1
    margin_x = bbox_w * margin_ratio
    margin_y = bbox_h * margin_ratio

    # Apply margin
    x1 = x1 - margin_x
    y1 = y1 - margin_y
    x2 = x2 + margin_x
    y2 = y2 + margin_y

    # Clamp to frame bounds
    x1 = max(0, min(w_full - 1, int(x1)))
    y1 = max(0, min(h_full - 1, int(y1)))
    x2 = max(0, min(w_full, int(x2)))
    y2 = max(0, min(h_full, int(y2)))

    # Validate dimensions
    if x2 <= x1 or y2 <= y1:
        return None

    return frame_bgr[y1:y2, x1:x2].copy()


def crop_bbox_exact(
    frame_bgr: np.ndarray,
    bbox_xyxy: list,
    source_resolution: Optional[Tuple[int, int]] = (576, 320),
) -> Optional[np.ndarray]:
    """
    Extract exact crop from frame (no margin) for embedding generation.

    This is a convenience wrapper around crop_bbox_with_margin with margin=0.
    Use this crop for DINOv3 embedding - it should match the detected object precisely.

    Parameters
    ----------
    frame_bgr : np.ndarray
        Full resolution BGR frame.
    bbox_xyxy : list
        Bounding box [x1, y1, x2, y2] in source_resolution coordinates.
    source_resolution : Tuple[int, int] or None
        (width, height) of the coordinate system for bbox_xyxy.
        If None, bbox_xyxy is assumed to be in full-res coordinates.

    Returns
    -------
    np.ndarray or None
        Cropped region, or None if invalid.
    """
    return crop_bbox_with_margin(
        frame_bgr=frame_bgr,
        bbox_xyxy=bbox_xyxy,
        margin_ratio=0.0,
        source_resolution=source_resolution
    )


def crop_bbox_for_display(
    frame_bgr: np.ndarray,
    bbox_xyxy: list,
    source_resolution: Optional[Tuple[int, int]] = (576, 320),
    margin_ratio: float = 0.25,
) -> Optional[np.ndarray]:
    """
    Extract crop with margin for visual context (image_url in backend).

    Default 25% margin provides context around the detected object,
    making it easier for users to identify what's on the tray.

    Parameters
    ----------
    frame_bgr : np.ndarray
        Full resolution BGR frame.
    bbox_xyxy : list
        Bounding box [x1, y1, x2, y2] in source_resolution coordinates.
    source_resolution : Tuple[int, int] or None
        (width, height) of the coordinate system for bbox_xyxy.
        If None, bbox_xyxy is assumed to be in full-res coordinates.
    margin_ratio : float
        Margin to add as ratio of bbox dimensions. Default 0.25 (25%).

    Returns
    -------
    np.ndarray or None
        Cropped region with margin, or None if invalid.
    """
    return crop_bbox_with_margin(
        frame_bgr=frame_bgr,
        bbox_xyxy=bbox_xyxy,
        margin_ratio=margin_ratio,
        source_resolution=source_resolution
    )
