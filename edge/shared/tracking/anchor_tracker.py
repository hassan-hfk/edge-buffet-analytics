"""
AnchorTracker — Tracker para objetos cuasi-estáticos (bandejas, dispensadores, botellas).

Diseñado como drop-in replacement de sv.ByteTrack para objetos que NO se mueven:
- Sin Kalman Filter (el ancla está donde se vio por última vez, suavizada con EMA)
- Matching espacial (IoU + center_distance) + visual (cosine similarity DINOv3)
- Memoria larga: TENTATIVE → CONFIRMED → DORMANT → destrucción
- Confirmación tolerante: hits acumulados en ventana, NO consecutivos
"""

import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple
from shared.system.env import env
import numpy as np
import supervision as sv
from PIL import Image as PILImage

from shared.logging_config import get_logger
logger = get_logger("mbo.tracking")

# ---------------------------------------------------------------------------
# Anchor data structures
# ---------------------------------------------------------------------------

class AnchorState(Enum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    DORMANT = "dormant"

@dataclass
class Anchor:
    id: int
    # --- Position ---
    bbox: np.ndarray                            # EMA-smoothed [x1,y1,x2,y2] YOLO coords
    raw_bbox: np.ndarray                        # Last raw detection (for crops)
    home_bbox: np.ndarray                       # Stable reference position
    # --- Appearance ---
    embedding: Optional[np.ndarray] = None
    embedding_last_refreshed: int = 0
    # --- Lifecycle ---
    state: AnchorState = AnchorState.CONFIRMED  # Changed: no more TENTATIVE, start as CONFIRMED
    first_seen_frame: int = 0
    last_seen_frame: int = 0
    hits: int = 0
    hit_window_start: int = 0
    disappeared_frame: Optional[int] = None
    tracker_exposed_uuid: Optional[str] = None  # UUID de la bandeja física actual
    replacement_pending: bool = False  # True cuando se emitió LOW_SIMILARITY_REACTIVATION y espera re-ID
    # --- Refresh retry logic ---
    refresh_retry_count: int = 0
    refresh_next_frame: Optional[int] = None
    # --- Replacement verification retry ---
    replacement_verification_pending: bool = False
    replacement_verification_count: int = 0
    replacement_verification_next_frame: Optional[int] = None
    replacement_original_embedding: Optional[np.ndarray] = None
    replacement_old_uuid: Optional[str] = None
    # --- Movement ---
    max_drift_from_home: float = 0.0
    moved_before_dormant: bool = False
    stability_counter: int = 0
    # --- Detection ---
    confidence: float = 0.0
    # --- Canonical Shape (voting with decay) ---
    shape_bins: Dict[int, float] = field(default_factory=dict)  # aspect_ratio_bin -> weight
    size_bins: Dict[int, float] = field(default_factory=dict)   # area_bin -> weight
    canonical_width: float = 0.0
    canonical_height: float = 0.0

@dataclass
class PendingDetection:
    """
    Detección en espera de confirmación/identificación.

    Reemplaza el sistema TENTATIVE: en lugar de crear anchor inmediatamente,
    esperamos N frames de detección estable y luego intentamos match contra DORMANT.
    """
    id: int
    # --- Position ---
    bbox: np.ndarray              # EMA-smoothed bbox (YOLO coords)
    raw_bbox: np.ndarray          # Último raw detection
    home_bbox: np.ndarray         # Posición inicial (para verificar drift)
    # --- Detection info ---
    class_id: int                 # Clase YOLO
    confidence: float             # Última confianza
    # --- Lifecycle ---
    first_seen_frame: int         # Frame de primera detección
    last_seen_frame: int          # Frame de última detección
    hits: int                     # Frames detectado (acumulado)
    # --- Retry logic ---
    retry_count: int              # 0, 1, 2 (intentos de match DORMANT)
    next_attempt_frame: int       # Frame para próximo intento de embedding
    last_embedding: Optional[np.ndarray] = None  # Último embedding generado

# ---------------------------------------------------------------------------
# AnchorTracker
# ---------------------------------------------------------------------------

class AnchorTracker:
    """
    Tracker for quasi-static objects.

    Usage (drop-in for sv.ByteTrack):
        tracker = AnchorTracker(embedding_fn=extractor.embed_from_pil, ...)
        tracked = tracker.update_with_detections(detections, frame_bgr=frame)
    """

    def __init__(
        self,
        # --- Matching ---
        spatial_weight: float = 0.4,
        appearance_weight: float = 0.6,
        match_threshold: float = 0.4,
        max_distance_ratio: float = 1.5,
        track_activation_threshold: float = 0.5,
        # --- Confirmation ---
        confirmation_min_hits: int = 5,
        confirmation_window: int = 50,
        # --- Lifecycle ---
        dormant_patience: int = 18000,
        # --- Movement ---
        drift_threshold_ratio: float = 0.15,
        home_stability_frames: int = 50,
        # --- BBox smoothing ---
        bbox_smoothing_alpha: float = 0.6,
        # --- Embeddings ---
        embedding_fn: Optional[Callable] = None,
        embedding_fn_batch: Optional[Callable] = None,
        embedding_refresh_interval: int = 500,
        embedding_ema_alpha: float = 0.2,
        # --- Resolution ---
        yolo_resolution: Tuple[int, int] = (576, 320),
        # --- Canonical Shape ---
        shape_decay: float = 0.998,                    # Decay per frame (~500 frames for 63% loss)
        aspect_bin_size: float = 0.2,                  # Aspect ratio bin granularity
        area_bin_size: float = 500.0,                  # Area bin granularity (px²)
        shape_anomaly_threshold: float = 0.4,          # Max aspect ratio diff to consider valid
        # --- DORMANT zone filtering ---
        dormant_containment_threshold: float = 0.3,    # Min IoU to consider "inside"
        dormant_reactivation_similarity: float = 0.7,  # Min similarity to reactivate
        # --- Pending identification ---
        pending_retry_interval: int = 125,             # Frames between retries (~5s at 25fps)
        pending_max_retries: int = 2,                  # Max retry attempts
        pending_max_missing_frames: int = 30,          # Discard if not seen for N frames
        pending_position_threshold: float = 0.5,       # Max drift (in diagonals) to track
        # --- Refresh retry ---
        refresh_retry_interval: int = 50,              # Frames between retries (~2s at 25fps)
        refresh_max_retries: int = 3,                  # Max retry attempts before discarding
        # --- Replacement verification retry ---
        replacement_verification_interval: int = 50,   # Frames between verifications (~2s at 25fps)
        replacement_verification_max_retries: int = 3, # Max verification attempts
        # --- Camera identifier (for logging) ---
        camera_name: str = "",
        # --- Dish logger callback ---
        dish_logger_callback: Optional[Callable[[str, dict], None]] = None,
    ):
        # Matching
        self.spatial_weight = spatial_weight
        self.appearance_weight = appearance_weight
        self.match_threshold = match_threshold
        self.max_distance_ratio = max_distance_ratio
        self.track_activation_threshold = track_activation_threshold
        # Confirmation
        self.confirmation_min_hits = confirmation_min_hits
        self.confirmation_window = confirmation_window
        # Lifecycle
        self.dormant_patience = dormant_patience
        # Movement
        self.drift_threshold_ratio = drift_threshold_ratio
        self.home_stability_frames = home_stability_frames
        # Smoothing
        self.bbox_smoothing_alpha = bbox_smoothing_alpha
        # Embeddings
        self.embedding_fn = embedding_fn
        self.embedding_fn_batch = embedding_fn_batch
        self.embedding_refresh_interval = embedding_refresh_interval
        self.embedding_ema_alpha = embedding_ema_alpha
        # Resolution
        self.yolo_w, self.yolo_h = yolo_resolution
        # Canonical Shape
        self.shape_decay = shape_decay
        self.aspect_bin_size = aspect_bin_size
        self.area_bin_size = area_bin_size
        self.shape_anomaly_threshold = shape_anomaly_threshold
        # DORMANT zone filtering
        self.dormant_containment_threshold = dormant_containment_threshold
        self.dormant_reactivation_similarity = dormant_reactivation_similarity
        # Pending identification
        self.pending_retry_interval = pending_retry_interval
        self.pending_max_retries = pending_max_retries
        self.pending_max_missing_frames = pending_max_missing_frames
        self.pending_position_threshold = pending_position_threshold
        # Refresh retry
        self.refresh_retry_interval = refresh_retry_interval
        self.refresh_max_retries = refresh_max_retries
        # Replacement verification retry
        self.replacement_verification_interval = replacement_verification_interval
        self.replacement_verification_max_retries = replacement_verification_max_retries
        # Camera identifier for logging
        self.camera_name = camera_name
        # Dish logger callback: fn(event_type, data_dict)
        self._dish_logger_callback = dish_logger_callback

        # Internal state
        self._anchors: Dict[int, Anchor] = {}
        self._next_id = 1
        self._frame_counter = 0
        self._destroyed_ids: set = set()
        self._lock = threading.Lock()
        # Pending detections (replaces TENTATIVE state)
        self._pending: Dict[int, PendingDetection] = {}
        self._next_pending_id = 1

        # Threshold for "strong match" — high spatial confidence, no embedding needed
        self._strong_spatial_threshold = 0.7
        # Max gap (frames) for strong match without embedding
        self._strong_max_gap = 2

    # ------------------------------------------------------------------
    # Dish Logger Callback
    # ------------------------------------------------------------------

    def _emit_dish_event(self, event_type: str, data: dict):
        """
        Emit an event to the dish logger callback if set.

        Args:
            event_type: One of CREATED, DORMANT, REACTIVATED, PENDING_MATCH_ATTEMPT
            data: Event-specific data dict
        """
        if self._dish_logger_callback:
            try:
                self._dish_logger_callback(event_type, data)
            except Exception as e:
                logger.warning(f"[ANCHOR] Dish logger callback failed: {e}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update_with_detections(
        self,
        detections: sv.Detections,
        frame_bgr: Optional[np.ndarray] = None,
    ) -> sv.Detections:
        """
        Drop-in replacement for sv.ByteTrack.update_with_detections().

        Returns sv.Detections with tracker_id populated (only CONFIRMED anchors).
        """
        with self._lock:
            return self._update_locked(detections, frame_bgr)

    def _update_locked(
        self,
        detections: sv.Detections,
        frame_bgr: Optional[np.ndarray] = None,
    ) -> sv.Detections:
        """Core update logic, called under _lock."""
        self._frame_counter += 1
        frame = self._frame_counter

        # 0. Empty input
        if len(detections) == 0:
            self._lifecycle_unmatched(set(), frame)
            return self._empty_detections()

        # 1. Filter by confidence
        if detections.confidence is not None:
            conf_mask = detections.confidence >= self.track_activation_threshold
            detections = detections[conf_mask]
        if len(detections) == 0:
            self._lifecycle_unmatched(set(), frame)
            return self._empty_detections()

        det_bboxes = detections.xyxy  # (N, 4)
        det_confs = detections.confidence if detections.confidence is not None else np.ones(len(detections))
        det_class_ids = detections.class_id
        n_det = len(detections)

        # 1b. Update pending detections (replaces TENTATIVE system)
        # This processes detections that are waiting for N-frame confirmation
        pending_used_det_indices, pending_matched_anchor_ids = self._update_pending(
            det_bboxes, det_class_ids, det_confs, frame, frame_bgr
        )

        # 2. Spatial matching: build cost matrix
        active_anchors = [
            a for a in self._anchors.values()
            if a.state != AnchorState.DORMANT or (frame - (a.disappeared_frame or frame)) <= self.dormant_patience
        ]
        dormant_anchors = [a for a in active_anchors if a.state == AnchorState.DORMANT]
        non_dormant_anchors = [a for a in active_anchors if a.state != AnchorState.DORMANT]

        # Match non-dormant first (CONFIRMED), then dormant
        # Start with indices/IDs already used by pending system
        matched_det_indices: set = set(pending_used_det_indices)
        matched_anchor_ids: set = set(pending_matched_anchor_ids)
        strong_matches: List[Tuple[int, Anchor]] = []       # (det_idx, anchor)
        uncertain_matches: List[Tuple[int, Anchor, float]] = []  # (det_idx, anchor, spatial_score)
        unmatched_det_indices: List[int] = []

        # 2a. Match against non-dormant anchors (excluding pending-used indices)
        if non_dormant_anchors:
            spatial_matrix = self._compute_spatial_matrix(det_bboxes, non_dormant_anchors)
            det_to_anchor, anchor_to_det = self._greedy_match(spatial_matrix, non_dormant_anchors)

            for det_idx, (anch_idx, score) in det_to_anchor.items():
                if det_idx in pending_used_det_indices:
                    continue  # Already used by pending
                anchor = non_dormant_anchors[anch_idx]
                if anchor.id in pending_matched_anchor_ids:
                    continue  # Already matched by pending
                gap = frame - anchor.last_seen_frame

                if (score >= self._strong_spatial_threshold
                        and anchor.state == AnchorState.CONFIRMED
                        and gap <= self._strong_max_gap):
                    strong_matches.append((det_idx, anchor))
                    matched_det_indices.add(det_idx)
                    matched_anchor_ids.add(anchor.id)
                else:
                    uncertain_matches.append((det_idx, anchor, score))
                    matched_det_indices.add(det_idx)
                    matched_anchor_ids.add(anchor.id)

        # Remaining detections that didn't match non-dormant
        remaining_det_indices = [i for i in range(n_det) if i not in matched_det_indices]

        # 2b. Match remaining against dormant anchors (spatial only, pre-filter)
        dormant_uncertain: List[Tuple[int, Anchor, float]] = []
        if dormant_anchors and remaining_det_indices:
            remaining_bboxes = det_bboxes[remaining_det_indices]
            spatial_matrix_d = self._compute_spatial_matrix(remaining_bboxes, dormant_anchors)
            det_to_anchor_d, _ = self._greedy_match(spatial_matrix_d, dormant_anchors)

            from shared.system.env import env as _env_step2b
            dormant_max_dist = _env_step2b.DORMANT_MAX_DISTANCE_RATIO
            for local_idx, (anch_idx, score) in det_to_anchor_d.items():
                real_det_idx = remaining_det_indices[local_idx]
                anchor = dormant_anchors[anch_idx]
                if score > 0:
                    if dormant_max_dist > 0:
                        dist_ratio = self._center_distance_ratio(det_bboxes[real_det_idx], anchor.home_bbox)
                        if dist_ratio > dormant_max_dist:
                            cam_prefix = f"[{self.camera_name}] " if self.camera_name else ""
                            logger.debug(
                                f"[ANCHOR] {cam_prefix}DORMANT #{anchor.id} skipped: "
                                f"dist_ratio={dist_ratio:.2f} > dormant_max={dormant_max_dist:.2f}"
                            )
                            continue
                    dormant_uncertain.append((real_det_idx, anchor, score))
                    matched_det_indices.add(real_det_idx)
                    matched_anchor_ids.add(anchor.id)

        uncertain_matches.extend(dormant_uncertain)
        unmatched_det_indices = [i for i in range(n_det) if i not in matched_det_indices]

        # 3. Apply strong matches (no embedding needed)
        for det_idx, anchor in strong_matches:
            self._apply_match(anchor, det_bboxes[det_idx], det_confs[det_idx], frame)

        # 4. Compute embeddings (batch) for uncertain + unmatched
        needs_embedding_det_indices: List[int] = []
        # Uncertain matches
        for det_idx, _anchor, _score in uncertain_matches:
            needs_embedding_det_indices.append(det_idx)
        # Unmatched detections
        needs_embedding_det_indices.extend(unmatched_det_indices)
        # Periodic refresh for strong matches - collect anchors that need refresh
        refresh_anchors: List[Anchor] = []
        for det_idx, anchor in strong_matches:
            if frame - anchor.embedding_last_refreshed >= self.embedding_refresh_interval:
                # Check if we're in retry wait period
                if anchor.refresh_next_frame is not None and frame < anchor.refresh_next_frame:
                    continue  # Still waiting for retry
                refresh_anchors.append(anchor)

        # De-duplicate indices for batch embedding (uncertain + unmatched only)
        unique_embed_indices = sorted(set(needs_embedding_det_indices))
        embeddings_map: Dict[int, np.ndarray] = {}

        if unique_embed_indices and frame_bgr is not None and self.embedding_fn_batch is not None:
            embeddings_map = self._batch_embed(det_bboxes, unique_embed_indices, frame_bgr)

        # 4a. Apply periodic refresh embeddings (with EMA) using HOME_BBOX
        # IMPORTANT: Use home_bbox (stable position) instead of detection bbox
        # to prevent embedding drift from detection noise
        if refresh_anchors and frame_bgr is not None and self.embedding_fn_batch is not None:
            refresh_crops = []
            valid_refresh_anchors = []
            for anchor in refresh_anchors:
                crop = self._crop_from_frame(frame_bgr, anchor.home_bbox)
                if crop is not None and crop.size > 0:
                    try:
                        pil_img = PILImage.fromarray(crop[:, :, ::-1])  # BGR → RGB
                        refresh_crops.append(pil_img)
                        valid_refresh_anchors.append(anchor)
                    except Exception:
                        continue
            if refresh_crops:
                anchors_to_destroy = []  # Track anchors with corrupted embeddings
                try:
                    refresh_embeddings = self.embedding_fn_batch(refresh_crops)
                    cam_prefix = f"[{self.camera_name}] " if self.camera_name else ""
                    for anchor, emb in zip(valid_refresh_anchors, refresh_embeddings):
                        # Validate consistency with current embedding before EMA
                        if anchor.embedding is not None:
                            similarity = self._cosine_similarity(anchor.embedding, emb)
                            if similarity >= self.dormant_reactivation_similarity:
                                # Embedding consistent → apply EMA
                                anchor.embedding = self._ema_embedding(anchor.embedding, emb)
                                anchor.embedding_last_refreshed = frame
                                anchor.refresh_retry_count = 0
                                anchor.refresh_next_frame = None
                            else:
                                # Embedding inconsistent → schedule retry
                                if anchor.refresh_retry_count < self.refresh_max_retries:
                                    anchor.refresh_retry_count += 1
                                    anchor.refresh_next_frame = frame + self.refresh_retry_interval
                                    logger.debug(
                                        f"[ANCHOR] {cam_prefix}Refresh rejected for anchor #{anchor.id} "
                                        f"(sim={similarity:.3f} < {self.dormant_reactivation_similarity}), "
                                        f"retry {anchor.refresh_retry_count}/{self.refresh_max_retries}"
                                    )
                                else:
                                    # Max retries reached → anchor embedding is corrupted
                                    # Mark for destruction - a new anchor will be created when YOLO detects again
                                    logger.warning(
                                        f"[ANCHOR] {cam_prefix}Destroying anchor #{anchor.id} "
                                        f"after {self.refresh_max_retries} failed refresh attempts (corrupted embedding)"
                                    )
                                    anchors_to_destroy.append(anchor.id)
                        else:
                            # No previous embedding → just set it
                            anchor.embedding = emb
                            anchor.embedding_last_refreshed = frame
                except Exception as e:
                    logger.warning(f"[ANCHOR] Periodic refresh batch embedding failed: {e}")

                # Destroy anchors with corrupted embeddings (outside the loop for safety)
                for aid in anchors_to_destroy:
                    if aid in self._anchors:
                        del self._anchors[aid]
                        self._destroyed_ids.add(aid)

        # 4b. Process replacement verification for anchors pending verification
        self._process_replacement_verifications(frame, frame_bgr)

        # 5. Resolve uncertain matches
        # For DORMANT anchors with spatial match, re-extract embedding from anchor.home_bbox
        # to ensure consistent embeddings (detection bbox may be noisy)
        newly_unmatched: List[int] = []
        for det_idx, anchor, spatial_score in uncertain_matches:
            # Determine embedding to use
            if spatial_score > 0:
                # Spatial match (DORMANT or NON-DORMANT): crop from anchor.home_bbox
                # IMPORTANT: Always use home_bbox for consistency between embedding updates
                # and later DORMANT reactivation comparisons
                crop = self._crop_from_frame(frame_bgr, anchor.home_bbox)
                if crop is not None and crop.size > 0:
                    det_emb = self._single_embed_from_crop(crop)
                else:
                    det_emb = None
            else:
                # No spatial match: use pre-computed embedding from detection bbox
                # (for pure appearance matching against distant DORMANT anchors)
                det_emb = embeddings_map.get(det_idx)

            if det_emb is not None and anchor.embedding is not None:
                cos_sim = self._cosine_similarity(det_emb, anchor.embedding)
                combined = self.spatial_weight * spatial_score + self.appearance_weight * cos_sim
            elif det_emb is None and anchor.embedding is None:
                # Both missing embedding: rely on spatial only
                combined = spatial_score
            else:
                # One has embedding, other doesn't: spatial with penalty
                combined = spatial_score * 0.8

            # Get cos_sim for logging (may be undefined in some branches)
            cos_sim_val = cos_sim if (det_emb is not None and anchor.embedding is not None) else None

            if combined >= self.match_threshold:
                was_dormant = anchor.state == AnchorState.DORMANT
                frames_missing = frame - anchor.last_seen_frame if was_dormant else 0

                self._apply_match(anchor, det_bboxes[det_idx], det_confs[det_idx], frame)

                if was_dormant:
                    anchor.state = AnchorState.CONFIRMED
                    anchor.disappeared_frame = None
                    was_moved = anchor.moved_before_dormant
                    anchor.moved_before_dormant = False
                    cam_prefix = f"[{self.camera_name}] " if self.camera_name else ""

                    # Decide: REACTIVATED (same tray) vs REPLACEMENT (different tray)
                    # IMPORTANT: Update embedding AFTER decision to prevent contamination
                    from shared.system.env import env
                    replacement_threshold = env.REPLACEMENT_SIMILARITY_THRESHOLD
                    max_reactivation_frames = env.REPLACEMENT_MAX_REACTIVATION_FRAMES
                    long_absence = max_reactivation_frames > 0 and frames_missing > max_reactivation_frames

                    if was_moved or long_absence or (cos_sim_val is not None and cos_sim_val < replacement_threshold):
                        # Low similarity - schedule verification instead of immediate REPLACEMENT
                        # Guard: Skip if already pending verification or re-identification
                        if anchor.replacement_pending or anchor.replacement_verification_pending:
                            logger.debug(
                                f"[ANCHOR] {cam_prefix}REPLACEMENT skipped for anchor #{anchor.id} "
                                f"(already pending verification/re-identification)"
                            )
                        else:
                            import uuid as uuid_module
                            # Schedule verification instead of immediate REPLACEMENT
                            anchor.replacement_verification_pending = True
                            anchor.replacement_verification_count = 0
                            anchor.replacement_verification_next_frame = frame + self.replacement_verification_interval
                            anchor.replacement_original_embedding = anchor.embedding.copy() if anchor.embedding is not None else None
                            anchor.replacement_old_uuid = anchor.tracker_exposed_uuid
                            # Generate new UUID but DON'T emit event yet
                            anchor.tracker_exposed_uuid = str(uuid_module.uuid4())
                            # Update embedding with the new one
                            # if det_emb is not None:
                            #     anchor.embedding = det_emb.copy()
                            #     anchor.embedding_last_refreshed = frame
                            if was_moved:
                                reason = "moved_before_dormant"
                            elif long_absence:
                                reason = f"long absence ({frames_missing} > {max_reactivation_frames} frames)"
                            else:
                                reason = f"sim={cos_sim_val:.3f} < {replacement_threshold}"
                            logger.info(
                                f"[ANCHOR] {cam_prefix}Scheduling replacement verification for anchor #{anchor.id} "
                                f"({reason})"
                            )
                    else:
                        # High similarity = same physical tray (REACTIVATED)
                        # Use EMA to smooth the embedding
                        if det_emb is not None:
                            anchor.embedding = self._ema_embedding(anchor.embedding, det_emb)
                            anchor.embedding_last_refreshed = frame
                        logger.info(
                            f"[ANCHOR] {cam_prefix}Reactivated dormant anchor #{anchor.id} "
                            f"(combined={combined:.3f}, spatial={spatial_score:.3f})"
                        )
                        self._emit_dish_event("REACTIVATED", {
                            "anchor_id": anchor.id,
                            "frames_missing": frames_missing,
                            "spatial_score": spatial_score,
                            "embedding_similarity": cos_sim_val,
                            "combined_score": combined,
                            "match_type": "uncertain_match",
                            "same_tray": True,
                        })
                else:
                    # Non-dormant anchor: normal EMA update
                    if det_emb is not None:
                        anchor.embedding = self._ema_embedding(anchor.embedding, det_emb)
                        anchor.embedding_last_refreshed = frame
            else:
                # Log failed DORMANT match attempt for debugging
                if anchor.state == AnchorState.DORMANT:
                    cos_sim_str = f"{cos_sim_val:.3f}" if cos_sim_val is not None else "N/A"
                    logger.debug(
                        f"[ANCHOR] DORMANT #{anchor.id} match failed: "
                        f"combined={combined:.3f} < threshold={self.match_threshold}, "
                        f"spatial={spatial_score:.3f}, cos_sim={cos_sim_str}"
                    )
                matched_anchor_ids.discard(anchor.id)
                newly_unmatched.append(det_idx)

        unmatched_det_indices.extend(newly_unmatched)

        # 5b. For unmatched detections, try matching against ALL dormant anchors
        # THREE matching strategies:
        #   1. Combined spatial+appearance (when spatial > 0, crop from anchor.home_bbox)
        #   2. Pure appearance (when spatial=0 but high embedding similarity, use det bbox)
        #   3. Spatial-only fallback (when anchor has no embedding but spatial is very high)
        still_unmatched: List[int] = []
        from shared.system.env import env
        pure_appearance_threshold = env.ANCHOR_PURE_APPEARANCE_THRESHOLD
        spatial_only_fallback_threshold = 0.7  # Very high spatial confidence required

        replacement_threshold = env.REPLACEMENT_SIMILARITY_THRESHOLD

        for det_idx in unmatched_det_indices:
            # Pre-computed embedding from detection bbox (for pure appearance matching)
            det_emb_from_bbox = embeddings_map.get(det_idx)
            det_box = det_bboxes[det_idx]

            best_anchor = None
            best_score = self.match_threshold
            best_match_type = None
            best_emb = None  # Track embedding used for best match (for EMA update)
            best_similarity = None  # Track raw cosine similarity for REPLACEMENT decision

            for anchor in self._anchors.values():
                if anchor.state != AnchorState.DORMANT or anchor.id in matched_anchor_ids:
                    continue

                # Use home_bbox for DORMANT (stable reference position)
                spatial = self._spatial_score_single(det_box, anchor.home_bbox)

                # Restrict DORMANT reactivation to nearby detections only
                dormant_max_dist = env.DORMANT_MAX_DISTANCE_RATIO  # env imported at step 5b start
                if dormant_max_dist > 0 and spatial > 0:
                    dist_ratio = self._center_distance_ratio(det_box, anchor.home_bbox)
                    if dist_ratio > dormant_max_dist:
                        cam_prefix = f"[{self.camera_name}] " if self.camera_name else ""
                        logger.debug(
                            f"[ANCHOR] {cam_prefix}DORMANT #{anchor.id} skipped in full scan: "
                            f"dist_ratio={dist_ratio:.2f} > dormant_max={dormant_max_dist:.2f}"
                        )
                        continue

                # Strategy 3: Spatial-only fallback for anchors without embedding
                if anchor.embedding is None:
                    if spatial >= spatial_only_fallback_threshold and spatial > best_score:
                        best_score = spatial
                        best_anchor = anchor
                        best_match_type = "spatial_only_fallback"
                        best_emb = None
                        best_similarity = None
                    continue

                if spatial > 0:
                    # Strategy 1: Combined matching - crop from anchor.home_bbox
                    # This ensures consistent embeddings regardless of detection noise
                    crop = self._crop_from_frame(frame_bgr, anchor.home_bbox)
                    if crop is None or crop.size == 0:
                        continue
                    det_emb = self._single_embed_from_crop(crop)
                    if det_emb is None:
                        continue

                    cos_sim = self._cosine_similarity(det_emb, anchor.embedding)
                    combined = self.spatial_weight * spatial + self.appearance_weight * cos_sim
                    if combined > best_score:
                        best_score = combined
                        best_anchor = anchor
                        best_match_type = "combined"
                        best_emb = det_emb
                        best_similarity = cos_sim
                else:
                    # Strategy 2: Pure appearance matching for distant anchors
                    # Use pre-computed embedding from detection bbox
                    if det_emb_from_bbox is None:
                        continue
                    cos_sim = self._cosine_similarity(det_emb_from_bbox, anchor.embedding)
                    if cos_sim >= pure_appearance_threshold and cos_sim > best_score:
                        best_score = cos_sim
                        best_anchor = anchor
                        best_match_type = "appearance_only"
                        best_emb = det_emb_from_bbox
                        best_similarity = cos_sim

            if best_anchor is not None:
                frames_missing = frame - best_anchor.last_seen_frame

                self._apply_match(best_anchor, det_box, det_confs[det_idx], frame)
                best_anchor.state = AnchorState.CONFIRMED
                best_anchor.disappeared_frame = None
                was_moved = best_anchor.moved_before_dormant
                best_anchor.moved_before_dormant = False
                matched_anchor_ids.add(best_anchor.id)
                cam_prefix = f"[{self.camera_name}] " if self.camera_name else ""

                # Decide: REACTIVATED (same tray) vs REPLACEMENT (different tray)
                # IMPORTANT: Update embedding AFTER decision to prevent contamination
                max_reactivation_frames = env.REPLACEMENT_MAX_REACTIVATION_FRAMES
                long_absence = max_reactivation_frames > 0 and frames_missing > max_reactivation_frames

                if was_moved or long_absence or (best_similarity is not None and best_similarity < replacement_threshold):
                    # Low similarity or long absence - schedule verification
                    # Guard: Skip if already pending verification or re-identification
                    if best_anchor.replacement_pending or best_anchor.replacement_verification_pending:
                        logger.debug(
                            f"[ANCHOR] {cam_prefix}REPLACEMENT skipped for anchor #{best_anchor.id} via full scan "
                            f"(already pending verification/re-identification)"
                        )
                    else:
                        import uuid as uuid_module
                        # Schedule verification instead of immediate REPLACEMENT
                        best_anchor.replacement_verification_pending = True
                        best_anchor.replacement_verification_count = 0
                        best_anchor.replacement_verification_next_frame = frame + self.replacement_verification_interval
                        best_anchor.replacement_original_embedding = best_anchor.embedding.copy() if best_anchor.embedding is not None else None
                        best_anchor.replacement_old_uuid = best_anchor.tracker_exposed_uuid
                        # Generate new UUID but DON'T emit event yet
                        best_anchor.tracker_exposed_uuid = str(uuid_module.uuid4())
                        if was_moved:
                            reason = "moved_before_dormant"
                        elif long_absence:
                            reason = f"long absence ({frames_missing} > {max_reactivation_frames} frames)"
                        else:
                            reason = f"sim={best_similarity:.3f} < {replacement_threshold}"
                        logger.info(
                            f"[ANCHOR] {cam_prefix}Scheduling replacement verification for anchor #{best_anchor.id} via full scan "
                            f"({reason})"
                        )
                else:
                    # High similarity or no embedding = same physical tray (REACTIVATED)
                    # Use EMA to smooth the embedding
                    if best_emb is not None:
                        best_anchor.embedding = self._ema_embedding(best_anchor.embedding, best_emb)
                        best_anchor.embedding_last_refreshed = frame
                    logger.info(
                        f"[ANCHOR] {cam_prefix}Reactivated dormant anchor #{best_anchor.id} via full scan "
                        f"({best_match_type}, score={best_score:.3f})"
                    )
                    self._emit_dish_event("REACTIVATED", {
                        "anchor_id": best_anchor.id,
                        "frames_missing": frames_missing,
                        "spatial_score": None,
                        "embedding_similarity": best_similarity,
                        "combined_score": best_score if best_match_type != "appearance_only" else None,
                        "match_type": f"full_scan_{best_match_type}",
                        "same_tray": True,
                    })
                continue

            still_unmatched.append(det_idx)

        # NOTE: 5b-2 (TENTATIVE matching) removed - replaced by pending system
        # Duplicate detection prevention is now handled in _update_pending()

        # 5c. Filter detections inside DORMANT zones (tray/dispenser only)
        filtered_still_unmatched = []
        for det_idx in still_unmatched:
            det_box = det_bboxes[det_idx]
            det_class_id = det_class_ids[det_idx] if det_class_ids is not None else -1

            dormant_anchor, should_create, zone_similarity, zone_emb = self._check_detection_in_dormant_zone(
                det_box, det_class_id, frame_bgr, matched_anchor_ids
            )

            if dormant_anchor is not None:
                # Reactivate DORMANT — apply same replacement logic as steps 5a/5b
                frames_missing = frame - dormant_anchor.last_seen_frame
                self._apply_match(dormant_anchor, det_box, det_confs[det_idx], frame)
                dormant_anchor.state = AnchorState.CONFIRMED
                dormant_anchor.disappeared_frame = None
                was_moved = dormant_anchor.moved_before_dormant
                dormant_anchor.moved_before_dormant = False
                matched_anchor_ids.add(dormant_anchor.id)
                cam_prefix = f"[{self.camera_name}] " if self.camera_name else ""

                from shared.system.env import env
                replacement_threshold = env.REPLACEMENT_SIMILARITY_THRESHOLD
                max_reactivation_frames = env.REPLACEMENT_MAX_REACTIVATION_FRAMES
                long_absence = max_reactivation_frames > 0 and frames_missing > max_reactivation_frames

                if was_moved or long_absence or (zone_similarity is not None and zone_similarity < replacement_threshold):
                    # Low similarity or long absence — schedule replacement verification
                    if dormant_anchor.replacement_pending or dormant_anchor.replacement_verification_pending:
                        logger.debug(
                            f"[ANCHOR] {cam_prefix}REPLACEMENT skipped for anchor #{dormant_anchor.id} via zone check "
                            f"(already pending verification/re-identification)"
                        )
                    else:
                        import uuid as uuid_module
                        dormant_anchor.replacement_verification_pending = True
                        dormant_anchor.replacement_verification_count = 0
                        dormant_anchor.replacement_verification_next_frame = frame + self.replacement_verification_interval
                        dormant_anchor.replacement_original_embedding = dormant_anchor.embedding.copy() if dormant_anchor.embedding is not None else None
                        dormant_anchor.replacement_old_uuid = dormant_anchor.tracker_exposed_uuid
                        dormant_anchor.tracker_exposed_uuid = str(uuid_module.uuid4())
                        if was_moved:
                            reason = "moved_before_dormant"
                        elif long_absence:
                            reason = f"long absence ({frames_missing} > {max_reactivation_frames} frames)"
                        else:
                            reason = f"sim={zone_similarity:.3f} < {replacement_threshold}"
                        logger.info(
                            f"[ANCHOR] {cam_prefix}Scheduling replacement verification for anchor #{dormant_anchor.id} via zone check "
                            f"({reason})"
                        )
                else:
                    # High similarity or no embedding — same tray, EMA update
                    if zone_emb is not None:
                        dormant_anchor.embedding = self._ema_embedding(dormant_anchor.embedding, zone_emb)
                        dormant_anchor.embedding_last_refreshed = frame
                    sim_str = f"{zone_similarity:.3f}" if zone_similarity is not None else "N/A"
                    logger.info(
                        f"[ANCHOR] {cam_prefix}Reactivated DORMANT #{dormant_anchor.id} via zone check "
                        f"(sim={sim_str})"
                    )
                    self._emit_dish_event("REACTIVATED", {
                        "anchor_id": dormant_anchor.id,
                        "frames_missing": frames_missing,
                        "embedding_similarity": zone_similarity,
                        "match_type": "zone_check",
                        "same_tray": True,
                    })
            elif should_create:
                # Not in DORMANT zone -> can create new anchor
                filtered_still_unmatched.append(det_idx)

        still_unmatched = filtered_still_unmatched

        # 5d. Filter detections that significantly overlap with ANY existing anchor
        # This prevents duplicate anchors from fragmented detections or when matching fails
        # Check against ALL anchors (CONFIRMED and DORMANT), not just matched ones
        # IMPORTANT: Always use home_bbox (stable position) for duplicate check,
        # not anchor.bbox which may have drifted due to EMA smoothing
        duplicate_overlap_threshold = 0.3  # IoU threshold for considering duplicate
        non_overlapping: List[int] = []
        for det_idx in still_unmatched:
            det_box = det_bboxes[det_idx]
            is_duplicate = False

            for anchor in self._anchors.values():
                if anchor.state in (AnchorState.CONFIRMED, AnchorState.DORMANT):
                    # Always use home_bbox (stable position) for duplicate detection
                    # This prevents duplicates when anchor.bbox has drifted from home
                    ref_box = anchor.home_bbox
                else:
                    continue

                iou = self._iou(det_box, ref_box)
                if iou >= duplicate_overlap_threshold:
                    cam_prefix = f"[{self.camera_name}] " if self.camera_name else ""
                    logger.debug(
                        f"[ANCHOR] {cam_prefix}Skipping detection (IoU={iou:.2f} with "
                        f"{anchor.state.value} anchor #{anchor.id}), likely duplicate"
                    )
                    is_duplicate = True
                    break

            if not is_duplicate:
                non_overlapping.append(det_idx)

        still_unmatched = non_overlapping

        # 6. Add unmatched detections to pending queue (replaces TENTATIVE creation)
        # Log if adding to pending while DORMANT anchors exist
        dormant_count = sum(1 for a in self._anchors.values() if a.state == AnchorState.DORMANT)
        pending_count = len(self._pending)
        if still_unmatched and dormant_count > 0:
            logger.debug(
                f"[ANCHOR] Adding {len(still_unmatched)} detection(s) to pending "
                f"while {dormant_count} DORMANT and {pending_count} pending exist"
            )

        for det_idx in still_unmatched:
            det_box = det_bboxes[det_idx].copy()
            det_class_id = det_class_ids[det_idx] if det_class_ids is not None else 0
            det_conf = float(det_confs[det_idx])
            self._add_to_pending(det_box, det_class_id, det_conf, frame)

        # 7. Lifecycle for unmatched anchors
        self._lifecycle_unmatched(matched_anchor_ids, frame)

        # 8. Movement tracking for matched anchors
        for aid in matched_anchor_ids:
            anchor = self._anchors.get(aid)
            if anchor is not None:
                self._update_movement(anchor)

        # 9. NOTE: TENTATIVE promotion removed - replaced by pending system
        # Anchors are created as CONFIRMED directly after pending confirmation

        # 10. Build output: only CONFIRMED anchors matched this frame
        return self._build_output(detections, matched_anchor_ids, det_class_ids, frame)

    def get_anchor_state(self, anchor_id: int) -> Optional[dict]:
        """Thread-safe snapshot of anchor state."""
        with self._lock:
            anchor = self._anchors.get(anchor_id)
            if anchor is None:
                return None
            return {
                "id": anchor.id,
                "bbox": anchor.bbox.copy(),
                "raw_bbox": anchor.raw_bbox.copy(),
                "embedding": anchor.embedding.copy() if anchor.embedding is not None else None,
                "home_bbox": anchor.home_bbox.copy(),
                "state": anchor.state.value,
                "first_seen_frame": anchor.first_seen_frame,
                "last_seen_frame": anchor.last_seen_frame,
                "disappeared_frame": anchor.disappeared_frame,
                "max_drift_from_home": anchor.max_drift_from_home,
                "moved_before_dormant": anchor.moved_before_dormant,
                "confidence": anchor.confidence,
                "tracker_exposed_uuid": anchor.tracker_exposed_uuid,
            }

    def clear_replacement_pending(self, anchor_id: int) -> bool:
        """
        Clear the replacement_pending flag for an anchor after re-identification completes.

        Args:
            anchor_id: ID of the anchor to clear

        Returns:
            True if flag was cleared, False if anchor not found
        """
        with self._lock:
            anchor = self._anchors.get(anchor_id)
            if anchor is None:
                return False
            if anchor.replacement_pending:
                anchor.replacement_pending = False
                cam_prefix = f"[{self.camera_name}] " if self.camera_name else ""
                logger.debug(
                    f"[ANCHOR] {cam_prefix}Cleared replacement_pending for anchor #{anchor_id}"
                )
            return True

    def get_dormant_anchors(self) -> List[dict]:
        """Thread-safe list of dormant anchors (for DishIdManager inactive search)."""
        with self._lock:
            result = []
            for anchor in self._anchors.values():
                if anchor.state == AnchorState.DORMANT:
                    result.append({
                        "id": anchor.id,
                        "bbox": anchor.bbox.copy(),
                        "embedding": anchor.embedding.copy() if anchor.embedding is not None else None,
                        "disappeared_frame": anchor.disappeared_frame,
                        "moved_before_dormant": anchor.moved_before_dormant,
                    })
            return result

    def get_destroyed_anchor_ids(self) -> set:
        """Return and clear the set of destroyed anchor IDs (for cleaning seen_ids)."""
        with self._lock:
            destroyed = self._destroyed_ids.copy()
            self._destroyed_ids.clear()
            return destroyed

    # ------------------------------------------------------------------
    # Spatial matching
    # ------------------------------------------------------------------

    def _compute_spatial_matrix(
        self, det_bboxes: np.ndarray, anchors: List[Anchor]
    ) -> np.ndarray:
        """Compute spatial score matrix [N_det x M_anchors].

        For DORMANT anchors, uses home_bbox (stable reference position) instead of
        bbox (last seen, potentially affected by transient variations).
        """
        n_det = len(det_bboxes)
        n_anch = len(anchors)
        matrix = np.zeros((n_det, n_anch), dtype=np.float64)

        for j, anchor in enumerate(anchors):
            # Use home_bbox for DORMANT anchors (stable position reference)
            # This prevents mismatches when last bbox was affected by transients
            anchor_bbox = anchor.home_bbox if anchor.state == AnchorState.DORMANT else anchor.bbox
            for i in range(n_det):
                matrix[i, j] = self._spatial_score_single(det_bboxes[i], anchor_bbox)

        return matrix

    def _spatial_score_single(self, det_box: np.ndarray, anchor_box: np.ndarray) -> float:
        """Compute spatial score for a single (detection, anchor) pair."""
        dist_ratio = self._center_distance_ratio(det_box, anchor_box)
        if dist_ratio >= self.max_distance_ratio:
            return 0.0
        iou = self._iou(det_box, anchor_box)
        proximity = 1.0 - dist_ratio / self.max_distance_ratio
        return max(iou, proximity)

    @staticmethod
    def _greedy_match(
        cost_matrix: np.ndarray, anchors: List[Anchor]
    ) -> Tuple[Dict[int, Tuple[int, float]], Dict[int, Tuple[int, float]]]:
        """
        Greedy matching: assign each detection to its best anchor (highest score).
        Returns (det_to_anchor, anchor_to_det) dicts of {idx: (partner_idx, score)}.
        """
        n_det, n_anch = cost_matrix.shape
        det_to_anchor: Dict[int, Tuple[int, float]] = {}
        anchor_to_det: Dict[int, Tuple[int, float]] = {}

        if n_det == 0 or n_anch == 0:
            return det_to_anchor, anchor_to_det

        # Flatten and sort by score descending
        indices = []
        for i in range(n_det):
            for j in range(n_anch):
                if cost_matrix[i, j] > 0:
                    indices.append((cost_matrix[i, j], i, j))
        indices.sort(reverse=True)

        used_det = set()
        used_anch = set()
        for score, det_idx, anch_idx in indices:
            if det_idx in used_det or anch_idx in used_anch:
                continue
            det_to_anchor[det_idx] = (anch_idx, score)
            anchor_to_det[anch_idx] = (det_idx, score)
            used_det.add(det_idx)
            used_anch.add(anch_idx)

        return det_to_anchor, anchor_to_det

    # ------------------------------------------------------------------
    # Matching helpers
    # ------------------------------------------------------------------

    def _apply_match(self, anchor: Anchor, det_bbox: np.ndarray, det_conf: float, frame: int):
        """Update anchor with matched detection."""
        # Update shape voting and get corrected bbox if needed
        bbox_to_use, _is_valid = self._update_shape_voting(anchor, det_bbox)

        anchor.raw_bbox = det_bbox.copy()  # Always store raw original

        # EMA smoothing with corrected bbox
        alpha = self.bbox_smoothing_alpha
        new_bbox = alpha * bbox_to_use + (1.0 - alpha) * anchor.bbox

        # Clamp center to not exceed max drift from home_bbox.
        # This prevents erroneous detections from drifting the anchor toward a neighboring tray.
        from shared.system.env import env as _env_apply
        max_drift = _env_apply.ANCHOR_MAX_BBOX_DRIFT_RATIO
        if max_drift > 0:
            drift = self._center_distance_ratio(anchor.home_bbox, new_bbox)
            if drift > max_drift:
                # Scale back the center offset to exactly max_drift
                cx_home = (anchor.home_bbox[0] + anchor.home_bbox[2]) / 2.0
                cy_home = (anchor.home_bbox[1] + anchor.home_bbox[3]) / 2.0
                cx_new = (new_bbox[0] + new_bbox[2]) / 2.0
                cy_new = (new_bbox[1] + new_bbox[3]) / 2.0
                t = max_drift / drift
                cx_clamp = cx_home + t * (cx_new - cx_home)
                cy_clamp = cy_home + t * (cy_new - cy_home)
                w = new_bbox[2] - new_bbox[0]
                h = new_bbox[3] - new_bbox[1]
                new_bbox = np.array([cx_clamp - w / 2, cy_clamp - h / 2,
                                     cx_clamp + w / 2, cy_clamp + h / 2])
                cam_prefix = f"[{self.camera_name}] " if self.camera_name else ""
                logger.debug(
                    f"[ANCHOR] {cam_prefix}Anchor #{anchor.id} bbox clamped "
                    f"(drift={drift:.2f} > max={max_drift:.2f})"
                )

        anchor.bbox = new_bbox

        anchor.last_seen_frame = frame
        anchor.hits += 1
        anchor.confidence = float(det_conf)
        if anchor.state == AnchorState.DORMANT:
            anchor.disappeared_frame = None

    def _update_movement(self, anchor: Anchor):
        """Update drift / home position tracking for a matched anchor."""
        drift = self._center_distance_ratio(anchor.home_bbox, anchor.bbox)
        anchor.max_drift_from_home = max(anchor.max_drift_from_home, drift)

        if drift < 0.02:
            anchor.stability_counter += 1
            if anchor.stability_counter >= self.home_stability_frames:
                anchor.home_bbox = anchor.bbox.copy()
                anchor.max_drift_from_home = 0.0
                anchor.stability_counter = 0
        else:
            anchor.stability_counter = 0

    # ------------------------------------------------------------------
    # Canonical Shape helpers
    # ------------------------------------------------------------------

    def _reconstruct_bbox_with_canonical(self, cx: float, cy: float, anchor: Anchor) -> np.ndarray:
        """Reconstruct bbox using detected center + canonical shape."""
        half_w = anchor.canonical_width / 2
        half_h = anchor.canonical_height / 2
        return np.array([cx - half_w, cy - half_h, cx + half_w, cy + half_h])

    def _get_canonical_bbox(self, anchor: Anchor) -> np.ndarray:
        """Return bbox using current position + canonical shape."""
        if anchor.canonical_width <= 0 or anchor.canonical_height <= 0:
            return anchor.bbox.copy()

        cx = (anchor.bbox[0] + anchor.bbox[2]) / 2
        cy = (anchor.bbox[1] + anchor.bbox[3]) / 2

        return self._reconstruct_bbox_with_canonical(cx, cy, anchor)

    def _single_embed_from_crop(self, crop_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Generate embedding from a BGR crop using embedding_fn."""
        if self.embedding_fn is None:
            return None
        try:
            pil_img = PILImage.fromarray(crop_bgr[:, :, ::-1])  # BGR -> RGB
            return self.embedding_fn(pil_img)
        except Exception as e:
            logger.debug(f"[ANCHOR] Single embed failed: {e}")
            return None

    def _update_shape_voting(self, anchor: Anchor, det_bbox: np.ndarray) -> Tuple[np.ndarray, bool]:
        """
        Update canonical shape bins and decide if detection is valid.

        Returns:
            (bbox_to_use, is_shape_valid)
            - bbox_to_use: original det_bbox or corrected with canonical shape
            - is_shape_valid: True if detection has similar shape to canonical
        """
        det_w = det_bbox[2] - det_bbox[0]
        det_h = det_bbox[3] - det_bbox[1]
        det_aspect = det_w / det_h if det_h > 0 else 1.0
        det_area = det_w * det_h
        det_cx = (det_bbox[0] + det_bbox[2]) / 2
        det_cy = (det_bbox[1] + det_bbox[3]) / 2

        # Discretize to bins
        aspect_bin = int(det_aspect / self.aspect_bin_size)
        area_bin = int(det_area / self.area_bin_size)

        # Decay ALL bins
        for k in anchor.shape_bins:
            anchor.shape_bins[k] *= self.shape_decay
        for k in anchor.size_bins:
            anchor.size_bins[k] *= self.shape_decay

        # Increment current bins
        anchor.shape_bins[aspect_bin] = anchor.shape_bins.get(aspect_bin, 0) + 1.0
        anchor.size_bins[area_bin] = anchor.size_bins.get(area_bin, 0) + 1.0

        # Calculate canonical shape (dominant bins)
        if anchor.shape_bins and anchor.size_bins:
            best_aspect_bin = max(anchor.shape_bins, key=anchor.shape_bins.get)
            best_area_bin = max(anchor.size_bins, key=anchor.size_bins.get)

            canonical_aspect = (best_aspect_bin + 0.5) * self.aspect_bin_size
            canonical_area = (best_area_bin + 0.5) * self.area_bin_size

            # Validate ratio before sqrt (negative values produce complex numbers)
            ratio = canonical_area / canonical_aspect if canonical_aspect != 0 else 0
            if ratio <= 0:
                # Corrupted bbox data - skip shape correction
                return det_bbox, True

            anchor.canonical_height = ratio ** 0.5
            anchor.canonical_width = anchor.canonical_height * canonical_aspect

        # Verify if current detection is valid (similar shape to canonical)
        if anchor.canonical_width > 0 and anchor.canonical_height > 0:
            canonical_aspect = anchor.canonical_width / anchor.canonical_height
            aspect_diff = abs(det_aspect - canonical_aspect) / canonical_aspect

            if aspect_diff > self.shape_anomaly_threshold:
                # Anomalous shape -> correct using detected center + canonical shape
                corrected_bbox = self._reconstruct_bbox_with_canonical(det_cx, det_cy, anchor)
                return corrected_bbox, False

        return det_bbox, True

    def _check_detection_in_dormant_zone(
        self,
        det_bbox: np.ndarray,
        det_class_id: int,
        frame_bgr: Optional[np.ndarray],
        matched_anchor_ids: set,
    ) -> Tuple[Optional[Anchor], bool, Optional[float], Optional[np.ndarray]]:
        """
        Check if a detection falls inside a DORMANT zone.

        Always reactivates the DORMANT when a detection is inside its zone —
        the caller is responsible for deciding REACTIVATED vs REPLACEMENT based
        on the returned similarity.

        Returns:
            (anchor, should_create_new, similarity, embedding)
            - (Anchor, True, sim, emb): Detection inside DORMANT zone — reactivate
              with replacement check in caller (sim/emb may be None if crop failed)
            - (None, True, None, None): Not in any DORMANT zone, can create new anchor
        """
        # Only for tray (7) and dispenser (2)
        if det_class_id not in (2, 7):
            return None, True, None, None  # Not applicable, continue normal

        det_cx = (det_bbox[0] + det_bbox[2]) / 2
        det_cy = (det_bbox[1] + det_bbox[3]) / 2

        for anchor in self._anchors.values():
            if anchor.state != AnchorState.DORMANT:
                continue
            if anchor.id in matched_anchor_ids:
                continue

            # Check if detection center falls inside DORMANT's home_bbox
            # or has significant IoU. Use home_bbox (consistent with stored embedding).
            ref_bbox = anchor.home_bbox
            iou = self._iou(det_bbox, ref_bbox)

            center_inside = (
                ref_bbox[0] <= det_cx <= ref_bbox[2] and
                ref_bbox[1] <= det_cy <= ref_bbox[3]
            )

            if not (center_inside or iou >= self.dormant_containment_threshold):
                continue

            # Detection is inside DORMANT zone — compute similarity for caller
            if frame_bgr is None or anchor.embedding is None:
                # No embedding available: reactivate conservatively (caller skips replacement check)
                logger.debug(
                    f"[ANCHOR] Detection inside DORMANT #{anchor.id} zone "
                    f"(no embedding available, reactivating conservatively)"
                )
                return anchor, True, None, None

            crop = self._crop_from_frame(frame_bgr, anchor.home_bbox)
            if crop is None or crop.size == 0:
                return anchor, True, None, None

            emb_current = self._single_embed_from_crop(crop)
            if emb_current is None:
                return anchor, True, None, None

            similarity = self._cosine_similarity(emb_current, anchor.embedding)
            logger.debug(
                f"[ANCHOR] Detection inside DORMANT #{anchor.id} zone "
                f"(similarity={similarity:.3f})"
            )
            # Always return anchor — caller applies replacement threshold logic
            return anchor, True, similarity, emb_current

        return None, True, None, None  # Not in any DORMANT zone

    # ------------------------------------------------------------------
    # Pending Identification
    # ------------------------------------------------------------------

    def _add_to_pending(
        self,
        det_bbox: np.ndarray,
        class_id: int,
        confidence: float,
        frame: int,
    ) -> None:
        """
        Add a new detection to the pending queue.

        Instead of creating a TENTATIVE anchor immediately, we track by position
        and wait for N frames before attempting embedding match against DORMANT.
        """
        # Check if there's already a pending detection at this position
        for pending in self._pending.values():
            dist_ratio = self._center_distance_ratio(det_bbox, pending.bbox)
            if dist_ratio < self.pending_position_threshold:
                # Already have pending here, update it
                alpha = self.bbox_smoothing_alpha
                pending.bbox = alpha * det_bbox + (1 - alpha) * pending.bbox
                pending.raw_bbox = det_bbox.copy()
                pending.last_seen_frame = frame
                pending.hits += 1
                pending.confidence = confidence
                return

        # Create new pending detection
        new_pending = PendingDetection(
            id=self._next_pending_id,
            bbox=det_bbox.copy(),
            raw_bbox=det_bbox.copy(),
            home_bbox=det_bbox.copy(),
            class_id=class_id,
            confidence=confidence,
            first_seen_frame=frame,
            last_seen_frame=frame,
            hits=1,
            retry_count=0,
            next_attempt_frame=frame + self.confirmation_min_hits,
        )
        self._pending[self._next_pending_id] = new_pending
        self._next_pending_id += 1

    def _find_detection_for_pending(
        self,
        pending: PendingDetection,
        det_bboxes: np.ndarray,
        used_indices: set,
    ) -> Optional[int]:
        """
        Find the detection index that corresponds to a pending detection.

        Uses center distance to match detections to pending by position.

        Returns:
            Detection index if found, None otherwise.
        """
        if len(det_bboxes) == 0:
            return None

        best_idx = None
        best_dist = self.pending_position_threshold

        for i, det_bbox in enumerate(det_bboxes):
            if i in used_indices:
                continue
            dist_ratio = self._center_distance_ratio(det_bbox, pending.bbox)
            if dist_ratio < best_dist:
                best_dist = dist_ratio
                best_idx = i

        return best_idx

    def _attempt_pending_match(
        self,
        pending: PendingDetection,
        frame_bgr: np.ndarray,
    ) -> Optional[Anchor]:
        """
        Attempt to match a pending detection against DORMANT anchors.

        KEY PRINCIPLE: When spatially close to a DORMANT anchor, we ASSUME the
        detection is that anchor and crop from anchor.home_bbox (stable position)
        instead of pending.bbox (noisy detection). This ensures consistent embeddings.

        Returns:
            Matched Anchor if found, None otherwise.
        """
        from shared.system.env import env
        pure_appearance_threshold = env.ANCHOR_PURE_APPEARANCE_THRESHOLD

        cam_prefix = f"[{self.camera_name}] " if self.camera_name else ""
        dormant_count = sum(1 for a in self._anchors.values() if a.state == AnchorState.DORMANT)

        # Find best match among DORMANT anchors
        best_anchor = None
        best_score = self.dormant_reactivation_similarity  # Minimum threshold
        best_embedding = None  # Track embedding from best match

        # Collect candidates for dish logger
        dormant_candidates: List[Dict] = []

        # For pure appearance matching (spatial=0), we need pending.bbox crop
        pending_crop = None
        pending_embedding = None

        if dormant_count > 0:
            logger.debug(
                f"[PENDING] {cam_prefix}Attempting match for pending #{pending.id} "
                f"against {dormant_count} DORMANT anchors (bbox={pending.bbox[:2].astype(int).tolist()})"
            )

        from shared.system.env import env as _env
        dormant_max_dist = _env.DORMANT_MAX_DISTANCE_RATIO

        for anchor in self._anchors.values():
            if anchor.state != AnchorState.DORMANT:
                continue

            # Spatial score (use home_bbox for DORMANT)
            spatial = self._spatial_score_single(pending.bbox, anchor.home_bbox)

            # Restrict DORMANT reactivation to nearby detections only
            if spatial > 0 and dormant_max_dist > 0:
                dist_ratio = self._center_distance_ratio(pending.bbox, anchor.home_bbox)
                if dist_ratio > dormant_max_dist:
                    logger.debug(
                        f"[PENDING] {cam_prefix}DORMANT #{anchor.id} skipped: "
                        f"dist_ratio={dist_ratio:.2f} > dormant_max={dormant_max_dist:.2f}"
                    )
                    continue

            if spatial > 0:
                # Spatially close: crop from anchor.home_bbox (stable position)
                # This ensures consistent embeddings regardless of YOLO noise
                crop = self._crop_from_frame(frame_bgr, anchor.home_bbox)
                if crop is None or crop.size == 0:
                    dormant_candidates.append({
                        "anchor_id": anchor.id,
                        "spatial": spatial,
                        "sim": None,
                        "combined": None,
                    })
                    continue

                det_embedding = self._single_embed_from_crop(crop)
                if det_embedding is None:
                    dormant_candidates.append({
                        "anchor_id": anchor.id,
                        "spatial": spatial,
                        "sim": None,
                        "combined": None,
                    })
                    continue

                # Compare embeddings
                similarity = self._cosine_similarity(det_embedding, anchor.embedding)
                combined = self.spatial_weight * spatial + self.appearance_weight * similarity

                logger.debug(
                    f"[PENDING] {cam_prefix}DORMANT #{anchor.id}: spatial={spatial:.3f}, "
                    f"sim={similarity:.3f}, combined={combined:.3f} "
                    f"(threshold={self.dormant_reactivation_similarity:.3f}) [crop from home_bbox]"
                )
                dormant_candidates.append({
                    "anchor_id": anchor.id,
                    "spatial": spatial,
                    "sim": similarity,
                    "combined": combined,
                })

                if combined > best_score:
                    best_score = combined
                    best_anchor = anchor
                    best_embedding = det_embedding
            else:
                # No spatial match: try pure appearance with pending.bbox crop
                # Lazy load pending crop only if needed
                if pending_embedding is None:
                    pending_crop = self._crop_from_frame(frame_bgr, pending.bbox)
                    if pending_crop is not None and pending_crop.size > 0:
                        pending_embedding = self._single_embed_from_crop(pending_crop)

                if pending_embedding is None:
                    dormant_candidates.append({
                        "anchor_id": anchor.id,
                        "spatial": 0.0,
                        "sim": None,
                        "combined": None,
                    })
                    continue

                similarity = self._cosine_similarity(pending_embedding, anchor.embedding)
                logger.debug(
                    f"[PENDING] {cam_prefix}DORMANT #{anchor.id}: spatial=0, "
                    f"sim={similarity:.3f} (pure_threshold={pure_appearance_threshold:.3f})"
                )
                dormant_candidates.append({
                    "anchor_id": anchor.id,
                    "spatial": 0.0,
                    "sim": similarity,
                    "combined": None,  # N/A for spatial=0
                })

                if similarity >= pure_appearance_threshold and similarity > best_score:
                    best_score = similarity
                    best_anchor = anchor
                    best_embedding = pending_embedding

        # Update pending's last_embedding with the best match's embedding
        if best_embedding is not None:
            pending.last_embedding = best_embedding
        elif pending_embedding is not None:
            pending.last_embedding = pending_embedding

        if best_anchor is None and dormant_count > 0:
            logger.debug(
                f"[PENDING] {cam_prefix}No DORMANT match found for pending #{pending.id} "
                f"(best_score={best_score:.3f})"
            )

        # Store candidates in pending for later callback emission
        pending._dormant_candidates = dormant_candidates

        return best_anchor

    def _create_confirmed_anchor(
        self,
        bbox: np.ndarray,
        class_id: int,
        confidence: float,
        frame: int,
        embedding: Optional[np.ndarray],
        first_seen_frame: int,
        pending_id: Optional[int] = None,
    ) -> Anchor:
        """
        Create a new CONFIRMED anchor directly (skipping TENTATIVE).

        Called after pending detection has been tracked for N frames
        and failed to match any DORMANT anchor.
        """
        det_w = bbox[2] - bbox[0]
        det_h = bbox[3] - bbox[1]
        aspect_bin = int((det_w / det_h) / self.aspect_bin_size) if det_h > 0 else 0
        area_bin = int((det_w * det_h) / self.area_bin_size)

        # Generate initial UUID for this anchor
        import uuid as uuid_module
        initial_uuid = str(uuid_module.uuid4())

        new_anchor = Anchor(
            id=self._next_id,
            bbox=bbox.copy(),
            raw_bbox=bbox.copy(),
            home_bbox=bbox.copy(),
            embedding=embedding,
            embedding_last_refreshed=frame if embedding is not None else 0,
            state=AnchorState.CONFIRMED,  # Skip TENTATIVE, go straight to CONFIRMED
            first_seen_frame=first_seen_frame,
            last_seen_frame=frame,
            hits=1,
            hit_window_start=frame,
            confidence=float(confidence),
            shape_bins={aspect_bin: 1.0},
            size_bins={area_bin: 1.0},
            canonical_width=det_w,
            canonical_height=det_h,
            tracker_exposed_uuid=initial_uuid,  # Assign UUID at creation
        )
        self._anchors[self._next_id] = new_anchor
        anchor_id = self._next_id
        self._next_id += 1

        cam_prefix = f"[{self.camera_name}] " if self.camera_name else ""
        logger.info(f"[ANCHOR] {cam_prefix}Created new CONFIRMED anchor #{anchor_id} (was pending since frame {first_seen_frame})")

        # Emit CREATED event for dish logger
        self._emit_dish_event("CREATED", {
            "anchor_id": anchor_id,
            "bbox": bbox.tolist() if hasattr(bbox, 'tolist') else list(bbox),
            "confidence": confidence,
            "frame": frame,
            "first_seen_frame": first_seen_frame,
            "pending_id": pending_id,
            "tracker_exposed_uuid": initial_uuid,  # Pass UUID for DishIdManager sync
        })

        return new_anchor

    def _update_pending(
        self,
        det_bboxes: np.ndarray,
        det_class_ids: Optional[np.ndarray],
        det_confs: np.ndarray,
        frame: int,
        frame_bgr: Optional[np.ndarray],
    ) -> Tuple[set, set]:
        """
        Update pending detections and process embedding match attempts.

        Called at the start of _update_locked() before regular matching.

        Returns:
            (used_det_indices, matched_anchor_ids): Indices/IDs already processed
        """
        used_det_indices: set = set()
        matched_anchor_ids: set = set()
        to_remove: List[int] = []

        for pending_id, pending in self._pending.items():
            # 1. Find detection that corresponds to this pending (by position)
            det_idx = self._find_detection_for_pending(pending, det_bboxes, used_det_indices)

            if det_idx is not None:
                # Update pending with new detection
                det_bbox = det_bboxes[det_idx]
                alpha = self.bbox_smoothing_alpha
                pending.bbox = alpha * det_bbox + (1 - alpha) * pending.bbox
                pending.raw_bbox = det_bbox.copy()
                pending.last_seen_frame = frame
                pending.hits += 1
                pending.confidence = det_confs[det_idx]
                used_det_indices.add(det_idx)
            else:
                # Not found this frame - check if we should discard
                gap = frame - pending.last_seen_frame
                from shared.system.env import env as _env_dormant
                if gap > _env_dormant.ANCHOR_DORMANT_WINDOW:
                    to_remove.append(pending_id)
                    logger.debug(f"[PENDING] #{pending_id} discarded (not seen for {gap} frames)")
                    continue

            # 2. Check drift from home position
            drift = self._center_distance_ratio(pending.home_bbox, pending.bbox)
            if drift > self.pending_position_threshold:
                to_remove.append(pending_id)
                logger.debug(f"[PENDING] #{pending_id} discarded (drift={drift:.2f} > threshold)")
                continue

            # 3. Check if it's time to attempt embedding match
            if frame >= pending.next_attempt_frame and pending.hits >= self.confirmation_min_hits:
                if frame_bgr is None:
                    continue  # Wait for frame with image

                matched_anchor = self._attempt_pending_match(pending, frame_bgr)

                # Emit PENDING_MATCH_ATTEMPT callback
                dormant_candidates = getattr(pending, '_dormant_candidates', [])
                result_str = "MATCHED" if matched_anchor else (
                    "RETRY_SCHEDULED" if pending.retry_count < self.pending_max_retries else "CREATE_NEW_ANCHOR"
                )
                self._emit_dish_event("PENDING_MATCH_ATTEMPT", {
                    "pending_id": pending_id,
                    "retry_count": pending.retry_count,
                    "hits": pending.hits,
                    "dormant_candidates": dormant_candidates,
                    "best_match": matched_anchor.id if matched_anchor else None,
                    "result": result_str,
                })

                if matched_anchor is not None:
                    # Match found! Reactivate DORMANT
                    frames_missing = frame - matched_anchor.last_seen_frame

                    self._apply_match(matched_anchor, pending.bbox, pending.confidence, frame)
                    matched_anchor.state = AnchorState.CONFIRMED
                    matched_anchor.disappeared_frame = None
                    was_moved = matched_anchor.moved_before_dormant
                    matched_anchor.moved_before_dormant = False
                    matched_anchor_ids.add(matched_anchor.id)
                    to_remove.append(pending_id)
                    cam_prefix = f"[{self.camera_name}] " if self.camera_name else ""
                    logger.info(
                        f"[PENDING] {cam_prefix}#{pending_id} matched DORMANT anchor #{matched_anchor.id} "
                        f"(retry={pending.retry_count}, hits={pending.hits})"
                    )

                    # Find the matching candidate info for similarity
                    match_similarity = None
                    for cand in dormant_candidates:
                        if cand.get("anchor_id") == matched_anchor.id:
                            match_similarity = cand.get("sim")
                            break

                    # Decide: REACTIVATED (same tray) vs REPLACEMENT (different tray)
                    # IMPORTANT: Update embedding AFTER decision to prevent contamination
                    from shared.system.env import env
                    replacement_threshold = env.REPLACEMENT_SIMILARITY_THRESHOLD
                    max_reactivation_frames = env.REPLACEMENT_MAX_REACTIVATION_FRAMES
                    long_absence = max_reactivation_frames > 0 and frames_missing > max_reactivation_frames

                    if was_moved or long_absence or (match_similarity is not None and match_similarity < replacement_threshold):
                        # Low similarity or long absence - schedule verification
                        # Guard: Skip if already pending verification or re-identification
                        if matched_anchor.replacement_pending or matched_anchor.replacement_verification_pending:
                            logger.debug(
                                f"[PENDING] {cam_prefix}REPLACEMENT skipped for anchor #{matched_anchor.id} "
                                f"(already pending verification/re-identification)"
                            )
                        else:
                            import uuid as uuid_module
                            # Schedule verification instead of immediate REPLACEMENT
                            matched_anchor.replacement_verification_pending = True
                            matched_anchor.replacement_verification_count = 0
                            matched_anchor.replacement_verification_next_frame = frame + self.replacement_verification_interval
                            matched_anchor.replacement_original_embedding = matched_anchor.embedding.copy() if matched_anchor.embedding is not None else None
                            matched_anchor.replacement_old_uuid = matched_anchor.tracker_exposed_uuid
                            # Generate new UUID but DON'T emit event yet
                            matched_anchor.tracker_exposed_uuid = str(uuid_module.uuid4())
                            # Update embedding with the new one
                            if pending.last_embedding is not None:
                                matched_anchor.embedding = pending.last_embedding.copy()
                                matched_anchor.embedding_last_refreshed = frame
                            if was_moved:
                                reason = "moved_before_dormant"
                            elif long_absence:
                                reason = f"long absence ({frames_missing} > {max_reactivation_frames} frames)"
                            else:
                                reason = f"sim={match_similarity:.3f} < {replacement_threshold}"
                            logger.info(
                                f"[PENDING] {cam_prefix}Scheduling replacement verification for anchor #{matched_anchor.id} "
                                f"({reason})"
                            )
                    else:
                        # High similarity = same physical tray (REACTIVATED)
                        # Use EMA to smooth the embedding
                        if pending.last_embedding is not None:
                            matched_anchor.embedding = self._ema_embedding(
                                matched_anchor.embedding, pending.last_embedding
                            )
                            matched_anchor.embedding_last_refreshed = frame
                        self._emit_dish_event("REACTIVATED", {
                            "anchor_id": matched_anchor.id,
                            "frames_missing": frames_missing,
                            "spatial_score": None,
                            "embedding_similarity": match_similarity,
                            "combined_score": None,
                            "match_type": "pending_match",
                            "pending_id": pending_id,
                            "same_tray": True,
                        })
                else:
                    # No match - decide if retry or create anchor
                    cam_prefix = f"[{self.camera_name}] " if self.camera_name else ""
                    if pending.retry_count < self.pending_max_retries:
                        pending.retry_count += 1
                        pending.next_attempt_frame = frame + self.pending_retry_interval
                        logger.debug(
                            f"[PENDING] {cam_prefix}#{pending_id} no DORMANT match, scheduling retry "
                            f"{pending.retry_count}/{self.pending_max_retries} at frame {pending.next_attempt_frame}"
                        )
                    else:
                        # Max retries reached -> check for duplicate before creating anchor
                        # Verify IoU against all existing anchors to prevent duplicates
                        # IMPORTANT: Always use home_bbox (stable position) for duplicate check
                        is_duplicate = False
                        duplicate_overlap_threshold = 0.3
                        for anchor in self._anchors.values():
                            if anchor.state in (AnchorState.CONFIRMED, AnchorState.DORMANT):
                                # Always use home_bbox for duplicate detection
                                ref_box = anchor.home_bbox
                            else:
                                continue
                            iou = self._iou(pending.bbox, ref_box)
                            if iou >= duplicate_overlap_threshold:
                                logger.debug(
                                    f"[PENDING] {cam_prefix}#{pending_id} discarded as duplicate "
                                    f"(IoU={iou:.2f} with {anchor.state.value} anchor #{anchor.id})"
                                )
                                is_duplicate = True
                                break

                        if is_duplicate:
                            to_remove.append(pending_id)
                        else:
                            # Generate embedding if not already set (e.g., no DORMANT anchors to match against)
                            if pending.last_embedding is None and frame_bgr is not None:
                                crop = self._crop_from_frame(frame_bgr, pending.bbox)
                                if crop is not None and crop.size > 0:
                                    pending.last_embedding = self._single_embed_from_crop(crop)
                                    logger.debug(f"[PENDING] Generated initial embedding for #{pending_id}")

                            # Create new anchor
                            new_anchor = self._create_confirmed_anchor(
                                pending.bbox,
                                pending.class_id,
                                pending.confidence,
                                frame,
                                pending.last_embedding,
                                pending.first_seen_frame,
                                pending_id=pending_id,
                            )
                            matched_anchor_ids.add(new_anchor.id)
                            to_remove.append(pending_id)

        # Clean up processed pending detections
        for pid in to_remove:
            del self._pending[pid]

        return used_det_indices, matched_anchor_ids

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _lifecycle_unmatched(self, matched_ids: set, frame: int):
        """Handle anchors that were NOT matched in this frame."""
        to_destroy = []
        for aid, anchor in self._anchors.items():
            if aid in matched_ids:
                continue

            if anchor.state == AnchorState.CONFIRMED:
                gap = frame - anchor.last_seen_frame
                from shared.system.env import env as _env_dormant
                if gap > _env_dormant.ANCHOR_DORMANT_WINDOW:
                    anchor.state = AnchorState.DORMANT
                    anchor.disappeared_frame = anchor.last_seen_frame
                    if anchor.max_drift_from_home > self.drift_threshold_ratio:
                        anchor.moved_before_dormant = True

                    # Emit DORMANT event for dish logger
                    self._emit_dish_event("DORMANT", {
                        "anchor_id": aid,
                        "last_seen_frame": anchor.last_seen_frame,
                        "bbox": anchor.bbox.tolist() if hasattr(anchor.bbox, 'tolist') else list(anchor.bbox),
                        "home_bbox": anchor.home_bbox.tolist() if hasattr(anchor.home_bbox, 'tolist') else list(anchor.home_bbox),
                        "moved_before_dormant": anchor.moved_before_dormant,
                        "total_visible_frames": anchor.hits,
                    })

            # NOTE: TENTATIVE state is no longer used - replaced by pending system
            # Keeping check for backwards compatibility in case old anchors exist
            elif anchor.state == AnchorState.TENTATIVE:
                # Convert legacy TENTATIVE to CONFIRMED or destroy
                if anchor.hits >= self.confirmation_min_hits:
                    anchor.state = AnchorState.CONFIRMED
                else:
                    window_elapsed = frame - anchor.hit_window_start
                    if window_elapsed > self.confirmation_window:
                        to_destroy.append(aid)

            elif anchor.state == AnchorState.DORMANT:
                if anchor.disappeared_frame is not None:
                    dormant_time = frame - anchor.disappeared_frame
                    if dormant_time > self.dormant_patience:
                        to_destroy.append(aid)

        for aid in to_destroy:
            del self._anchors[aid]
            self._destroyed_ids.add(aid)

    # ------------------------------------------------------------------
    # Embedding helpers
    # ------------------------------------------------------------------

    def _ema_embedding(
        self,
        old: Optional[np.ndarray],
        new: np.ndarray,
    ) -> np.ndarray:
        """
        Actualiza embedding con EMA (Exponential Moving Average).

        Args:
            old: Embedding anterior (None si es el primero)
            new: Embedding nuevo

        Returns:
            Embedding actualizado y normalizado (vector unitario)
        """
        # Primera vez: solo normalizar
        if old is None:
            norm = np.linalg.norm(new)
            return new / norm if norm > 1e-8 else new

        # EMA: alpha * nuevo + (1 - alpha) * viejo
        alpha = self.embedding_ema_alpha
        blended = alpha * new + (1.0 - alpha) * old

        # Normalizar (importante para cosine similarity)
        norm = np.linalg.norm(blended)
        if norm > 1e-8:
            blended = blended / norm

        return blended

    def _process_replacement_verifications(
        self,
        frame: int,
        frame_bgr: Optional[np.ndarray],
    ) -> None:
        """
        Process replacement verification for anchors with pending verification.

        For each anchor with replacement_verification_pending:
        - If it's time to verify (frame >= replacement_verification_next_frame)
        - Take a fresh embedding from home_bbox
        - Compare with the original embedding (before the low-similarity match)
        - If similarity improved → cancel REPLACEMENT (restore old UUID)
        - If still low after max retries → confirm REPLACEMENT (emit event)
        """
        if frame_bgr is None or self.embedding_fn is None:
            return

        cam_prefix = f"[{self.camera_name}] " if self.camera_name else ""
        
        # Importamos el umbral correcto del entorno
        
        replacement_threshold = env.REPLACEMENT_SIMILARITY_THRESHOLD

        for anchor in self._anchors.values():
            if not anchor.replacement_verification_pending:
                continue
            if anchor.replacement_verification_next_frame is None:
                continue
            if frame < anchor.replacement_verification_next_frame:
                continue  # Not time yet

            # Time to verify - get fresh embedding from home_bbox
            crop = self._crop_from_frame(frame_bgr, anchor.home_bbox)
            if crop is None or crop.size == 0:
                # Can't get crop, schedule next attempt
                anchor.replacement_verification_next_frame = frame + self.replacement_verification_interval
                continue

            fresh_emb = self._single_embed_from_crop(crop)
            if fresh_emb is None:
                # Can't get embedding, schedule next attempt
                anchor.replacement_verification_next_frame = frame + self.replacement_verification_interval
                continue

            # Compare fresh embedding with original (before the low-similarity match)
            if anchor.replacement_original_embedding is None:
                # No original to compare, confirm replacement
                logger.warning(
                    f"[ANCHOR] {cam_prefix}No original embedding for anchor #{anchor.id}, confirming REPLACEMENT"
                )
                self._confirm_replacement(anchor, frame)
                continue

            similarity = self._cosine_similarity(fresh_emb, anchor.replacement_original_embedding)

            # FIX: Usar replacement_threshold (0.85) en lugar de dormant_reactivation (0.7)
            # para evitar cancelaciones erróneas por valores intermedios.
            if similarity >= replacement_threshold:
                # Similarity improved → NOT a replacement, cancel
                anchor.replacement_verification_pending = False
                anchor.replacement_verification_count = 0
                anchor.replacement_verification_next_frame = None
                # Restore old UUID
                anchor.tracker_exposed_uuid = anchor.replacement_old_uuid
                anchor.replacement_old_uuid = None
                anchor.replacement_original_embedding = None
                logger.info(
                    f"[ANCHOR] {cam_prefix}REPLACEMENT cancelled for anchor #{anchor.id} "
                    f"(similarity improved to {similarity:.3f} >= {replacement_threshold})"
                )
            else:
                # Still low similarity
                anchor.replacement_verification_count += 1
                if anchor.replacement_verification_count >= self.replacement_verification_max_retries:
                    # Max retries reached → confirm REPLACEMENT
                    logger.info(
                        f"[ANCHOR] {cam_prefix}REPLACEMENT confirmed for anchor #{anchor.id} "
                        f"after {anchor.replacement_verification_count} verifications "
                        f"(sim={similarity:.3f} still < {replacement_threshold})"
                    )
                    
                    # FIX: Ahora que es seguro, actualizamos el embedding oficial con el nuevo
                    anchor.embedding = fresh_emb.copy()
                    anchor.embedding_last_refreshed = frame
                    anchor.replacement_original_embedding = None
                    
                    self._confirm_replacement(anchor, frame, similarity)
                else:
                    # Schedule next verification
                    anchor.replacement_verification_next_frame = frame + self.replacement_verification_interval
                    logger.debug(
                        f"[ANCHOR] {cam_prefix}Verification {anchor.replacement_verification_count}/"
                        f"{self.replacement_verification_max_retries} for anchor #{anchor.id} "
                        f"(sim={similarity:.3f}), scheduling next..."
                    )

    def _confirm_replacement(self, anchor: "Anchor", frame: int, similarity: Optional[float] = None) -> None:
        """Confirm a replacement after verification retries exhausted."""
        cam_prefix = f"[{self.camera_name}] " if self.camera_name else ""

        # Clear verification state
        anchor.replacement_verification_pending = False
        anchor.replacement_verification_count = 0
        anchor.replacement_verification_next_frame = None

        # Mark as pending re-identification
        anchor.replacement_pending = True

        # Emit the event now
        self._emit_dish_event("LOW_SIMILARITY_REACTIVATION", {
            "anchor_id": anchor.id,
            "old_tracker_exposed_uuid": anchor.replacement_old_uuid,
            "new_tracker_exposed_uuid": anchor.tracker_exposed_uuid,
            "frames_missing": None,  # Not available at this point
            "similarity": similarity,
            "match_type": "verified_replacement",
        })

        # Clean up
        anchor.replacement_old_uuid = None
        anchor.replacement_original_embedding = None

    def _batch_embed(
        self,
        det_bboxes: np.ndarray,
        indices: List[int],
        frame_bgr: np.ndarray,
    ) -> Dict[int, np.ndarray]:
        """Extract crops, compute batch embeddings, return {det_idx: embedding}."""
        result: Dict[int, np.ndarray] = {}
        crops_pil: List[PILImage.Image] = []
        valid_indices: List[int] = []

        for det_idx in indices:
            crop = self._crop_from_frame(frame_bgr, det_bboxes[det_idx])
            if crop is not None and crop.size > 0:
                try:
                    pil_img = PILImage.fromarray(crop[:, :, ::-1])  # BGR → RGB
                    crops_pil.append(pil_img)
                    valid_indices.append(det_idx)
                except Exception:
                    continue

        if not crops_pil:
            return result

        try:
            embeddings = self.embedding_fn_batch(crops_pil)  # (N, dim)
            for i, det_idx in enumerate(valid_indices):
                if i < len(embeddings):
                    result[det_idx] = embeddings[i]
        except Exception as e:
            logger.warning(f"[ANCHOR] Batch embedding failed: {e}")
            # Fallback: try single embedding
            if self.embedding_fn is not None:
                for pil_img, det_idx in zip(crops_pil, valid_indices):
                    try:
                        result[det_idx] = self.embedding_fn(pil_img)
                    except Exception:
                        continue

        return result

    def _crop_from_frame(self, frame_bgr: np.ndarray, bbox_yolo: np.ndarray) -> Optional[np.ndarray]:
        """Scale bbox from YOLO coords to fullres and extract crop."""
        h, w = frame_bgr.shape[:2]
        sx = w / self.yolo_w
        sy = h / self.yolo_h
        x1 = max(0, int(bbox_yolo[0] * sx))
        y1 = max(0, int(bbox_yolo[1] * sy))
        x2 = min(w, int(bbox_yolo[2] * sx))
        y2 = min(h, int(bbox_yolo[3] * sy))
        if x2 <= x1 or y2 <= y1:
            return None
        return frame_bgr[y1:y2, x1:x2].copy()

    # ------------------------------------------------------------------
    # Output construction
    # ------------------------------------------------------------------

    def _build_output(
        self,
        original_detections: sv.Detections,
        matched_anchor_ids: set,
        det_class_ids: Optional[np.ndarray],
        frame: int,
    ) -> sv.Detections:
        """Build sv.Detections output with only CONFIRMED anchors matched this frame."""
        out_bboxes = []
        out_confs = []
        out_class_ids = []
        out_tracker_ids = []

        for aid in matched_anchor_ids:
            anchor = self._anchors.get(aid)
            if anchor is None or anchor.state != AnchorState.CONFIRMED:
                continue
            if anchor.last_seen_frame != frame:
                continue

            out_bboxes.append(anchor.bbox)
            out_confs.append(anchor.confidence)
            out_tracker_ids.append(anchor.id)

            # Find class_id from the detection that was matched to this anchor
            # Use raw_bbox proximity to find the original detection
            if det_class_ids is not None and len(det_class_ids) > 0:
                dists = np.sum((original_detections.xyxy - anchor.raw_bbox) ** 2, axis=1)
                closest = np.argmin(dists)
                out_class_ids.append(det_class_ids[closest])
            else:
                out_class_ids.append(0)

        if not out_bboxes:
            return self._empty_detections()

        return sv.Detections(
            xyxy=np.array(out_bboxes, dtype=np.float32),
            confidence=np.array(out_confs, dtype=np.float32),
            class_id=np.array(out_class_ids, dtype=int),
            tracker_id=np.array(out_tracker_ids, dtype=int),
        )

    @staticmethod
    def _empty_detections() -> sv.Detections:
        """Return empty Detections with tracker_id field."""
        return sv.Detections(
            xyxy=np.empty((0, 4), dtype=np.float32),
            confidence=np.empty(0, dtype=np.float32),
            class_id=np.empty(0, dtype=int),
            tracker_id=np.empty(0, dtype=int),
        )

    # ------------------------------------------------------------------
    # Geometry utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
        """Compute IoU between two [x1,y1,x2,y2] boxes."""
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
        area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    @staticmethod
    def _center_distance_ratio(box_a: np.ndarray, box_b: np.ndarray) -> float:
        """Center-to-center distance normalized by average bbox diagonal."""
        cx_a = (box_a[0] + box_a[2]) / 2.0
        cy_a = (box_a[1] + box_a[3]) / 2.0
        cx_b = (box_b[0] + box_b[2]) / 2.0
        cy_b = (box_b[1] + box_b[3]) / 2.0
        dist = np.sqrt((cx_a - cx_b) ** 2 + (cy_a - cy_b) ** 2)

        diag_a = np.sqrt((box_a[2] - box_a[0]) ** 2 + (box_a[3] - box_a[1]) ** 2)
        diag_b = np.sqrt((box_b[2] - box_b[0]) ** 2 + (box_b[3] - box_b[1]) ** 2)
        avg_diag = (diag_a + diag_b) / 2.0

        return dist / avg_diag if avg_diag > 0 else float("inf")

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two vectors."""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a < 1e-8 or norm_b < 1e-8:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))
