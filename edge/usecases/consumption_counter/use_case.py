import queue
import numpy as np
import supervision as sv

from usecases.consumption_counter.interaction_manager import TrayInteractionManager
from usecases.consumption_counter.bottle_analyzer import BottleTiltAnalyzer
from usecases.consumption_counter.tray_manager import DishIdManager
from usecases.consumption_counter.workers.tray_refresh_worker import TrayRefreshWorker
from usecases.consumption_counter.workers.tray_identification_worker import TrayIdentificationWorker
from usecases.consumption_counter.item_group_manager import ItemGroupManager
from usecases.consumption_counter.workers.item_group_identification_worker import ItemGroupIdentificationWorker
from usecases.consumption_counter.workers.item_group_refresh_worker import ItemGroupRefreshWorker
from usecases.consumption_counter.consumption_tracker import ItemGroupConsumptionTracker
from shared.events.event_sender_worker import EventsSenderWorker, Event, EventType
from shared.tracking.anchor_tracker import AnchorTracker
from shared.embedding.dinov3_feature_extractor import Dinov3FeatureExtractor
from shared.utils.draw import draw_image_with_supervision, draw_yolo_raw, get_visual_manager
from shared.utils.anomaly_detector import get_anomaly_detector
from shared.system.env import env
from shared.system.dish_logger import dish_logger
from shared.camera.preprocess import letterbox_params

from shared.logging_config import get_logger
logger = get_logger("mbo.usecase.consumption")

class UseCase:
    def __init__(self, cam: str, model_names, debug_show: bool, events_output_queue=None, embedding_client=None):
        """
        Initialize UseCase.

        Args:
            cam: Camera code identifier
            model_names: Dictionary mapping class_id to class name
            debug_show: Whether to show debug visualization
            events_output_queue: Optional external queue for events (multiprocessing mode).
                                 If None, creates internal EventsSenderWorker.
            embedding_client: Optional EmbeddingClient for GPU embeddings via main process.
                              If None, creates local Dinov3FeatureExtractor (legacy mode).
        """
        self.cam = cam
        self.model_names = model_names
        self.debug_show = debug_show
        self.iteration = 0
        self._debug_frame = None  # Frame anotado para visualización

        # 1. Shared Event Sender
        # In multiprocessing mode, use external queue; otherwise create internal worker
        if events_output_queue is not None:
            self.events_queue = events_output_queue
            self.events_sender = None  # Managed externally
        else:
            self.events_queue = queue.Queue(maxsize=256)
            self.events_sender = EventsSenderWorker(input_queue=self.events_queue, waiting_time_if_empty=1)
            self.events_sender.start()

        # Resolution attributes (initialized with defaults, updated in process())
        self._yolo_w = 576
        self._yolo_h = 320
        self._fullres_w = 576
        self._fullres_h = 320

        # 2. Asset Registry (Centralized Config)
        # Embedding functions for AnchorTracker callbacks
        # Use EmbeddingClient if provided, otherwise fallback to local DINOv3
        if embedding_client is not None:
            # New mode: use centralized EmbeddingService via queue
            embed_fn = embedding_client.embed
            embed_batch_fn = embedding_client.embed_batch
            logger.info(f"[UseCase][{cam}] Using EmbeddingClient for embeddings")
        else:
            # Legacy mode: load local DINOv3 extractor (uses more GPU memory)
            extractor = Dinov3FeatureExtractor()
            embed_fn = extractor.embed_from_pil
            embed_batch_fn = extractor.embed_batch_from_pil
            logger.info(f"[UseCase][{cam}] Using local Dinov3FeatureExtractor")

        # Local reference for closure capture in callbacks
        events_queue = self.events_queue

        def _dish_logger_callback(event_type: str, data: dict) -> None:
            """
            Callback for AnchorTracker to log dish events.

            Enriches raw anchor events with dish context (dish_id, dish_name, tracker_exposed_uuid)
            from DishIdManager and logs to the per-dish debug log files.
            """
            anchor_id = data.get("anchor_id")
            if anchor_id is None:
                return

            # Look up dish info from DishIdManager
            dish_id = DishIdManager.get_dish_id_for_tray(cam, anchor_id)
            dish_name = DishIdManager.get_dish_name_for_tray(cam, anchor_id)
            known_dish = DishIdManager.get_dish_known_for_tray(cam, anchor_id)
            tracker_exposed_uuid = DishIdManager.get_tracker_exposed_uuid_for_tray(cam, anchor_id) or ""

            # Default values for unknown dishes
            if dish_id is None:
                dish_id = None
                dish_name = None
                known_dish = False

            if event_type == "CREATED":
                dish_logger.log_created(
                    cam_code=cam,
                    dish_id=dish_id,
                    dish_name=dish_name,
                    known_dish=known_dish,
                    anchor_id=anchor_id,
                    tracker_exposed_uuid=tracker_exposed_uuid,
                    bbox=data.get("bbox"),
                    confidence=data.get("confidence", 0.0),
                    frame=data.get("frame", 0),
                    pending_id=data.get("pending_id"),
                )
            elif event_type == "DORMANT":
                dish_logger.log_dormant(
                    cam_code=cam,
                    dish_id=dish_id,
                    dish_name=dish_name,
                    known_dish=known_dish,
                    anchor_id=anchor_id,
                    tracker_exposed_uuid=tracker_exposed_uuid,
                    last_frame=data.get("last_seen_frame", 0),
                    bbox=data.get("bbox"),
                    home_bbox=data.get("home_bbox"),
                    moved_before=data.get("moved_before_dormant", False),
                    total_visible_frames=data.get("total_visible_frames", 0),
                )
            elif event_type == "REACTIVATED":
                dish_logger.log_reactivated(
                    cam_code=cam,
                    dish_id=dish_id,
                    dish_name=dish_name,
                    known_dish=known_dish,
                    anchor_id=anchor_id,
                    tracker_exposed_uuid=tracker_exposed_uuid,
                    frames_missing=data.get("frames_missing", 0),
                    embedding_similarity=data.get("embedding_similarity"),
                    same_tray=True,  # Reactivation means same tray
                )
            elif event_type == "PENDING_MATCH_ATTEMPT":
                dish_logger.log_pending_attempt(
                    cam_code=cam,
                    pending_id=data.get("pending_id", 0),
                    retry_count=data.get("retry_count", 0),
                    hits=data.get("hits", 0),
                    dormant_candidates=data.get("dormant_candidates", []),
                    best_match=data.get("best_match"),
                    result=data.get("result", "UNKNOWN"),
                )
            elif event_type == "LOW_SIMILARITY_REACTIVATION":
                # AnchorTracker detected DORMANT reactivation with low similarity
                # Mark for re-identification and pass metadata for deferred TRAY_REPLACEMENT
                old_tracker_exposed_uuid = data.get("old_tracker_exposed_uuid") or ""
                new_tracker_exposed_uuid = data.get("new_tracker_exposed_uuid", "")
                frames_missing = data.get("frames_missing", 0)
                similarity = data.get("similarity")

                # Pass metadata to DishIdManager for deferred TRAY_REPLACEMENT event
                # (will be emitted after identification completes with dish_id)
                DishIdManager.mark_for_reidentification(
                    cam, anchor_id, new_tracker_exposed_uuid,
                    similarity=similarity,
                    frames_missing=frames_missing,
                    old_tracker_exposed_uuid=old_tracker_exposed_uuid,
                )
                sim_str = f"{similarity:.3f}" if similarity is not None else "N/A"
                logger.info(
                    f"[LOW_SIM_REACTIVATION] Forzando re-identificación anchor #{anchor_id} "
                    f"(similarity={sim_str}, frames_missing={frames_missing})"
                )
                # NOTE: TRAY_REPLACEMENT event will be emitted by DishIdManager
                # in update_tray_identification() after dish_id is known

        def _make_anchor_tracker(activation_threshold: float) -> AnchorTracker:
            return AnchorTracker(
                spatial_weight=env.ANCHOR_SPATIAL_WEIGHT,
                appearance_weight=env.ANCHOR_APPEARANCE_WEIGHT,
                match_threshold=env.ANCHOR_MATCH_THRESHOLD,
                max_distance_ratio=env.TRAY_REID_MAX_DISTANCE_RATIO,
                track_activation_threshold=activation_threshold,
                confirmation_min_hits=env.ANCHOR_CONFIRMATION_MIN_HITS,
                confirmation_window=env.ANCHOR_CONFIRMATION_WINDOW,
                dormant_patience=env.TRAY_HISTORY_REID_MAX_FRAMES,
                drift_threshold_ratio=env.TRAY_DRIFT_THRESHOLD_RATIO,
                home_stability_frames=env.TRAY_HOME_STABILITY_FRAMES,
                bbox_smoothing_alpha=env.ANCHOR_BBOX_SMOOTHING_ALPHA,
                embedding_fn=embed_fn,
                embedding_fn_batch=embed_batch_fn,
                embedding_refresh_interval=env.ANCHOR_EMBEDDING_REFRESH_INTERVAL,
                embedding_ema_alpha=env.ANCHOR_EMBEDDING_EMA_ALPHA,
                yolo_resolution=(self._yolo_w, self._yolo_h),
                # Pending identification system
                pending_retry_interval=env.PENDING_RETRY_INTERVAL,
                pending_max_retries=env.PENDING_MAX_RETRIES,
                pending_max_missing_frames=env.PENDING_MAX_MISSING_FRAMES,
                pending_position_threshold=env.PENDING_POSITION_THRESHOLD,
                # Camera identifier for logging
                camera_name=cam,
                # Dish logger callback for per-dish debug logging
                dish_logger_callback=_dish_logger_callback,
            )

        self.assets = {
            "tray": {
                "manager": DishIdManager,
                "id_key": "tray_id",
                "live_key": "live_trays",
                "ident_queue": queue.Queue(maxsize=32),
                "refresh_queue": queue.Queue(maxsize=64),
                "seen_ids": set(),
                "tracker": _make_anchor_tracker(env.TRAY_TRACK_ACTIVATION_THRESHOLD),
            },
            "bottle": {
                "manager": DishIdManager,
                # Note: Uses "tray_id" and "live_trays" for compatibility with DishIdManager interface
                # which handles both trays and bottles uniformly (distinguished by asset_type param)
                "id_key": "tray_id",
                "live_key": "live_trays",
                "ident_queue": queue.Queue(maxsize=32),
                "refresh_queue": queue.Queue(maxsize=64),
                "seen_ids": set(),
                "tracker": _make_anchor_tracker(env.GRAB_TRACK_ACTIVATION_THRESHOLD),
            }
        }

        # 3. Start Specific Workers (both tray and bottle use the same worker types)
        self.tray_ident_worker = TrayIdentificationWorker(input_queue=self.assets["tray"]["ident_queue"], events_queue=self.events_queue)
        self.tray_refresh_worker = TrayRefreshWorker(input_queue=self.assets["tray"]["refresh_queue"])
        self.bottle_ident_worker = TrayIdentificationWorker(input_queue=self.assets["bottle"]["ident_queue"], events_queue=self.events_queue)
        self.bottle_refresh_worker = TrayRefreshWorker(input_queue=self.assets["bottle"]["refresh_queue"])

        # Item Group Identification & Refresh
        self.item_group_ident_queue = queue.Queue(maxsize=32)
        self.item_group_refresh_queue = queue.Queue(maxsize=64)
        self.item_group_ident_worker = ItemGroupIdentificationWorker(input_queue=self.item_group_ident_queue, events_queue=self.events_queue)
        self.item_group_refresh_worker = ItemGroupRefreshWorker(input_queue=self.item_group_refresh_queue)

        for worker in [self.tray_ident_worker, self.bottle_ident_worker, self.tray_refresh_worker, self.bottle_refresh_worker, self.item_group_ident_worker, self.item_group_refresh_worker]:
            worker.start()

        # 4. Class IDs and Analyzer
        # Nota: algunas clases pueden no existir en el modelo (dish, spoon) - usar -1 como fallback
        self.ids = self.get_class_ids(self.model_names, "touch", "tray", "dish", "spoon", "tong", "dispenser", "bottle", "item")
        self.tray_interaction_manager = TrayInteractionManager(
            cam_code=cam, events_queue=self.events_queue,
            TOUCH_ID=self.ids.get("touch", -1), SPOON_ID=self.ids.get("spoon", -1), TRAY_ID=self.ids.get("tray", -1),
            TONG_ID=self.ids.get("tong", -1), DISPENSER_ID=self.ids.get("dispenser", -1),
            hand_min_region_in_tray_ratio=0.10,  # 30% default is too strict for hand-only (no utensil)
            hand_displacement_frac=0.02,          # 5% diagonal too aggressive; 2% ~5px for 250px tray
            event_cooldown_frames=25,             # 45 frames blocked rapid consecutive touches
            touch_cooldown_frames=25,
            touch_grace_frames=12,                # 6 frames (240ms) too short for momentary tracking loss
        )

        self.bottle_interaction_manager = BottleTiltAnalyzer(
            cam_code=cam,
            events_queue=self.events_queue,
            BOTTLE_ID=self.ids.get("bottle", -1),
            TOUCH_ID=self.ids.get("touch", -1)
        )

        self.item_group_consumption_tracker = ItemGroupConsumptionTracker(
            cam_code=cam,
            events_queue=self.events_queue
        )

        # Dedicated tracker for touch (hands) — isolated to prevent ByteTrack
        # from stealing touch detections for guest/tong/worker tracks via IoU.
        # Uses permissive params: low IoU threshold (hands move fast between frames).
        self.touch_tracker = sv.ByteTrack(
            track_activation_threshold=env.TOUCH_TRACK_ACTIVATION_THRESHOLD,
            lost_track_buffer=env.TOUCH_LOST_TRACK_BUFFER,
            minimum_matching_threshold=env.TOUCH_MINIMUM_MATCHING_THRESHOLD,
            minimum_consecutive_frames=env.TOUCH_MINIMUM_CONSECUTIVE_FRAMES
        )

        # Tracker for remaining other classes (tong, guest, worker, dish)
        self.other_tracker = sv.ByteTrack(
            track_activation_threshold=env.OTHER_TRACK_ACTIVATION_THRESHOLD,
            lost_track_buffer=env.OTHER_LOST_TRACK_BUFFER,
            minimum_matching_threshold=env.OTHER_MINIMUM_MATCHING_THRESHOLD,
            minimum_consecutive_frames=env.OTHER_MINIMUM_CONSECUTIVE_FRAMES
        )

    def _letterbox_params(self):
        """(scale, padx, pady) entre full-res y el frame YOLO letterboxeado.
        Mismo cálculo que en shared.camera.preprocess.letterbox_gray.
        """
        return letterbox_params(self._fullres_w, self._fullres_h, self._yolo_w, self._yolo_h)

    def scale_bbox_to_fullres(self, bbox_xyxy):
        """
        Scale bbox(es) desde el frame YOLO letterboxeado al full-res original.

        Args:
            bbox_xyxy: [x1,y1,x2,y2] o np.ndarray (N,4)

        Returns:
            list [x1,y1,x2,y2] (single) o np.ndarray (N,4) int (batch)
        """
        scale, padx, pady = self._letterbox_params()
        offset = np.array([padx, pady, padx, pady], dtype=np.float32)
        arr = np.asarray(bbox_xyxy, dtype=np.float32)
        out = (arr - offset) / scale
        if arr.ndim == 1:
            return out.astype(int).tolist()
        return out.astype(int)

    def scale_bbox_to_yolo(self, bbox_xyxy):
        """
        Scale bbox(es) desde full-res al frame YOLO letterboxeado.

        Args:
            bbox_xyxy: [x1,y1,x2,y2] o np.ndarray (N,4)

        Returns:
            list [x1,y1,x2,y2] (single) o np.ndarray (N,4) int (batch)
        """
        scale, padx, pady = self._letterbox_params()
        offset = np.array([padx, pady, padx, pady], dtype=np.float32)
        arr = np.asarray(bbox_xyxy, dtype=np.float32)
        out = arr * scale + offset
        if arr.ndim == 1:
            return out.astype(int).tolist()
        return out.astype(int)

    @staticmethod
    def _suppress_contained_detections(detections: sv.Detections) -> sv.Detections:
        """
        Elimina detecciones duplicadas del mismo objeto donde una bbox está contenida
        dentro de otra de la misma clase. Conserva la de mayor confianza; si no hay
        confianza disponible, conserva la más grande.
        """
        if len(detections) <= 1:
            return detections

        boxes = detections.xyxy
        class_ids = detections.class_id
        confs = detections.confidence
        has_conf = confs is not None
        keep = np.ones(len(detections), dtype=bool)

        for i in range(len(detections)):
            if not keep[i]:
                continue
            for j in range(i + 1, len(detections)):
                if not keep[j]:
                    continue
                if class_ids[i] != class_ids[j]:
                    continue

                bi, bj = boxes[i], boxes[j]
                i_contains_j = bi[0] <= bj[0] and bi[1] <= bj[1] and bi[2] >= bj[2] and bi[3] >= bj[3]
                j_contains_i = bj[0] <= bi[0] and bj[1] <= bi[1] and bj[2] >= bi[2] and bj[3] >= bi[3]

                if not i_contains_j and not j_contains_i:
                    continue

                # Decidir cuál eliminar: menor confianza pierde
                if has_conf:
                    if confs[i] >= confs[j]:
                        keep[j] = False
                    else:
                        keep[i] = False
                        break
                else:
                    # Sin confianza: eliminar la contenida (más pequeña)
                    if i_contains_j:
                        keep[j] = False
                    else:
                        keep[i] = False
                        break

        return detections[keep]

    def _scale_item_groups_to_yolo(self, item_groups):
        """
        Scale item_groups coordinates from full-res to YOLO for visualization.

        Args:
            item_groups: List of group dicts with 'bbox' and 'centroids' in fullres coords

        Returns:
            List of group dicts with coordinates scaled to YOLO resolution
        """
        if not item_groups:
            return item_groups

        scaled_groups = []
        for group in item_groups:
            scaled_group = group.copy()

            # Scale bbox
            if 'bbox' in group and len(group['bbox']) == 4:
                scaled_group['bbox'] = self.scale_bbox_to_yolo(group['bbox'])

            # Scale centroids (letterbox: scale + offset)
            if 'centroids' in group:
                scale, padx, pady = self._letterbox_params()
                scaled_group['centroids'] = [
                    (int(cx * scale + padx), int(cy * scale + pady))
                    for cx, cy in group['centroids']
                ]

            scaled_groups.append(scaled_group)

        return scaled_groups

    # Obtener IDS de clases de objetos detectados por YOLO
    @staticmethod
    def get_class_ids(names_dict, *wanted):
        out = {}
        for w in wanted:
            lw = w.lower()
            for cid, cname in names_dict.items():
                if str(cname).lower() == lw:
                    out[w] = int(cid)
                    break
        return out

    def process_detections(self, frame_yolo, frame_fullres, detections: sv.Detections, frame_idx: int = None):
        """
        Process pre-extracted detections (for multiprocessing mode).

        Args:
            frame_yolo: YOLO resolution frame for visualization
            frame_fullres: Full resolution frame for crops/embeddings
            detections: sv.Detections object with xyxy, confidence, class_id
            frame_idx: Optional frame index (uses self.iteration if None)
        """
        if frame_idx is not None:
            self.iteration = frame_idx

        # Store resolutions for bbox scaling
        self._yolo_h, self._yolo_w = frame_yolo.shape[:2]
        self._fullres_h, self._fullres_w = frame_fullres.shape[:2]

        # Use the same processing logic as process()
        self._process_detections_internal(frame_yolo, detections, frame_fullres)

    def process(self, frame, results, frame_fullres=None):
        """
        Process detections from YOLO.

        Args:
            frame: YOLO resolution frame (576x320) for visualization
            results: YOLO detection results
            frame_fullres: Original resolution frame for high-quality crops/embeddings
        """
        # Store resolutions for bbox scaling
        self._yolo_h, self._yolo_w = frame.shape[:2]
        if frame_fullres is not None:
            self._fullres_h, self._fullres_w = frame_fullres.shape[:2]
        else:
            # Fallback: use YOLO frame if no fullres provided
            frame_fullres = frame
            self._fullres_h, self._fullres_w = self._yolo_h, self._yolo_w

        detections_all = sv.Detections.from_ultralytics(results[0])
        self._process_detections_internal(frame, detections_all, frame_fullres)
        self.iteration += 1

    def _process_detections_internal(self, frame, detections_all: sv.Detections, frame_fullres):
        """
        Internal method to process detections (used by both process() and process_detections()).

        Args:
            frame: YOLO resolution frame for visualization
            detections_all: sv.Detections with all detections
            frame_fullres: Full resolution frame for crops/embeddings
        """
        # --- DETECCIÓN DE ANOMALÍAS (cruce entre cámaras) ---
        # Actualiza firma de detecciones típicas y detecta si las detecciones actuales
        # no corresponden a esta cámara (posiblemente de otra cámara por bug de batch)
        if len(detections_all) > 0 and detections_all.xyxy is not None:
            detector = get_anomaly_detector()
            frame_shape = (frame.shape[0], frame.shape[1])

            # Actualizar firma cada frame (usa EMA muy lento)
            detector.update_signature(
                cam_name=self.cam,
                detections_xyxy=detections_all.xyxy,
                frame_shape=frame_shape,
                frame_idx=self.iteration
            )

            # Verificar anomalía cada 10 frames para reducir overhead
            if self.iteration % 10 == 0:
                # Recopilar estado de trackers para el snapshot
                extra_state = {
                    "tray_tracker_anchors": len(self.assets["tray"]["tracker"]._anchors),
                    "bottle_tracker_anchors": len(self.assets["bottle"]["tracker"]._anchors),
                    "touch_tracker_tracks": len(self.touch_tracker.tracked_tracks) if hasattr(self.touch_tracker, 'tracked_tracks') else 0,
                    "det_fingerprint": int(detections_all.xyxy.sum()) % 100000,
                    "frame_fingerprint": int(frame[:10, :10].sum()) % 100000 if frame is not None else 0,
                }

                detector.check_for_anomaly(
                    cam_name=self.cam,
                    detections_xyxy=detections_all.xyxy,
                    frame_shape=frame_shape,
                    frame_idx=self.iteration,
                    frame_yolo=frame,
                    extra_state=extra_state
                )

        # 1. Create Masks (guard contra class_id=None en detecciones vacías)
        n_det = len(detections_all)
        touch_cls_id = self.ids.get("touch", -1)
        if detections_all.class_id is None or n_det == 0:
            _empty = np.zeros(n_det, dtype=bool)
            mask_tray = mask_bottle = mask_item = mask_touch = mask_other = _empty
        else:
            mask_tray = (detections_all.class_id == self.ids.get("tray", -1)) | (detections_all.class_id == self.ids.get("dispenser", -1))
            mask_bottle = (detections_all.class_id == self.ids.get("bottle", -1))
            mask_item = (detections_all.class_id == self.ids.get("item", -1))
            mask_touch = (detections_all.class_id == touch_cls_id) if touch_cls_id != -1 else np.zeros(n_det, dtype=bool)
            mask_other = ~mask_tray & ~mask_bottle & ~mask_item & ~mask_touch

        # 2. Update Trackers
        tray_tracks = self.assets["tray"]["tracker"].update_with_detections(detections_all[mask_tray], frame_bgr=frame_fullres)
        bottle_tracks = self.assets["bottle"]["tracker"].update_with_detections(detections_all[mask_bottle], frame_bgr=frame_fullres)
        touch_tracks = self.touch_tracker.update_with_detections(detections_all[mask_touch])
        other_only_tracks = self.other_tracker.update_with_detections(detections_all[mask_other])

        # Offset other_only tracker IDs to avoid collisions with touch tracker IDs
        # Touch IDs: 1, 2, 3, ...  Other IDs: 100001, 100002, ...
        if len(other_only_tracks) > 0 and other_only_tracks.tracker_id is not None:
            other_only_tracks.tracker_id = other_only_tracks.tracker_id + 100000

        # Merge touch + other for downstream consumers
        other_tracks = sv.Detections.merge([t for t in [touch_tracks, other_only_tracks] if len(t) > 0])

        # 2a. Suprimir detecciones duplicadas (misma clase, bbox contenida en otra)
        other_tracks = self._suppress_contained_detections(other_tracks)
        tray_tracks = self._suppress_contained_detections(tray_tracks)
        bottle_tracks = self._suppress_contained_detections(bottle_tracks)
        
        # 2b. Process Item Groups (separate from bottle tracker)
        item_detections = detections_all[mask_item]
        # Scale item boxes from YOLO to full-res coordinates (vectorizado)
        if len(item_detections) > 0:
            item_boxes_fullres_arr = self.scale_bbox_to_fullres(item_detections.xyxy)
            item_boxes_fullres = [tuple(row) for row in item_boxes_fullres_arr]
        else:
            item_boxes_fullres = []
        item_groups = ItemGroupManager.process_item_detections(
            cam_code=self.cam,
            item_boxes=item_boxes_fullres,
            frame_bgr=frame_fullres,
            frame_idx=self.iteration,
            identification_queue=self.item_group_ident_queue
        )

        # 2c. Process Item Group Refresh (periodic re-identification)
        ItemGroupManager.process_refresh_counters(
            refresh_queue=self.item_group_refresh_queue,
            frame_bgr=frame_fullres,
            cam_code=self.cam,
            frame_idx=self.iteration
        )

        # 3. Execute Asset Logic (The Refactored Part)
        self._run_asset_pipeline(frame, tray_tracks, "tray", frame_fullres=frame_fullres)
        self._run_asset_pipeline(frame, bottle_tracks, "bottle", frame_fullres=frame_fullres)

        # 4. Consumption Analysis
        # Tray consumption (utensil + hand, unified via ROI-based sticky logic)
        self.tray_interaction_manager.step(
            tray_tracks, other_tracks, self.iteration,
            names=self.model_names,
            tray_tracker=self.assets["tray"]["tracker"]
        )

        # Collect visual events for drawing (votes/intersections and consumptions)
        interaction_events = self.tray_interaction_manager.pop_events()
        if self.debug_show:
            visual_manager = get_visual_manager(self.cam)

            # Filter vote events (active intersections) for yellow highlight
            vote_events = [e for e in interaction_events if e.get("type") == "vote"]
            visual_manager.set_frame_intersections(vote_events)

            # Filter consumption events for "CONSUMIDO" messages
            for ev in interaction_events:
                if ev.get("type") == "consumption":
                    visual_manager.add_consumption_event(ev)

        # Bottle consumption (bottle + hand only)
        bottle_context_tracks = sv.Detections.merge([t for t in [bottle_tracks, other_tracks] if len(t) > 0])
        self.bottle_interaction_manager.step(bottle_context_tracks, self.iteration)

        # Item Group consumption (hand taking individual items)
        if item_groups and other_tracks is not None and len(other_tracks) > 0:
            touch_mask = other_tracks.class_id == self.ids.get("touch", -1)
            touch_dets = other_tracks[touch_mask]
            if len(touch_dets) > 0:
                touch_boxes_fullres = [
                    self.scale_bbox_to_fullres(box) for box in touch_dets.xyxy
                ]
                self.item_group_consumption_tracker.step(
                    touch_boxes_fullres=touch_boxes_fullres,
                    item_groups=item_groups,
                    frame_idx=self.iteration
                )

        # 5. Visualization (DEBUG_SHOW)
        if self.debug_show:
            # Full annotations with IDs, names, consumption points, etc.
            self._add_class_names_to_tracks(tray_tracks)
            self._add_class_names_to_tracks(bottle_tracks)
            self._add_class_names_to_tracks(other_tracks)
            all_tracks = sv.Detections.merge([t for t in [tray_tracks, bottle_tracks, other_tracks] if len(t) > 0])
            item_groups_yolo = self._scale_item_groups_to_yolo(item_groups)
            draw_frame = draw_image_with_supervision(frame, all_tracks, self.cam, self.iteration, item_groups=item_groups_yolo)

            # Añadir marca de cámara para diagnóstico de cruce entre cámaras
            import cv2
            cv2.putText(
                draw_frame,
                f"CAM:{self.cam}",
                (10, draw_frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),  # Amarillo
                1
            )

            # Store for display_queue
            self._debug_frame = draw_frame

    def _run_asset_pipeline(self, frame, tracks, asset_type, frame_fullres=None):
        """Standardized pipeline for any asset (tray, bottle, etc.)

        Args:
            frame: YOLO resolution frame (for fallback)
            tracks: Detection tracks from ByteTrack
            asset_type: "tray" or "bottle"
            frame_fullres: Original resolution frame for high-quality crops
        """
        cfg = self.assets[asset_type]
        manager = cfg["manager"]

        # Use fullres frame for crops/embeddings, fallback to YOLO frame
        crop_frame = frame_fullres if frame_fullres is not None else frame

        # A. Gather Live Data — índice original preservado para acceder a tracks.xyxy
        tracker = cfg["tracker"]
        live_ids = []
        live_indices = []  # Índices originales en tracks para acceder a xyxy
        if tracks.tracker_id is not None:
            for i, tid_raw in enumerate(tracks.tracker_id):
                if tid_raw is not None:
                    live_ids.append(int(tid_raw))
                    live_indices.append(i)

        # B. Sync _TRAY_STATE with AnchorTracker (replaces cleanup_disappeared + deduplicate)
        try:
            manager.sync_with_tracker(
                tracker=tracker,
                cam_code=self.cam,
                live_anchor_ids=set(live_ids),
                frame_idx=self.iteration,
            )
        except Exception as e:
            logger.error(f"Error in {asset_type} sync_with_tracker: {e}")

        # B.1. Drain completed replacements and clear replacement_pending in tracker
        try:
            completed = manager.drain_completed_replacements()
            for comp_cam, comp_anchor_id in completed:
                if str(comp_cam) == str(self.cam):
                    tracker.clear_replacement_pending(comp_anchor_id)
        except Exception as e:
            logger.error(f"Error draining completed replacements: {e}")

        # NOTE: Replacement detection is now handled by AnchorTracker via REPLACEMENT event
        # (see _dish_logger_callback for handler)

        # Clean seen_ids of destroyed anchors (expired TENTATIVE/DORMANT)
        destroyed = tracker.get_destroyed_anchor_ids()
        if destroyed:
            cfg["seen_ids"] -= destroyed

        # C. Enqueue New Tracks for Identification
        for idx, tid in zip(live_indices, live_ids):
            if tid not in cfg["seen_ids"]:
                # Obtener embedding y home_bbox del AnchorTracker (consistentes)
                anchor_state = tracker.get_anchor_state(tid)
                embedding = anchor_state.get("embedding") if anchor_state else None
                if embedding is None:
                    logger.debug(f"[{asset_type.upper()}] Anchor #{tid} sin embedding, skipping")
                    continue

                # Usar home_bbox del anchor (consistente con embedding)
                home_bbox = anchor_state.get("home_bbox")
                if home_bbox is None:
                    logger.debug(f"[{asset_type.upper()}] Anchor #{tid} sin home_bbox, skipping")
                    continue
                bbox_yolo = home_bbox.tolist() if hasattr(home_bbox, 'tolist') else list(home_bbox)

                manager.enqueue_identification(
                    identification_queue=cfg["ident_queue"],
                    events_queue=self.events_queue,
                    frame_bgr=crop_frame,
                    bbox_xyxy=bbox_yolo,  # home_bbox (consistente con embedding)
                    tray_id=tid,
                    cam_code=self.cam,
                    frame_idx=self.iteration,
                    embedding=embedding,  # Embedding del AnchorTracker
                    asset_type=asset_type,
                    tracker_exposed_uuid=anchor_state.get("tracker_exposed_uuid"),  # UUID from AnchorTracker
                )
                cfg["seen_ids"].add(tid)
            else:
                # Check if this track needs re-identification (marked by REPLACEMENT callback)
                if manager.needs_reidentification(self.cam, tid):
                    # Obtener embedding y home_bbox del AnchorTracker
                    anchor_state = tracker.get_anchor_state(tid)
                    embedding = anchor_state.get("embedding") if anchor_state else None
                    if embedding is None:
                        logger.debug(f"[{asset_type.upper()}] Anchor #{tid} sin embedding para reident, skipping")
                        continue

                    # Usar home_bbox del anchor (consistente con embedding)
                    home_bbox = anchor_state.get("home_bbox")
                    if home_bbox is None:
                        logger.debug(f"[{asset_type.upper()}] Anchor #{tid} sin home_bbox para reident, skipping")
                        continue
                    bbox_yolo = home_bbox.tolist() if hasattr(home_bbox, 'tolist') else list(home_bbox)

                    manager.enqueue_reidentification(
                        identification_queue=cfg["ident_queue"],
                        events_queue=self.events_queue,
                        frame_bgr=crop_frame,
                        bbox_xyxy=bbox_yolo,
                        tray_id=tid,
                        cam_code=self.cam,
                        frame_idx=self.iteration,
                        embedding=embedding,  # Embedding del AnchorTracker
                        asset_type=asset_type
                    )

        # D. Prune old inactive entries (every 1000 frames)
        if self.iteration > 0 and self.iteration % 1000 == 0:
            manager._prune_history(self.cam, self.iteration)

        # E. Process Refresh
        if len(tracks) > 0:
            # Pasar tracks como tray_tracks o bottle_tracks según el tipo de asset
            tracks_kwargs = {"tray_tracks": tracks} if asset_type == "tray" else {"bottle_tracks": tracks}
            manager.process_refresh_counters(
                refresh_queue=cfg["refresh_queue"],
                frame_bgr=crop_frame,
                live_trays=live_ids,
                cam_code=self.cam,
                ident_queue=cfg["ident_queue"],
                tracker=tracker,  # Pasar tracker para obtener embeddings
                **tracks_kwargs
            )

    def _add_class_names_to_tracks(self, tracks: sv.Detections):
        """Add class_name to tracks data based on class_id (lost during tracker update)."""
        if tracks is None or len(tracks) == 0 or tracks.class_id is None:
            return

        if not hasattr(tracks, 'data') or tracks.data is None:
            tracks.data = {}

        class_names = [
            self.model_names.get(int(cid), f"class_{cid}") for cid in tracks.class_id
        ]
        tracks.data["class_name"] = class_names

    def get_debug_frame(self):
        """Return the last annotated frame for display_queue.

        Called by CameraWorker after process_detections() to send
        the annotated frame to the display queue for Foxglove streaming.
        """
        frame = self._debug_frame
        self._debug_frame = None  # Clear after reading
        return frame