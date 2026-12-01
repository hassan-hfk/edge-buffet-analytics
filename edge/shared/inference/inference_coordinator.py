"""
Unified Inference Coordinator for multiprocessing architecture.
Handles YOLO batch inference and distributes results to camera workers.

Supports both Buffet and Restaurant services with optional scale integration.

Moved from services/buffet/workers/coordinator.py for unified usage.
"""
import multiprocessing as mp
import time
import threading
from typing import List, Dict, Optional
import numpy as np

from shared.logging_config import get_logger
logger = get_logger("mbo.inference")
from shared.system.env import env
from shared.detection.yolo_wrapper import YoloWrapper
from shared.runtime import RuntimeConfig
from shared.camera import RecorderFactory
from core.inference import EmbeddingService
from shared.inference.camera_worker import CameraWorker, WorkerConfig
from shared.inference import DetectionPacket
from shared.events.event_sender_worker import EventsSenderWorker
from shared.utils.fps_logger import FPSLogger


# Use cases cuyo process_detections lee frame_fullres (crops/embeddings a
# resolución original). El resto (people_counter, showcooking, weighing) solo
# usa frame_yolo, así que enviarles el frame fullres (~6-12 MB en cámaras 4MP)
# por la mp.Queue es serialización pura desperdiciada. Ver DetectionPacket.
_USECASES_NEED_FULLRES = frozenset({"consumption_counter", "passout"})


class InferenceCoordinator:
    """
    Main coordinator that handles YOLO inference and distributes to workers.

    Args:
        cameras_config: List of camera configurations from backend
        scales_config: Optional list of scale configurations (for Restaurant)
        num_workers: Number of worker processes
        runtime: RuntimeConfig from orchestrator (platform, GPU device, recorder backend)
    """

    def __init__(
        self,
        cameras_config: List[dict],
        scales_config: List[dict] = None,
        num_workers: int = 3,
        runtime: RuntimeConfig = None,
        iot_logger=None,
        gated_cameras=None,
        log_queue=None,
        service_kind: str = "buffet",
    ):
        self.cameras_config = cameras_config
        self.scales_config = scales_config or []
        self.num_workers = num_workers
        self.runtime = runtime
        # Identifica al servicio que hospeda este coordinator. Se propaga al
        # WorkerConfig y de ahí al use case (p.ej. "restaurant" → passout en
        # modo vision-only).
        self.service_kind = service_kind
        # Optional IoT logger (DEBUG_SHOW): owned by the service entry.
        # Used to tap scale readings and expose camera video as MCAP channels.
        self._iot_logger = iot_logger
        # Phase 5: shared mp.Queue used by workers to ship logs to main.
        # None when MCAP wiring isn't active (workers fall back to stderr).
        self._log_queue = log_queue

        # Camera gating: cada camara gateada pertenece a una puerta ("buffet",
        # "restaurant"), y cada puerta se abre/cierra con los turnos de SU
        # servicio. Acepta dict {cam: gate} o, por compatibilidad, una lista de
        # nombres (que se asigna entera a la puerta "buffet").
        if isinstance(gated_cameras, dict):
            self._gated_cameras: Dict[str, str] = dict(gated_cameras)
        else:
            self._gated_cameras = {cam: "buffet" for cam in (gated_cameras or [])}
        # Puerta -> habilitada. Controlado por el ServiceRunner.
        self._gates_enabled: Dict[str, bool] = {
            gate: True for gate in set(self._gated_cameras.values())
        }

        # Build usecase_types mapping and station_id -> cam_name mapping
        self.usecase_types: Dict[str, str] = {}
        self._station_to_cam: Dict[str, str] = {}  # station_id -> cam_name
        # cam_name -> "buffet"|"restaurant"; en Unified mezclamos ambos.
        # Si la config no marca el campo, hereda del service_kind global.
        self.camera_service_kinds: Dict[str, str] = {}
        for cfg in cameras_config:
            cam_name = cfg.get('camera_name', f"cam{cfg.get('camera_id', 0)}")
            self.usecase_types[cam_name] = cfg.get('camera_usecase', 'consumption_counter')
            self.camera_service_kinds[cam_name] = cfg.get('service_kind', service_kind)
            # Map station_id to cam_name (for scale weight lookup)
            station_id = cfg.get('station_id')
            if station_id:
                self._station_to_cam[station_id] = cam_name

        # Assign cameras to workers
        self.camera_assignments = self._assign_cameras()

        # Queues
        self.detection_queues: Dict[int, mp.Queue] = {}
        self.events_queue = mp.Queue(maxsize=512)
        self.display_queue = mp.Queue(maxsize=64)
        self.shutdown_event = mp.Event()

        # Workers
        self.workers: List[CameraWorker] = []

        # YOLO
        self.yolo_wrapper = None

        # Recorders
        self.recorders: Dict[str, object] = {}

        # Scales (for Restaurant)
        self._scales: Dict[str, object] = {}
        self._scale_workers: List[object] = []
        self._station_to_scale_worker: Dict[str, object] = {}  # cam_name -> PassoutScaleWorker
        self._last_empty_packet_time: Dict[str, float] = {}  # Throttle empty packets

        # Events sender (in main process)
        self.events_sender = None

        # Embedding service (singleton, runs in main process)
        self.embedding_service = None

        # FPS loggers per camera
        self.fps_loggers: Dict[str, FPSLogger] = {}

        # Mapping cam_name -> worker_id
        self.cam_to_worker: Dict[str, int] = {}

        # Frame counter
        self._frame_idx = 0

        # Latest frames for DEBUG_SHOW visualization
        self.latest_frames: Dict[str, np.ndarray] = {}
        self.latest_frames_fullres: Dict[str, np.ndarray] = {}
        self.latest_detections: Dict[str, tuple] = {}

        # Pending raw frames for synchronized publishing with debug frames
        self._pending_raw_frames: Dict[str, bytes] = {}  # cam_name -> raw jpeg bytes

    def _assign_cameras(self) -> Dict[int, List[str]]:
        """Distribute cameras among workers in a balanced way."""
        cam_names = [cfg.get('camera_name', f"cam{i}") for i, cfg in enumerate(self.cameras_config)]
        assignments = {i: [] for i in range(self.num_workers)}

        for i, cam in enumerate(cam_names):
            worker_id = i % self.num_workers
            assignments[worker_id].append(cam)

        return assignments

    def set_gate_enabled(self, gate: str, enabled: bool) -> None:
        """Enable or disable the cameras behind one turn gate.

        When disabled, those cameras are skipped during process_one_cycle().
        Always-on cameras (not in _gated_cameras) keep processing regardless.

        Args:
            gate: gate key ("buffet", "restaurant")
            enabled: True to process that gate's cameras, False to skip them
        """
        if gate not in self._gates_enabled:
            # Puerta sin camaras: no es un error (un servicio puede tener turnos
            # y solo dispositivos 24/7), pero conviene verlo en el log.
            logger.debug(f"[InferenceCoordinator] Gate '{gate}' has no gated cameras")
            return
        if self._gates_enabled[gate] != enabled:
            cams = sorted(c for c, g in self._gated_cameras.items() if g == gate)
            status = "enabled" if enabled else "disabled"
            logger.info(f"[InferenceCoordinator] Gate '{gate}' cameras {status}: {cams}")
        self._gates_enabled[gate] = enabled

    def set_gated_cameras_enabled(self, enabled: bool) -> None:
        """Enable or disable every turn gate at once."""
        for gate in list(self._gates_enabled):
            self.set_gate_enabled(gate, enabled)

    def start(self):
        """Initialize all components."""
        logger.info(f"[InferenceCoordinator] Starting with {len(self.cameras_config)} cameras, "
                     f"{len(self.scales_config)} scales, {self.num_workers} workers")

        # 1. Load YOLO
        gpu_device = self.runtime.gpu_device if self.runtime else None
        model_path = self.runtime.get_model_path() if self.runtime else "models/weights.pt"
        self.yolo_wrapper = YoloWrapper(
            model_path=model_path,
            model_kwargs={},
            device=gpu_device
        )

        # 2. Start EmbeddingService
        self.embedding_service = EmbeddingService.instance(device=gpu_device)
        self.embedding_service.start()
        logger.info(f"[InferenceCoordinator] EmbeddingService started on device: {self.embedding_service.stats.get('device')}")

        # 3. Start recorders
        self.recorders = RecorderFactory.create_all(
            cameras_config=self.cameras_config,
            runtime=self.runtime,
            auto_start=True,
        )
        for cam_name in self.recorders.keys():
            self.fps_loggers[cam_name] = FPSLogger(interval=30, cam_name=cam_name)

        logger.debug(f"[InferenceCoordinator] Waiting for recorders to initialize (5s)...")
        time.sleep(5)

        # 3b. Expose camera video as MCAP channels (DEBUG_SHOW).
        if self._iot_logger is not None:
            self._register_iot_video()

        # 4. Connect scales (if configured)
        if self.scales_config:
            self._connect_scales()

        # 5. Create queues and workers
        for worker_id, cam_names in self.camera_assignments.items():
            if not cam_names:
                continue

            detection_queue = mp.Queue(maxsize=8)
            self.detection_queues[worker_id] = detection_queue

            for cam in cam_names:
                self.cam_to_worker[cam] = worker_id

            worker_usecase_types = {cam: self.usecase_types.get(cam, 'consumption_counter')
                                    for cam in cam_names}
            worker_service_kinds = {cam: self.camera_service_kinds.get(cam, self.service_kind)
                                    for cam in cam_names}

            embedding_response_queue = None
            if self.embedding_service:
                embedding_response_queue = self.embedding_service.create_response_queue(worker_id)

            worker = CameraWorker(
                config=WorkerConfig(
                    worker_id=worker_id,
                    camera_names=cam_names,
                    model_names=self.yolo_wrapper.names,
                    debug_show=env.DEBUG_SHOW,
                    usecase_types=worker_usecase_types,
                    embedding_queue=self.embedding_service.request_queue if self.embedding_service else None,
                    embedding_response_queue=embedding_response_queue,
                    service_kind=self.service_kind,
                    camera_service_kinds=worker_service_kinds,
                ),
                detection_queue=detection_queue,
                events_queue=self.events_queue,
                display_queue=self.display_queue if env.DEBUG_SHOW else None,
                shutdown_event=self.shutdown_event,
                log_queue=self._log_queue,
            )
            self.workers.append(worker)

        # 6. Start workers
        for worker in self.workers:
            worker.start()

        # 7. Start events sender
        self.events_sender = EventsSenderWorker(
            input_queue=self.events_queue,
            waiting_time_if_empty=1,
            iot_logger=self._iot_logger,
        )
        self.events_sender.start()

        logger.info(f"[InferenceCoordinator] Started: {len(self.workers)} workers, {len(self.recorders)} recorders")
        for worker_id, cams in self.camera_assignments.items():
            logger.debug(f"  Worker-{worker_id}: {cams}")

    def _register_iot_video(self):
        """Expose each camera as a CompressedVideo channel on the IoT logger.

        Reads from the MediaMTX republish on localhost (started by the orchestrator
        under DEBUG_SHOW), NOT the camera directly: IP cameras are often
        single-client and MediaMTX already holds the connection (and serves clean
        H.264, handling the h264_aac.sdp -> h264.sdp swap).
        """
        from shared.mediamtx.manager import sanitize_path_name

        for cfg in self.cameras_config:
            cam_name = cfg.get('camera_name')
            if not cam_name:
                continue
            url = f"rtsp://localhost:{env.MEDIAMTX_PORT}/{sanitize_path_name(cam_name)}"
            self._iot_logger.add_video_source(cam_name, url)

    def _iot_weight_tap(self, scale_id):
        """Build a callback that publishes a reading to the IoT logger.

        Matches PassoutScaleWorker.on_weight_update signature:
        (weight_kg: float, unit: str, stable: bool, connected: bool) -> None
        """
        logger = self._iot_logger

        def _tap(weight_kg: float, unit: str = "kg", stable: bool = True, connected: bool = True):
            if connected:
                logger.log_weight(scale_id, weight_kg, "passout", stable=stable, unit=unit)
        return _tap

    def _iot_print_tap(self, scale_id):
        """Build a callback that publishes a PRINT event to the IoT logger.

        Matches PassoutScaleWorker.on_print_event signature:
        (weight_kg: float, unit: str) -> None

        Separado del weight tap para que el cast pueda reproducir PRINTs en su
        instante exacto leyendo el canal /print (no inferirlos por huecos SIRU).
        """
        logger = self._iot_logger

        def _tap(weight_kg: float, unit: str = "kg"):
            logger.log_print(scale_id, weight_kg, unit=unit)
        return _tap

    def _connect_scales(self):
        """Connect scales and link callbacks to workers.

        Deduplicates by host:port - multiple stations sharing the same physical
        scale will share a single PassoutScaleWorker connection.
        """
        from shared.hardware.scales import WasteScaleWorker

        # Track workers by endpoint to avoid duplicate connections
        # (physical scales often only support 1 concurrent connection)
        passout_workers_by_endpoint: dict = {}

        for scale_cfg in self.scales_config:
            scale_id = scale_cfg.get('scale_id')
            scale_type = scale_cfg.get('scale_type', 'kcp')
            usecase_key = scale_cfg.get('usecase_key', 'weighing')
            station_id = scale_cfg.get('station_id')

            host = scale_cfg.get('scale_host')
            if not host or str(host).strip() in ('-', ''):
                logger.warning(f"[InferenceCoordinator] Skipping scale {scale_id} (station={station_id}): invalid scale_host={host!r}")
                continue

            if scale_type in ('kcp_siru', 'passout'):
                # Continuous streaming scale (PassoutScaleWorker)
                scale_host = scale_cfg.get('scale_host')
                scale_port = scale_cfg.get('scale_port', 23)
                endpoint = f"{scale_host}:{scale_port}"

                # Check if we already have a worker for this endpoint
                if endpoint in passout_workers_by_endpoint:
                    # Reuse existing worker
                    worker = passout_workers_by_endpoint[endpoint]
                    cam_name = self._station_to_cam.get(station_id)
                    if cam_name:
                        self._station_to_scale_worker[cam_name] = worker
                    logger.debug(f"[InferenceCoordinator] Reusing PassoutScaleWorker for {scale_id} (station={station_id}, cam={cam_name}, endpoint={endpoint})")
                    continue

                # Create new worker for this endpoint
                try:
                    from usecases.passout.scale_worker import PassoutScaleWorker
                    # Tap continuous readings to the IoT logger via on_weight_update
                    # (unused otherwise; weight for inference is read via polling).
                    iot_cb = self._iot_weight_tap(scale_id) if self._iot_logger is not None else None
                    iot_print_cb = self._iot_print_tap(scale_id) if self._iot_logger is not None else None
                    worker = PassoutScaleWorker(
                        scale_host=scale_host,
                        scale_port=scale_port,
                        on_weight_update=iot_cb,  # Weight for inference read via worker.current_weight_grams
                        on_print_event=iot_print_cb,  # PRINT canal aparte para replay exacto
                    )
                    worker.station_id = station_id
                    worker.scale_id = scale_id
                    worker.start()
                    self._scale_workers.append(worker)
                    passout_workers_by_endpoint[endpoint] = worker

                    # Map cam_name to scale worker for weight lookup
                    cam_name = self._station_to_cam.get(station_id)
                    if cam_name:
                        self._station_to_scale_worker[cam_name] = worker
                    logger.info(f"[InferenceCoordinator] PassoutScaleWorker started for {scale_id} (station={station_id}, cam={cam_name}, endpoint={endpoint})")
                except Exception as e:
                    logger.error(f"[InferenceCoordinator] Failed to start PassoutScaleWorker for {scale_id}: {e}")
            else:
                # Stable-weight scale (WasteScaleWorker)
                try:
                    scale = WasteScaleWorker.from_config(scale_cfg)
                    self._scales[scale_id] = scale

                    # Create callback that sends weight events to backend
                    iot_logger = self._iot_logger

                    def make_weight_callback(sid):
                        def cb(weight_kg, waste_type):
                            # Tap to IoT logger (DEBUG_SHOW) for MCAP capture
                            if iot_logger is not None:
                                iot_logger.log_weight(sid, weight_kg, waste_type, stable=True)
                            from shared.services import backend
                            t = threading.Thread(
                                target=backend.register_weight_event,
                                args=(sid, weight_kg, waste_type),
                                daemon=True
                            )
                            t.start()
                        return cb

                    # listen() handles connection internally with auto-reconnect
                    scale.listen(make_weight_callback(scale_id))
                    logger.info(f"[InferenceCoordinator] WasteScaleWorker started for {scale_id} (auto-connect)")
                except Exception as e:
                    logger.error(f"[InferenceCoordinator] Failed to start scale {scale_id}: {e}")

    def _publish_debug_frames(self):
        """Drena el display_queue de frames anotados y los publica como JPEG en
        el canal '<cam>/debug' del IotLogServer (sustituye la ventana X11).

        Uses log_synchronized_frames() to publish debug and raw frames together
        with the same timestamp for MCAP synchronization.
        """
        from shared.utils.jpeg_encoder import encode_jpeg
        drained = 0
        while drained < 16:  # acotar por ciclo para no bloquear la inferencia
            try:
                cam_name, frame = self.display_queue.get_nowait()
            except Exception:
                break
            drained += 1
            try:
                # Motor de JPEG del Jetson si esta disponible; si no, OpenCV en CPU.
                debug_jpeg = encode_jpeg(frame, quality=70)
                if debug_jpeg is not None:
                    # Get pending raw frame for this camera (if available)
                    raw_jpeg = self._pending_raw_frames.pop(cam_name, None)
                    # Publish synchronized (debug + raw with same timestamp)
                    self._iot_logger.log_synchronized_frames(cam_name, debug_jpeg, raw_jpeg)
            except Exception:  # noqa: BLE001
                pass

    def _store_raw_frames(self, cam_names: list, frames: list):
        """Guarda frames raw (pre-YOLO) para publicar sincronizados con debug.

        Los raw frames se encodean a JPEG y se guardan en _pending_raw_frames.
        Cuando llega el debug frame correspondiente, ambos se publican juntos
        con log_synchronized_frames() usando el mismo timestamp.
        """
        from shared.utils.jpeg_encoder import encode_jpeg
        if self._iot_logger is None:
            return
        for cam_name, frame in zip(cam_names, frames):
            try:
                jpeg = encode_jpeg(frame, quality=60)
                if jpeg is not None:
                    self._pending_raw_frames[cam_name] = jpeg
            except Exception:  # noqa: BLE001
                pass

    def process_one_cycle(self) -> bool:
        """
        Process one cycle: collect frames, run inference, distribute.

        Returns:
            True if frames were processed, False if no frames available.
        """
        if self.shutdown_event.is_set():
            return False

        if not hasattr(self, 'yolo_wrapper') or self.yolo_wrapper is None:
            return False

        # Publish annotated debug frames to the IoT logger (replaces X11/OpenCV)
        if self._iot_logger is not None and self.display_queue is not None:
            self._publish_debug_frames()

        # Collect frames from all cameras first (for raw frame publishing)
        all_frames: dict = {}  # cam_name -> (frame_yolo, frame_fullres)

        # Use sorted keys for deterministic order (prevents index drift over time)
        for cam_name in sorted(self.recorders.keys()):
            recorder = self.recorders[cam_name]
            frame_yolo, frame_fullres = recorder.get_next_frame_pair()
            if frame_yolo is None:
                continue

            # Turn-gating: skip gated cameras while their gate is closed
            gate = self._gated_cameras.get(cam_name)
            if gate is not None and not self._gates_enabled.get(gate, True):
                continue

            all_frames[cam_name] = (frame_yolo, frame_fullres)

        # Store raw frames for synchronized publishing with debug frames
        # This ensures passout cameras show raw video even when weight < threshold
        if all_frames:
            all_cam_names = list(all_frames.keys())
            all_raw_frames = [all_frames[c][0] for c in all_cam_names]
            self._store_raw_frames(all_cam_names, all_raw_frames)

        # Build YOLO batch sin weight-gating: el passout SIEMPRE infiere.
        # Razones por las que el gate de peso aquí estaba mal:
        #   - YOLO arrancaba "frío" para la passout cada vez que llegaba peso:
        #     ByteTrack sin historial, embeddings no cacheados, primeras N
        #     detecciones descartadas. Cuando confirmaba un tray ya no estaba.
        #   - Inferir siempre la passout (1 cámara más en cada batch) cuesta
        #     ~3 ms extra a 22 batches/s — irrelevante con workers a 45 %.
        # El peso se sigue exigiendo, pero como condición en PassoutUseCase
        # antes de emitir el evento (ver _finalize_tray).
        batch_frames_yolo = []
        batch_frames_fullres = []
        batch_cam_names = []

        for cam_name, (frame_yolo, frame_fullres) in all_frames.items():
            batch_frames_yolo.append(frame_yolo)
            batch_frames_fullres.append(frame_fullres)
            batch_cam_names.append(cam_name)

        if not batch_frames_yolo:
            return False

        # Store for visualization
        for i, cam_name in enumerate(batch_cam_names):
            self.latest_frames[cam_name] = batch_frames_yolo[i]
            self.latest_frames_fullres[cam_name] = batch_frames_fullres[i]

        # YOLO inference
        try:
            results = self.yolo_wrapper.detect(batch_frames_yolo)

            # Sanity check: verify results count matches input
            if len(results) != len(batch_frames_yolo):
                logger.error(
                    f"[InferenceCoordinator] BATCH SIZE MISMATCH! "
                    f"input={len(batch_frames_yolo)}, output={len(results)}, "
                    f"cameras={batch_cam_names}"
                )


            # Log batch composition every 1000 frames for debugging
            if self._frame_idx % 1000 == 0:
                # Count total detections returned by YOLO this batch
                total_dets = sum(
                    len(r.boxes) if r.boxes is not None else 0 for r in results
                )
                per_cam = [
                    (batch_cam_names[i], len(r.boxes) if r.boxes is not None else 0)
                    for i, r in enumerate(results)
                ]
                logger.debug(
                    f"[InferenceCoordinator] BATCH DIAG: frame_idx={self._frame_idx}, "
                    f"batch_size={len(batch_frames_yolo)}, total_dets={total_dets}, "
                    f"per_cam={per_cam}"
                )
        except RuntimeError as e:
            error_str = str(e).lower()
            if "illegal memory access" in error_str or "cuda" in error_str:
                logger.error(f"[InferenceCoordinator] CUDA error: {e}")
                if not self.shutdown_event.is_set():
                    self.shutdown_event.set()
                return False
            raise

        # Distribute to workers
        for i, result in enumerate(results):
            cam_name = batch_cam_names[i]
            worker_id = self.cam_to_worker.get(cam_name)
            if worker_id is None:
                continue

            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                det_xyxy = boxes.xyxy.cpu().numpy()
                det_conf = boxes.conf.cpu().numpy()
                det_cls = boxes.cls.cpu().numpy().astype(int)
            else:
                det_xyxy = np.empty((0, 4), dtype=np.float32)
                det_conf = np.empty(0, dtype=np.float32)
                det_cls = np.empty(0, dtype=np.int32)

            self.latest_detections[cam_name] = (det_xyxy, det_conf, det_cls)

            # Build metadata (e.g., scale weight for passout)
            metadata = None
            pending_print = None  # Tracked outside metadata to allow restore on queue-full
            if cam_name in self._station_to_scale_worker:
                scale_worker = self._station_to_scale_worker[cam_name]
                # Check for pending PRINT event (clears after reading)
                pending_print = scale_worker.get_and_clear_pending_print()
                if pending_print is not None:
                    logger.info(
                        f"[InferenceCoordinator] PRINT routed to {cam_name}: "
                        f"weight_kg={pending_print:.3f}"
                    )
                metadata = {
                    'scale_weight_grams': scale_worker.current_weight_grams,
                    'scale_stable': scale_worker.is_stable,
                    'scale_connected': scale_worker.is_connected,
                    'pending_print_weight': pending_print,  # None if no PRINT pending
                }

            # Solo enviar el frame fullres si la use case de esta cámara lo usa.
            # People counter / showcooking trabajan solo con frame_yolo, así que
            # evitamos picklear ~6-12 MB/frame por la cola (el cuello de botella
            # del proceso main). El fullres para DEBUG_SHOW se conserva aparte
            # en self.latest_frames_fullres (vive en main, no viaja por la cola).
            uc_type = self.usecase_types.get(cam_name)
            frame_fullres_pkt = (
                batch_frames_fullres[i] if uc_type in _USECASES_NEED_FULLRES else None
            )

            packet = DetectionPacket(
                cam_name=cam_name,
                frame_idx=self._frame_idx,
                frame_yolo=batch_frames_yolo[i],
                frame_fullres=frame_fullres_pkt,
                detections_xyxy=det_xyxy,
                detections_conf=det_conf,
                detections_cls=det_cls,
                timestamp=time.time(),
                metadata=metadata,
            )

            try:
                self.detection_queues[worker_id].put_nowait(packet)
                self.fps_loggers[cam_name].tick_and_log()
            except Exception:
                # Packet dropped (queue full). If it was carrying a PRINT,
                # re-insert it so the next frame can ship it instead of
                # losing the operator's button press.
                if pending_print is not None and cam_name in self._station_to_scale_worker:
                    self._station_to_scale_worker[cam_name].restore_pending_print(pending_print)
                    logger.warning(
                        f"[InferenceCoordinator] Packet dropped for {cam_name} "
                        f"(worker queue full); PRINT weight_kg={pending_print:.3f} "
                        f"restored for next frame"
                    )

        self._frame_idx += 1
        return True

    def _send_empty_packet(self, cam_name: str, frame_yolo, frame_fullres, scale_worker) -> None:
        """Send packet with no detections (weight-gated) so UseCase can update display."""
        worker_id = self.cam_to_worker.get(cam_name)
        if worker_id is None:
            return

        metadata = {
            'scale_weight_grams': scale_worker.current_weight_grams,
            'scale_stable': scale_worker.is_stable,
            'scale_connected': scale_worker.is_connected,
        }

        packet = DetectionPacket(
            cam_name=cam_name,
            frame_idx=self._frame_idx,
            frame_yolo=frame_yolo,
            frame_fullres=frame_fullres,
            detections_xyxy=np.empty((0, 4), dtype=np.float32),
            detections_conf=np.empty(0, dtype=np.float32),
            detections_cls=np.empty(0, dtype=np.int32),
            timestamp=time.time(),
            metadata=metadata,
        )

        try:
            self.detection_queues[worker_id].put_nowait(packet)
        except Exception:
            pass  # Queue full

    def get_frames_for_display(self) -> Dict[str, np.ndarray]:
        """Return latest frames for DEBUG_SHOW visualization."""
        return self.latest_frames_fullres.copy()

    def get_detections_for_display(self) -> Dict[str, tuple]:
        """Return latest detections for DEBUG_SHOW visualization."""
        return self.latest_detections.copy()

    def run_loop(self):
        """Main loop: inference + distribution (runs until shutdown)."""
        while not self.shutdown_event.is_set():
            if not self.process_one_cycle():
                time.sleep(0.002)

    def shutdown(self):
        """
        Graceful shutdown with proper synchronization.

        Order is critical to avoid CUDA memory corruption:
        1. Stop recorders
        2. Wait for pipeline to drain
        3. Clear queues
        4. Stop workers
        5. Stop scales
        6. Release GPU resources
        """
        logger.info("[InferenceCoordinator] Initiating graceful shutdown...")

        # 1. Stop recorders
        logger.debug("[InferenceCoordinator] Stopping recorders...")
        for cam_name, recorder in self.recorders.items():
            try:
                recorder.stop()
            except Exception as e:
                logger.warning(f"[InferenceCoordinator] Error stopping recorder {cam_name}: {e}")

        # 2. Wait for recorders
        for cam_name, recorder in self.recorders.items():
            try:
                recorder.join(timeout=3)
            except Exception:
                pass

        time.sleep(0.5)

        # 3. Clear queues
        logger.debug("[InferenceCoordinator] Clearing queues...")
        for worker_id, queue in self.detection_queues.items():
            while not queue.empty():
                try:
                    queue.get_nowait()
                except Exception:
                    break

        if self.display_queue:
            while not self.display_queue.empty():
                try:
                    self.display_queue.get_nowait()
                except Exception:
                    break

        # 4. Stop workers
        logger.debug("[InferenceCoordinator] Stopping workers...")
        self.shutdown_event.set()

        for worker in self.workers:
            try:
                worker.join(timeout=10)
                if worker.is_alive():
                    logger.warning(f"Worker {worker.name} did not terminate, killing...")
                    worker.terminate()
                    worker.join(timeout=2)
            except Exception as e:
                logger.warning(f"Error joining worker {worker.name}: {e}")

        # Stop events sender
        if self.events_sender:
            try:
                self.events_sender.stop()
                self.events_sender.join(timeout=5)
            except Exception:
                pass

        # 5. Stop scales
        logger.debug("[InferenceCoordinator] Stopping scales...")
        for scale in self._scales.values():
            try:
                scale.disconnect()
            except Exception:
                pass

        for worker in self._scale_workers:
            try:
                worker.stop()
            except Exception:
                pass

        # 6. Release GPU resources
        logger.debug("[InferenceCoordinator] Releasing GPU resources...")
        if hasattr(self, 'yolo_wrapper') and self.yolo_wrapper:
            del self.yolo_wrapper
            self.yolo_wrapper = None

        if self.embedding_service is not None:
            self.embedding_service.stop()
            self.embedding_service = None

        logger.info("[InferenceCoordinator] Shutdown complete")


# Backward compatibility alias
Coordinator = InferenceCoordinator
