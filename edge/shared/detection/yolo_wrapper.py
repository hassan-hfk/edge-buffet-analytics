import torch
import time
from collections import deque
from shared.logging_config import get_logger
logger = get_logger("mbo.detection")
from shared.system.env import env

# NOTE: ultralytics.YOLO is imported lazily in load_model() to avoid
# hanging when using multiprocessing.spawn() on Jetson

# Inference-timing aggregator window. Every N calls to detect() the wrapper
# emits a single INFO line with avg / p50 / p99 / fps and resets. This is the
# only always-on telemetry the operator should see in production.
_TIMING_WINDOW = 100


class YoloWrapper:
    """
    Wrapper for YOLO model using ultralytics optimized for Jetson AGX Thor.
    Supports:
    1. Rectangular Inference (1216x544)
    2. Dynamic Batching (1-16)
    3. Manual Class Name Injection (Fixes TensorRT missing metadata without crashing)

    Args:
        model_path: Path to YOLO model (.pt or .engine)
        model_kwargs: Extra model parameters (e.g., yolo_world_classes)
        device: Device to run inference on ("cuda:0", "mps", "cpu").
                If None, auto-detects: CUDA > MPS > CPU.
    """

    def __init__(self, model_path, model_kwargs=None, device: str = None):
        self.model_path = model_path
        self.model_kwargs = model_kwargs if model_kwargs else {}
        self.model = None
        self._requested_device = device  # Device from RuntimeConfig (preferred)

        # --- 1. CONFIGURACIÓN CRÍTICA: RESOLUCIÓN RECTANGULAR ---
        # Ultralytics usa formato (Alto, Ancho)
        # 576x320 es cercano a 16:9 (1.80:1) y múltiplo de 32 para YOLO/TensorRT
        self.inference_size = (320, 576)

        # --- 2. CONFIGURACIÓN CRÍTICA: NOMBRES DE CLASES MANUALES ---
        # Definimos aquí la verdad absoluta. Ignoramos lo que diga el engine.
        # Debe coincidir con las clases del modelo entrenado.
        self._manual_names = {
            0: 'bottle',
            1: 'dish',
            2: 'dispenser',
            3: 'guest',
            4: 'item',
            5: 'tong',
            6: 'touch',
            7: 'tray',
            8: 'worker'
        }

        # CUDA stream dedicado para aislar operaciones de otros modelos (ej: DINOv3)
        self.stream = None

        # Inference timing ring buffer. Holds at most _TIMING_WINDOW samples;
        # when full, _emit_summary() emits one INFO line and clears it.
        self._timings: deque[float] = deque(maxlen=_TIMING_WINDOW)

        self.load_model()

    def load_model(self):
        # Lazy import: load ultralytics only when needed
        from ultralytics import YOLO

        if YOLO is None:
            raise ImportError("ultralytics package is required")

        self.model = YOLO(self.model_path, task='detect')

        # Device selection priority:
        # 1. Explicit device from RuntimeConfig (self._requested_device)
        # 2. Auto-detect: CUDA > MPS > CPU
        if self._requested_device:
            self.device = self._requested_device
            logger.debug(f"[YOLO] Using device from RuntimeConfig: {self.device}")
        else:
            # Auto-detect device
            if torch.cuda.is_available():
                self.device = 'cuda:0'
            elif torch.backends.mps.is_available():
                self.device = 'mps'
            else:
                self.device = 'cpu'
            logger.debug(f"[YOLO] Auto-detected device: {self.device}")

        if self.model_path.endswith('.pt'):
            self.model.to(self.device)
            logger.info(f"[{self.__class__.__name__}] YOLO .pt loaded on device={self.device}")
        elif self.model_path.endswith('.engine'):
            logger.info(f"[{self.__class__.__name__}] YOLO TensorRT Engine loaded.")
        else:
            logger.info(f"[{self.__class__.__name__}] Model loaded from: {self.model_path}")

        # Crear CUDA stream dedicado para aislar operaciones YOLO de otros modelos
        if self.device and 'cuda' in self.device:
            self.stream = torch.cuda.Stream(device=self.device)
            logger.debug(f"[{self.__class__.__name__}] Created dedicated CUDA stream for {self.device}")

        self.load_extra_parameters(self.model_kwargs)

    @property
    def names(self):
        """
        Devuelve SIEMPRE los nombres manuales cuando usamos un engine.
        Esto arregla el KeyError en el __init__ de tu UseCase.
        """
        # Si es un engine, no confiamos en él. Devolvemos el manual directamente.
        if self.model_path.endswith('.engine'):
            return self._manual_names
            
        # Para .pt, intentamos usar los del modelo, si fallan, usamos manual
        try:
            return self.model.names if self.model.names else self._manual_names
        except AttributeError:
            return self._manual_names

    def load_extra_parameters(self, model_kwargs):
        if model_kwargs and isinstance(model_kwargs, dict):
            if "yolo_world_classes" in model_kwargs:
                self.model.set_classes(model_kwargs["yolo_world_classes"])

    # Batch óptimo con el que se compiló el engine TRT (--optShapes=17x...).
    # Coincide con las 17 cámaras de prod (16 buffet + 1 passout). Pasar más
    # que esto fuerza al wrapper a trocear el batch; ver pt_to_engine_jetson_thor.sh
    # que ahora compila el engine a optShapes=17 (maxShapes sigue en 24).
    _ENGINE_MAX_BATCH = 17

    def detect(self, source, conf=0.25, iou=0.45):
        """
        Perform object detection using the YOLO model optimized for Batches.
        """
        # Detectamos si es un batch (lista) o una sola imagen
        is_batch = isinstance(source, list)

        # Si no es lista, lo convertimos a lista para procesar igual
        if not is_batch:
            source = [source]

        total_images = len(source)

        if total_images == 0:
            return []

        # Trocear si el batch excede el opt del engine TRT.
        engine_used = self.model_path.endswith('.engine')
        if engine_used and total_images > self._ENGINE_MAX_BATCH:
            chunks = [
                source[i:i + self._ENGINE_MAX_BATCH]
                for i in range(0, total_images, self._ENGINE_MAX_BATCH)
            ]
        else:
            chunks = [source]

        # Always-on inference timing: one perf_counter() per detect() call,
        # whatever chunking happens internally. Wall-clock through the GPU.
        t_inference_start = time.perf_counter()

        all_results = []
        for chunk in chunks:
            if self.stream is not None:
                with torch.cuda.stream(self.stream):
                    chunk_results = self.model(
                        chunk,
                        device=self.device,
                        half=(self.device == 'cuda:0'),
                        imgsz=self.inference_size,
                        conf=conf,
                        iou=iou,
                        verbose=False,
                        rect=False
                    )
                self.stream.synchronize()
            else:
                chunk_results = self.model(
                    chunk,
                    device=self.device,
                    half=(self.device == 'cuda:0'),
                    imgsz=self.inference_size,
                    conf=conf,
                    iou=iou,
                    verbose=False,
                    rect=False
                )
            all_results.extend(chunk_results)

        dt_ms = (time.perf_counter() - t_inference_start) * 1000.0
        self._timings.append(dt_ms)
        logger.debug("yolo_batch n=%d ms=%.1f", total_images, dt_ms)

        if len(self._timings) >= _TIMING_WINDOW:
            self._emit_timing_summary(total_images)
            self._timings.clear()

        # --- PARCHE DE EMERGENCIA PARA TENSORRT ---
        if self.model_path.endswith('.engine'):
            for r in all_results:
                r.names = self._manual_names

        # Si la entrada original NO era un batch, devolvemos el primer elemento
        if not is_batch:
            return all_results[0]

        return all_results

    def _emit_timing_summary(self, batch_size: int) -> None:
        """Emit one INFO line with the aggregate over the last _TIMING_WINDOW
        detect() calls. avg / p50 / p99 in ms, and the implied fps at avg."""
        ts = sorted(self._timings)
        n = len(ts)
        if n == 0:
            return
        avg = sum(ts) / n
        p50 = ts[n // 2]
        p99_idx = min(int(n * 0.99), n - 1)
        p99 = ts[p99_idx]
        fps = 1000.0 / avg if avg > 0 else 0.0
        logger.info(
            "yolo_perf window=%d batch=%d avg_ms=%.1f p50=%.1f p99=%.1f fps=%.1f",
            n, batch_size, avg, p50, p99, fps,
        )