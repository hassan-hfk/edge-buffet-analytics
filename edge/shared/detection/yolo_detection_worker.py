# Import YOLO from ultralytics

from ultralytics import YOLO
from shared.logging_config import get_logger
logger = get_logger("mbo.detection")

from shared.system.threading.worker_thread import WorkerThread

class YoloDetectionWorker(WorkerThread):
    """
    Worker thread that loads a YOLO model and processes frames from the input queue.
    Each frame is passed through the YOLO model, and the detections are put into the output queue.
    """
    def __init__(self, yolo_model_path, input_queue=None, output_queue=None, model_kwargs=None):
        """
        yolo_model_path: Path to the YOLO model (e.g., .pt file)
        input_queue: Queue with frames (numpy arrays)
        output_queue: Queue to put detection results
        model_kwargs: Optional dict of kwargs for YOLO model instantiation
        """
        super().__init__(input_queue, output_queue)
        if YOLO is None:
            raise ImportError("ultralytics package is required for YoloDetectionWorker")
        self.yolo_model_path = yolo_model_path
        self.model_kwargs = model_kwargs or {}
        self.model = YOLO(self.yolo_model_path, **self.model_kwargs)
        logger.info(f"[{self.__class__.__name__}][{self.name}] YOLO model loaded from: {self.yolo_model_path}")

    def process(self, item):
        """
        Process a frame (numpy array) and returns the frame and YOLO detections.
        """
        if item is None:
            return None
        # Run YOLO inference
        results = self.model(item)
        return (item, results) # Return the frame and results

    def stop(self):
        super().stop()
        # No explicit resource to release for YOLO model
