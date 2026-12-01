import queue
import time
import threading  # <--- Necesario para el control de parada
from shared.logging_config import get_logger
logger = get_logger("mbo.detection")

from shared.detection.yolo_wrapper import YoloWrapper
from shared.system.threading.worker_thread import WorkerThread

class YoloDetectionWorker(WorkerThread):
    """
    Worker thread that loads a YOLO model and processes frames from the input queue.
    OPTIMIZED FOR JETSON AGX THOR: Uses Batch Processing.
    Instead of processing 1 frame at a time, it gathers frames into a batch (e.g., 6)
    and sends them to the GPU in a single call.
    """
    def __init__(self, detection_model: YoloWrapper, input_queue=None, output_queue=None, model_kwargs=None, waiting_time_if_empty=0.001, batch_size=6):
        """
        Args:
            batch_size (int): Number of frames to stack before inference (Match this with your stream count, e.g., 6).
        """
        super().__init__(input_queue=input_queue, output_queue=output_queue, waiting_time_if_empty=waiting_time_if_empty)
        self.detection_model = detection_model
        
        # Configuration for Batching
        self.batch_size = batch_size
        self.max_latency = 0.015 # 15ms max wait to fill a batch
        
        # Evento interno para controlar cuando detener el hilo de forma segura
        self._stop_event = threading.Event()
        
        logger.info(f"[{self.__class__.__name__}][{self.name}] Detection model loaded. Batch Size: {self.batch_size}")

    def run(self):
        """
        Overridden run loop to handle Batch Inference.
        Consumes multiple items from the queue before calling the model.
        """
        logger.info(f"[{self.__class__.__name__}][{self.name}] Starting Batched Processing Loop")

        # CORRECCIÓN: Usamos nuestro propio evento para controlar el bucle
        while not self._stop_event.is_set():
            batch_frames = []
            
            try:
                # 1. Block for the first frame
                try:
                    # Usamos un timeout corto para poder revisar _stop_event regularmente
                    first_item = self.input_queue.get(timeout=0.1)
                    if first_item is None: 
                        continue
                    batch_frames.append(first_item)
                except queue.Empty:
                    continue # Vuelve al while para verificar is_set()

                # 2. Greedy Batch Filling
                start_collect = time.time()
                
                while len(batch_frames) < self.batch_size:
                    try:
                        item = self.input_queue.get_nowait()
                        if item is not None:
                            batch_frames.append(item)
                    except queue.Empty:
                        if (time.time() - start_collect) > self.max_latency:
                            break
                        time.sleep(0.0005) 

                # 3. Batched Inference
                if batch_frames:
                    # results will be a list of detection results
                    results_batch = self.detection_model.detect(batch_frames)
                    
                    # 4. Output Distribution
                    for i, frame in enumerate(batch_frames):
                        result = results_batch[i]
                        
                        if self.output_queue:
                            self.output_queue.put((frame, result))

            except Exception as e:
                logger.error(f"[{self.__class__.__name__}][{self.name}] Error in batch loop: {e}")
                time.sleep(0.1)

    def process(self, item):
        """
        Legacy method. Not used in the new Batched run loop but kept for compatibility.
        """
        if item is None:
            return None
        results = self.detection_model.detect([item])
        return (item, results[0])

    def stop(self):
        """
        Signal the thread to stop and call parent stop method.
        """
        logger.info(f"[{self.__class__.__name__}][{self.name}] Stopping worker...")
        self._stop_event.set() # Señalamos al bucle while que termine
        super().stop()