import queue
import threading
import typing

from shared.logging_config import get_logger
logger = get_logger("mbo.runtime")

class WorkerThread(threading.Thread):
    def __init__(self, input_queue: typing.Union[queue.Queue, None] = None, 
                 output_queue: typing.Union[queue.Queue, None] = None, 
                 waiting_time_if_empty: float = 0.001):
        super().__init__()
        self.input_queue = input_queue
        self.output_queue = output_queue
        self._stop_event = threading.Event()
        self._output_lock = threading.Lock() if output_queue is not None else None
        self.waiting_time_if_empty = waiting_time_if_empty  # Default wait time for empty input queue

    def run(self):
        while not self._stop_event.is_set():
            if self.input_queue is not None:
                try:
                    item = self.input_queue.get_nowait()
                except queue.Empty:
                    threading.Event().wait(self.waiting_time_if_empty)
                    continue
            else:
                # No input queue, just call process with None
                item = None
                
            try:
                result = self.process(item)
            except Exception:
                logger.exception(f"[{self.__class__.__name__}][{self.name}] Unhandled exception in process()")
                result = None
            
            if self.output_queue is not None:
                with self._output_lock:
                    try:
                        self.output_queue.put_nowait(result)
                    except queue.Full:
                        try:
                            dropped = self.output_queue.get_nowait()
                            logger.warning(f"[{self.__class__.__name__}][{self.name}] Output queue full, dropped oldest item:")
                        except queue.Empty:
                            # NOTE: This should never happen
                            logger.warning(f"[{self.__class__.__name__}][{self.name}] Output queue unexpectedly empty while trying to drop oldest item.")
                        try:
                            self.output_queue.put_nowait(result)
                        except queue.Full:
                            # NOTE: This should never happen
                            logger.warning(f"[{self.__class__.__name__}][{self.name}] Output queue still full after dropping.")
            if self.input_queue is not None and hasattr(self.input_queue, 'task_done'):
                self.input_queue.task_done()

    def process(self, item):
        # Override this in subclasses
        raise NotImplementedError

    def stop(self):
        self._stop_event.set()
