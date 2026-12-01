import time

from shared.logging_config import get_logger
logger = get_logger("mbo.runtime")

class FPSLogger:
    def __init__(self, interval=250, cam_name=None):
        self.interval = interval
        self.cam_name = cam_name
        self.frame_counter = 0
        self.interval_start_time = time.time()
        self.total_start_time = self.interval_start_time

    def tick_and_log(self):
        """
        Call this method every time a frame is processed. It increments the frame counter and logs FPS if the interval is reached.
        """
        self.frame_counter += 1
        if self.frame_counter % self.interval == 0:
            now = time.time()
            interval_time = now - self.interval_start_time
            total_time = now - self.total_start_time
            fps = self.interval / interval_time if interval_time > 0 else 0
            avg_fps = self.frame_counter / total_time if total_time > 0 else 0
            logger.info(f"[Camera: {self.cam_name}] Last interval FPS: {fps:.2f} FPS | Avg FPS: {avg_fps:.2f}")
            self.interval_start_time = now
