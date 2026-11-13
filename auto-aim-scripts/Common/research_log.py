import json
import logging
import os
import queue
import threading
import time
from datetime import datetime

log = logging.getLogger(__name__)

LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'research_logs')


class RunStats:
    """Whole-run statistics for the research log end record."""

    def __init__(self):
        self.frames = 0
        self.frames_with_target = 0
        self.loop_time = 0.0
        self.inference_time = 0.0
        self.fps_min = None
        self.fps_max = None

    def add(self, loop_time, inference_time, has_target):
        self.frames += 1
        self.frames_with_target += has_target
        self.loop_time += loop_time
        self.inference_time += inference_time
        fps = 1 / loop_time
        self.fps_min = fps if self.fps_min is None else min(self.fps_min, fps)
        self.fps_max = fps if self.fps_max is None else max(self.fps_max, fps)

    def summary(self):
        if self.frames == 0:
            return {'frames': 0}
        return {
            'frames': self.frames,
            # Mean FPS = frames / total frame time, not the mean of per-frame FPS
            'fps_mean': round(self.frames / self.loop_time, 2),
            'fps_min': round(self.fps_min, 2),
            'fps_max': round(self.fps_max, 2),
            'inference_mean_ms': round(1000 * self.inference_time / self.frames, 2),
            'frames_with_target': self.frames_with_target,
            'detection_ratio': round(self.frames_with_target / self.frames, 4),
        }


class ResearchLog:
    """Appends research records to research_logs/<model name>.jsonl, one JSON object per line.
    Every record has a "type" (run, frame, msp, end) and times "t..." in seconds since the
    start of the run (monotonic clock, shared by the main loop and the MSP thread).
    Records are written by a separate thread, so logging never delays the RC stream."""

    def __init__(self, model_path):
        model_name = os.path.splitext(os.path.basename(model_path))[0]
        os.makedirs(LOG_DIR, exist_ok=True)
        self.path = os.path.join(LOG_DIR, f'{model_name}.jsonl')
        self.t0 = time.monotonic()
        self.start_time = datetime.now().astimezone().isoformat(timespec='seconds')
        self._queue = queue.SimpleQueue()
        self._file = open(self.path, 'a', encoding='utf-8')
        self._thread = threading.Thread(target=self._write_loop, daemon=True)
        self._thread.start()
        log.info(f'Research log: {self.path}')

    def rel(self, t):
        """Monotonic time -> seconds since the start of the run."""
        return None if t is None else round(t - self.t0, 4)

    def write(self, record_type, **fields):
        self._queue.put({'type': record_type, **fields})

    def close(self):
        self._queue.put(None)
        self._thread.join()
        self._file.close()

    def _write_loop(self):
        while True:
            record = self._queue.get()
            if record is None:
                break
            self._file.write(json.dumps(record) + '\n')
            # Flushed once the queue is drained, so a crash loses at most the last few records
            if self._queue.empty():
                self._file.flush()
