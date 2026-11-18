"""Real-time recording of the frames shown in the game window (play.py --record)."""
import queue
import threading
import time
from pathlib import Path

import cv2


class Recorder:
    """Real-time video recording of the frames shown in the window (cv2.VideoWriter in a thread).

    The loop rate varies (camera-capped), so the file uses a fixed fps and each shown frame is
    written as many times as wall-clock time requires (frames_written >= elapsed * fps), which
    makes the video duration equal the wall time. The main thread only does that bookkeeping and
    a frame copy; encoding runs in a background thread behind a bounded queue (frames are dropped
    and counted if it falls behind). The size is fixed by the first frame; later frames of another
    size are resized.
    """

    def __init__(self, path, fps=30.0, max_queue=60):
        self.path, self.fps = Path(path), float(fps)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.q = queue.Queue(maxsize=max_queue)
        self.t0 = None
        self.scheduled = 0   # output frames requested so far (accepted into the queue)
        self.written = 0     # output frames actually written by the thread
        self.dropped = 0     # output frames lost because the queue was full
        self.size = None
        self.writer = None
        self.thread = None
        self.last = None
        self.error = None

    def _open(self, size):
        w, h = size
        for ext, code in ((".mp4", "mp4v"), (".avi", "MJPG")):
            path = self.path.with_suffix(ext) if ext != self.path.suffix else self.path
            if ext == ".avi" and self.path.suffix == ".mp4":
                print(f"record: mp4v failed to open, falling back to MJPG .avi ({path})")
            wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*code), self.fps, (w, h))
            if wr.isOpened():
                self.path, self.writer = path, wr
                return
            wr.release()
        raise RuntimeError("record: no video codec could be opened")

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            frame, n = item
            try:
                for _ in range(n):
                    self.writer.write(frame)
                    self.written += 1
            except Exception as e:  # keep draining so the main loop never blocks
                self.error = e

    def add(self, frame, now=None):
        """Offer the frame that is being shown; call once per loop iteration."""
        now = time.perf_counter() if now is None else now
        if self.t0 is None:
            self.t0, self.size = now, (frame.shape[1], frame.shape[0])
            self._open(self.size)
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size)
        # +1: the first frame is due immediately (t = 0)
        due = int((now - self.t0) * self.fps) + 1 - self.scheduled
        if due <= 0:
            return
        self.last = frame.copy()
        try:
            self.q.put_nowait((self.last, due))
            self.scheduled += due
        except queue.Full:
            self.dropped += due
            self.scheduled += due  # those instants are lost; keep the clock honest

    def close(self, now=None):
        """Pad to the wall-clock end, flush, release. Returns (duration_s, written, dropped)."""
        if self.t0 is None:
            return 0.0, 0, 0
        now = time.perf_counter() if now is None else now
        due = int((now - self.t0) * self.fps) - self.scheduled
        if due > 0 and self.last is not None:
            self.q.put((self.last, due))
            self.scheduled += due
        self.q.put(None)
        self.thread.join()
        self.writer.release()
        return self.written / self.fps, self.written, self.dropped
