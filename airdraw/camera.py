"""Camera opening and two frame readers with the same interface.

Why this exists: on Day 1 `cap.read()` took a median 69 ms because (a) the webcam
only delivered ~14 fps with the default format and (b) reading ran serially with
processing, so we waited for the camera and then the camera waited for us.

- `open_camera` asks for MJPG + 30 fps (DSHOW otherwise often picks a slow raw
  format) and returns what the driver *reports* it actually uses.
- `SyncCamera` is the old behaviour (plain `cap.read()`), kept for the baseline.
- `ThreadedCamera` reads in a background thread so capture overlaps processing,
  and hands out only the newest frame.

Both readers: `read() -> (ok, frame, info)` with info = seq, t_arrival
(perf_counter seconds), age_ms (now - t_arrival when handed out) and wait_ms
(time spent inside read()); `stats()`; `release()`; usable as context managers.
"""
import threading
import time
from collections import deque

import cv2
import numpy as np


def _decode_fourcc(v: float) -> str:
    v = int(v)
    if v <= 0:
        return "?"
    s = "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4))
    return s if s.isprintable() else "?"


def open_camera(index: int, width: int, height: int, fourcc: str | None = "MJPG",
                fps: float | None = 30, manual_exposure: float | None = None,
                auto_exposure: bool = False) -> tuple[cv2.VideoCapture, dict]:
    # DirectShow opens much faster than the default MSMF backend on many Windows laptops.
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {index}. Try --camera 1.")
    # FOURCC must come before the size: DSHOW picks the media type when the size is
    # set, and silently ignores a later FOURCC change.
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if fps:
        cap.set(cv2.CAP_PROP_FPS, fps)
    if manual_exposure is not None:
        # DSHOW convention: 0.25 = manual, 0.75 = auto. Auto exposure lengthens the
        # exposure in dim light, which caps the frame rate (the camera can't deliver
        # 30 fps with a 66 ms exposure).
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        cap.set(cv2.CAP_PROP_EXPOSURE, manual_exposure)
    elif auto_exposure:
        # DSHOW/UVC settings persist in the camera driver across sessions, so a manual
        # exposure set by an earlier run can stay active. Explicitly restore auto (0.75).
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
    reported = dict(
        backend=cap.getBackendName(),
        fourcc=_decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC)),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        fps=cap.get(cv2.CAP_PROP_FPS),
        auto_exposure=cap.get(cv2.CAP_PROP_AUTO_EXPOSURE),
        exposure=cap.get(cv2.CAP_PROP_EXPOSURE),
    )
    return cap, reported


def format_reported(d: dict) -> str:
    return (f"camera: backend={d['backend']} fourcc={d['fourcc']} {d['width']}x{d['height']} "
            f"fps={d['fps']:g} auto_exposure={d['auto_exposure']:g} exposure={d['exposure']:g}")


def _fps_from_intervals(intervals) -> float | None:
    # Median, not mean: one long hiccup shouldn't drag the delivery rate down.
    return 1.0 / float(np.median(intervals)) if len(intervals) >= 2 else None


class _Reader:
    def __init__(self, cap: cv2.VideoCapture):
        self.cap = cap
        self._intervals = deque(maxlen=10_000)  # camera inter-arrival times (s)
        self._reset_counters()

    def _reset_counters(self):
        self.consumed = self.dropped = self.duplicates = 0
        self._t_first_consume = self._t_last_consume = None

    def _consumed_now(self):
        t = time.perf_counter()
        self.consumed += 1
        self._t_first_consume = self._t_first_consume or t
        self._t_last_consume = t

    def _loop_fps(self):
        if self.consumed < 2 or self._t_last_consume == self._t_first_consume:
            return None
        return (self.consumed - 1) / (self._t_last_consume - self._t_first_consume)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


class SyncCamera(_Reader):
    """Plain cap.read() in the caller's thread: the Day 1 baseline, reproducible."""

    def __init__(self, cap):
        super().__init__(cap)
        self._seq = 0
        self._t_prev = None

    def reset_stats(self):
        """Forget warm-up (camera start, model init) so stats() covers steady state."""
        self._reset_counters()
        self._intervals.clear()
        self._t_prev = None

    def read(self):
        t0 = time.perf_counter()
        ok, frame = self.cap.read()
        t1 = time.perf_counter()
        if not ok:
            return False, None, None
        self._seq += 1
        # Here the "arrival interval" is the loop period, so camera fps == loop fps by
        # design: a serial loop can never see frames faster than it asks for them.
        if self._t_prev is not None:
            self._intervals.append(t1 - self._t_prev)
        self._t_prev = t1
        self._consumed_now()
        return True, frame, dict(seq=self._seq, t_arrival=t1, age_ms=0.0, wait_ms=(t1 - t0) * 1000.0)

    def stats(self) -> dict:
        return dict(delivered=self.consumed, consumed=self.consumed, dropped=0, duplicates=0,
                    camera_fps=_fps_from_intervals(self._intervals), loop_fps=self._loop_fps())

    def release(self):
        self.cap.release()


class ThreadedCamera(_Reader):
    """A daemon thread keeps cap.read() busy so capture overlaps processing.

    Newest-frame policy: only the latest frame is kept. If processing is slower than
    the camera, older frames are dropped (counted in `dropped`) instead of queued:
    a queue would only add latency, since we'd be drawing where the hand *was*.
    """

    def __init__(self, cap):
        super().__init__(cap)
        self._cond = threading.Condition()
        self._frame, self._seq, self._t_arrival = None, 0, 0.0
        self._last_seq = 0       # seq of the last frame handed out
        self._seq0 = 0           # seq at the last reset_stats(), for `delivered`
        self._failed = self._stop = False
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    def _run(self):
        t_prev = None
        while not self._stop:
            # No output array is passed in, so cap.read() allocates a fresh array
            # every call. The thread therefore never writes into a frame the consumer
            # already holds, and read() can hand it out without a copy.
            ok, frame = self.cap.read()
            t = time.perf_counter()
            with self._cond:
                if not ok:
                    # Wake the consumer so read() returns ok=False instead of hanging.
                    self._failed = True
                    self._cond.notify_all()
                    return
                self._frame, self._t_arrival = frame, t
                self._seq += 1
                if t_prev is not None:
                    self._intervals.append(t - t_prev)
                t_prev = t
                self._cond.notify_all()

    def reset_stats(self):
        """Forget warm-up (camera start, model init) so stats() covers steady state."""
        with self._cond:
            self._reset_counters()
            self._intervals.clear()
            self._seq0 = self._seq

    def read(self, wait_new: bool = True, timeout: float = 1.0):
        """wait_new=True blocks until a frame newer than the last one handed out exists,
        so a frame is never processed twice. wait_new=False returns the latest frame at
        once, possibly the same one again (a duplicate): that would count as a loop
        iteration without new information and inflate the measured FPS."""
        t0 = time.perf_counter()
        with self._cond:
            if wait_new:
                if not self._cond.wait_for(lambda: self._seq > self._last_seq or self._failed,
                                           timeout):
                    return False, None, None
            elif self._seq == 0:
                self._cond.wait_for(lambda: self._seq > 0 or self._failed, timeout)
            if self._failed or self._seq == 0:
                return False, None, None
            frame, seq, t_arr = self._frame, self._seq, self._t_arrival
            if seq == self._last_seq:
                self.duplicates += 1
            else:  # frames the camera produced that we never processed (none before a reset)
                self.dropped += max(0, seq - max(self._last_seq, self._seq0) - 1)
            self._last_seq = seq
            self._consumed_now()
        now = time.perf_counter()
        return True, frame, dict(seq=seq, t_arrival=t_arr, age_ms=(now - t_arr) * 1000.0,
                                 wait_ms=(now - t0) * 1000.0)

    def stats(self) -> dict:
        with self._cond:
            intervals = list(self._intervals)
            delivered = self._seq - self._seq0
            out = dict(delivered=delivered, consumed=self.consumed, dropped=self.dropped,
                       duplicates=self.duplicates, loop_fps=self._loop_fps())
        out["camera_fps"] = _fps_from_intervals(intervals)
        return out

    def release(self):
        self._stop = True
        self._thread.join(timeout=2.0)  # at most one cap.read() still in flight
        self.cap.release()
