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

Camera reopen (play.py `w` / `--camera-reopen auto`): on this laptop (DSHOW), when a second
process (WhatsApp Desktop) opens the webcam both get ~1 fps, and the game's open capture STAYS
at ~1 fps after the other process lets go; only a fresh open restores the full rate.
`FpsWatchdog` is the pure decision logic (fed arrival times + black flags, says "reopen now",
with backoff); `is_black` flags the black frames DSHOW may deliver while the camera is held
elsewhere; `CameraOpenError` lets a reopen fail without exiting.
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


class CameraOpenError(SystemExit):
    """The camera could not be opened. A SystemExit, so an uncaught one ends the program with the
    message exactly as before; a reopen catches it and retries later."""


def open_camera(index: int, width: int, height: int, fourcc: str | None = "MJPG",
                fps: float | None = 30, manual_exposure: float | None = None,
                auto_exposure: bool = False) -> tuple[cv2.VideoCapture, dict]:
    # DirectShow opens much faster than the default MSMF backend on many Windows laptops.
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise CameraOpenError(f"Could not open camera {index}. Try --camera 1.")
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


def is_black(frame: np.ndarray, thresh: float = 8.0, step: int = 8) -> bool:
    """True for an (almost) all-black frame: mean of a 1-in-`step` pixel subsample below `thresh`
    (0-255). ~0.05 ms at 640x480. A dark room is ~20-60, a covered / blocked DSHOW camera ~0-3."""
    return frame is None or float(frame[::step, ::step].mean()) < thresh


class FpsWatchdog:
    """Decides when to reopen the webcam because it delivers too few usable frames.

    Pure logic (no camera, no clock): the caller feeds `observe(t, n, black)` per consumed frame,
    with t = arrival time (perf_counter s), n = frames the camera delivered since the previous
    observe (seq difference, so a slow loop does not look like a slow camera) and black = the frame
    is all black (`is_black`; black frames do not count as usable when count_black). Then
    `due(t)` says "reopen now":
      - only once a FULL window (`window_s`) has been observed since the last reset / reopen, and
        the usable fps over that window is below `min_fps` (or `stalled=True`: no frame at all);
      - never before the backoff since the last reopen has passed. Each automatic reopen sets
        next_allowed = t + backoff, then doubles backoff up to `max_backoff_s`
        (5, 10, 20, 30, 30 ... s), so a camera still held by another process is not thrashed;
      - a full window with good fps resets the backoff to `backoff_s` (a reopen that worked).
    `reset(t)` restarts the window (e.g. after a role swap back to the webcam: frames were not
    observed in between, so the gap must not count as low fps). `reopened(t, manual)` books a
    reopen: restarts the window; a manual reopen does not grow the backoff.
    """

    def __init__(self, min_fps: float = 3.0, window_s: float = 2.0, backoff_s: float = 5.0,
                 max_backoff_s: float = 30.0, count_black: bool = True):
        self.min_fps, self.window_s = float(min_fps), float(window_s)
        self.backoff_s, self.max_backoff_s = float(backoff_s), float(max_backoff_s)
        self.count_black = count_black
        self.backoff = self.backoff_s       # wait after the NEXT automatic reopen
        self.next_allowed = float("-inf")   # earliest time of the next automatic reopen
        self.n_reopens = 0
        self._t0 = None                     # window start (None until the first reset/observe)
        self._obs = deque()                 # (t, n_frames, n_black)

    def reset(self, t: float, backoff: bool = False):
        """Restart the measurement window at t (backoff=True also forgets the backoff)."""
        self._t0 = t
        self._obs.clear()
        if backoff:
            self.backoff, self.next_allowed = self.backoff_s, float("-inf")

    def observe(self, t: float, n: int = 1, black: bool = False):
        if self._t0 is None:
            self._t0 = t
        if n > 0:
            self._obs.append((t, int(n), int(n) if black else 0))

    def _prune(self, t: float):
        while self._obs and self._obs[0][0] <= t - self.window_s:
            self._obs.popleft()

    def window_full(self, t: float) -> bool:
        return self._t0 is not None and t - self._t0 >= self.window_s

    def fps(self, t: float) -> float | None:
        """Usable frames per second over the last window_s (None until the window is full)."""
        if not self.window_full(t):
            return None
        self._prune(t)
        n = sum(o[1] - (o[2] if self.count_black else 0) for o in self._obs)
        return n / self.window_s

    def black_frac(self, t: float) -> float | None:
        self._prune(t)
        n = sum(o[1] for o in self._obs)
        return sum(o[2] for o in self._obs) / n if n else None

    def due(self, t: float, stalled: bool = False) -> bool:
        if self._t0 is None:
            self._t0 = t
        fps = self.fps(t)
        if not stalled and fps is not None and fps >= self.min_fps:
            self.backoff = self.backoff_s  # a full good window: the last reopen worked
            return False
        if t < self.next_allowed:
            return False
        return stalled or (fps is not None and fps < self.min_fps)

    def reopened(self, t: float, manual: bool = False):
        self.n_reopens += 1
        self.reset(t)
        if manual:
            self.backoff = self.backoff_s
            self.next_allowed = t + self.backoff_s
        else:
            self.next_allowed = t + self.backoff
            self.backoff = min(self.backoff * 2.0, self.max_backoff_s)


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

    def peek(self):
        """(newest frame, t_arrival) or None, never blocking and WITHOUT touching the counters
        (consumed / dropped / duplicates) or the hand-out state: display-only use (the game UI's guesser
        tile shows the idle webcam in call role guess). The array is the reader's own: do not modify it."""
        with self._cond:
            if self._failed or self._seq == 0:
                return None
            return self._frame, self._t_arrival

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
        with self._cond:  # reading a released camera fails at once instead of waiting for the timeout
            self._failed = True
            self._cond.notify_all()
