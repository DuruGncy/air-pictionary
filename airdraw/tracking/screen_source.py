"""Screen-region frame source: a drop-in for `ThreadedCamera` that grabs part of the screen.

Why: remote play over a video call. The drawer air-draws in front of her own camera; her
video shows up in a call window (e.g. WhatsApp Desktop) on this screen. Grabbing that
window region and feeding it to the same HandTracker -> gestures -> drawing pipeline means
nothing downstream has to know the frames come from a call instead of the webcam.

Interface (mirrors `airdraw.tracking.camera.ThreadedCamera`):
  read(wait_new=True, timeout=1.0) -> (ok, frame, info)
      frame: (H, W, 3) uint8 BGR, C-contiguous, a fresh array per grab (never reused).
      info:  seq, t_arrival (perf_counter s, taken right after the grab), age_ms, wait_ms
             (same keys as ThreadedCamera), plus grab_ms (time the grab + BGRA->BGR took
             in the thread) and repeat (True if the pixels equal the previous grab).
  stats(), reset_stats(), release(), context manager. Newest-frame-only.

Timestamps: t_arrival is strictly increasing across frames (perf_counter is monotonic and
grabs are sequential; it is additionally forced up by 1 us if two grabs ever collide).
Callers derive the MediaPipe VIDEO timestamp exactly like play.py does for the camera:
    now_ms = (info["t_arrival"] - t_start) * 1000.0
and HandTracker.process() bumps equal integer milliseconds by +1, so the VIDEO-mode
"strictly increasing" requirement holds.

Repeats: a call window repaints at the call's video rate (often 15-25 fps, lower under
bad network), so grabbing at 30 fps returns some frames whose pixels did not change.
They are still distinct grabs (new arrays, new timestamps); `repeat` flags them, stats()
reports `content_fps` (rate of frames that actually changed), and skip_repeats=True drops
them in the thread so the consumer only ever sees changed frames (saves tracker CPU).

DPI: on a scaled display (this laptop: 150 %, 2560x1600 physical = 1707x1067 logical)
mss makes the whole process per-monitor DPI aware when it is created, and then works in
PHYSICAL pixels. `set_dpi_aware()` does the same thing explicitly; call it (or construct a
ScreenRegionSource / call select_region) BEFORE creating any OpenCV window, so window
sizes and all coordinates in the process are physical pixels from the start. Regions are
always in physical screen pixels (mss coordinates). Note: OpenCV windows then appear
smaller (no bitmap scaling by Windows) and airdraw.ui.screens.list_monitors() should be
called with dpi_aware=True so its coordinates match.
"""
import json
import sys
import threading
import time
import zlib
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from airdraw.paths import RESULTS_REMOTE
from airdraw.tracking.camera import _fps_from_intervals, _Reader

DEFAULT_REGION_PATH = RESULTS_REMOTE / "region.json"  # per-machine state, gitignored


def set_dpi_aware() -> None:
    """Make the process per-monitor DPI aware (what mss does anyway). Process-wide and
    irreversible: call before any OpenCV window exists. No-op off Windows."""
    if sys.platform != "win32":
        return
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
    except Exception:  # already set (E_ACCESSDENIED) or pre-8.1 Windows
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _new_mss():
    import mss
    return mss.MSS() if hasattr(mss, "MSS") else mss.mss()  # mss >= 10 deprecates mss.mss()


def _to_region(region) -> tuple[int, int, int, int]:
    if isinstance(region, dict):
        region = (region["left"], region["top"], region["width"], region["height"])
    left, top, width, height = (int(v) for v in region)
    if width <= 0 or height <= 0:
        raise ValueError(f"region needs a positive size, got {width}x{height}")
    return left, top, width, height


class _NullCap:
    """_Reader expects a cap; the screen has nothing to release."""

    def release(self):
        pass


class ScreenRegionSource(_Reader):
    """Background thread grabbing (left, top, width, height) physical screen pixels with mss.

    fps: grab-rate cap (default 30) so the thread does not burn a core; None/0 = uncapped.
    skip_repeats: don't publish grabs whose pixels equal the previous grab (see module doc).
    The mss instance is created INSIDE the thread: on Windows it holds thread-bound GDI
    handles (device contexts), which must not be used from another thread.
    """

    def __init__(self, region, fps: float | None = 30, skip_repeats: bool = False):
        super().__init__(_NullCap())
        self.region = _to_region(region)
        self.fps_cap = fps if fps and fps > 0 else None
        self.skip_repeats = skip_repeats
        set_dpi_aware()  # in the caller's thread, before it opens any window
        self._cond = threading.Condition()
        self._frame, self._seq, self._t_arrival = None, 0, 0.0
        self._grab_ms, self._repeat = 0.0, False
        self._last_seq = 0
        self._seq0 = 0
        self._grabs = self._repeats = 0          # all grabs / unchanged grabs since reset
        self._content_intervals = deque(maxlen=10_000)  # intervals between changed frames
        self._failed = self._stop = False
        self.error: str | None = None
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name="screen", daemon=True)
        self._thread.start()
        self._ready.wait(5.0)  # mss created (or failed) before we return
        if self._failed:
            raise RuntimeError(f"screen capture failed: {self.error}")

    def _run(self):
        left, top, width, height = self.region
        mon = {"left": left, "top": top, "width": width, "height": height}
        try:
            sct = _new_mss()
        except Exception as e:  # noqa: BLE001
            self.error, self._failed = repr(e), True
            self._ready.set()
            return
        self._ready.set()
        period = 1.0 / self.fps_cap if self.fps_cap else 0.0
        t_prev = t_prev_content = None
        prev_sig = None
        t_next = time.perf_counter()
        try:
            while not self._stop:
                if period:
                    delay = t_next - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                    # Fixed schedule; if we fell behind by more than a period, resync
                    # instead of bursting to catch up.
                    t_next = max(t_next + period, time.perf_counter())
                t0 = time.perf_counter()
                try:
                    shot = sct.grab(mon)
                    # BGRA buffer -> new contiguous BGR array (cvtColor always allocates).
                    frame = cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR)
                except Exception as e:  # noqa: BLE001  (e.g. region off-screen, session locked)
                    with self._cond:
                        self.error, self._failed = repr(e), True
                        self._cond.notify_all()
                    return
                t = time.perf_counter()
                # Cheap change detector: CRC of a strided subsample (~1/64 of the pixels).
                sig = zlib.crc32(np.ascontiguousarray(frame[::8, ::8]).data)
                repeat = sig == prev_sig
                prev_sig = sig
                with self._cond:
                    self._grabs += 1
                    if repeat:
                        self._repeats += 1
                    else:
                        if t_prev_content is not None:
                            self._content_intervals.append(t - t_prev_content)
                        t_prev_content = t
                    if repeat and self.skip_repeats:
                        continue
                    if t <= self._t_arrival:  # keep timestamps strictly increasing
                        t = self._t_arrival + 1e-6
                    self._frame, self._t_arrival = frame, t
                    self._grab_ms, self._repeat = (t - t0) * 1000.0, repeat
                    self._seq += 1
                    if t_prev is not None:
                        self._intervals.append(t - t_prev)
                    t_prev = t
                    self._cond.notify_all()
        finally:
            sct.close()

    def reset_stats(self):
        """Forget warm-up so stats() covers steady state."""
        with self._cond:
            self._reset_counters()
            self._intervals.clear()
            self._content_intervals.clear()
            self._grabs = self._repeats = 0
            self._seq0 = self._seq

    def read(self, wait_new: bool = True, timeout: float = 1.0):
        """Same semantics as ThreadedCamera.read(): wait_new=True never hands out a frame twice."""
        t0 = time.perf_counter()
        with self._cond:
            if wait_new:
                if not self._cond.wait_for(lambda: self._seq > self._last_seq or self._failed, timeout):
                    return False, None, None
            elif self._seq == 0:
                self._cond.wait_for(lambda: self._seq > 0 or self._failed, timeout)
            if self._failed or self._seq == 0:
                return False, None, None
            frame, seq, t_arr = self._frame, self._seq, self._t_arrival
            grab_ms, repeat = self._grab_ms, self._repeat
            if seq == self._last_seq:
                self.duplicates += 1
            else:
                self.dropped += max(0, seq - max(self._last_seq, self._seq0) - 1)
            self._last_seq = seq
            self._consumed_now()
        now = time.perf_counter()
        return True, frame, dict(seq=seq, t_arrival=t_arr, age_ms=(now - t_arr) * 1000.0,
                                 wait_ms=(now - t0) * 1000.0, grab_ms=grab_ms, repeat=repeat)

    def peek(self):
        """(newest frame, t_arrival) or None: non-blocking, counters untouched (display only, see
        ThreadedCamera.peek)."""
        with self._cond:
            if self._failed or self._seq == 0:
                return None
            return self._frame, self._t_arrival

    def stats(self) -> dict:
        """ThreadedCamera keys (camera_fps = rate of published grabs) plus grabs, repeats and
        content_fps (rate of grabs whose pixels changed: the call's effective video fps)."""
        with self._cond:
            intervals = list(self._intervals)
            content = list(self._content_intervals)
            out = dict(delivered=self._seq - self._seq0, consumed=self.consumed, dropped=self.dropped,
                       duplicates=self.duplicates, loop_fps=self._loop_fps(),
                       grabs=self._grabs, repeats=self._repeats)
        out["camera_fps"] = _fps_from_intervals(intervals)
        out["content_fps"] = _fps_from_intervals(content)
        return out

    def release(self):
        self._stop = True
        self._thread.join(timeout=2.0)
        self.cap.release()


# ---------------------------------------------------------------- region helpers

def list_screen_monitors() -> list[dict]:
    """mss monitors in physical pixels: [0] = all monitors together, [1..] = each monitor."""
    set_dpi_aware()
    with _new_mss() as sct:
        return [dict(m) for m in sct.monitors]


def select_region(monitor: int = 1, max_display: tuple[int, int] = (1600, 900),
                  window: str = "Select the call video (drag, Enter/Space = OK, c = cancel)"):
    """Grab a monitor (1 = first/primary, 0 = all monitors), show it downscaled, let the user
    drag a box with cv2.selectROI, and return (left, top, width, height) in physical screen
    pixels (mss coordinates). Returns None if cancelled.

    Tip: put the call in a large (ideally full-screen) window first; select only the
    remote video, not the self-view thumbnail or the call buttons.
    """
    set_dpi_aware()  # before the selectROI window, so nothing is bitmap-scaled
    with _new_mss() as sct:
        mon = sct.monitors[monitor]
        img = cv2.cvtColor(np.asarray(sct.grab(mon)), cv2.COLOR_BGRA2BGR)
    h, w = img.shape[:2]
    s = min(1.0, max_display[0] / w, max_display[1] / h)
    shown = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    try:
        x, y, rw, rh = cv2.selectROI(window, shown, showCrosshair=False, fromCenter=False)
    finally:
        cv2.destroyWindow(window)
    if rw <= 0 or rh <= 0:
        return None
    return (mon["left"] + round(x / s), mon["top"] + round(y / s), round(rw / s), round(rh / s))


def save_region(path: Path | str | None, region) -> Path:
    path = Path(path or DEFAULT_REGION_PATH)
    left, top, width, height = _to_region(region)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(left=left, top=top, width=width, height=height,
                                    units="physical screen pixels (mss)"), indent=2) + "\n")
    return path


def load_region(path: Path | str | None = None) -> tuple[int, int, int, int]:
    path = Path(path or DEFAULT_REGION_PATH)
    if not path.exists():
        raise FileNotFoundError(f"no saved region at {path}; pick one with --select")
    return _to_region(json.loads(path.read_text()))
