"""Plain-assert tests for the webcam reopen logic (play.py `w` / --camera-reopen auto).

FpsWatchdog is pure (fed timestamps, no clock, no camera), so the trigger, backoff growth, reset after a
working reopen and reset on a role swap are tested with synthetic arrival times. The reader part uses a
fake VideoCapture (no device).

Run: .venv\\Scripts\\python.exe tests\\test_camera_reopen.py (or pytest).
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airdraw.tracking.camera import (CameraOpenError, FpsWatchdog, SyncCamera, ThreadedCamera,  # noqa: E402
                                     is_black)
from play import KEY_ACTIONS  # noqa: E402


def _feed(wd, t0, t1, fps, black=False):
    """Observe frames at `fps` from t0 (exclusive) to t1 (inclusive); returns t1."""
    n = int(round((t1 - t0) * fps))
    for i in range(1, n + 1):
        wd.observe(t0 + i / fps, 1, black)
    return t1


def _wd(**kw):
    wd = FpsWatchdog(min_fps=3.0, window_s=2.0, backoff_s=5.0, max_backoff_s=30.0, **kw)
    wd.reset(0.0)
    return wd


def test_good_fps_never_due():
    wd = _wd()
    t = 0.0
    while t < 20:
        t = _feed(wd, t, t + 0.5, 30)
        assert not wd.due(t)
    assert 29 <= wd.fps(t) <= 31 and wd.black_frac(t) == 0.0


def test_low_fps_due_only_after_full_window():
    wd = _wd()
    _feed(wd, 0.0, 1.9, 1)
    assert wd.fps(1.9) is None and not wd.due(1.9)  # window not full yet: no decision
    _feed(wd, 1.9, 2.0, 1)
    assert wd.fps(2.0) < 3 and wd.due(2.0)


def test_backoff_grows_and_caps():
    wd = _wd()
    t = _feed(wd, 0.0, 2.0, 1)
    assert wd.due(t)
    times = []
    for _ in range(6):  # camera stays at 1 fps: reopen whenever allowed, record when
        while not wd.due(t):
            t = round(t + 0.1, 6)
            wd.observe(t, 1 if abs(t - round(t)) < 1e-6 else 0)
        times.append(t)
        wd.reopened(t)
    gaps = [round(b - a, 1) for a, b in zip(times, times[1:])]
    assert gaps == [5.0, 10.0, 20.0, 30.0, 30.0], gaps
    assert wd.n_reopens == 6


def test_backoff_reset_after_success():
    wd = _wd()
    t = _feed(wd, 0.0, 2.0, 1)
    assert wd.due(t)
    wd.reopened(t)                  # next allowed t+5, backoff now 10
    t = _feed(wd, t, t + 5.0, 1)    # still bad
    assert wd.due(t) and wd.backoff == 10.0
    wd.reopened(t)                  # next allowed +10, backoff 20
    t = _feed(wd, t, t + 3.0, 30)   # this one worked: a full good window
    assert not wd.due(t) and wd.backoff == 5.0
    # later the camera goes bad again: the first retry waits only the base backoff
    t0 = t
    t = _feed(wd, t, t + 20.0, 1)
    assert wd.due(t)
    wd.reopened(t)
    assert wd.next_allowed - t == 5.0 and t > t0


def test_reset_on_role_swap():
    wd = _wd()
    t = _feed(wd, 0.0, 5.0, 30)
    assert not wd.due(t)
    # role guess for 60 s: the webcam is not observed. Without a reset the gap looks like 0 fps ...
    t_back = t + 60.0
    assert wd.due(t_back)
    # ... with the reset done by the swap back to role draw, it does not
    wd2 = _wd()
    t = _feed(wd2, 0.0, 5.0, 30)
    wd2.reset(t + 60.0)
    t = t + 60.0
    assert not wd2.due(t) and wd2.fps(t) is None
    t = _feed(wd2, t, t + 1.0, 30)
    assert not wd2.due(t)          # window still not full: no decision
    t = _feed(wd2, t, t + 2.0, 30)
    assert not wd2.due(t) and wd2.fps(t) >= 29


def test_black_frames_are_not_usable():
    wd = _wd()
    t = _feed(wd, 0.0, 2.0, 30, black=True)
    assert wd.fps(t) == 0.0 and wd.black_frac(t) == 1.0 and wd.due(t)
    wd2 = _wd(count_black=False)
    t = _feed(wd2, 0.0, 2.0, 30, black=True)
    assert not wd2.due(t)
    assert is_black(np.zeros((480, 640, 3), np.uint8))
    assert is_black(np.full((480, 640, 3), 3, np.uint8))
    assert not is_black(np.full((480, 640, 3), 25, np.uint8))  # a dark room is not "black"


def test_seq_counting_slow_loop_is_not_slow_camera():
    """The loop consumes 1 frame/s but the camera delivered 30 in between (seq difference): good fps."""
    wd = _wd()
    for i in range(1, 6):
        wd.observe(float(i), 30)
    assert wd.fps(5.0) >= 29 and not wd.due(5.0)


def test_stalled_respects_backoff():
    wd = _wd()
    assert wd.due(0.5, stalled=True)   # no frame at all: no need to wait for a full window
    wd.reopened(0.5)
    assert not wd.due(1.5, stalled=True) and not wd.due(5.4, stalled=True)
    assert wd.due(5.5, stalled=True)


def test_manual_reopen_does_not_grow_backoff():
    wd = _wd()
    wd.reopened(1.0, manual=True)
    assert wd.backoff == 5.0 and wd.next_allowed == 6.0
    t = _feed(wd, 1.0, 6.0, 1)
    assert wd.due(t)
    wd.reopened(t)
    assert wd.backoff == 10.0


def test_scenario_whatsapp_releases_camera():
    """Simulated call: WhatsApp holds the camera (1 fps) until t=12, then lets go; the open capture stays
    at 1 fps until it is reopened (measured behaviour), a reopen after t=12 restores 30 fps."""
    wd = _wd()
    t, dt, reopens, cam_fps = 0.0, 1 / 30, [], 1.0
    next_frame = 1.0 / cam_fps
    while t < 60.0:
        t = round(t + dt, 6)
        if t >= next_frame:
            wd.observe(t, 1)
            next_frame = t + 1.0 / cam_fps
        if wd.due(t):
            reopens.append(t)
            wd.reopened(t)
            cam_fps = 30.0 if t >= 12.0 else 1.0
            next_frame = t + 0.2 + 1.0 / cam_fps  # the first frame after an open takes a while
    assert reopens[0] < 2.5, reopens                  # bad from the start: first reopen after 2 s
    assert all(r < 30.0 for r in reopens), reopens    # recovered quickly once released (backoff <= 20 s)
    assert reopens[-1] >= 12.0 and cam_fps == 30.0
    assert not wd.due(60.0) and wd.backoff == 5.0     # and stays good, backoff reset
    assert len(reopens) <= 4, reopens


class _FakeCap:
    def __init__(self, fps=200.0):
        self.dt, self.released, self.n = 1.0 / fps, False, 0

    def read(self):
        if self.released:
            return False, None
        time.sleep(self.dt)
        self.n += 1
        return True, np.full((48, 64, 3), 100, np.uint8)

    def release(self):
        self.released = True


def test_released_reader_fails_fast():
    for make in (ThreadedCamera, SyncCamera):
        cam = make(_FakeCap())
        ok, frame, info = cam.read()
        assert ok and info["seq"] >= 1
        cam.release()
        t0 = time.perf_counter()
        ok, frame, info = cam.read()
        assert not ok and time.perf_counter() - t0 < 0.2, make.__name__
        st = cam.stats()  # stats still work on a released reader (summed into capture_*.json)
        assert {"delivered", "consumed", "dropped", "duplicates", "camera_fps"} <= set(st)


def test_new_reader_timestamps_after_reopen():
    """A reopen = new reader: its frames all arrive after the old one's, so now_ms stays increasing."""
    a = ThreadedCamera(_FakeCap())
    _, _, ia = a.read()
    a.release()
    t_reopen = time.perf_counter()
    b = ThreadedCamera(_FakeCap())
    _, _, ib = b.read()
    b.release()
    assert ib["t_arrival"] > t_reopen > ia["t_arrival"] and ib["seq"] >= 1


def test_key_binding_and_error_type():
    assert KEY_ACTIONS[ord("w")] == "camera:reopen"
    assert KEY_ACTIONS[ord("c")] == "clear"  # c stays clear
    assert list(KEY_ACTIONS.values()).count("camera:reopen") == 1
    assert issubclass(CameraOpenError, SystemExit)  # uncaught at startup: same exit as before


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"OK: {len(tests)} tests passed")
