"""Test for airdraw.ui.recorder.Recorder (real-time recording): synthetic frames at an irregular rate.

Run: .venv\\Scripts\\python.exe tests\\test_record.py (or pytest).
3 s of wall-clock time at 8-20 fps must give a video of ~3 s (+-0.2 s) with no drops.
"""
import random
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airdraw.ui.recorder import Recorder  # noqa: E402


def test_record_realtime(out_dir=None):
    out_dir = Path(out_dir or tempfile.mkdtemp())
    rec = Recorder(out_dir / "t.mp4", fps=30)
    rng = random.Random(0)
    t0 = time.perf_counter()
    costs, i = [], 0
    while time.perf_counter() - t0 < 3.0:
        frame = np.full((480, 800, 3), (i * 7) % 256, np.uint8)
        cv2.putText(frame, str(i), (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 4)
        if i == 5:
            frame = cv2.resize(frame, (640, 360))  # a size change must be handled
        t = time.perf_counter()
        rec.add(frame)
        costs.append((time.perf_counter() - t) * 1000)
        i += 1
        time.sleep(1.0 / rng.uniform(8, 20))
    dur, written, dropped = rec.close()
    cap = cv2.VideoCapture(str(rec.path))
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    ok, f = cap.read()
    cap.release()
    wall = time.perf_counter() - t0
    print(f"{rec.path.name}: {i} loop frames, wall {wall:.2f} s, video {n} frames @ {fps:g} = {n / fps:.2f} s, "
          f"written {written}, dropped {dropped}; add() cost median {np.median(costs):.2f} ms, max {max(costs):.2f} ms")
    assert ok and f.shape[:2] == (480, 800)
    assert dropped == 0 and n == written
    assert abs(n / fps - wall) < 0.2, (n / fps, wall)
    return rec.path


if __name__ == "__main__":
    test_record_realtime(ROOT / "recordings" / "_test")
    print("OK")
