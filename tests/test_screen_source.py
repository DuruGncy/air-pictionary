"""Test for airdraw.tracking.screen_source.ScreenRegionSource (real screen grabs, no call needed).

Run: .venv\\Scripts\\python.exe tests\\test_screen_source.py (or pytest).
Opens a small region of the primary monitor, reads ~10 frames and checks shape/dtype/contiguity,
that every frame is a new grab (new seq, new array), strictly increasing timestamps, sane stats,
save/load of the region JSON, and that release() stops the thread.
"""
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airdraw.tracking.screen_source import (ScreenRegionSource, list_screen_monitors,  # noqa: E402
                                            load_region, save_region)

REGION = (10, 20, 320, 240)


def test_read_frames():
    with ScreenRegionSource(REGION, fps=30) as src:
        frames, infos = [], []
        for _ in range(10):
            ok, frame, info = src.read(timeout=2.0)
            assert ok, f"read failed: {src.error}"
            frames.append(frame)
            infos.append(info)
        stats = src.stats()
        thread = src._thread
    for f in frames:
        assert f.shape == (240, 320, 3), f.shape
        assert f.dtype == np.uint8
        assert f.flags["C_CONTIGUOUS"]
    assert len({id(f) for f in frames}) == len(frames), "frames must be distinct arrays"
    assert not any(np.shares_memory(a, b) for a, b in zip(frames, frames[1:]))
    seqs = [i["seq"] for i in infos]
    assert all(b > a for a, b in zip(seqs, seqs[1:])), seqs  # wait_new: never the same frame twice
    ts = [i["t_arrival"] for i in infos]
    assert all(b > a for a, b in zip(ts, ts[1:])), ts
    ms = [int((t - ts[0]) * 1000) for t in ts]
    assert all(b > a for a, b in zip(ms, ms[1:])), f"ms timestamps collide at 30 fps: {ms}"
    for i in infos:
        assert {"seq", "t_arrival", "age_ms", "wait_ms", "grab_ms", "repeat"} <= i.keys()
        assert i["age_ms"] >= 0 and i["wait_ms"] >= 0 and i["grab_ms"] > 0
    assert stats["consumed"] == 10 and stats["duplicates"] == 0
    assert stats["camera_fps"] and 20 < stats["camera_fps"] < 40, stats  # 30 fps cap
    assert not thread.is_alive(), "release() must stop the grab thread"
    fps = stats["camera_fps"]
    print(f"ok: 10 frames {frames[0].shape} {frames[0].dtype}, capture {fps:.1f} fps, "
          f"grab median {np.median([i['grab_ms'] for i in infos]):.2f} ms, repeats "
          f"{sum(i['repeat'] for i in infos)}/10")


def test_wait_new_false_and_release_twice():
    src = ScreenRegionSource(REGION, fps=30)
    ok1, f1, i1 = src.read(wait_new=False)
    ok2, f2, i2 = src.read(wait_new=False)  # immediately: usually the same frame -> duplicate
    assert ok1 and ok2
    if i2["seq"] == i1["seq"]:
        assert f2 is f1 and src.stats()["duplicates"] == 1
    src.release()
    src.release()  # idempotent
    print("ok: wait_new=False duplicates counted, double release fine")


def test_region_json():
    p = Path(tempfile.mkdtemp()) / "region.json"
    save_region(p, (1, 2, 300, 200))
    assert load_region(p) == (1, 2, 300, 200)
    print(f"ok: region json round-trip ({p})")


def test_monitors_physical():
    mons = list_screen_monitors()
    assert len(mons) >= 2  # [0] = all, [1] = first monitor
    print(f"ok: monitors (physical px) {[(m['left'], m['top'], m['width'], m['height']) for m in mons]}")


if __name__ == "__main__":
    n0 = threading.active_count()
    test_read_frames()
    test_wait_new_false_and_release_twice()
    test_region_json()
    test_monitors_physical()
    time.sleep(0.1)
    assert threading.active_count() == n0, "leftover threads"
    print("all screen_source tests passed")
