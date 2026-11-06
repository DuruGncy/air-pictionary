"""Tests for ui.render_guesser_view, Dashboard ai_hidden and screens.list_monitors.
Run: .venv\\Scripts\\python.exe tests\\test_guesser_view.py (or pytest). Set GV_OUT_DIR to save sample PNGs."""
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airdraw import ui  # noqa: E402
from airdraw.gestures import Gesture  # noqa: E402
from airdraw.screens import list_monitors, pick_guesser_monitor  # noqa: E402

FRAME = (640, 480)
VALS = dict(debounce=3, hysteresis=True, on=1.15, off=1.0, clear_hold_ms=1000, smooth=True,
            min_cutoff=1.0, beta=0.05, brush=0, thickness=4)


def _strokes():
    t = np.linspace(0, 2 * np.pi, 40)
    return [(list(320 + 120 * np.cos(t)), list(240 + 120 * np.sin(t)), ((0, 0, 255), 4)),
            ([100.0, 200.0, 300.0], [100.0, 150.0, 100.0], ((255, 0, 0), 6)),
            ([50.0], [50.0], ((0, 0, 255), 4))]


PLAYING = dict(state="playing", time_left=12.3, duration=20.0, score_ai=1, score_friend=2,
               ai_locked=False)
RESULT = dict(state="result", time_left=8.0, duration=20.0, score_ai=1, score_friend=3, result="friend",
              ai_locked=False, target="house",
              ai_history=[dict(t_ms=1200, label="cat", p=.3), dict(t_ms=2500, label="cat", p=.4),
                          dict(t_ms=4100, label="house", p=.6)])
VOICE = dict(enabled=True, last_text="is it a cat", last_match="cat", last_correct=False)


def _views():
    s = _strokes()
    return {
        "none": ui.render_guesser_view(s, None, None, frame_size=FRAME),
        "idle": ui.render_guesser_view(s, dict(state="idle", duration=20.0), VOICE, frame_size=FRAME),
        "playing": ui.render_guesser_view(s, PLAYING, VOICE, frame_size=FRAME),
        "result": ui.render_guesser_view(s, RESULT, VOICE, frame_size=FRAME),
        "result_ai": ui.render_guesser_view(s, {**RESULT, "result": "ai", "ai_locked": True}, None,
                                            frame_size=FRAME),
    }


def test_shapes():
    for name, v in _views().items():
        assert v.shape == (720, 1280, 3) and v.dtype == np.uint8, name
    assert ui.render_guesser_view(_strokes(), PLAYING, size=(800, 600)).shape == (600, 800, 3)
    assert ui.render_guesser_view([], PLAYING).shape == (720, 1280, 3)


def test_target_hidden_while_playing():
    s = _strokes()
    orig = ui.time_ms_now
    ui.time_ms_now = lambda: 0.0  # the "AI is watching..." dots animate with the clock
    try:
        a = ui.render_guesser_view(s, PLAYING, VOICE, frame_size=FRAME)
        b = ui.render_guesser_view(s, {**PLAYING, "target": "house", "ai_label": "house",
                                       "ai_history": RESULT["ai_history"]}, VOICE, frame_size=FRAME)
        r = ui.render_guesser_view(s, RESULT, VOICE, frame_size=FRAME)
    finally:
        ui.time_ms_now = orig
    assert np.array_equal(a, b)
    assert not np.array_equal(a, r)


def _dash_info(rnd):
    return dict(state=Gesture.DRAW, raw=Gesture.DRAW, ext=None, palm_frac=None, gt=None, saved=0, strokes=0,
                fps=30.0, cam_fps=30.0, latency={}, guesses=[("cat", .6), ("dog", .2), ("sun", .1)],
                round=rnd, message=None, voice=None)


def test_dashboard_ai_hidden():
    frame = np.zeros((480, 640, 3), np.uint8)
    rnd = dict(state="playing", target="cat", time_left=10.0, duration=20.0, score_ai=0, score_friend=0,
               result=None, ai_locked=False)
    d0 = ui.Dashboard("t", VALS, [(0, 0, 255)])
    d1 = ui.Dashboard("t", VALS, [(0, 0, 255)], ai_hidden=False)
    d2 = ui.Dashboard("t", VALS, [(0, 0, 255)], ai_hidden=True)
    a = d0.render(frame, _dash_info(rnd)).copy()
    assert np.array_equal(a, d1.render(frame, _dash_info(rnd)).copy())
    assert not np.array_equal(a, d2.render(frame, _dash_info(rnd)).copy())
    for extra in ({"ai_locked": True}, {"state": "result", "result": "ai"}):
        r = {**rnd, **extra}
        assert np.array_equal(d0.render(frame, _dash_info(r)).copy(), d2.render(frame, _dash_info(r)).copy())


def test_monitors():
    ms = list_monitors()
    assert len(ms) >= 1
    for m in ms:
        print("monitor", m)
    assert ms[0]["primary"]
    assert pick_guesser_monitor([ms[0]]) is None
    assert pick_guesser_monitor(ms, 0) is ms[0]
    two = [dict(x=0, y=0, w=1, h=1, primary=True), dict(x=1, y=0, w=1, h=1, primary=False)]
    assert pick_guesser_monitor(two) is two[1]


def _synth_strokes(n_strokes=8, n_points=300, seed=0):
    """~300 air-drawing-like points in ~8 strokes (wobbly arcs and lines, some leave the frame)."""
    rng = np.random.default_rng(seed)
    out, per = [], n_points // n_strokes
    for k in range(n_strokes):
        t = np.linspace(0, 1, per)
        cx, cy, r = rng.uniform(150, 490), rng.uniform(120, 360), rng.uniform(40, 140)
        a0, a1 = rng.uniform(0, 2 * np.pi), rng.uniform(1, 5)
        xs = cx + r * np.cos(a0 + a1 * t) + rng.normal(0, 2.0, per)
        ys = cy + r * np.sin(a0 + a1 * t) + rng.normal(0, 2.0, per)
        out.append((xs.tolist(), ys.tolist()))
    return out


def test_cached_view_matches_fresh():
    """GuesserView (cached, incremental) == render_guesser_view (from scratch) at every step of a
    growing drawing with pen-ups, a 1-point stroke, undo, clear, a stroke leaving the canvas band,
    state changes (idle -> playing -> result -> playing), voice changes, the dots animation and a size
    change, through a real Drawing (append-only display strokes, stable identities)."""
    from airdraw.drawing import Drawing
    orig = ui.time_ms_now
    clock = [0.0]
    ui.time_ms_now = lambda: clock[0]
    try:
        gv, d = ui.GuesserView(), Drawing()
        steps = [0]
        sizes = [(1280, 720)]

        def check(info, voice=None, frame=FRAME, size=None):
            size = size or sizes[0]
            v0 = gv.version
            a = gv.render(d.display_strokes(), info, voice, size=size, frame_size=frame)
            b = ui.render_guesser_view(d.display_strokes(), info, voice, size=size, frame_size=frame)
            assert a.shape == b.shape and np.array_equal(a, b), (steps[0], info, size,
                                                                int((a != b).any(axis=2).sum()))
            # version: unchanged => same image as the previous call
            if gv.version == v0:
                assert np.array_equal(a, check.prev), steps[0]
            check.prev = a.copy()
            steps[0] += 1

        check.prev = None
        check(None)
        check(dict(state="idle", duration=20.0), VOICE)
        check(dict(state="idle", duration=20.0), VOICE)  # unchanged
        style = ((0, 0, 255), 4)
        for k, (xs, ys) in enumerate(_synth_strokes()):
            d.pen_down(((255, 0, 0), 6) if k == 3 else style)
            check({**PLAYING, "time_left": 20.0 - k})  # empty current stroke
            for i, (x, y) in enumerate(zip(xs, ys)):
                clock[0] += 33.0
                info = {**PLAYING, "time_left": 20.0 - k - i / 30.0}
                d.add_point(x, y, clock[0])
                check(info, VOICE if i % 20 < 10 else None)
                if i % 7 == 3:
                    check(info, VOICE if i % 20 < 10 else None)  # same frame again
            d.pen_up()
            check({**PLAYING, "time_left": 19.0 - k})
            if k == 2:  # 1-point stroke (shown as a dot) then dropped at pen-up
                d.add_point(300.0, 200.0, clock[0])
                check(PLAYING)
                d.pen_up()
                check(PLAYING)
            if k == 4:
                d.undo()
                check(PLAYING)
            if k == 5:  # a stroke leaving the frame upwards: drawn over the header band
                for i in range(30):
                    d.add_point(320.0 + i, 40.0 - 4 * i, clock[0] + i)
                    check(PLAYING)
                d.undo()
                check(PLAYING)
            if k == 6:  # one leaving downwards (over the footer) and kept, then the dots animate
                for i in range(40):
                    d.add_point(200.0 + 5 * i, 420.0 + 6 * i, clock[0] + i)
                    check(PLAYING, VOICE)
                d.pen_up()
                for _ in range(3):
                    clock[0] += 400.0
                    check(PLAYING, VOICE)
        # One long self-crossing stroke (loops over itself and over earlier strokes): the incremental
        # tail redraw then needs several separate runs of segments.
        d.pen_down(style)
        t = np.linspace(0, 1, 160)
        for i, (x, y) in enumerate(zip(320 + 150 * np.cos(6 * np.pi * t) + 100 * t,
                                       240 + 90 * np.sin(4 * np.pi * t))):
            d.add_point(float(x), float(y), clock[0] + i)
            check(PLAYING)
        d.pen_up()
        check(PLAYING)
        check(RESULT, VOICE)
        check({**RESULT, "result": "ai", "ai_locked": True}, None)
        sizes[0] = (1920, 1080)
        check(PLAYING, VOICE)
        check(PLAYING, VOICE, frame=None)  # frame size from the strokes
        sizes[0] = (800, 600)
        check(PLAYING, VOICE)
        d.clear()
        check(PLAYING, VOICE)
        for i in range(5):
            d.add_point(100.0 + 10 * i, 100.0, clock[0] + i)
            check(PLAYING, VOICE)
        # Fresh list objects every call (no stable identities): still exact.
        s = _strokes()
        for _ in range(3):
            a = gv.render([(list(x), list(y), st) for x, y, st in s], PLAYING, VOICE, size=(1280, 720),
                          frame_size=FRAME)
            assert np.array_equal(a, ui.render_guesser_view(s, PLAYING, VOICE, size=(1280, 720),
                                                            frame_size=FRAME))
        print(f"cached == fresh at {steps[0]} steps")
    finally:
        ui.time_ms_now = orig


def test_cached_view_target_hidden_while_playing():
    s = _strokes()
    orig = ui.time_ms_now
    ui.time_ms_now = lambda: 0.0
    try:
        g1, g2 = ui.GuesserView(), ui.GuesserView()
        leak = {**PLAYING, "target": "house", "ai_label": "house", "ai_history": RESULT["ai_history"]}
        for info2 in (PLAYING, leak, leak):
            a = g1.render(s, PLAYING, VOICE, frame_size=FRAME).copy()
            b = g2.render(s, info2, VOICE, frame_size=FRAME).copy()
            assert np.array_equal(a, b)
        assert g1.version == g2.version  # the target does not even trigger a redraw
        r = g1.render(s, RESULT, VOICE, frame_size=FRAME)
        assert not np.array_equal(a, r)
    finally:
        ui.time_ms_now = orig


def main():
    test_shapes()
    test_target_hidden_while_playing()
    test_cached_view_matches_fresh()
    test_cached_view_target_hidden_while_playing()
    test_dashboard_ai_hidden()
    test_monitors()
    out = os.environ.get("GV_OUT_DIR")
    if out:
        for name, v in _views().items():
            cv2.imwrite(str(Path(out) / f"guesser_{name}.png"), v)
    print("OK")


if __name__ == "__main__":
    main()
