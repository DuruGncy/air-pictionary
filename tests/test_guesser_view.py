"""Tests for ui.render_guesser_view, Dashboard ai_hidden and screens.list_monitors.
Run: .venv\\Scripts\\python.exe tests\\test_guesser_view.py (or pytest). Set GV_OUT_DIR to save sample PNGs."""
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airdraw.ui import dashboard as ui  # noqa: E402
from airdraw.tracking.gestures import Gesture  # noqa: E402
from airdraw.ui.screens import list_monitors, pick_guesser_monitor  # noqa: E402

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
    from airdraw.tracking.drawing import Drawing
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


def _camera(seed=0, size=FRAME):
    """Synthetic textured 'camera' frame (BGR uint8), different per seed like a live feed."""
    rng = np.random.default_rng(seed)
    w, h = size
    img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    cv2.circle(img, (w // 2 + 7 * seed % 50, h // 2), 60, (40, 180, 220), -1)
    return img


def test_camera_shown_in_canvas():
    cam = _camera()
    a = ui.render_guesser_view([], PLAYING, None, frame_size=FRAME, camera=cam)
    b = ui.render_guesser_view([], PLAYING, None, frame_size=FRAME)
    assert a.shape == b.shape == (720, 1280, 3)
    geo = ui._canvas_geometry(1280, 720, ui._g_bot_h("playing"), [], FRAME)
    x0, y0, x1, y1 = ui._canvas_rect(geo)
    inner = (slice(y0 + 3, y1 - 3), slice(x0 + 3, x1 - 3))
    assert (b[inner] == 255).all()  # white canvas without a camera
    assert not (a[inner] == 255).all()  # camera pixels inside
    assert np.array_equal(a[:y0 - 2], b[:y0 - 2]) and np.array_equal(a[y1 + 3:], b[y1 + 3:])  # header / footer
    # frame_size defaults to the camera size
    assert np.array_equal(a, ui.render_guesser_view([], PLAYING, None, camera=cam))
    # the strokes are already in the camera image (the drawer's frame): not drawn a second time
    assert np.array_equal(a, ui.render_guesser_view(_strokes(), PLAYING, None, frame_size=FRAME, camera=cam))


def test_camera_target_hidden_while_playing():
    """Camera mode keeps the leak checks: target / AI labels never change the view while PLAYING."""
    s, cam = _strokes(), _camera(3)
    orig = ui.time_ms_now
    ui.time_ms_now = lambda: 0.0
    try:
        leak = {**PLAYING, "target": "house", "ai_label": "house", "ai_history": RESULT["ai_history"]}
        a = ui.render_guesser_view(s, PLAYING, VOICE, frame_size=FRAME, camera=cam)
        b = ui.render_guesser_view(s, leak, VOICE, frame_size=FRAME, camera=cam)
        assert np.array_equal(a, b)
        g1, g2 = ui.GuesserView(), ui.GuesserView()
        for info2 in (PLAYING, leak, leak):
            x = g1.render(s, PLAYING, VOICE, frame_size=FRAME, camera=cam).copy()
            y = g2.render(s, info2, VOICE, frame_size=FRAME, camera=cam).copy()
            assert np.array_equal(x, y) and np.array_equal(x, a)
        r = g1.render(s, RESULT, VOICE, frame_size=FRAME, camera=cam)
        assert not np.array_equal(a, r)
    finally:
        ui.time_ms_now = orig


def test_cached_view_matches_fresh_camera():
    """GuesserView == render_guesser_view in camera mode, across a new camera frame every call, growing
    strokes (incl. ones over header / footer), undo, clear, state changes, size changes and switching
    camera mode off and on again (the cached no-camera path must still match afterwards)."""
    from airdraw.tracking.drawing import Drawing
    orig = ui.time_ms_now
    clock = [0.0]
    ui.time_ms_now = lambda: clock[0]
    try:
        gv, d = ui.GuesserView(), Drawing()
        n = [0]

        def check(info, voice=None, size=(1280, 720), cam=True, frame=FRAME):
            n[0] += 1
            c = _camera(n[0], frame or FRAME) if cam else None
            v0 = gv.version
            a = gv.render(d.display_strokes(), info, voice, size=size, frame_size=frame, camera=c)
            b = ui.render_guesser_view(d.display_strokes(), info, voice, size=size, frame_size=frame, camera=c)
            assert a.shape == b.shape and np.array_equal(a, b), (n[0], info, size,
                                                                int((a != b).any(axis=2).sum()))
            if cam:
                assert gv.version > v0

        check(None)
        check(dict(state="idle", duration=20.0), VOICE)
        style = ((0, 0, 255), 4)
        for k, (xs, ys) in enumerate(_synth_strokes(n_strokes=6, n_points=180)):
            d.pen_down(((255, 0, 0), 6) if k == 3 else style)
            for i, (x, y) in enumerate(zip(xs, ys)):
                clock[0] += 33.0
                d.add_point(x, y, clock[0])
                if i % 3 == 0:
                    check({**PLAYING, "time_left": 20.0 - k - i / 30.0}, VOICE if i % 20 < 10 else None)
            d.pen_up()
            check(PLAYING)
            if k == 1:  # over the header, then undone
                for i in range(20):
                    d.add_point(320.0 + i, 40.0 - 4 * i, clock[0] + i)
                    check(PLAYING)
                d.undo()
                check(PLAYING)
            if k == 2:  # over the footer, kept
                for i in range(30):
                    d.add_point(200.0 + 5 * i, 420.0 + 6 * i, clock[0] + i)
                    check(PLAYING, VOICE)
                d.pen_up()
        check(RESULT, VOICE)
        check({**RESULT, "result": "ai", "ai_locked": True})
        check(PLAYING, VOICE, size=(1920, 1080))
        check(PLAYING, VOICE, size=(1920, 1080), frame=None)  # frame size from the camera
        check(PLAYING, VOICE, cam=False)  # camera off: the cached no-camera path still matches
        check(PLAYING, VOICE, cam=False)
        check(PLAYING, VOICE)  # and on again
        check(PLAYING, VOICE, size=(800, 600))
        d.clear()
        check(PLAYING, VOICE)
        for i in range(5):
            d.add_point(100.0 + 10 * i, 100.0, clock[0] + i)
            check(PLAYING, VOICE)
        print(f"camera: cached == fresh at {n[0]} steps")
    finally:
        ui.time_ms_now = orig


def test_cached_view_matches_fresh_scoreboard():
    """Call mode: GuesserView == render_guesser_view with the optional scoreboard (names, scores, speaker)
    and a card number, through growing strokes, score changes, idle / playing / result, the scoreboard
    switched off and on, camera on and off, and a size change."""
    from airdraw.tracking.drawing import Drawing
    orig = ui.time_ms_now
    clock = [0.0]
    ui.time_ms_now = lambda: clock[0]
    try:
        gv, d = ui.GuesserView(), Drawing()
        n = [0]

        def check(info, voice=None, sb=None, size=(1280, 720), cam=False):
            n[0] += 1
            c = _camera(n[0]) if cam else None
            v0 = gv.version
            a = gv.render(d.display_strokes(), info, voice, size=size, frame_size=FRAME, camera=c, scoreboard=sb)
            b = ui.render_guesser_view(d.display_strokes(), info, voice, size=size, frame_size=FRAME, camera=c,
                                       scoreboard=sb)
            assert a.shape == b.shape and np.array_equal(a, b), (n[0], info, sb, size,
                                                                int((a != b).any(axis=2).sum()))
            if gv.version == v0:
                assert np.array_equal(a, check.prev), n[0]
            check.prev = a.copy()

        check.prev = None
        sb = dict(entries=[("Mathias", 0), ("Anna", 0), ("AI", 0)], speaker="Anna")
        card = {**PLAYING, "card_no": 12}
        check(None, sb=sb)
        check(dict(state="idle", duration=20.0), VOICE, sb)
        check(dict(state="idle", duration=20.0), VOICE, sb)  # unchanged
        style = ((0, 0, 255), 4)
        for k, (xs, ys) in enumerate(_synth_strokes(n_strokes=4, n_points=120)):
            d.pen_down(style)
            for i, (x, y) in enumerate(zip(xs, ys)):
                clock[0] += 33.0
                d.add_point(x, y, clock[0])
                check({**card, "time_left": 20.0 - k - i / 30.0}, VOICE if i % 20 < 10 else None, sb)
            d.pen_up()
            sb = {**sb, "entries": [("Mathias", k), ("Anna", 1), ("AI", k // 2)]}  # scores change
            check(card, VOICE, sb)
        check(card, {**VOICE, "last_text": None}, sb)  # the "<speaker>: say your guess" hint
        check(card, VOICE, None)  # scoreboard off: classic header / footer
        check(card, VOICE, sb)
        check(card, VOICE, {**sb, "speaker": None})
        check({**RESULT, "card_no": 12}, VOICE, sb)
        check({**RESULT, "card_no": 12}, VOICE, sb)  # unchanged
        check(dict(state="idle", duration=20.0), VOICE, sb)
        check(card, VOICE, sb, cam=True)
        check(card, VOICE, sb, cam=True)
        check(card, VOICE, sb, size=(800, 600))
        check(card, VOICE, {**sb, "entries": [("A very long player name", 10), ("Another long one", 11),
                                              ("AI", 12)]}, size=(800, 600))
        d.clear()
        check(card, VOICE, sb)
        print(f"scoreboard: cached == fresh at {n[0]} steps")
    finally:
        ui.time_ms_now = orig


KEYS_DRAW = ["n: new round", "x: skip", "y: guessed it", "r: swap roles", "p: pause", "u: undo", "c: clear",
             "w: camera", "h: hide keys", "q: quit"]
KEYS_GUESS = ["n: new round", "x: skip", "y: guessed it", "r: swap roles", "p: pause", "h: hide keys", "q: quit"]


def test_cached_view_matches_fresh_countdown_keys():
    """Call mode auto-flow: GuesserView == render_guesser_view with the countdown (seconds ticking, the
    next drawer's name, paused) and the key bar (draw / guess lists, hidden), through growing strokes,
    playing / result / idle, camera on and off and size changes (one and two key-bar lines)."""
    from airdraw.tracking.drawing import Drawing
    orig = ui.time_ms_now
    clock = [0.0]
    ui.time_ms_now = lambda: clock[0]
    try:
        gv, d = ui.GuesserView(), Drawing()
        n = [0]
        sb = dict(entries=[("Humans", 1), ("AI", 0)], speaker="Anna")

        def check(info, cd=None, keys=None, voice=VOICE, size=(1280, 720), cam=False):
            n[0] += 1
            c = _camera(n[0]) if cam else None
            v0 = gv.version
            kw = dict(size=size, frame_size=FRAME, camera=c, scoreboard=sb, countdown=cd, keys=keys)
            a = gv.render(d.display_strokes(), info, voice, **kw)
            b = ui.render_guesser_view(d.display_strokes(), info, voice, **kw)
            assert a.shape == b.shape and np.array_equal(a, b), (n[0], info, cd, keys, size,
                                                                int((a != b).any(axis=2).sum()))
            if gv.version == v0:
                assert np.array_equal(a, check.prev), n[0]
            check.prev = a.copy()
            return check.prev

        check.prev = None
        card = {**PLAYING, "card_no": 3}
        check(None, keys=KEYS_DRAW)
        check(dict(state="idle", duration=20.0), keys=KEYS_DRAW)
        style = ((0, 0, 255), 4)
        for k, (xs, ys) in enumerate(_synth_strokes(n_strokes=3, n_points=100)):
            d.pen_down(style)
            for i, (x, y) in enumerate(zip(xs, ys)):
                clock[0] += 33.0
                d.add_point(x, y, clock[0])
                paused = dict(paused=True) if (i // 25) % 2 else None  # p toggled while playing
                check({**card, "time_left": 20.0 - k - i / 30.0}, paused, KEYS_DRAW if k != 1 else KEYS_GUESS)
            d.pen_up()
        res = {**RESULT, "card_no": 3}
        shown = []
        for s in (5, 4, 4, 3, 2, 1):  # countdown on the result banner, each second a new image
            shown.append(check(res, dict(seconds_left=s, next_drawer_name="Anna", paused=False), KEYS_DRAW))
        assert not np.array_equal(shown[0], shown[1]) and np.array_equal(shown[1], shown[2])
        check(res, dict(seconds_left=1, next_drawer_name="Mathias"), KEYS_DRAW)  # r: the name changes
        check(res, dict(paused=True), KEYS_DRAW)                                  # p
        check(res, dict(paused=True), None)                                       # h: hidden keys
        check(res, None, None)
        check(res, dict(seconds_left=3, next_drawer_name=None), KEYS_GUESS)
        check(dict(state="idle", duration=20.0), dict(seconds_left=2, next_drawer_name="Anna"), KEYS_GUESS)
        check(dict(state="idle", duration=20.0), dict(paused=True), KEYS_GUESS)
        check(card, None, KEYS_GUESS, cam=True)
        check(card, dict(paused=True), KEYS_GUESS, cam=True)
        check(card, dict(paused=True), None, cam=True)
        check(res, dict(seconds_left=4, next_drawer_name="Anna"), KEYS_DRAW, size=(800, 600))  # two lines
        check(card, dict(paused=True), KEYS_DRAW, size=(800, 600))
        check(card, None, KEYS_DRAW, size=(1920, 1080))
        d.clear()
        check(card, None, KEYS_DRAW)
        # extra keys in the countdown dict are ignored (whitelist)
        a = ui.render_guesser_view([], res, VOICE, frame_size=FRAME,
                                   countdown=dict(seconds_left=3, next_drawer_name="Anna", target="house"))
        b = ui.render_guesser_view([], res, VOICE, frame_size=FRAME,
                                   countdown=dict(seconds_left=3, next_drawer_name="Anna"))
        assert np.array_equal(a, b)
        assert ui.countdown_spec(None) is None and ui.countdown_spec({}) is None
        assert ui.countdown_text(ui.countdown_spec(dict(seconds_left=3, next_drawer_name="Anna"))) == \
            "Next round in 3 - Anna draws"
        assert ui.countdown_text(ui.countdown_spec(dict(paused=True, seconds_left=3))) == "Paused (p)"
        # key bar: one line at 1280 (both roles), two lines at 800 for role draw
        assert len(ui._key_lines(ui.keys_spec(KEYS_DRAW), 1280)[1]) == 1
        assert len(ui._key_lines(ui.keys_spec(KEYS_DRAW), 800)[1]) == 2
        print(f"countdown/keys: cached == fresh at {n[0]} steps")
    finally:
        ui.time_ms_now = orig


def test_dashboard_countdown_hint():
    """Role draw: the drawer dashboard shows the same countdown / paused text in its header."""
    d = ui.Dashboard("t", VALS, [(0, 0, 255)], show=False)
    frame = np.zeros((480, 640, 3), np.uint8)
    rnd = dict(state="result", result="time_up", target="house", time_left=0.0, duration=20.0,
               score_ai=0, score_friend=0, ai_locked=False)
    base = _dash_info(rnd)
    a = d.render(frame, base).copy()
    b = d.render(frame, {**base, "countdown": dict(seconds_left=3, next_drawer_name="Anna")}).copy()
    c = d.render(frame, {**base, "countdown": None}).copy()
    assert not np.array_equal(a, b) and np.array_equal(a, c)


UNTIMED = dict(timed=False, time_left=None, duration=None, timer_frac=None, elapsed=7.4, score_ai=1,
               score_friend=2, score_humans=2, ai_locked=False)
U_PLAYING = dict(UNTIMED, state="playing")
U_RESULT = dict(UNTIMED, state="result", result="friend", target="house", elapsed=12.0,
                ai_history=RESULT["ai_history"])
U_IDLE = dict(UNTIMED, state="idle", elapsed=0.0)


def test_untimed_renders_no_bar():
    s = _strokes()
    orig = ui.time_ms_now
    ui.time_ms_now = lambda: 0.0
    try:
        for info in (U_IDLE, U_PLAYING, U_RESULT, {**U_RESULT, "result": "ai", "ai_locked": True}):
            v = ui.render_guesser_view(s, info, VOICE, frame_size=FRAME)
            assert v.shape == (720, 1280, 3)
        up = ui.render_guesser_view(s, U_PLAYING, VOICE, frame_size=FRAME)
        tp = ui.render_guesser_view(s, PLAYING, VOICE, frame_size=FRAME)
        # timer bar region of the timed header is plain background in the untimed one
        bar = up[35:76, 330:800]
        assert (bar == np.array(ui.G_BG, np.uint8)).all()
        assert not (tp[35:76, 330:800] == np.array(ui.G_BG, np.uint8)).all()
        assert ui._clock_text(7.4) == "0:07" and ui._clock_text(65.9) == "1:05" and ui._clock_text(None) == "0:00"
        assert "Humans" in ui._score_text(U_PLAYING, None)
        # timed look unchanged: header spec still a "clock"
        assert ui._header_spec(PLAYING, 1280)[0] == "clock"
        # leak-safety untimed
        a = ui.render_guesser_view(s, U_PLAYING, VOICE, frame_size=FRAME)
        b = ui.render_guesser_view(s, {**U_PLAYING, "target": "house", "ai_label": "house",
                                       "ai_history": RESULT["ai_history"]}, VOICE, frame_size=FRAME)
        assert np.array_equal(a, b)
        assert not np.array_equal(a, ui.render_guesser_view(s, U_RESULT, VOICE, frame_size=FRAME))
        # elapsed changes the render only when the displayed whole second changes
        r = lambda e: ui.render_guesser_view(s, {**U_PLAYING, "elapsed": e}, VOICE, frame_size=FRAME)
        assert np.array_equal(r(7.0), r(7.99)) and not np.array_equal(r(7.99), r(8.0))
        assert ui._header_spec(U_PLAYING, 1280) == ui._header_spec({**U_PLAYING, "elapsed": 7.9}, 1280)
        assert ui._header_spec(U_PLAYING, 1280) != ui._header_spec({**U_PLAYING, "elapsed": 8.0}, 1280)
    finally:
        ui.time_ms_now = orig


def test_untimed_cached_matches_fresh():
    from airdraw.tracking.drawing import Drawing
    orig = ui.time_ms_now
    clock = [0.0]
    ui.time_ms_now = lambda: clock[0]
    try:
        gv, d = ui.GuesserView(), Drawing()
        sbs = [None, dict(entries=[("Humans", 1), ("AI", 2)], speaker="Anna"),
               dict(entries=[("A", 1), ("B", 2), ("AI", 3)], speaker=None)]
        prev = [None]

        def check(info, sb):
            v0 = gv.version
            a = gv.render(d.display_strokes(), info, VOICE, frame_size=FRAME, scoreboard=sb)
            b = ui.render_guesser_view(d.display_strokes(), info, VOICE, frame_size=FRAME, scoreboard=sb)
            assert np.array_equal(a, b), (info, sb)
            if gv.version == v0:
                assert np.array_equal(a, prev[0])
            prev[0] = a.copy()

        for sb in sbs:
            check(None if False else U_IDLE, sb)
            d.pen_down(((0, 0, 255), 4))
            for i in range(60):
                clock[0] += 33.0
                d.add_point(100 + 5 * i, 100 + 3 * i, clock[0])
                check({**U_PLAYING, "elapsed": i / 10.0}, sb)
            d.pen_up()
            check(U_RESULT, sb)
            check(U_RESULT, sb)
            d.clear()
        print("untimed: cached == fresh")
    finally:
        ui.time_ms_now = orig


def test_dashboard_untimed():
    d = ui.Dashboard("t", VALS, [(0, 0, 255)], show=False)
    frame = np.zeros((480, 640, 3), np.uint8)
    rnd = dict(U_PLAYING, target="cat", result=None)
    a = d.render(frame, _dash_info(rnd)).copy()
    b = d.render(frame, _dash_info({**rnd, "elapsed": 8.0})).copy()
    c = d.render(frame, _dash_info({**rnd, "elapsed": 7.9})).copy()
    assert not np.array_equal(a, b) and np.array_equal(a, c)
    d.render(frame, _dash_info(dict(U_RESULT)))
    d.render(frame, _dash_info(dict(U_IDLE)))


def main():
    test_shapes()
    test_target_hidden_while_playing()
    test_cached_view_matches_fresh()
    test_cached_view_target_hidden_while_playing()
    test_camera_shown_in_canvas()
    test_camera_target_hidden_while_playing()
    test_cached_view_matches_fresh_camera()
    test_cached_view_matches_fresh_scoreboard()
    test_cached_view_matches_fresh_countdown_keys()
    test_dashboard_ai_hidden()
    test_dashboard_countdown_hint()
    test_untimed_renders_no_bar()
    test_untimed_cached_matches_fresh()
    test_dashboard_untimed()
    test_monitors()
    out = os.environ.get("GV_OUT_DIR")
    if out:
        for name, v in _views().items():
            cv2.imwrite(str(Path(out) / f"guesser_{name}.png"), v)
    print("OK")


if __name__ == "__main__":
    main()
