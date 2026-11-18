"""Tests for airdraw/ui/game_view.py (GameView: the game-style shared window, render_word_card).

Leak checks are OCR-free (like tests/test_guesser_view.py and tests/test_call_mode.py): inputs that differ
ONLY in secrets (target, AI labels, unknown extra keys) must give pixel-identical frames while PLAYING.
Cache checks: a long-lived GameView must equal a brand-new one for the same final inputs at every step.
Run: .venv\\Scripts\\python.exe -m pytest tests/test_game_view.py -q
"""
import itertools
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airdraw.categories import read_categories  # noqa: E402
from airdraw.game.deck import Deck, card_target  # noqa: E402
from airdraw.game.rounds import PLAYING, Game  # noqa: E402
from airdraw.tracking.drawing import Drawing  # noqa: E402
from airdraw.ui.game_view import GameView, render_word_card, render_word_strip  # noqa: E402

FRAME = (640, 480)
KEYS = ["n: new round", "x: skip", "y: guessed it", "r: swap roles", "p: pause", "u: undo", "c: clear",
        "w: camera", "h: hide keys", "q: quit"]
VOICE = dict(enabled=True, status="ready", listening=True, level=0.03, speaking=False, last_text=None,
             last_match=None, last_correct=False)
U = dict(timed=False, time_left=None, duration=None, timer_frac=None, score_ai=1, score_friend=2, score_humans=2,
         ai_locked=False, card_no=7)
PLAY = dict(U, state="playing", elapsed=7.4, ai_conf=0.6,
            ai_said=[dict(label="barn", t_ms=3000.0, correct=False), dict(label="tree", t_ms=6000.0, correct=False)])
RESULT = dict(U, state="result", result="friend", elapsed=12.0, target="house", ai_label=None, ai_conf=None,
              ai_said=PLAY["ai_said"], ai_history=[dict(t_ms=1200, label="cat", p=.3, p_max=.4)])
IDLE = dict(U, state="idle", elapsed=0.0, ai_said=[], ai_conf=None, card_no=None)
LEAK = dict(target="house", ai_label="house", ai_history=RESULT["ai_history"])
M = dict(round_no=4, first_to=5, t_phase_ms=0.0, intro_seconds_left=None, drawer_name="Ben", guesser_name="Anna",
         winner=None, rounds=[], fastest=None)
ROUNDS = [dict(round_no=1, outcome="friend", word="cat", duration_s=12.3, drawer="Ben", guesser="Anna",
               ai_wrong=["dog"]),
          dict(round_no=2, outcome="ai", word="house", duration_s=8.1, drawer="Anna", guesser="Ben", ai_wrong=[]),
          dict(round_no=3, outcome="skipped", word="tree", duration_s=30.0, drawer="Ben", guesser="Anna",
               ai_wrong=["barn"])]
HUMAN = [dict(text="is it a castle", t_ms=4000.0, correct=False)]


def _strokes():
    t = np.linspace(0, 2 * np.pi, 40)
    return [(list(320 + 120 * np.cos(t)), list(240 + 120 * np.sin(t)), ((0, 0, 255), 4)),
            ([100.0, 200.0, 300.0], [100.0, 150.0, 100.0], ((255, 0, 0), 6)),
            ([50.0], [50.0], ((0, 0, 255), 4))]


def _camera(seed=0, size=FRAME):
    """Synthetic 'camera' frame (gradient + shapes), different per seed like a live feed."""
    w, h = size
    img = np.zeros((h, w, 3), np.uint8)
    img[..., 0] = np.linspace(40, 200, w, dtype=np.uint8)[None, :]
    img[..., 1] = np.linspace(60, 160, h, dtype=np.uint8)[:, None]
    img[..., 2] = 90
    cv2.circle(img, (w // 2 + 7 * seed % 50, h // 2), 60, (40, 180, 220), -1)
    return img


def _gcam(seed=0):
    img = np.full((180, 320, 3), (60, 80, 100), np.uint8)
    cv2.circle(img, (160 + 3 * (seed % 20), 80), 40, (150, 175, 215), -1)
    return img


def _render(gv=None, strokes=None, info=PLAY, now=10_000.0, **kw):
    gv = gv or GameView()
    kw.setdefault("frame_size", FRAME)
    return gv.render(_strokes() if strokes is None else strokes, info, now_ms=now, **kw).copy()


# ---- shapes / robustness ---------------------------------------------------------------------------
def test_shapes_all_sizes_and_scenes():
    scenes = [dict(match={**M, "phase": p}) for p in ("title", "intro", "playing", "result", "match_end")]
    scenes += [dict(match=None), dict(match={**M, "phase": "bogus"})]
    for size in ((1280, 720), (960, 540), (1920, 1080), (800, 600), (720, 1280), (2000, 300), (479, 270),
                 (320, 180), (100, 50), (1, 1), (0, 0)):
        for s in scenes:
            for info in (PLAY, RESULT, IDLE, None):
                img = GameView().render(_strokes(), info, now_ms=1000.0, size=size, **s)
                assert img.dtype == np.uint8 and img.shape == (max(1, size[1]), max(1, size[0]), 3), (size, s)


def test_robust_to_garbage():
    gv = GameView()
    long = "A very very long player name that never ends " * 3
    junk = [None, {}, [], "x", 3, float("nan")]
    for i, j in enumerate(itertools.product(junk, repeat=2)):
        info = {**PLAY, "elapsed": j[0], "ai_conf": j[1], "score_ai": j[0], "card_no": j[1],
                "time_left": j[0], "ai_said": j[1] if i % 2 else [j[0], {"label": j[1], "t_ms": j[0]}]}
        match = {**M, "phase": "playing", "first_to": j[0], "round_no": j[1], "t_phase_ms": j[0],
                 "drawer_name": long, "guesser_name": "", "rounds": j[1], "fastest": j[0]}
        gv.render(j[0], info, now_ms=j[1], voice_ui={"level": j[0], "speaking": j[1]}, match=match,
                  human_said=[{"text": long * 2, "t_ms": j[0], "correct": j[1]}, j[0]],
                  scoreboard={"entries": j[0], "speaker": j[1]}, countdown={"seconds_left": j[0]}, keys=[j[0]],
                  people={"drawer": j[1]}, guesser_cam=np.zeros((0, 0, 3), np.uint8), camera=j[0],
                  say_threshold=j[1], size=(1280, 720))
    for n in range(0, 13):  # 0..12 said words on both sides, first_to up to 10 (and beyond)
        said = [dict(label=f"word{k}", t_ms=500.0 * k, correct=False) for k in range(n)]
        hs = [dict(text=f"guess number {k} " + "long " * k, t_ms=400.0 * k, correct=False) for k in range(n)]
        for ft in (1, 5, 10, 99):
            for size in ((1280, 720), (960, 540)):
                img = gv.render(_strokes(), {**PLAY, "ai_said": said, "elapsed": 7.0}, now_ms=0.0, size=size,
                                match={**M, "phase": "playing", "first_to": ft, "guesser_name": long},
                                human_said=hs, voice_ui=VOICE, keys=KEYS)
                assert img.shape == (size[1], size[0], 3)
    # grey / BGRA camera frames are accepted
    _render(camera=_camera()[..., 0].copy(), guesser_cam=np.dstack([_gcam(), _gcam()[..., :1]]))


def test_scenes_differ():
    cam = _camera(1)
    imgs = {
        "title": _render(match={**M, "phase": "title"}),
        "intro": _render(match={**M, "phase": "intro", "intro_seconds_left": 3}, info=IDLE, camera=cam),
        "playing": _render(match={**M, "phase": "playing"}, camera=cam),
        "result": _render(match={**M, "phase": "result"}, info=RESULT, camera=cam),
        "match_end": _render(match={**M, "phase": "match_end", "winner": "humans", "rounds": ROUNDS}),
        "idle": _render(match=None, info=IDLE),
    }
    for (a, x), (b, y) in itertools.combinations(imgs.items(), 2):
        assert not np.array_equal(x, y), (a, b)
    # different outcomes / winners differ too
    r = [_render(match={**M, "phase": "result"}, info={**RESULT, "result": o}) for o in
         ("friend", "ai", "skipped", "time_up")]
    for x, y in itertools.combinations(r, 2):
        assert not np.array_equal(x, y)
    e = [_render(match={**M, "phase": "match_end", "winner": w, "rounds": ROUNDS}) for w in ("humans", "ai")]
    assert not np.array_equal(*e)


def test_word_card():
    a, b = render_word_card("house"), render_word_card("cat")
    assert a.shape == (180, 420, 3) and a.dtype == np.uint8
    assert not np.array_equal(a, b)
    assert not np.array_equal(a, render_word_card("house", 7))
    assert np.array_equal(a, render_word_card("house"))
    assert render_word_card("x" * 80, 3, size=(200, 90)).shape == (90, 200, 3)
    assert render_word_card(None, None, size=(1, 1)).shape == (1, 1, 3)
    # GameView has no parameter through which a word could be passed
    import inspect
    params = set(inspect.signature(GameView.render).parameters)
    assert not params & {"word", "target", "secret", "card_word"}


def test_word_strip():
    word, hidden, neutral = (render_word_strip(word="house"), render_word_strip(hidden_for="Anna"),
                             render_word_strip())
    for img in (word, hidden, neutral):
        assert img.shape == (64, 1280, 3) and img.dtype == np.uint8
    assert render_word_strip(word="cat", card_no=3, size=(300, 40)).shape == (40, 300, 3)
    assert render_word_strip(word="x" * 80, card_no=12, size=(1, 1)).shape == (1, 1, 3)
    # the three looks differ, and the word / card number / name change the pixels
    assert not np.array_equal(word, hidden) and not np.array_equal(word, neutral)
    assert not np.array_equal(hidden, neutral)
    assert not np.array_equal(word, render_word_strip(word="cat"))
    assert not np.array_equal(word, render_word_strip(word="house", card_no=7))
    assert not np.array_equal(hidden, render_word_strip(hidden_for="Ben"))
    # the hidden look ignores any card number (no word can reach it: word given -> word look)
    assert np.array_equal(hidden, render_word_strip(hidden_for="Anna", card_no=7))
    assert np.array_equal(neutral, render_word_strip(card_no=5))
    # cached: equal pixels (and the cached array is read-only)
    assert np.array_equal(word, render_word_strip(word="house")) and not word.flags.writeable
    assert np.array_equal(hidden, render_word_strip(hidden_for="Anna"))


# ---- leak safety -------------------------------------------------------------------------------------
def _leaky_kwargs(base):
    """The same render kwargs with secrets injected into every dict input (unknown keys)."""
    k = dict(base)
    k["match"] = {**(k.get("match") or {}), "target": "house", "word": "house", "secret": "house"}
    k["scoreboard"] = {**(k.get("scoreboard") or {"entries": [("Humans", 2), ("AI", 1)], "speaker": "Anna"}),
                       "target": "house", "guesses": [("house", .9)]}
    k["countdown"] = {**(k.get("countdown") or {}), "target": "house", "card_no": 9}
    k["voice_ui"] = {**(k.get("voice_ui") or {}), "target": "house", "guesses": [("house", .9)]}
    k["human_said"] = [{**e, "match": "house", "target": "house"} for e in (k.get("human_said") or [])]
    k["people"] = {**(k.get("people") or {}), "word": "house"}
    return k


def test_target_hidden_while_playing():
    for cam in (None, _camera(3)):
        for phase in ("playing", "intro", None):
            m = None if phase is None else {**M, "phase": phase, "intro_seconds_left": 2}
            kw = dict(voice_ui=VOICE, human_said=HUMAN, keys=KEYS, camera=cam, guesser_cam=_gcam(),
                      scoreboard={"entries": [("Humans", 2), ("AI", 1)], "speaker": "Anna"},
                      countdown={"paused": True}, match=m, people={"drawer": "Ben", "guesser": "Anna"})
            a = _render(info=PLAY, **kw)
            for leak in ({**PLAY, **LEAK}, {**PLAY, **LEAK, "extra": "house"}):
                assert np.array_equal(a, _render(info=leak, **_leaky_kwargs(kw))), (phase, cam is None)
            # cached views: two long-lived views, one fed the secrets, stay identical (and redraw equally)
            g1, g2 = GameView(), GameView()
            for i, info2 in enumerate((PLAY, {**PLAY, **LEAK}, {**PLAY, **LEAK, "target": "cat"})):
                x = _render(g1, info=PLAY, now=10_000.0 + i, **kw)
                y = _render(g2, info=info2, now=10_000.0 + i, **(_leaky_kwargs(kw) if i else kw))
                assert np.array_equal(x, y) and g1.version == g2.version
            # a correct AI word while PLAYING cannot exist (the round ends in the same update): never drawn
            bad = {**PLAY, "ai_said": PLAY["ai_said"] + [dict(label="house", t_ms=7000.0, correct=True)]}
            assert np.array_equal(a, _render(info=bad, **kw))
            # after the round the word may be revealed (the view changes)
            assert not np.array_equal(a, _render(info=RESULT, **{**kw, "match": None if m is None else
                                                                   {**m, "phase": "result"}}))


def test_rounds_words_not_read_while_playing():
    """match rounds (finished words) and fastest are ignored while the public state is playing."""
    kw = dict(match={**M, "phase": "playing"}, voice_ui=VOICE)
    a = _render(**kw)
    b = _render(**{**kw, "match": {**kw["match"], "rounds": ROUNDS,
                                   "fastest": dict(round_no=2, who="ai", word="house", duration_s=8.1)}})
    assert np.array_equal(a, b)


def _game():
    return Game(read_categories(), duration_ms=0, threshold=0.95, lock_frames=3)


def test_call_mode_two_secrets_identical():
    """Port of test_call_mode: two rounds with different secret words and different AI live guesses (below the
    say threshold, same probabilities) give identical shared windows while PLAYING, camera mode included;
    the card number is shown (changing it changes the image)."""
    cats = read_categories()
    sa = "seedA"
    sb = next(f"seedB{k}" for k in range(100) if card_target(sa, cats, 1) != card_target(f"seedB{k}", cats, 1))
    d = Drawing()
    d.pen_down(((0, 0, 255), 4))
    for i in range(40):
        d.add_point(200.0 + 5 * i, 200.0 + 40 * np.sin(i / 6), 33.0 * i)
    d.pen_up()
    cam = _camera(5)
    outs, games = [], []
    for seed, names in ((sa, ("cat", "dog")), (sb, ("tree", "fish"))):
        g = _game()
        deck = Deck(seed, cats)
        n, t = deck.next()
        g.start(0.0, target=t, card_no=n)
        g.update(500.0, [(g.target, 0.45), (names[0], 0.3)], 40)
        g.update(900.0, [(names[1], 0.6), (g.target, 0.2)], 40)
        assert g.state == PLAYING and g.card_no == 1
        pub = g.public_round_info(1000.0)
        assert "target" not in pub and "ai_history" not in pub
        row = []
        for c in (None, cam):
            row.append(GameView().render(d.display_strokes(), pub, now_ms=1000.0, camera=c, frame_size=FRAME,
                                         voice_ui=VOICE, match={**M, "phase": "playing", "t_phase_ms": 0.0},
                                         keys=KEYS).copy())
        outs.append(row)
        games.append(g)
    assert games[0].target != games[1].target
    for k in range(2):
        assert np.array_equal(outs[0][k], outs[1][k]), "the shared window depends on the secret word"
    pub = games[0].public_round_info(1000.0)
    other = GameView().render(d.display_strokes(), {**pub, "card_no": 2}, now_ms=1000.0, frame_size=FRAME,
                              voice_ui=VOICE, match={**M, "phase": "playing", "t_phase_ms": 0.0}, keys=KEYS)
    assert not np.array_equal(outs[0][0], other)


# ---- cache == fresh ------------------------------------------------------------------------------------
def test_cached_matches_fresh_sequence():
    """Scripted session through one long-lived GameView; every frame must equal a brand-new GameView's frame
    for the same inputs and now_ms. Covers growing strokes, a 1-point stroke, undo, clear, fresh stroke lists,
    said words arriving (mid-animation), voice level / speaking, scene changes (title, intro countdown,
    playing, result with confetti, match end), timed mode, size changes, camera / guesser_cam on and off."""
    gv, d = GameView(), Drawing()
    clock = [0.0]
    n = [0]
    prev = [None]

    def check(info, size=(1280, 720), cam=False, gcam=False, **kw):
        n[0] += 1
        c = _camera(n[0]) if cam else None
        g = _gcam(n[0]) if gcam else None
        args = dict(now_ms=clock[0], size=size, frame_size=FRAME, camera=c, guesser_cam=g, **kw)
        v0 = gv.version
        a = gv.render(d.display_strokes(), info, **args)
        b = GameView().render(d.display_strokes(), info, **args)
        assert a.shape == b.shape and np.array_equal(a, b), (n[0], int((a != b).any(axis=2).sum()))
        if gv.version == v0:
            assert prev[0] is not None and np.array_equal(a, prev[0]), n[0]
        prev[0] = a.copy()

    m = dict(M, t_phase_ms=0.0)
    check(None)
    check(IDLE, keys=KEYS)
    check(IDLE, keys=KEYS)  # unchanged
    for t in (0.0, 400.0, 900.0):
        clock[0] = t
        check(IDLE, match={**m, "phase": "title"}, keys=KEYS)
    for left, t in ((3, 1000.0), (3, 1100.0), (2, 2000.0), (2, 2150.0), (1, 3050.0), (0, 4000.0)):
        clock[0] = t
        check(IDLE, match={**m, "phase": "intro", "t_phase_ms": 1000.0, "intro_seconds_left": left}, cam=True,
              gcam=True, voice_ui=VOICE)
    t0 = 4100.0
    mp = {**m, "phase": "playing", "t_phase_ms": t0}
    said = []
    style = ((0, 0, 255), 4)
    rng = np.random.default_rng(0)
    for k in range(4):
        d.pen_down(((255, 0, 0), 6) if k == 2 else style)
        for i in range(25):
            clock[0] += 33.0
            el = (clock[0] - t0) / 1000.0
            d.add_point(150 + 12 * i + 30 * k, 120 + 80 * np.sin(i / 4) + 40 * k, clock[0])
            if k == 1 and i == 5:
                said.append(dict(label="barn", t_ms=el * 1000.0, correct=False))
            if k == 3 and i == 2:
                said.append(dict(label="tree", t_ms=el * 1000.0, correct=False))
            info = {**PLAY, "elapsed": el, "ai_conf": float(rng.uniform(0.2, 0.99)), "ai_said": list(said)}
            voice = {**VOICE, "level": 0.01 * (i % 7), "speaking": 8 < i < 16}
            hs = HUMAN if k >= 2 else []
            check(info, match=mp, voice_ui=voice, human_said=hs, keys=KEYS, cam=k == 3, gcam=k >= 1)
            if i % 9 == 4:
                check(info, match=mp, voice_ui=voice, human_said=hs, keys=KEYS, gcam=k >= 1)  # cam off again
        d.pen_up()
        if k == 1:  # 1-point stroke shown as a dot, dropped at pen-up; then undo
            d.add_point(300.0, 200.0, clock[0])
            check(info, match=mp, voice_ui=VOICE)
            d.pen_up()
            check(info, match=mp, voice_ui=VOICE)
            d.undo()
            check(info, match=mp, voice_ui=VOICE)
    # fresh list objects every call (no stable identities)
    for _ in range(2):
        s = [(list(x), list(y), st) for x, y, st in d.display_strokes()]
        a = gv.render(s, info, now_ms=clock[0], frame_size=FRAME, match=mp)
        assert np.array_equal(a, GameView().render(s, info, now_ms=clock[0], frame_size=FRAME, match=mp))
    check(info, match=mp, size=(960, 540), keys=KEYS, gcam=True)
    check(info, match=mp, size=(1920, 1080), keys=KEYS)
    check(info, match=mp, size=(320, 180))
    check(info, match=mp, size=(1280, 720), countdown={"paused": True})
    check({**info, "timed": True, "time_left": 4.2, "duration": 20.0, "timer_frac": 0.21}, match=None)
    # result: the AI gets it, card pops, confetti, score bump
    t_res = clock[0] + 100.0
    res = {**RESULT, "result": "ai", "score_ai": 2, "ai_said": said + [dict(label="house", t_ms=(t_res - t0),
                                                                            correct=True)],
           "elapsed": (t_res - t0) / 1000.0}
    for dt in (0.0, 60.0, 200.0, 450.0, 1500.0, 2900.0, 3500.0, 3533.0):
        clock[0] = t_res + dt
        check(res, match={**m, "phase": "result", "t_phase_ms": t_res}, cam=dt > 1000, gcam=True,
              countdown={"seconds_left": 4 - dt // 1000, "next_drawer_name": "Anna"}, keys=KEYS)
    d.clear()
    check(res, match={**m, "phase": "result", "t_phase_ms": t_res})
    check(RESULT, match=None)
    for dt in (0.0, 900.0, 4000.0):
        clock[0] = t_res + 5000.0 + dt
        check(IDLE, match={**m, "phase": "match_end", "t_phase_ms": t_res + 5000.0, "winner": "ai",
                           "rounds": ROUNDS, "fastest": dict(round_no=2, who="ai", word="house", duration_s=8.1)},
              keys=KEYS)
    check(IDLE, match=None)
    print(f"game view: cached == fresh at {n[0]} steps")


def test_unchanged_inputs_do_not_redraw():
    gv = GameView()
    kw = dict(match={**M, "phase": "playing"}, voice_ui=VOICE, human_said=HUMAN, keys=KEYS, frame_size=FRAME)
    info = {**PLAY, "elapsed": 7.0}
    s = _strokes()
    first = gv.render(s, info, now_ms=0.0, **kw).copy()
    v = gv.version
    for t in (1.0, 50.0, 100.0, 150.0):  # same thinking-dots phase (400 ms), elapsed within the same second
        img = gv.render(s, {**info, "elapsed": 7.0 + t / 1000.0}, now_ms=t, **kw)
    assert gv.version == v and np.array_equal(img, first)
    gv.render(s, {**info, "elapsed": 8.0}, now_ms=200.0, **kw)  # the clock changes the image
    assert gv.version == v + 1
    gv.render(_strokes(), {**info, "elapsed": 8.0}, now_ms=200.0, **kw)  # new objects: rebuilt, same pixels
    assert np.array_equal(gv.render(s, {**info, "elapsed": 8.0}, now_ms=200.0, **kw),
                          GameView().render(s, {**info, "elapsed": 8.0}, now_ms=200.0, **kw))


def test_said_word_animation_deterministic():
    kw = dict(match={**M, "phase": "playing"}, voice_ui=VOICE, frame_size=FRAME)
    said = [dict(label="barn", t_ms=5000.0, correct=False)]
    frames = {}
    for age in (0.0, 80.0, 160.0, 300.0, 2000.0, 2600.0):
        info = {**PLAY, "ai_said": said, "elapsed": (5000.0 + age) / 1000.0}
        a = _render(info=info, now=5000.0 + age, **kw)
        b = _render(info=info, now=5000.0 + age, **kw)
        assert np.array_equal(a, b)
        frames[age] = a
    assert not np.array_equal(frames[0.0], frames[80.0]) and not np.array_equal(frames[80.0], frames[300.0])
    # after the animations settle the AI panel is static (only the clock / dots may change elsewhere)
    y0, y1, x0, x1 = 94, 362, 14, 354  # AI panel at 1280x720
    assert np.array_equal(frames[2000.0][y0:y1, x0:x1 - 120], frames[2600.0][y0:y1, x0:x1 - 120])
    # human said: pop on arrival, deterministic
    hs = [dict(text="castle", t_ms=6000.0, correct=False)]
    h1 = _render(info={**PLAY, "elapsed": 6.05}, now=6050.0, human_said=hs, **kw)
    h2 = _render(info={**PLAY, "elapsed": 6.05}, now=6050.0, human_said=hs, **kw)
    h3 = _render(info={**PLAY, "elapsed": 7.5}, now=6050.0, human_said=hs, **kw)
    assert np.array_equal(h1, h2) and not np.array_equal(h1, h3)


def test_camera_and_tile_shown():
    cam, g = _camera(2), _gcam(2)
    kw = dict(match={**M, "phase": "playing"}, voice_ui=VOICE, frame_size=FRAME)
    a = _render(camera=cam, guesser_cam=g, **kw)
    b = _render(**kw)
    assert not np.array_equal(a, b)
    # the camera already carries the strokes: they are not drawn again
    assert np.array_equal(a, _render(strokes=[], camera=cam, guesser_cam=g, **kw))
    # frame_size defaults to the camera size
    assert np.array_equal(a, _render(camera=cam, guesser_cam=g, **{**kw, "frame_size": None}))
    # the guesser tile changes the image only inside the human panel
    c = _render(camera=cam, **kw)
    diff = (a != c).any(axis=2)
    ys, xs = np.nonzero(diff)
    assert xs.max() < 360 and ys.min() > 370


def test_perf_budget():
    """Loose guard (the real numbers are measured by hand: see the module report). Steady playing with
    cameras changing every frame, and unchanged inputs without cameras."""
    gv = GameView()
    cams = [_camera(1), _camera(2)]
    gcs = [_gcam(1), _gcam(2)]
    kw = dict(match={**M, "phase": "playing"}, voice_ui=VOICE, human_said=HUMAN, keys=KEYS, frame_size=FRAME)
    s = _strokes()
    ta, tb = [], []
    for i in range(130):
        t0 = time.perf_counter()
        gv.render(s, {**PLAY, "elapsed": 7.0 + i / 30.0}, now_ms=i * 33.0, camera=cams[i % 2], guesser_cam=gcs[i % 2],
                  **kw)
        ta.append(time.perf_counter() - t0)
    gv2 = GameView()
    for i in range(130):
        t0 = time.perf_counter()
        gv2.render(s, PLAY, now_ms=0.0, **kw)
        tb.append(time.perf_counter() - t0)
    ma, mb = np.median(ta[30:]) * 1000, np.median(tb[30:]) * 1000
    print(f"perf: cameras {ma:.2f} ms, unchanged {mb:.3f} ms (median)")
    assert ma < 15 and mb < 2.5
