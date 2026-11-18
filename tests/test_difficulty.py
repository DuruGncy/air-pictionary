"""Plain-assert tests for the AI difficulty levels (airdraw/game/difficulty.py: level -> model checkpoint, all
delays 0) and the reaction delay of the AI say rule (airdraw/game/rounds.py `say_delay_ms`, now only via
play.py --ai-delay), incl. leak safety of the public `ai_thinking` flag. Level switching with fake
classifiers: tests/test_level_switch.py.

Run: .venv\\Scripts\\python.exe -m pytest tests/test_difficulty.py -q
"""
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airdraw.categories import read_categories  # noqa: E402
from airdraw.game import difficulty as D  # noqa: E402
from airdraw.game.rounds import IDLE, PLAYING, RESULT, Game  # noqa: E402

NAMES = ["cat", "dog", "sun", "house"]
CATS = read_categories()
HI = 0.97


def _g(delay=1000.0, target="cat", **kw):
    g = Game(NAMES, threshold=0.95, lock_frames=3, say_delay_ms=delay, **kw)
    g.start(0.0, target=target)
    return g


def _decide(g, label, t0=100.0, p=HI, step=100.0):
    """3 confident classifications of `label` at t0, t0+step, t0+2*step: the AI decides at the third."""
    for i in range(3):
        g.update(t0 + i * step, [(label, p), ("zzz", 0.01)], 10 + i)
    return t0 + 2 * step


# ---- levels = models ---------------------------------------------------------------------------------
def test_levels_table_maps_to_models_and_no_delay():
    assert D.names() == ("easy", "normal", "hard") and D.DEFAULT == "normal"
    assert {n: D.model_stem(n) for n in D.names()} == {"easy": "cnn_28_easy", "normal": "cnn_28_normal",
                                                       "hard": "cnn_28_aug"}
    # the final design: the SAME say rule on every level (0.95 x 3, no delay); levels differ only in the model
    # (results/training/learning_curve.md)
    for n in D.names():
        assert D.say_settings(n) == dict(threshold=0.95, lock_frames=3, say_delay_ms=0.0)
        assert D.LEVELS[n]["say_delay_ms"] == 0.0  # key kept for eval_say_rule.py
    assert D.settings("hard") == dict(model="cnn_28_aug", threshold=0.95, lock_frames=3, say_delay_ms=0.0)
    s = D.settings("easy")
    s["model"] = "x"  # a copy: the table is not changed
    assert D.settings("easy")["model"] == "cnn_28_easy"
    assert [D.next_level(n) for n in D.names()] == ["normal", "hard", "easy"]
    assert D.next_level(None) == "easy" and D.next_level("bogus") == "easy"
    for bad in ("insane", None):
        try:
            D.settings(bad)
            raise AssertionError("unknown level accepted")
        except ValueError:
            pass


FAKE_LEVELS = {  # a made-up table with DIFFERENT per-level say settings: the mechanism must support it
    "easy":   dict(model="cnn_28_easy",   threshold=0.30, lock_frames=2, say_delay_ms=0.0),
    "normal": dict(model="cnn_28_normal", threshold=0.60, lock_frames=3, say_delay_ms=500.0),
    "hard":   dict(model="cnn_28_aug",    threshold=0.95, lock_frames=4, say_delay_ms=0.0),
}


def test_per_level_say_settings_supported(monkeypatch):
    monkeypatch.setattr(D, "LEVELS", FAKE_LEVELS)
    assert {n: D.say_settings(n) for n in D.names()} == {
        n: {k: FAKE_LEVELS[n][k] for k in D.SAY_KEYS} for n in FAKE_LEVELS}
    for n in D.names():  # an explicit override wins on every level; None keeps the level's own
        assert D.say_settings(n, dict(threshold=0.8))["threshold"] == 0.8
        assert D.say_settings(n, dict(threshold=None, lock_frames=None)) == \
            {k: FAKE_LEVELS[n][k] for k in D.SAY_KEYS}


def test_say_settings_overrides():
    assert D.say_settings("easy", dict(threshold=0.9, lock_frames=None, say_delay_ms=1500.0)) ==         dict(threshold=0.9, lock_frames=3, say_delay_ms=1500.0)
    for n in D.names():  # an explicit threshold wins on every level; None keeps the level's own
        assert D.say_settings(n, dict(threshold=0.5))["threshold"] == 0.5
        assert D.say_settings(n, dict(threshold=None))["threshold"] == D.LEVELS[n]["threshold"]
    try:
        D.say_settings("easy", dict(model="cnn_28"))
        raise AssertionError("unknown override accepted")
    except ValueError:
        pass


def test_checkpoint_path_and_missing_message():
    from airdraw.paths import MODELS
    assert D.checkpoint_path("hard") == MODELS / "cnn_28_aug.pt"
    assert D.checkpoint_path("easy") == MODELS / "cnn_28_easy.pt"
    assert D.checkpoint_path("normal", "elsewhere") == Path("elsewhere") / "cnn_28_normal.pt"
    msg = D.missing_model_message("easy", "models/cnn_28_easy.pt")
    for part in ("scripts/train/train_cnn.py --augment", "--train-per-class N", "--out models/cnn_28_easy.pt",
                 "scripts/train/export_onnx.py --model models/cnn_28_easy.pt", "results/training/learning_curve.md"):
        assert part in msg, part


def test_next_level_skips_unavailable():
    assert D.next_level("easy", ("easy", "hard")) == "hard"
    assert D.next_level("hard", ("easy", "hard")) == "easy"
    assert D.next_level("hard", ("hard",)) is None
    assert D.next_level(None, ("normal", "hard")) == "normal"
    assert D.next_level("normal", ()) is None


# ---- delay 0 == the old rule -----------------------------------------------------------------------
def test_delay_zero_identical_to_old_behaviour():
    rng = random.Random(3)
    for trial in range(200):
        seq = []
        for i in range(rng.randint(3, 40)):
            if rng.random() < 0.08:
                seq.append([])
            else:
                lab = rng.choice(NAMES)
                seq.append([(lab, rng.choice((0.5, 0.94, 0.95, 0.97, 0.99))), ("zzz", 0.001)])
        a = Game(NAMES, threshold=0.95, lock_frames=3)                    # the old constructor
        b = Game(NAMES, threshold=0.95, lock_frames=3, say_delay_ms=0, difficulty="hard")
        for g in (a, b):
            g.start(0.0, target=NAMES[trial % 4])
            for i, gs in enumerate(seq):
                g.tick(i * 50.0)
                g.update(i * 50.0 + 1, gs, i)
            g.skip(10_000.0)
        ra, rb = a.rounds[-1], b.rounds[-1]
        assert {k: v for k, v in rb.items() if k not in ("say_delay_ms", "difficulty")} == \
            {k: v for k, v in ra.items() if k not in ("say_delay_ms", "difficulty")}
        assert all(set(e) == {"label", "t_ms", "p", "correct"} for e in rb["ai_said"])  # no t_decided_ms key
        assert rb["say_delay_ms"] == 0.0 and rb["difficulty"] == "hard" and ra["difficulty"] is None
        assert a.score_ai == b.score_ai


# ---- fire at due ---------------------------------------------------------------------------------------
def test_fire_via_tick_at_due_time():
    g = _g(1000.0)
    t_dec = _decide(g, "cat")
    assert g.state == PLAYING and g.ai_said == [] and g.ai_thinking
    g.tick(t_dec + 999.0)
    assert g.state == PLAYING and g.ai_thinking
    g.tick(t_dec + 1700.0)  # late tick: still stamped at the DUE time
    assert g.state == RESULT and g.result == "ai" and g.score_ai == 1 and not g.ai_thinking
    e = g.ai_said[0]
    assert e == {"label": "cat", "t_ms": 1300.0, "p": HI, "correct": True, "t_decided_ms": 300.0}
    assert g.t_lock_ms == 1300.0 and g.t_end == 1300.0
    r = g.rounds[-1]
    assert r["outcome"] == "ai" and r["t_lock_ms"] == 1300.0 and r["duration_ms"] == 1300.0
    assert r["say_delay_ms"] == 1000.0 and r["ai_said"][0]["t_decided_ms"] == 300.0


def test_fire_via_update_before_the_new_classification():
    g = _g(1000.0)
    _decide(g, "cat")
    g.update(1500.0, [("dog", 0.3)], 20)  # after due: the pending target is said first (at 1300), round over
    assert g.state == RESULT and g.result == "ai" and g.ai_said[0]["t_ms"] == 1300.0
    assert g.n_points == 12 and g.history[-1][0] == 300.0  # the late classification was not processed
    # a wrong word fires in update and the classification is then processed normally
    g = _g(1000.0)
    _decide(g, "dog")
    g.update(1400.0, [("sun", 0.3)], 20)
    assert g.state == PLAYING and [(e["label"], e["t_ms"], e["correct"]) for e in g.ai_said] == [("dog", 1300.0, False)]
    assert g.n_points == 20 and g.n_say_cancelled == 0 and not g.ai_thinking


def test_t_ms_relative_to_round_start():
    g = Game(NAMES, threshold=0.95, lock_frames=3, say_delay_ms=2000.0)
    g.start(10_000.0, target="cat")
    _decide(g, "cat", t0=10_100.0)
    g.tick(12_300.0)
    assert g.ai_said[0]["t_ms"] == 2300.0 and g.ai_said[0]["t_decided_ms"] == 300.0 and g.t_end == 12_300.0


# ---- cancel / no cancel -----------------------------------------------------------------------------
def test_cancel_on_label_change_at_any_probability():
    g = _g(1000.0)
    _decide(g, "cat")
    g.update(500.0, [("dog", 0.2), ("cat", 0.19)], 15)  # another top-1, far below the threshold
    assert not g.ai_thinking and g.pending is None and g.n_say_cancelled == 1
    g.tick(5000.0)
    assert g.state == PLAYING and g.ai_said == []


def test_cancel_on_empty_classification():
    g = _g(1000.0)
    _decide(g, "cat")
    g.update(500.0, [], 0)  # drawing cleared
    assert not g.ai_thinking and g.n_say_cancelled == 1
    g.tick(5000.0)
    assert g.ai_said == [] and g.state == PLAYING


def test_no_cancel_on_dip_below_threshold():
    g = _g(1000.0)
    _decide(g, "cat")
    g.update(500.0, [("cat", 0.5)], 15)
    g.update(600.0, [("cat", 0.6)], 16)
    assert g.ai_thinking and g.streak == 0 and g.n_say_cancelled == 0
    g.tick(1300.0)
    assert g.result == "ai" and g.ai_said[0]["p"] == HI  # p at the decision


def test_rearm_after_cancel():
    g = _g(1000.0)
    _decide(g, "cat")
    g.update(400.0, [("dog", 0.5)], 15)  # cancelled
    _decide(g, "cat", t0=2000.0)          # decides again at 2200
    assert g.ai_thinking and g.pending["t_decided_ms"] == 2200.0
    g.tick(3200.0)
    assert g.result == "ai" and g.ai_said[0]["t_ms"] == 3200.0 and g.ai_said[0]["t_decided_ms"] == 2200.0


def test_only_one_pending_and_each_label_once():
    g = _g(1000.0)
    _decide(g, "dog")                               # wrong word pending
    for t in (400.0, 500.0, 600.0):                # still dog, still confident: no second pending
        g.update(t, [("dog", 0.99)], 20)
    g.tick(1300.0)
    assert [e["label"] for e in g.ai_said] == ["dog"] and g.state == PLAYING
    for t in (1400.0, 1500.0, 1600.0, 1700.0):     # dog stays confident: never said or armed again
        g.update(t, [("dog", 0.99)], 30)
    assert not g.ai_thinking
    g.tick(9000.0)
    assert [e["label"] for e in g.ai_said] == ["dog"]
    _decide(g, "cat", t0=9100.0)
    g.tick(10_300.0)
    assert [(e["label"], e["correct"]) for e in g.ai_said] == [("dog", False), ("cat", True)]


# ---- human vs AI timing ---------------------------------------------------------------------------
def test_human_before_due_wins_and_drops_pending():
    g = _g(1000.0)
    _decide(g, "cat")
    assert g.friend_guessed(1299.0) is True
    assert g.result == "friend" and g.score_friend == 1 and g.pending is None and not g.ai_thinking
    g.tick(5000.0)
    assert g.score_ai == 0 and g.ai_said == [] and g.rounds[-1]["outcome"] == "friend"


def test_pending_due_at_or_before_the_human_guess_wins():
    for t_h in (1300.0, 1800.0):  # tie goes to the AI (due at or before the human's time)
        g = _g(1000.0)
        _decide(g, "cat")
        assert g.friend_guessed(t_h) is False
        assert g.result == "ai" and g.score_ai == 1 and g.score_friend == 0 and g.t_end == 1300.0
    # a pending WRONG word that is due is said, and the human still wins
    g = _g(1000.0)
    _decide(g, "dog")
    assert g.friend_guessed(1500.0) is True
    assert g.result == "friend" and [e["label"] for e in g.ai_said] == ["dog"]


def test_pending_dropped_on_skip_new_start_and_time_up():
    g = _g(1000.0)
    _decide(g, "cat")
    assert g.skip(500.0) and g.pending is None and not g.ai_thinking
    g.tick(2000.0)
    assert g.score_ai == 0 and g.result == "skipped"
    g = _g(1000.0)
    _decide(g, "cat")
    g.start(600.0, target="dog")  # new start while playing: old round skipped, pending gone
    assert g.rounds[-1]["outcome"] == "skipped" and g.pending is None
    g.tick(1300.0)
    assert g.state == PLAYING and g.ai_said == []
    # timed: a say due after the time limit never fires
    g = Game(NAMES, duration_ms=1000.0, threshold=0.95, lock_frames=3, say_delay_ms=900.0)
    g.start(0.0, target="cat")
    _decide(g, "cat")  # due at 1200 > 1000
    g.tick(1500.0)
    assert g.result == "time_up" and g.score_ai == 0 and g.ai_said == [] and g.pending is None


# ---- set_level -----------------------------------------------------------------------------------------
def test_set_level_refused_while_playing():
    g = Game(NAMES, say_delay_ms=2000.0, difficulty="normal", model="cnn_28_normal")
    assert g.set_level(0.95, 3, 4000.0, "easy", model="cnn_28_easy") is True  # IDLE
    assert g.say_delay_ms == 4000.0 and g.difficulty == "easy" and g.model == "cnn_28_easy"
    g.start(0.0, target="cat")
    assert g.set_level(0.5, 1, 0.0, "hard", model="cnn_28_aug") is False
    assert (g.threshold, g.lock_frames, g.say_delay_ms, g.difficulty, g.model) == (0.95, 3, 4000.0, "easy",
                                                                                   "cnn_28_easy")
    g.skip(100.0)
    assert g.state == RESULT and g.set_level(0.95, 3, 0.0, "hard", model="cnn_28_aug") is True
    r = g.rounds[-1]
    assert (r["difficulty"], r["say_delay_ms"], r["model"]) == ("easy", 4000.0, "cnn_28_easy")
    g.start(1000.0, target="cat")
    g.skip(1100.0)
    r = g.rounds[-1]
    assert (r["difficulty"], r["say_delay_ms"], r["model"]) == ("hard", 0.0, "cnn_28_aug")


# ---- leak safety: ai_thinking is the only trace of a pending say ------------------------------------
def _walk(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k, v
            yield from _walk(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield None, v
            yield from _walk(v)


def test_public_ai_thinking_and_nothing_else_leaks():
    for target in CATS:
        g = Game(CATS, threshold=0.95, lock_frames=3, say_delay_ms=2000.0)
        g.start(0.0, target=target)
        assert g.public_round_info(10.0)["ai_thinking"] is False
        for i, t in enumerate((100.0, 200.0, 300.0)):
            g.update(t, [(target, 0.9612), (CATS[(CATS.index(target) + 1) % len(CATS)], 0.01)], 10 + i)
        assert g.ai_thinking and g.state == PLAYING
        for info in (g.public_round_info(1000.0), g.info(1000.0)):
            assert info["ai_thinking"] is True
        pub = g.public_round_info(1000.0)
        for k, v in _walk(pub):
            assert k not in ("target", "pending", "due_ms", "t_decided_ms", "label", "p"), (k, pub)
            assert not (isinstance(v, str) and target in v), (k, v)
            # the pending p / due time / decided time appear nowhere (ai_conf is the latest top-1 on purpose)
            if k != "ai_conf":
                assert not (isinstance(v, float) and v in (0.9612, 2300.0, 2.3, 300.0, 0.3)), (k, v, pub)
        # the drawer's info carries the target as before, but no pending fields either
        assert not ({"pending", "due_ms", "t_decided_ms"} & set(g.info(1000.0)))
        g.tick(2300.0)
        assert g.state == RESULT and g.public_round_info(2400.0)["ai_thinking"] is False
        assert g.info(2400.0)["ai_thinking"] is False
    assert Game(CATS).public_round_info(0.0)["ai_thinking"] is False  # IDLE


def test_game_view_thinking_shown_and_target_independent():
    """Two rounds with DIFFERENT targets, both with a pending say on the target: the game window inputs and
    pixels are identical; thinking vs not thinking differ; the level name is shown and whitelisted."""
    from airdraw.tracking.drawing import Drawing
    from airdraw.ui.game_view import GameView
    from play import GAME_VIEW_KEYS, game_view_args
    d = Drawing()
    d.pen_down(((0, 0, 255), 4))
    for i in range(10):
        d.add_point(100.0 + 10 * i, 120.0 + 5 * i, 10.0 * i)
    d.pen_up()
    frames, args = [], []
    for target in ("cat", "house"):
        g = Game(NAMES, threshold=0.95, lock_frames=3, say_delay_ms=2000.0, difficulty="normal")
        g.start(0.0, target=target)
        _decide(g, target)
        a = game_view_args(g, None, d, None, [], 1000.0)
        assert set(a) == set(GAME_VIEW_KEYS) and a["difficulty"] == "normal"
        assert a["public_info"]["ai_thinking"] is True and target not in repr(a["public_info"])
        args.append(a)
        frames.append(GameView().render(**a, now_ms=1000.0, size=(1280, 720), frame_size=(640, 480)).copy())
    assert np.array_equal(frames[0], frames[1]), "the game window depends on the pending word"
    gv = lambda a, now=1000.0: GameView().render(**a, now_ms=now, size=(1280, 720), frame_size=(640, 480)).copy()
    pub = args[0]["public_info"]
    calm = gv({**args[0], "public_info": {**pub, "ai_thinking": False}})
    assert not np.array_equal(frames[0], calm)
    assert not np.array_equal(gv(args[0], 1000.0), gv(args[0], 1300.0))  # the dots move (300 ms steps)
    assert not np.array_equal(calm, gv({**args[0], "public_info": {**pub, "ai_thinking": False}, "difficulty": "easy"}))
    # only known level names are drawn; anything else is ignored (same pixels as no level)
    none = gv({**args[0], "difficulty": None})
    assert np.array_equal(none, gv({**args[0], "difficulty": "cat"}))
    assert np.array_equal(none, gv({**args[0], "difficulty": 3}))
    # ai_thinking is only honoured while playing and only as a real bool
    assert np.array_equal(calm, gv({**args[0], "public_info": {**pub, "ai_thinking": "yes"}}))
    # the title scene shows the level
    title = dict(phase="title", round_no=None, first_to=5, t_phase_ms=0.0, intro_seconds_left=None,
                 drawer_name="Ben", guesser_name="Anna", winner=None, rounds=[], fastest=None)
    t1 = gv({**args[0], "match": title, "public_info": None})
    t2 = gv({**args[0], "match": title, "public_info": None, "difficulty": "hard"})
    assert not np.array_equal(t1, t2)


def test_sound_cue_at_say_time_not_decision():
    """SoundCues reacts to public ai_said, which only grows at the due time."""
    from airdraw.game.session_ui import SoundCues
    g = _g(1000.0)
    cues = SoundCues(wrong_gap_ms=0)
    mp = dict(phase="playing", match_no=1, round_no=1, rounds=[])
    assert cues.update(0.0, mp, g.public_round_info(0.0)) == ["go"]
    _decide(g, "dog")
    assert cues.update(300.0, mp, g.public_round_info(300.0)) == []   # decided: silent
    g.tick(1200.0)
    assert cues.update(1200.0, mp, g.public_round_info(1200.0)) == []
    g.tick(1300.0)
    assert cues.update(1300.0, mp, g.public_round_info(1300.0)) == ["wrong"]  # said: the cue


def test_play_key_and_csv_columns():
    """play.py: key l cycles the level, listed in the game key bar; level columns appended last."""
    import play
    assert play.KEY_ACTIONS[ord("l")] == "ai:level"
    assert any(k == "l" for k, *_ in play.GAME_KEY_BAR)
    assert play.LEVEL_CSV_COLS == ["difficulty", "say_delay_ms", "model"]
    assert not set(play.LEVEL_CSV_COLS) & set(play.VOICE_CSV_COLS + play.CALL_CSV_COLS)
    r = dict(difficulty="easy", outcome="ai", say_delay_ms=0.0, model="cnn_28_easy")
    assert [play._csv_cell(r, c) for c in play.LEVEL_CSV_COLS] == ["easy", "0.0000", "cnn_28_easy"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
