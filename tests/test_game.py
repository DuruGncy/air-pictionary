"""Plain-assert tests for airdraw/game/rounds.py. Run: .venv\\Scripts\\python.exe tests\\test_game.py (or pytest)."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airdraw.game.rounds import IDLE, PLAYING, RESULT, Game  # noqa: E402

NAMES = ["cat", "dog", "sun", "house"]
INFO_KEYS = {"state", "target", "time_left", "duration", "timed", "elapsed", "result", "score_ai",
             "score_friend", "score_humans", "ai_locked", "ai_said", "ai_conf",
             "ai_thinking"}  # ai_thinking: difficulty levels (reaction delay)


def _game(**kw):
    g = Game(NAMES, **{"duration_ms": 20000, "threshold": 0.5, "lock_frames": 3, "result_show_ms": 3000, **kw})
    g.start(0, random.Random(0))
    return g


def _hit(g, p=0.9):  # target top-1 with prob p
    return [(g.target, p), ("other", 0.05)]


def test_start_picks_valid_target_no_repeat():
    g = Game(NAMES)
    assert g.info(0)["state"] == IDLE and g.info(0)["target"] is None
    rng = random.Random(1)
    prev = None
    for i in range(50):
        t = g.start(i * 1000, rng)
        assert t in NAMES and t != prev
        prev = t
        g.skip(i * 1000 + 1)
    info = g.info(50_000)
    assert set(info) == INFO_KEYS
    # numpy Generators work too
    import numpy as np
    assert Game(NAMES).start(0, np.random.default_rng(0)) in NAMES
    # a single class can repeat (no other choice)
    g1 = Game(["sun"])
    assert g1.start(0) == "sun" and g1.skip(1) and g1.start(2) == "sun"


def test_timeout_time_up():
    g = _game()
    g.tick(19_999)
    assert g.state == PLAYING
    i = g.info(10_000)
    assert i["state"] == "playing" and abs(i["time_left"] - 10.0) < 1e-9 and i["duration"] == 20.0
    g.tick(20_500)
    assert g.state == RESULT and g.result == "time_up"
    r = g.rounds[-1]
    assert r["outcome"] == "time_up" and r["duration_ms"] == 20000 and r["t_lock_ms"] is None
    assert g.score_ai == 0 and g.score_friend == 0
    assert g.info(21_000)["time_left"] == 0.0 and g.info(21_000)["result"] == "time_up"


def test_lock_needs_exactly_lock_frames():
    g = _game(lock_frames=3)
    g.update(100, _hit(g), 10)
    g.update(200, _hit(g), 20)
    assert g.state == PLAYING and not g.info(200)["ai_locked"]
    g.update(300, _hit(g), 30)
    assert g.state == RESULT and g.result == "ai" and g.score_ai == 1
    info = g.info(400)
    assert info["ai_locked"] and info["result"] == "ai" and info["score_ai"] == 1
    r = g.rounds[-1]
    assert r["t_lock_ms"] == 300 and r["t_first_correct_ms"] == 100 and r["outcome"] == "ai"
    assert len(r["guess_history"]) == 3 and r["top1_final"] == g.target and r["p_top1_final"] == 0.9
    # lock_frames=1 locks on the first qualifying classification
    g1 = _game(lock_frames=1)
    g1.update(50, _hit(g1), 5)
    assert g1.result == "ai"


def test_non_qualifying_resets_streak():
    g = _game(lock_frames=3, threshold=0.5)
    g.update(100, _hit(g), 10)
    g.update(200, _hit(g), 20)
    g.update(300, _hit(g, p=0.4), 25)           # top-1 but below threshold -> reset
    g.update(400, _hit(g), 30)
    g.update(500, _hit(g), 35)
    assert g.state == PLAYING
    g.update(600, [("other", 0.8), (g.target, 0.1)], 40)  # target not top-1 -> reset
    g.update(700, [], 0)                         # empty drawing -> reset
    g.update(800, _hit(g), 45)
    g.update(900, _hit(g), 50)
    assert g.state == PLAYING
    g.update(1000, _hit(g), 55)
    assert g.result == "ai" and g.rounds[-1]["t_lock_ms"] == 1000
    assert g.rounds[-1]["t_first_correct_ms"] == 100  # first top-1, independent of the streak


def test_threshold_is_inclusive():
    g = _game(lock_frames=2, threshold=0.5)
    g.update(1, _hit(g, 0.5), 1)
    g.update(2, _hit(g, 0.5), 2)
    assert g.result == "ai"


def test_friend_win_stops_ai_scoring():
    g = _game()
    g.update(100, _hit(g), 10)
    assert g.friend_guessed(500)
    assert g.state == RESULT and g.result == "friend" and g.score_friend == 1
    for t in (600, 700, 800, 900):
        g.update(t, _hit(g), 20)
    assert g.score_ai == 0 and g.result == "friend" and len(g.rounds) == 1
    assert not g.friend_guessed(1000) and g.score_friend == 1  # only while playing
    assert not g.info(1000)["ai_locked"]


def test_result_returns_to_idle():
    g = _game(result_show_ms=3000)
    g.friend_guessed(1000)
    g.tick(3999)
    assert g.state == RESULT
    g.tick(4000)
    assert g.state == IDLE
    i = g.info(5000)
    assert i["state"] == "idle" and i["result"] is None and i["target"] is None and i["time_left"] == 20.0
    assert i["score_friend"] == 1  # scores survive across rounds


def test_skip_not_scored():
    g = _game()
    g.update(100, _hit(g), 10)
    assert g.skip(500)
    assert g.result == "skipped" and g.score_ai == 0 and g.score_friend == 0
    assert g.rounds[-1]["outcome"] == "skipped"
    assert not g.skip(600)
    # starting a new round mid-round records the old one as skipped
    g.start(10_000, random.Random(0))
    g.start(11_000, random.Random(0))
    assert [r["outcome"] for r in g.rounds] == ["skipped", "skipped"]
    assert [r["outcome"] for r in g.pop_finished()] == ["skipped", "skipped"] and g.pop_finished() == []


def test_frac_points():
    g = _game()
    g.update(100, [("other", 0.9)], 10)
    g.update(200, _hit(g, 0.3), 25)   # first top-1 at 25 points (below threshold still counts)
    g.update(300, _hit(g, 0.3), 60)
    g.update(400, [("other", 0.9)], 100)
    g.tick(25_000)
    r = g.rounds[-1]
    assert r["n_points_first_correct"] == 25 and r["n_points"] == 100
    assert abs(r["frac_points_first_correct"] - 0.25) < 1e-12
    assert r["t_first_correct_ms"] == 200
    # never correct -> None
    g2 = _game()
    g2.update(100, [("other", 0.9)], 10)
    g2.skip(200)
    assert g2.rounds[-1]["frac_points_first_correct"] is None


def test_new_round_resets_state():
    g = _game()
    g.update(100, _hit(g), 10)
    g.friend_guessed(200)
    g.start(1000, random.Random(3))
    i = g.info(1000)
    assert i["state"] == "playing" and i["result"] is None and not i["ai_locked"] and i["time_left"] == 20.0
    assert g.streak == 0 and g.history == [] and g.t_first_correct_ms is None


def _untimed(**kw):
    g = Game(NAMES, **{"threshold": 0.5, "lock_frames": 3, "result_show_ms": 3000, **kw})
    g.start(0, random.Random(0))
    return g


def test_default_is_untimed():
    assert not Game(NAMES).timed and Game(NAMES).duration_ms == 0
    assert not Game(NAMES, duration_ms=-5).timed and Game(NAMES, duration_ms=20000).timed


def test_untimed_never_times_out():
    g = _untimed()
    for t in (19_999, 20_000, 60_000, 3_600_000, 10 * 3_600_000):
        g.tick(t)
        assert g.state == PLAYING and g.result is None
    i = g.info(3_600_000)
    assert i["timed"] is False and i["time_left"] is None and i["duration"] is None
    assert abs(i["elapsed"] - 3600.0) < 1e-9
    assert g.rounds == []


def test_untimed_ends_by_lock_friend_skip():
    g = _untimed()
    for t in (100_000, 100_100, 100_200):
        g.update(t, _hit(g), 10)
    assert g.state == RESULT and g.result == "ai" and g.score_ai == 1
    assert g.rounds[-1]["timed"] is False and g.rounds[-1]["duration_ms"] == 100_200
    g.start(200_000, random.Random(1))
    assert g.friend_guessed(500_000) and g.result == "friend" and g.score_friend == 1
    assert g.info(500_001)["score_humans"] == 1 == g.info(500_001)["score_friend"]
    g.start(600_000, random.Random(2))
    assert g.skip(700_000) and g.result == "skipped" and g.score_ai == 1 and g.score_friend == 1
    assert [r["outcome"] for r in g.rounds] == ["ai", "friend", "skipped"]
    assert all(r["timed"] is False for r in g.rounds)


def test_untimed_elapsed_and_result_show():
    g = _untimed(result_show_ms=3000)
    assert abs(g.info(1500)["elapsed"] - 1.5) < 1e-9
    assert abs(g.info(9000)["elapsed"] - 9.0) < 1e-9
    g.friend_guessed(10_000)
    for t in (10_000, 11_000, 12_999):
        g.tick(t)
        i = g.info(t)
        assert i["state"] == "result" and abs(i["elapsed"] - 10.0) < 1e-9  # frozen
        assert i["time_left"] is None and i["duration"] is None and i["timed"] is False
    g.tick(13_000)
    i = g.info(14_000)
    assert i["state"] == "idle" and i["elapsed"] == 0.0 and i["time_left"] is None
    assert Game(NAMES).info(5)["elapsed"] == 0.0


def test_timed_info_extra_keys():
    g = _game()
    i = g.info(5000)
    assert set(i) == INFO_KEYS and i["timed"] is True and abs(i["elapsed"] - 5.0) < 1e-9
    assert abs(i["time_left"] - 15.0) < 1e-9 and i["duration"] == 20.0
    g.tick(20_500)
    i = g.info(21_000)
    assert i["result"] == "time_up" and i["elapsed"] == 20.0 and i["time_left"] == 0.0
    assert g.rounds[-1]["timed"] is True


# ---------------------------------------------------------------- AI says words (any label)
def _other(g, k=0):
    return [n for n in NAMES if n != g.target][k]


def _said(g, label, p=0.97):  # `label` top-1 with prob p
    return [(label, p), ("zzz", 0.01)]


def test_default_threshold_is_095():
    g = Game(NAMES)
    assert g.threshold == 0.95 and g.lock_frames == 3


def test_wrong_word_said_once_round_continues():
    g = _game(threshold=0.95)
    w = _other(g)
    for t in (100, 200):
        g.update(t, _said(g, w), 10)
    assert g.ai_said == []
    g.update(300, _said(g, w, 0.99), 10)
    assert g.state == PLAYING and g.result is None and g.score_ai == 0 and not g.ai_locked
    assert g.ai_said == [{"label": w, "t_ms": 300.0, "p": 0.99, "correct": False}]
    for t in range(400, 1500, 100):          # keeps believing it: not said again
        g.update(t, _said(g, w), 10)
    assert len(g.ai_said) == 1 and g.state == PLAYING
    # it goes away and comes back confidently: still not repeated
    g.update(1600, _said(g, _other(g, 1)), 10)
    for t in (1700, 1800, 1900):
        g.update(t, _said(g, w), 10)
    assert [e["label"] for e in g.ai_said] == [w] and g.t_lock_ms is None
    # then the target: the round ends exactly like the old lock
    for t in (2000, 2100, 2200):
        g.update(t, _said(g, g.target), 12)
    assert g.state == RESULT and g.result == "ai" and g.score_ai == 1 and g.t_lock_ms == 2200
    assert [(e["label"], e["correct"]) for e in g.ai_said] == [(w, False), (g.target, True)]
    r = g.rounds[-1]
    assert r["ai_said"] == g.ai_said and r["ai_said"] is not g.ai_said
    assert r["ai_said"][1] == {"label": g.target, "t_ms": 2200.0, "p": 0.97, "correct": True}
    assert r["outcome"] == "ai" and r["t_lock_ms"] == 2200 and r["threshold"] == 0.95


def test_label_switch_restarts_streak():
    g = _game(threshold=0.9, lock_frames=3)
    a, b = _other(g, 0), _other(g, 1)
    g.update(100, _said(g, a), 1)
    g.update(200, _said(g, a), 2)
    g.update(300, _said(g, b), 3)       # other confident top-1: streak 1 for b
    assert g.streak == 1 and g.streak_label == b
    g.update(400, _said(g, b), 4)
    assert g.ai_said == []
    g.update(500, _said(g, b), 5)
    assert [e["label"] for e in g.ai_said] == [b] and g.ai_said[0]["t_ms"] == 500.0
    # switching away from the target also restarts it
    g.update(600, _said(g, g.target), 6)
    g.update(700, _said(g, g.target), 7)
    g.update(800, _said(g, a), 8)
    g.update(900, _said(g, g.target), 9)
    g.update(1000, _said(g, g.target), 10)
    assert g.state == PLAYING
    g.update(1100, _said(g, g.target), 11)
    assert g.result == "ai" and g.t_lock_ms == 1100


def test_dip_below_threshold_or_empty_resets():
    g = _game(threshold=0.95, lock_frames=3)
    w = _other(g)
    g.update(100, _said(g, w), 1)
    g.update(200, _said(g, w), 2)
    g.update(300, _said(g, w, 0.949), 3)   # dip below -> 0
    assert g.streak == 0 and g.streak_label is None
    g.update(400, _said(g, w), 4)
    g.update(500, [], 0)                  # empty -> 0
    assert g.streak == 0 and g.ai_conf is None
    g.update(600, _said(g, w), 4)
    g.update(700, _said(g, w), 4)
    assert g.ai_said == []
    g.update(800, _said(g, w), 4)
    assert len(g.ai_said) == 1


def test_said_threshold_inclusive():
    g = _game(threshold=0.95, lock_frames=2)
    w = _other(g)
    g.update(1, _said(g, w, 0.95), 1)
    g.update(2, _said(g, w, 0.95), 1)
    assert g.ai_said[0]["label"] == w and g.state == PLAYING
    g.update(3, _hit(g, 0.95), 1)
    g.update(4, _hit(g, 0.95), 1)
    assert g.result == "ai"


def test_said_correct_never_public_while_playing():
    rng = random.Random(7)
    for trial in range(200):
        g = _game(threshold=0.8, lock_frames=rng.randint(1, 3))
        t = 0
        while g.state == PLAYING and t < 20_000:
            t += 100
            lab = rng.choice(NAMES)
            g.update(t, [] if rng.random() < 0.1 else [(lab, rng.choice((0.5, 0.8, 0.9, 0.99)))], 5)
            for info in (g.public_round_info(t), g.info(t)):
                if info["state"] == PLAYING:
                    assert all(e["correct"] is False for e in info["ai_said"]), info
                    assert all(e["label"] != g.target for e in info["ai_said"]), info
                    assert all(set(e) == {"label", "t_ms", "correct"} for e in info["ai_said"])
        if g.state == RESULT and g.result == "ai":
            assert g.public_round_info(t)["ai_said"][-1]["correct"] is True


def test_ai_conf_public_no_label():
    g = _game(threshold=0.95)
    assert g.public_round_info(0)["ai_conf"] is None   # nothing classified yet
    w = _other(g)
    g.update(100, [(w, 0.42), (g.target, 0.3)], 5)
    pub = g.public_round_info(150)
    assert pub["ai_conf"] == 0.42 and isinstance(pub["ai_conf"], float)
    assert g.info(150)["ai_conf"] == 0.42
    for k in ("target", "ai_label", "ai_history"):
        assert k not in pub
    flat = repr(pub)
    assert w not in flat and g.target not in flat   # no label anywhere (nothing said yet)
    g.update(200, [], 0)
    assert g.public_round_info(250)["ai_conf"] is None
    g.update(300, [(w, 0.5)], 5)
    g.friend_guessed(400)
    pub = g.public_round_info(500)
    assert pub["state"] == RESULT and pub["ai_conf"] is None and pub["ai_said"] == []
    g.tick(10_000)
    pub = g.public_round_info(10_000)
    assert pub["state"] == IDLE and pub["ai_conf"] is None and pub["ai_said"] == []


def test_said_resets_with_new_round():
    g = _game(threshold=0.9)
    w = _other(g)
    for t in (100, 200, 300):
        g.update(t, _said(g, w), 1)
    assert len(g.ai_said) == 1
    g.skip(400)
    assert g.public_round_info(500)["ai_said"] == [{"label": w, "t_ms": 300.0, "correct": False}]
    g.start(1000, random.Random(5))
    assert g.ai_said == [] and g.ai_conf is None and g.streak_label is None
    assert g.rounds[-1]["ai_said"][0]["label"] == w


def test_format_ai_said():
    from airdraw.game.rounds import format_ai_said
    assert format_ai_said([{"label": "house", "t_ms": 1200.0, "p": 0.97, "correct": False},
                           {"label": "cat", "t_ms": 3449.0, "p": 0.99, "correct": True}]) == "house@1.2s>cat@3.4s"
    assert format_ai_said([]) == "" and format_ai_said(None) == ""


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(tests)} tests passed")
