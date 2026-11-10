"""Plain-assert tests for airdraw/game/rounds.py. Run: .venv\\Scripts\\python.exe tests\\test_game.py (or pytest)."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airdraw.game.rounds import IDLE, PLAYING, RESULT, Game  # noqa: E402

NAMES = ["cat", "dog", "sun", "house"]
INFO_KEYS = {"state", "target", "time_left", "duration", "timed", "elapsed", "result", "score_ai",
             "score_friend", "score_humans", "ai_locked"}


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


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(tests)} tests passed")
