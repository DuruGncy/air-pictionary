"""Plain-assert tests for the two-screen game state (ai_history, public_round_info).

Run: .venv\\Scripts\\python.exe tests\\test_two_screen.py (or pytest).
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airdraw.categories import read_categories  # noqa: E402
from airdraw.game.rounds import IDLE, PLAYING, RESULT, Game, format_ai_history  # noqa: E402

CATS = read_categories()
INFO_KEYS = {"state", "target", "time_left", "duration", "timed", "elapsed", "result", "score_ai",
             "score_friend", "score_humans", "ai_locked", "ai_said", "ai_conf",
             "ai_thinking"}  # ai_thinking: difficulty levels (reaction delay)
PUBLIC_KEYS = {"state", "timed", "elapsed", "time_left", "duration", "timer_frac", "result", "score_ai",
               "score_friend", "score_humans", "ai_locked", "card_no", "ai_said", "ai_conf", "ai_thinking"}
RESULT_EXTRA = {"target", "ai_label", "ai_history"}
GUESS_KEYS = {"guesses", "last_guesses", "top3", "top1", "p", "probs", "p_top1", "ai_history", "history"}


def _game(names=CATS, **kw):
    return Game(names, **{"duration_ms": 20000, "threshold": 0.5, "lock_frames": 3,
                          "result_show_ms": 3000, **kw})


def _walk(obj):
    """Yield (key, value) for every key/value at any depth (key None for list items / top value)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k, v
            yield from _walk(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield None, v
            yield from _walk(v)


def _assert_safe(pub, target):
    for k, v in _walk(pub):
        assert k != "target", pub
        assert k not in GUESS_KEYS, (k, pub)
        assert not (isinstance(v, str) and v == target), (k, v, pub)
        assert not (isinstance(v, str) and target in v), (k, v, pub)  # no target inside a string either


def test_history_compression():
    g = _game(["cat", "dog", "sun"], lock_frames=99)
    g.start(1000, random.Random(0))
    seq = [(1100, "cat", 0.2), (1200, "cat", 0.35), (1300, "dog", 0.3), (1400, "dog", 0.25),
           (1500, "cat", 0.4), (1600, "cat", 0.6)]
    for t, lab, p in seq:
        g.update(t, [(lab, p), ("zzz", 0.01)], 10)
    g.update(1650, [], 0)                    # empty classification: not recorded
    g.update(1700, [("cat", 0.55)], 12)      # same label as last entry: no new entry
    h = g.ai_history
    assert [e["label"] for e in h] == ["cat", "dog", "cat"], h
    assert [e["t_ms"] for e in h] == [100.0, 300.0, 500.0], h
    assert [e["p"] for e in h] == [0.2, 0.3, 0.4], h
    assert [e["p_max"] for e in h] == [0.35, 0.3, 0.6], h
    assert all(set(e) == {"t_ms", "label", "p", "p_max"} for e in h)
    assert format_ai_history(h) == "cat@0.1s>dog@0.3s>cat@0.5s"
    assert format_ai_history([]) == "" and format_ai_history(None) == ""
    # rounding: t 1 decimal, p 3 decimals
    g2 = _game(["cat", "dog"], lock_frames=99)
    g2.start(0, random.Random(0))
    g2.update(123.456, [("dog", 0.123456)], 1)
    assert g2.ai_history == [{"t_ms": 123.5, "label": "dog", "p": 0.123, "p_max": 0.123}]


def test_history_in_record_and_reset():
    g = _game(["cat", "dog"], lock_frames=99)
    g.start(0, random.Random(0))
    g.update(100, [("cat", 0.3)], 5)
    g.update(200, [("dog", 0.3)], 6)
    g.skip(300)
    rec = g.rounds[-1]
    assert [e["label"] for e in rec["ai_history"]] == ["cat", "dog"]
    rec_copy = [dict(e) for e in rec["ai_history"]]
    g.start(1000, random.Random(1))
    assert g.ai_history == [] and g.history == []
    g.update(1100, [("dog", 0.9)], 3)
    assert rec["ai_history"] == rec_copy  # the finished record is not aliased to the live list


def test_public_playing_never_leaks_target():
    for target in CATS:
        g = _game()
        g.start(0, random.Random(0))
        g.target = target  # force every category as target
        g.prev_target = target
        for i, t in enumerate((0, 100, 5000, 19_999)):
            pub = g.public_round_info(t)
            assert pub["state"] == PLAYING and set(pub) == PUBLIC_KEYS, pub
            _assert_safe(pub, target)
            # AI guessing the target (below lock), other labels too: still nothing leaks
            g.update(t + 1, [(target, 0.45), (CATS[(i + 1) % len(CATS)], 0.3)], 10 * (i + 1))
            pub = g.public_round_info(t + 1)
            assert g.state == PLAYING and set(pub) == PUBLIC_KEYS
            _assert_safe(pub, target)
            assert not any(isinstance(v, float) and v in (0.45, 0.3) for k, v in _walk(pub) if k != "ai_conf")
            assert pub["ai_conf"] == 0.45 and pub["ai_said"] == []  # public on purpose: bare top-1 prob
        assert 0.0 <= pub["timer_frac"] <= 1.0
    # also via the real random start for every seed that hits each category
    g = _game()
    rng = random.Random(42)
    for i in range(200):
        tgt = g.start(i * 30_000, rng)
        _assert_safe(g.public_round_info(i * 30_000 + 10), tgt)


def test_public_timer_fields():
    g = _game()
    pub = g.public_round_info(0)
    assert pub["state"] == IDLE and set(pub) == PUBLIC_KEYS and pub["timer_frac"] == 1.0
    g.start(1000, random.Random(0))
    pub = g.public_round_info(6000)
    assert abs(pub["time_left"] - 15.0) < 1e-9 and abs(pub["timer_frac"] - 0.75) < 1e-9
    assert pub["duration"] == 20.0 and pub["ai_locked"] is False and pub["result"] is None


def test_result_reveals_target_and_history():
    g = _game(lock_frames=99)
    tgt = g.start(0, random.Random(0))
    other = next(c for c in CATS if c != tgt)
    g.update(100, [(other, 0.4)], 5)
    g.update(200, [(tgt, 0.3)], 8)
    g.friend_guessed(500)
    pub = g.public_round_info(600)
    assert pub["state"] == RESULT and set(pub) == PUBLIC_KEYS | RESULT_EXTRA
    assert pub["target"] == tgt and pub["result"] == "friend" and pub["ai_label"] is None
    assert not pub["ai_locked"] and pub["score_friend"] == 1
    assert [e["label"] for e in pub["ai_history"]] == [other, tgt]
    pub["ai_history"][0]["label"] = "mutated"   # caller cannot corrupt game state
    assert g.ai_history[0]["label"] == other
    # time up
    g.start(10_000, random.Random(1))
    g.tick(30_000)
    pub = g.public_round_info(30_001)
    assert pub["result"] == "time_up" and pub["target"] == g.target and pub["ai_history"] == []
    assert pub["time_left"] == 0.0 and pub["timer_frac"] == 0.0
    # back to IDLE: nothing revealed any more
    g.tick(40_000)
    pub = g.public_round_info(40_000)
    assert pub["state"] == IDLE and set(pub) == PUBLIC_KEYS


def test_ai_win_sets_ai_label():
    g = _game(lock_frames=3)
    tgt = g.start(0, random.Random(0))
    for t in (100, 200):
        g.update(t, [(tgt, 0.9)], t)
        _assert_safe(g.public_round_info(t), tgt)
    g.update(300, [(tgt, 0.9)], 300)
    pub = g.public_round_info(400)
    assert pub["state"] == RESULT and pub["result"] == "ai" and pub["ai_locked"] is True
    assert pub["ai_label"] == tgt == pub["target"] and pub["score_ai"] == 1
    assert pub["ai_history"] == [{"t_ms": 100.0, "label": tgt, "p": 0.9, "p_max": 0.9}]
    assert g.rounds[-1]["ai_history"] == pub["ai_history"]


def test_public_untimed_fields_and_leak_safety():
    for target in CATS:
        g = _game(duration_ms=0)
        g.start(0, random.Random(0))
        g.target = g.prev_target = target
        for i, t in enumerate((0, 100, 30_000, 3_600_000)):
            g.tick(t)
            g.update(t + 1, [(target, 0.45), (CATS[(i + 1) % len(CATS)], 0.3)], 10 * (i + 1))
            pub = g.public_round_info(t + 1)
            assert pub["state"] == PLAYING and set(pub) == PUBLIC_KEYS, pub
            assert pub["timed"] is False and pub["time_left"] is None and pub["duration"] is None
            assert pub["timer_frac"] is None and abs(pub["elapsed"] - (t + 1) / 1000.0) < 1e-9
            _assert_safe(pub, target)
            assert not any(isinstance(v, float) and v in (0.45, 0.3) for k, v in _walk(pub) if k != "ai_conf")
            assert pub["ai_conf"] == 0.45 and pub["ai_said"] == []  # public on purpose: bare top-1 prob
    g = _game(duration_ms=0)
    pub = g.public_round_info(0)
    assert pub["state"] == IDLE and set(pub) == PUBLIC_KEYS and pub["timer_frac"] is None
    assert pub["elapsed"] == 0.0
    tgt = g.start(1000, random.Random(0))
    g.friend_guessed(8000)
    pub = g.public_round_info(9000)
    assert pub["state"] == RESULT and set(pub) == PUBLIC_KEYS | RESULT_EXTRA and pub["target"] == tgt
    assert pub["elapsed"] == 7.0 and pub["score_humans"] == 1 == pub["score_friend"]
    assert pub["time_left"] is None and pub["timer_frac"] is None


def test_public_timed_extra_fields():
    g = _game()
    g.start(1000, random.Random(0))
    pub = g.public_round_info(6000)
    assert pub["timed"] is True and abs(pub["elapsed"] - 5.0) < 1e-9 and pub["score_humans"] == 0


def test_existing_info_unchanged():
    g = _game()
    assert set(g.info(0)) == INFO_KEYS
    tgt = g.start(0, random.Random(0))
    i = g.info(100)
    assert set(i) == INFO_KEYS and i["target"] == tgt  # drawer's screen still sees the word
    g.update(100, [(tgt, 0.9)], 1)
    g.update(200, [(tgt, 0.9)], 2)
    g.update(300, [(tgt, 0.9)], 3)
    i = g.info(400)
    assert set(i) == INFO_KEYS and i["ai_locked"] and i["result"] == "ai"
    rec = g.rounds[-1]
    old_keys = {"target", "outcome", "duration_ms", "t_first_correct_ms", "t_lock_ms",
                "n_points_first_correct", "frac_points_first_correct", "n_points", "top3_final",
                "top1_final", "p_top1_final", "n_classifications", "guess_history", "threshold",
                "lock_frames"}
    assert set(rec) == old_keys | {"ai_history", "card_no", "timed", "ai_said",  # card_no: --call, None without a deck
                                   "say_delay_ms", "difficulty", "model"}  # difficulty levels
    assert rec["card_no"] is None


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"OK: {len(tests)} tests passed")


if __name__ == "__main__":
    main()
