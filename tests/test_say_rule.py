"""Plain-assert tests for scripts/eval/eval_say_rule.py. Run: .venv\\Scripts\\python.exe tests\\test_say_rule.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval.eval_say_rule import (fmt_said, old_rule_lock, point_times, replay_delay,  # noqa: E402
                                        replay_game)

C = ["cat", "dog", "sun"]


def P(*rows):
    """rows of (top label, p) -> (N, 3) probs with the rest spread evenly."""
    out = []
    for lab, p in rows:
        v = np.full(3, (1 - p) / 2, np.float32)
        v[C.index(lab)] = p
        out.append(v)
    return np.stack(out)


def test_point_times():
    d = [[[0, 1], [0, 0], [100, 150]], [[2, 3, 4], [1, 1, 1], [400, 450, 500]]]
    assert point_times(d) == [0, 50, 300, 350, 400]
    assert point_times([[[0, 1], [0, 0]]]) is None


def test_wrong_word_then_target():
    # dog confident 3x (said, wrong), then cat 3x (said, wins); 'dog' is not repeated
    pr = P(("dog", .97), ("dog", .97), ("dog", .97), ("dog", .99), ("cat", .96), ("cat", .96), ("cat", .96))
    out = replay_game(pr, C, "cat", 0.95, 3, times_ms=[0, 100, 200, 300, 400, 500, 600])
    assert [(e["label"], e["k"], e["correct"]) for e in out["said"]] == [("dog", 3, False), ("cat", 7, True)]
    assert out["k_target"] == 7 and out["t_target_ms"] == 600
    assert fmt_said(out["said"], 7, True) == "dog@0.2s>cat@0.6s"
    assert fmt_said(out["said"], 7, False) == "dog@43%>cat@100%"


def test_streak_breaks_below_threshold_and_on_label_change():
    pr = P(("cat", .96), ("cat", .96), ("cat", .94), ("cat", .96), ("dog", .96), ("cat", .96), ("cat", .96))
    out = replay_game(pr, C, "cat", 0.95, 3)
    assert out["said"] == [] and out["k_target"] is None
    assert replay_game(pr, C, "cat", 0.95, 1)["k_target"] == 1


def test_old_rule_only_target_streaks():
    pr = P(("dog", .9), ("cat", .6), ("cat", .55), ("dog", .6), ("cat", .5), ("cat", .5), ("cat", .5))
    assert old_rule_lock(pr, C, "cat", 0.5, 3) == 7
    assert old_rule_lock(pr, C, "cat", 0.5, 2) == 3
    assert old_rule_lock(pr, C, "sun", 0.5, 1) is None
    # new Game at 0.5 x 3 would also never say dog here (dog streak max 1)
    assert replay_game(pr, C, "cat", 0.5, 3)["k_target"] == 7


def test_replay_delay():
    pr = P(("dog", .97), ("dog", .97), ("dog", .97), ("sun", .5), ("cat", .96), ("cat", .96), ("cat", .96), ("cat", .9))
    times = [0, 100, 200, 300, 400, 500, 600, 700]
    # delay 0 = replay_game
    d0 = replay_delay(pr, C, "cat", 0.95, 3, 0.0, times)
    g0 = replay_game(pr, C, "cat", 0.95, 3, times_ms=times)
    assert [(e["label"], e["t_ms"]) for e in d0["said"]] == [(e["label"], e["t_ms"]) for e in g0["said"]]
    assert [e["k_decided"] for e in d0["said"]] == [e["k"] for e in g0["said"]] and d0["pending_end"] is None
    # delay 50 ms: dog decided at k=3 (200 ms) is due at 250, before sun arrives at 300: said, not cancelled
    d = replay_delay(pr, C, "cat", 0.95, 3, 50.0, times)
    assert [(e["label"], e["t_ms"], e["k_decided"]) for e in d["said"]] == [("dog", 250.0, 3), ("cat", 650.0, 7)]
    # delay 150 ms: dog is cancelled by sun at 300 (due 350); cat decided at 600 is still pending at the end
    d = replay_delay(pr, C, "cat", 0.95, 3, 150.0, times)
    assert d["said"] == [] and d["n_cancelled"] == 1 and d["target"] is None
    assert d["pending_end"] == {"label": "cat", "correct": True, "t_decided_ms": 600, "due_ms": 750, "k_decided": 7}
    # a pen-up pause: the say fires at its due time inside the gap (stamped at due, not at the next point)
    d = replay_delay(pr, C, "cat", 0.95, 3, 150.0, [0, 100, 200, 300, 400, 500, 600, 5000])
    assert d["target"]["t_ms"] == 750.0 and d["target"]["k_decided"] == 7


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
