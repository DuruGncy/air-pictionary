"""Plain-assert tests for scripts/eval/eval_early.py (prefixes and per-drawing metrics). Run: .venv\\Scripts\\python.exe tests\\test_early.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval.eval_early import (binom_two_sided, f_first, f_stable, first_true, k_for_fraction,  # noqa: E402
                                     k_for_time, n_points, prefix_by_points, prefix_strokes)

# 3 strokes: 4 + 3 + 3 = 10 points, with t rows (pen-up pause between strokes)
D = [[[0, 1, 2, 3], [0, 0, 0, 0], [0, 100, 200, 300]],
     [[5, 6, 7], [5, 5, 5], [1000, 1100, 1200]],
     [[9, 9, 9], [1, 2, 3], [1300, 1400, 2000]]]
FR = [i / 20 for i in range(1, 21)]


def test_counts():
    assert n_points(D) == 10
    assert [k_for_fraction(10, f) for f in (0.05, 0.1, 0.15, 0.5, 0.55, 1.0)] == [1, 1, 2, 5, 6, 10]
    assert k_for_fraction(20, 0.15) == 3          # float 0.15*20 = 3.0000000000000004 must not become 4
    assert k_for_fraction(7, 0.05) == 1           # small f keeps >= 1 point
    assert k_for_fraction(0, 0.5) == 0
    for n in range(1, 60):
        ks = [k_for_fraction(n, f) for f in FR]
        assert ks == sorted(ks) and ks[-1] == n and ks[0] >= 1


def test_prefix_cutting():
    p = prefix_strokes(D, 5)
    assert len(p) == 2 and p[0] == D[0] and p[1] == [[5], [5], [1000]]   # second stroke cut, t row kept
    assert n_points(prefix_strokes(D, 7)) == 7 and len(prefix_strokes(D, 7)) == 2
    assert prefix_strokes(D, 1) == [[[0], [0], [0]]]
    assert prefix_by_points(D, 1.0) == D                                  # f = 1 identity
    assert prefix_by_points(D, 1.0) is not D                              # a copy
    assert n_points(prefix_by_points(D, 0.01)) == 1                       # f small keeps >= 1 point
    assert prefix_strokes(D, 100) == D
    # empty strokes skipped, 2-row strokes fine
    assert prefix_strokes([[[], []], [[1, 2], [3, 4]]], 1) == [[[1], [3]]]
    for k in range(1, 11):
        assert n_points(prefix_strokes(D, k)) == k


def test_time_axis():
    assert k_for_time(D, 1.0) == 10
    assert k_for_time(D, 0.0001) == 1
    # t0 = 0, t_max = 2000: threshold = f * 2000
    assert k_for_time(D, 0.5) == 5           # t <= 1000: 4 points of stroke 1 + first of stroke 2
    assert k_for_time(D, 0.15) == 4          # t <= 300
    assert k_for_time(D, 0.6) == 7           # t <= 1200
    assert k_for_time(D, 0.65) == 8          # t <= 1300
    assert k_for_time(D, 0.99) == 9          # last point at 2000 only at f = 1


def test_metrics():
    c = [0, 0, 1, 0, 1, 1, 1]
    f = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    assert f_first(c, f) == 0.3
    assert f_stable(c, f) == 0.5
    assert f_stable([1] * 7, f) == 0.1 and f_first([1] * 7, f) == 0.1
    assert f_stable([1, 1, 1, 1, 1, 1, 0], f) is None
    assert f_first([0] * 7, f) is None and f_stable([0] * 7, f) is None
    assert f_stable([0, 0, 0, 0, 0, 0, 1], f) == 0.7
    assert first_true([False, True, True], [0.1, 0.2, 0.3]) == 0.2 and first_true([False], [1.0]) is None
    assert binom_two_sided(0, 3) == 0.25 and binom_two_sided(3, 3) == 0.25
    assert binom_two_sided(0, 0) == 1.0 and abs(binom_two_sided(1, 2) - 1.0) < 1e-12
    assert abs(binom_two_sided(0, 6) - 2 / 64) < 1e-12


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")
    print("all passed")
