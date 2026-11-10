"""Plain-assert tests for the offline filters in airdraw/tracking/filters.py.

Run: .venv\\Scripts\\python.exe tests\\test_filters.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airdraw.tracking.filters import OneEuroFilter, gaussian_smooth, smooth_strokes  # noqa: E402

rng = np.random.default_rng(0)

CONFIGS = [
    ("none", {}),
    ("one_euro", {"min_cutoff": 1.0, "beta": 0.05}),
    ("one_euro", {"min_cutoff": 0.3, "beta": 0.0}),
    ("moving_average", {"window": 3}),
    ("moving_average", {"window": 5}),
    ("gaussian", {"sigma_ms": 64}),
    ("gaussian", {"sigma_ms": 150}),
]


def _noisy_drawing():
    strokes, t0 = [], 0.0
    for n in (1, 2, 5, 40, 120):
        xs = 300 + np.cumsum(rng.normal(3, 2, n))
        ys = 200 + np.cumsum(rng.normal(0, 2, n))
        dt = rng.choice([64.0, 64.0, 64.0, 96.0, 128.0], n)  # uneven frame times, like dropped frames
        ts = t0 + np.concatenate([[0.0], np.cumsum(dt[1:])])
        t0 = ts[-1] + 500
        strokes.append([np.round(xs, 1).tolist(), np.round(ys, 1).tolist(), ts.tolist()])
    return strokes


def test_shape_and_t_preserved():
    d = _noisy_drawing()
    for m, p in CONFIGS:
        out = smooth_strokes(d, m, **p)
        assert len(out) == len(d), (m, p)
        for a, b in zip(d, out):
            assert len(b) == 3
            assert len(b[0]) == len(a[0]) and len(b[1]) == len(a[1]), (m, p)
            assert b[2] == a[2], f"t changed for {m} {p}"
            assert np.all(np.isfinite(b[0])) and np.all(np.isfinite(b[1]))


def test_input_not_mutated():
    d = _noisy_drawing()
    snap = [[list(r) for r in s] for s in d]
    for m, p in CONFIGS:
        smooth_strokes(d, m, **p)
    assert d == snap


def test_none_is_identity():
    d = _noisy_drawing()
    assert smooth_strokes(d, "none") == d


def test_moving_average_straight_line_stays_straight():
    n = 50
    xs = np.linspace(100, 400, n)
    ys = 0.5 * xs + 20
    ts = np.arange(n) * 64.0
    for w in (3, 5, 7):
        out = smooth_strokes([[xs.tolist(), ys.tolist(), ts.tolist()]], "moving_average", window=w)[0]
        ox, oy = np.array(out[0]), np.array(out[1])
        assert np.allclose(oy, 0.5 * ox + 20, atol=1e-9), w
        assert np.allclose(ox, xs, atol=1e-9), w  # evenly spaced line: centred average is exact
        assert ox[0] == xs[0] and ox[-1] == xs[-1]  # ends fixed, stroke not shortened


def test_gaussian_straight_line_and_ends():
    n = 40
    xs = np.linspace(0, 200, n)
    ys = np.full(n, 50.0)
    ts = np.arange(n) * 64.0
    out = smooth_strokes([[xs.tolist(), ys.tolist(), ts.tolist()]], "gaussian", sigma_ms=128)[0]
    assert np.allclose(out[1], 50.0)
    assert np.allclose(out[0], xs, atol=1e-9)
    assert out[0][0] == 0 and out[0][-1] == 200


def test_one_euro_constant_is_constant():
    n = 30
    ts = (np.arange(n) * 64.0).tolist()
    out = smooth_strokes([[[123.4] * n, [56.7] * n, ts]], "one_euro", min_cutoff=1.0, beta=0.05)[0]
    assert np.allclose(out[0], 123.4) and np.allclose(out[1], 56.7)


def test_one_euro_matches_live_filter_and_resets_per_stroke():
    d = _noisy_drawing()
    out = smooth_strokes(d, "one_euro", min_cutoff=1.0, beta=0.05)
    for a, b in zip(d, out):
        fx = OneEuroFilter(min_cutoff=1.0, beta=0.05)  # fresh filter per stroke
        ref = [fx(x, t) for x, t in zip(a[0], a[2])]
        assert np.allclose(ref, b[0])
        assert b[0][0] == a[0][0]  # first point of every stroke passes through (reset)


def test_smoothing_reduces_jitter():
    n = 200
    ts = np.arange(n) * 64.0
    xs = np.linspace(0, 400, n) + rng.normal(0, 3, n)
    ys = np.full(n, 100.0) + rng.normal(0, 3, n)
    for m, p in CONFIGS[1:]:
        out = smooth_strokes([[xs.tolist(), ys.tolist(), ts.tolist()]], m, **p)[0]
        assert np.std(np.array(out[1]) - 100) < np.std(ys - 100), (m, p)


def test_gaussian_uses_real_positions():
    # A point after a long gap must get little weight from the far side.
    v = np.array([[0.0], [0.0], [0.0], [10.0], [10.0], [10.0]])
    pos = np.array([0, 64, 128, 2000, 2064, 2128], float)
    out = gaussian_smooth(v, pos, sigma=64)
    assert abs(out[2, 0]) < 1e-6 and abs(out[3, 0] - 10) < 1e-6


def test_two_row_strokes_and_errors():
    d = [[[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]]]
    assert len(smooth_strokes(d, "moving_average", window=3)[0]) == 2
    for m in ("one_euro", "gaussian"):
        try:
            smooth_strokes(d, m)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{m} without t should raise")
    try:
        smooth_strokes(d, "kalman")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown method should raise")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"all {len(tests)} tests passed")
