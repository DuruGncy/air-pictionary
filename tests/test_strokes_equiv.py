"""Bit-identity of the Day 6 fast stroke pipeline vs the reference implementation.

prepare()/rasterize()/rdp()/simplify_like_quickdraw() must give EXACTLY the old output (training data and the
frozen air test set go through them). Checks every 5 % raw-point prefix of every air drawing (data/air +
data/air_rounds), ~2000 Quick, Draw! drawings (both "quickdraw" and the re-simplifying "air" path, plus
prefixes), random synthetic drawings and edge cases.
Run: .venv\\Scripts\\python.exe tests\\test_strokes_equiv.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airdraw.ml.strokes import (_rdp_reference, load_ndjson, prepare, rasterize, rdp,  # noqa: E402
                                simplify_like_quickdraw)
from airdraw.ml.prefix import k_for_fraction, n_points, prefix_strokes  # noqa: E402

QD_PER_CLASS = 67  # x 30 classes ~ 2000 drawings
COUNTS = {}


def _same(strokes, source="air", sizes=(28,), eps=None):
    """Assert new == reference for prepare (or simplify with `eps`) and rasterize of its output."""
    if eps is None:
        a, b = prepare(strokes, source), prepare(strokes, source, reference=True)
    else:
        a = simplify_like_quickdraw(strokes, eps)
        b = simplify_like_quickdraw(strokes, eps, reference=True)
    assert a == b, (a, b)
    assert all(type(v) is int for s in a for row in s for v in row)
    for size in sizes:
        ra, rb = rasterize(a, size=size), rasterize(b, size=size, reference=True)
        assert ra.dtype == rb.dtype and ra.shape == rb.shape and np.array_equal(ra, rb), size
    return a


def _prefixes(drawing):
    n = n_points(drawing)
    return [prefix_strokes(drawing, k_for_fraction(n, s / 20)) for s in range(1, 21)]


def test_air_prefixes():
    n_draw = n_pre = 0
    for folder in ("air", "air_rounds"):
        d = ROOT / "data" / folder
        if not d.exists():
            print(f"  (skip: {d} missing)")
            continue
        for f in sorted(d.glob("*.ndjson")):
            for rec in load_ndjson(f):
                n_draw += 1
                for pre in _prefixes(rec["drawing"]):
                    _same(pre, "air")
                    n_pre += 1
                _same(rec, "air", sizes=(28, 64))  # dict input + another size on the full drawing
    COUNTS["air"] = (n_draw, n_pre)
    return f"{n_draw} drawings, {n_pre} prefixes"


def test_quickdraw_sample():
    qd = ROOT / "data" / "quickdraw"
    files = sorted(qd.glob("*.ndjson")) if qd.exists() else []
    if not files:
        print(f"  (skip: no ndjson in {qd})")
        return "skipped"
    n_draw = n_pre = 0
    for f in files:
        for rec in load_ndjson(f, limit=QD_PER_CLASS):
            d = rec["drawing"]
            _same(d, "quickdraw")  # training path (normalize, unchanged) + fast rasterizer
            _same(d, "air")  # eval_early's QD reference path re-simplifies through the air pipeline
            n_draw += 1
            for pre in _prefixes(d)[::4]:  # 5 prefixes per drawing (5 %, 25 %, ... 85 %)
                _same(pre, "air")
                n_pre += 1
    COUNTS["qd"] = (n_draw, n_pre)
    return f"{n_draw} drawings (quickdraw + air path), {n_pre} prefixes"


def test_random_drawings():
    """Synthetic air-like drawings: float noise, numpy-array rows, t rows, multiple strokes, odd epsilons."""
    rng = np.random.default_rng(0)
    n = 0
    for _ in range(1500):
        strokes = []
        for _ in range(int(rng.integers(1, 6))):
            m = int(rng.integers(1, 120))
            walk = np.cumsum(rng.normal(0, rng.choice([0.5, 3, 15]), (m, 2)), axis=0) + rng.uniform(0, 600, 2)
            if rng.random() < 0.3:
                walk = np.round(walk)  # integer grid -> many exact ties in RDP distances
            if rng.random() < 0.2 and m > 3:
                walk[-1] = walk[0]  # closed loop: zero-length chord branch in RDP
            t = np.arange(m) * 33.0
            row = [walk[:, 0], walk[:, 1], t] if rng.random() < 0.5 else [walk[:, 0].tolist(), walk[:, 1].tolist()]
            strokes.append(row)
        _same(strokes, "air", sizes=(28, 32, 64))
        for eps in (0.0, 0.5, 5.0):
            _same(strokes, eps=eps)
        n += 1
    return f"{n} drawings"


def test_rdp_direct():
    rng = np.random.default_rng(1)
    for _ in range(3000):
        m = int(rng.integers(0, 300))
        pts = rng.normal(0, rng.choice([0.3, 2, 20]), (m, 2)).cumsum(axis=0)
        if rng.random() < 0.4:
            pts = np.round(pts)
        if rng.random() < 0.2 and m > 2:
            pts[-1] = pts[0]
        for eps in (0.0, 1.0, 2.0, 4.0):
            assert np.array_equal(rdp(pts, eps), _rdp_reference(pts, eps))
    # collinear, all-identical and symmetric (tie) cases
    line = np.stack([np.arange(50.0), np.zeros(50)], 1)
    same = np.ones((20, 2))
    tie = np.array([[0, 0], [1, 5], [2, 0], [3, 5], [4, 0]], float)
    for pts in (line, same, tie):
        for eps in (0.0, 1.0, 2.0):
            assert np.array_equal(rdp(pts, eps), _rdp_reference(pts, eps))


def test_edge_cases():
    nan, inf = float("nan"), float("inf")
    cases = [
        [],
        [[[], []]],
        [[[], [], []]],
        [[[10.5], [20.25], [0]]],  # single point
        [[[10, 30], [20, 20]]],  # 2-point stroke
        [[[5, 5, 5, 5], [7, 7, 7, 7]]],  # duplicate points only
        [[[1, 1], [1, 1]], [[1], [1]]],  # zero-extent drawing, several strokes
        [[[0, 1, 1, 2], [0, 0, 0, 0]], [[], []], [[3, 3], [3, 3]]],  # empty stroke in the middle
        [[[0, 100, 100, 0], [0, 0, 100, 0]]],  # closed loop
        [[[0, 100, 200], [0, 50]]],  # ragged rows (len x != len y)
        [[[0, nan, 100, 200], [0, 10, inf, 50]], [[nan], [nan]], [[5, 6], [5, 9]]],  # non-finite points
        [None, [[1, 2]], [[3, 4, 5], [6, 7, 8]]],  # None / 1-row strokes are skipped
        [[[0, 255], [0, 0]], [[0, 255], [60, 60]]],
        [[np.array([1.0, 2.0, 3.0]), np.array([4.0, 4.0, 9.0])]],
    ]
    for c in cases:
        _same(c, "air", sizes=(28, 32, 64))
        _same(c, "quickdraw", sizes=(28,))
    assert prepare([], "air") == [] and np.array_equal(rasterize([]), rasterize([], reference=True))
    return f"{len(cases)} cases"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        r = fn()
        print(f"PASS {fn.__name__}" + (f" ({r})" if r else ""))
    print(f"{len(tests)} tests passed")
