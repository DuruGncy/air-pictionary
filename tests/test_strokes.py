"""Plain-assert tests for airdraw/ml/strokes.py. Run: .venv\\Scripts\\python.exe tests\\test_strokes.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airdraw.ml.strokes import (normalize, prepare, rasterize, rdp, simplify_like_quickdraw,  # noqa: E402
                                truncate)

rng = np.random.default_rng(0)


def _all_points(strokes):
    xs = np.concatenate([s[0] for s in strokes])
    ys = np.concatenate([s[1] for s in strokes])
    return xs, ys


def _npoints(strokes):
    return sum(len(s[0]) for s in strokes)


def _air_shape(cx=320, cy=300, r=110, noise=1.0, with_t=True):
    """A house-like air drawing in camera pixels (~200-450): square body + roof + circle, with jitter."""
    def seg(p0, p1, n):
        t = np.linspace(0, 1, n)[:, None]
        return np.asarray(p0) * (1 - t) + np.asarray(p1) * t

    body = np.vstack([seg((cx - r, cy), (cx + r, cy), 60), seg((cx + r, cy), (cx + r, cy + r), 40),
                      seg((cx + r, cy + r), (cx - r, cy + r), 60), seg((cx - r, cy + r), (cx - r, cy), 40)])
    roof = np.vstack([seg((cx - r, cy), (cx, cy - r * 0.9), 50), seg((cx, cy - r * 0.9), (cx + r, cy), 50)])
    ang = np.linspace(0, 2 * np.pi, 80)
    sun = np.stack([cx + r * 0.3 * np.cos(ang), cy + r * 0.5 + r * 0.3 * np.sin(ang)], axis=1)
    strokes, t0 = [], 0
    for pts in (body, roof, sun):
        pts = pts + rng.normal(0, noise, pts.shape)
        ts = t0 + np.arange(len(pts)) * 33
        t0 = ts[-1] + 300
        s = [np.round(pts[:, 0], 1).tolist(), np.round(pts[:, 1], 1).tolist()]
        if with_t:
            s.append(ts.astype(int).tolist())
        strokes.append(s)
    return strokes


def test_simplify_range_and_max():
    s = simplify_like_quickdraw(_air_shape())
    xs, ys = _all_points(s)
    assert xs.min() == 0 and ys.min() == 0, (xs.min(), ys.min())
    assert max(xs.max(), ys.max()) == 255
    assert xs.max() <= 255 and ys.max() <= 255
    assert all(isinstance(v, int) for st in s for row in st for v in row)
    assert all(len(st) == 2 for st in s)  # t row dropped


def test_noisy_line_collapses():
    n = 400
    x = np.linspace(200, 450, n)
    y = 240 + rng.normal(0, 0.4, n)
    t = np.arange(n) * 33
    s = simplify_like_quickdraw([[x.tolist(), y.tolist(), t.tolist()]])
    assert len(s) == 1
    assert len(s[0][0]) <= 6, len(s[0][0])


def test_aspect_ratio_preserved():
    # 200 x 100 rectangle -> 255 x ~128
    xs = [100, 300, 300, 100, 100]
    ys = [50, 50, 150, 150, 50]
    s = simplify_like_quickdraw([[xs, ys]])
    ax, ay = _all_points(s)
    assert ax.max() == 255
    assert abs(ay.max() - 127.5) <= 1, ay.max()


def test_edge_cases():
    assert simplify_like_quickdraw([]) == []
    assert simplify_like_quickdraw([[[], [], []]]) == []
    # zero-size drawing
    s = simplify_like_quickdraw([[[5, 5], [7, 7]]])
    assert s == [[[0], [0]]], s
    # single-point stroke next to a real one
    s = simplify_like_quickdraw([[[0, 100], [0, 0]], [[50], [50]], [[], []]])
    assert len(s) == 2 and len(s[1][0]) == 1
    # rasterize single-point / empty
    assert rasterize([[[10], [10]]]).max() > 0
    assert rasterize([]).max() == 0
    # normalize drops empty strokes and t rows, casts to int
    n = normalize([[[1.0, 2.0], [3.0, 4.0], [0, 5]], [[], []]])
    assert n == [[[1, 2], [3, 4]]], n
    # rdp keeps endpoints
    p = np.array([[0, 0], [1, 0.1], [2, 0], [3, 0]], dtype=float)
    r = rdp(p, 1.0)
    assert len(r) == 2 and (r[0] == p[0]).all() and (r[-1] == p[-1]).all()


def test_truncate():
    s = simplify_like_quickdraw(_air_shape())
    assert truncate(s, 1.0) == s
    half = truncate(s, 0.5)
    assert abs(_npoints(half) - _npoints(s) / 2) <= 1, (_npoints(half), _npoints(s))
    # prefix property
    flat = [(x, y) for st in s for x, y in zip(st[0], st[1])]
    flat_h = [(x, y) for st in half for x, y in zip(st[0], st[1])]
    assert flat[:len(flat_h)] == flat_h
    assert _npoints(truncate(s, 1e-6)) == 1
    try:
        truncate(s, 0)
        raise AssertionError("frac=0 should raise")
    except ValueError:
        pass


def test_rasterize_shape_range_centered():
    for size in (28, 64):
        # top-left aligned, short drawing: centering must move it to the middle
        img = rasterize([[[0, 255], [0, 0]], [[0, 255], [60, 60]]], size=size)
        assert img.shape == (size, size) and img.dtype == np.float32
        assert img.min() >= 0 and img.max() <= 1 and img.max() > 0.5
        ys, xs = np.indices(img.shape)
        cy, cx = (img * ys).sum() / img.sum(), (img * xs).sum() / img.sum()
        mid = (size - 1) / 2
        assert abs(cy - mid) < size * 0.05 and abs(cx - mid) < size * 0.05, (cx, cy, mid)
    # stroke width at 28 should look like QD bitmaps (~1-2 px)
    img = rasterize([[[0, 255], [128, 128]]], size=28)
    col = img[:, 14]
    assert 1.0 <= col.sum() <= 2.5, col.sum()


def test_air_vs_presimplified_raster_match():
    raw = _air_shape(noise=0.8)
    # "pre-simplified" version of the same shape: scaled by hand to 0..255 with no resample/RDP
    pts = np.concatenate([np.stack(s[:2], axis=1) for s in raw])
    mn = pts.min(axis=0)
    sc = 255 / (pts.max(axis=0) - mn).max()
    pre = [[np.round((np.asarray(s[0]) - mn[0]) * sc).astype(int).tolist(),
            np.round((np.asarray(s[1]) - mn[1]) * sc).astype(int).tolist()] for s in raw]
    a = rasterize(prepare({"drawing": raw}, "air")) > 0.3
    b = rasterize(prepare({"drawing": pre}, "quickdraw")) > 0.3
    iou = (a & b).sum() / (a | b).sum()
    assert iou > 0.8, iou
    return iou


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        r = fn()
        print(f"PASS {fn.__name__}" + (f" (IoU={r:.3f})" if r is not None else ""))
    print(f"{len(tests)} tests passed")
