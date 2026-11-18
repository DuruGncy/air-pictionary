"""Plain-assert tests for airdraw/ml/augment.py. Run: .venv\\Scripts\\python.exe tests\\test_augment.py"""
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airdraw.ml.augment import (AugmentConfig, AugmentedBatches, StrokeStore, augment, augment_raster,  # noqa: E402
                                augment_raw)
from airdraw.ml.strokes import normalize, rasterize, simplify_like_quickdraw  # noqa: E402


def _qd_like(seed=0):
    """A few QD-style simplified drawings (0..255 ints): house, circle+dot, single dot, zigzag."""
    r = np.random.default_rng(seed)
    ang = np.linspace(0, 2 * np.pi, 20)
    circle = [np.round(128 + 100 * np.cos(ang)).astype(int).tolist(), np.round(128 + 100 * np.sin(ang)).astype(int).tolist()]
    house = [[[0, 255, 255, 0, 0], [100, 100, 255, 255, 100]], [[0, 128, 255], [100, 0, 100]]]
    zig = [[list(range(0, 256, 32)), [0 if i % 2 else 60 for i in range(8)]]]
    raw = [house, [circle, [[128], [128]]], [[[5], [5]]], zig,
           [[r.integers(0, 256, 6).tolist(), r.integers(0, 256, 6).tolist()] for _ in range(4)]]
    # bring them into the QD simplified convention (aligned top-left, longest side 255), like real data
    return [simplify_like_quickdraw(d) for d in raw]


def _valid(strokes):
    assert isinstance(strokes, list) and len(strokes) >= 1
    for s in strokes:
        assert len(s) == 2 and len(s[0]) == len(s[1]) >= 1
        a = np.asarray(s, dtype=float)
        assert np.all(np.isfinite(a)) and a.min() >= 0 and a.max() <= 255, a


def _iou(a, b, t=0.2):
    a, b = a > t, b > t
    return (a & b).sum() / max((a | b).sum(), 1)


def test_valid_output_and_nonempty_raster():
    cfg = AugmentConfig()
    strong = AugmentConfig(p_affine=1, p_drop=1, p_connect=1, p_hook=1, p_trim=1, p_wobble=1, p_jitter=1,
                           jitter_sigma=(4, 6), wobble_amp=(8, 10), rotate_deg=30)
    rng = np.random.default_rng(1)
    for d in _qd_like():
        for c in (cfg, strong):
            for _ in range(30):
                out = augment(d, c, rng)
                _valid(out)
                img = rasterize(out)
                assert img.shape == (28, 28) and img.max() > 0.5, "augmented raster is empty"
                raw = augment_raw(d, c, rng)
                assert all(np.all(np.isfinite(p)) and len(p) >= 1 for p in raw)
                assert all(np.abs(p).max() < 1000 for p in raw), "raw augmented coords out of a sane range"


def test_deterministic():
    cfg = AugmentConfig()
    for d in _qd_like():
        a = augment(d, cfg, np.random.default_rng(42))
        b = augment(d, cfg, np.random.default_rng(42))
        c = augment(d, cfg, np.random.default_rng(43))
        assert a == b
    assert a != c or len(a[0][0]) == 1  # different seed differs (except trivially)


def test_identity_config():
    """Zero-magnitude config == simplify_like_quickdraw(strokes); and on QD data ~ the original raster."""
    idc = AugmentConfig.identity()
    rng = np.random.default_rng(0)
    for d in _qd_like():
        assert augment(d, idc, rng) == simplify_like_quickdraw(d)
        iou = _iou(rasterize(augment(d, idc, rng)), rasterize(normalize(d)))
        assert iou > 0.9, iou
    # on REAL Quick, Draw! drawings (if the local stroke cache exists): re-simplifying is ~lossless
    sc = Path(__file__).resolve().parents[1] / "data" / "quickdraw" / "strokes_train_cache_28.npz"
    if sc.exists():
        store, _ = StrokeStore.load(sc)
        ious = [_iou(rasterize(augment(store.get(int(i)), idc, rng)), rasterize(store.get(int(i))))
                for i in np.random.default_rng(0).choice(len(store), 300, replace=False)]
        print(f"     real QD identity: median IoU {np.median(ious):.3f}, min {np.min(ious):.3f}")
        assert np.median(ious) > 0.95, np.median(ious)
    # zero magnitudes with probabilities ON is also the identity
    zero = AugmentConfig(p_affine=1, rotate_deg=0, scale_range=(1, 1), shear=0, p_drop=0, p_connect=1,
                         connect_frac=(0, 0), p_hook=1, hook_len=(0, 0), p_trim=1, trim_len=(0, 0),
                         frame_spacing=(0, 0), p_wobble=1, wobble_amp=(0, 0), p_jitter=1, jitter_sigma=(0, 0))
    for d in _qd_like():
        a, b = augment(d, zero, rng), simplify_like_quickdraw(d)
        assert np.allclose(np.concatenate([np.asarray(s, float).T for s in a]),
                           np.concatenate([np.asarray(s, float).T for s in b]), atol=1), (a, b)


def test_config_roundtrip():
    cfg = AugmentConfig(jitter_sigma=(1.0, 3.0), p_hook=0.4)
    assert AugmentConfig.from_dict(cfg.to_dict()) == cfg
    try:
        AugmentConfig.from_dict({"nope": 1})
        raise AssertionError("unknown key accepted")
    except KeyError:
        pass


def test_store_and_dataset():
    draws = [normalize(d) for d in _qd_like()]
    store = StrokeStore.pack(draws)
    assert len(store) == len(draws)
    for i, d in enumerate(draws):
        got = [[s[0].tolist(), s[1].tolist()] for s in store.get(i)]
        assert got == d
    imgs = np.stack([np.round(rasterize(d) * 255).astype(np.uint8) for d in draws])
    ds = AugmentedBatches(imgs, np.arange(len(draws)), store, AugmentConfig(), p=1.0, seed=0)
    ds = pickle.loads(pickle.dumps(ds))  # must survive Windows spawn
    x1, y1, na, nf = ds[(1, 0, np.array([0, 2, 4]))]
    x2, *_ = ds[(1, 0, np.array([0, 2, 4]))]
    assert x1.shape == (3, 1, 28, 28) and x1.dtype == np.uint8 and na == 3 and nf == 0
    assert np.array_equal(x1, x2) and list(y1) == [0, 2, 4]
    x0, _, na0, _ = AugmentedBatches(imgs, np.arange(len(draws)), store, AugmentConfig(), p=0.0)[(1, 0, np.arange(5))]
    assert na0 == 0 and np.array_equal(x0[:, 0], imgs)
    assert np.array_equal(augment_raster(draws[0], AugmentConfig.identity(), np.random.default_rng(0)),
                          np.round(rasterize(simplify_like_quickdraw(draws[0])) * 255).astype(np.uint8))


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} tests passed")
