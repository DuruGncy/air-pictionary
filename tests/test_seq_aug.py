"""Tests for the augmented stroke-sequence dataset (airdraw.ml.augment.AugmentedSeqBatches) and the GRU
training batch sampler (scripts/train/train_rnn.BucketBatchSampler).

Run: .venv\\Scripts\\python.exe tests\\test_seq_aug.py (or pytest).
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airdraw.ml.augment import AugmentConfig, AugmentedSeqBatches, StrokeStore  # noqa: E402
from airdraw.ml.seq import N_FEATURES, encode  # noqa: E402
from airdraw.ml.strokes import simplify_like_quickdraw  # noqa: E402

CFG = AugmentConfig.from_json(ROOT / "configs" / "augment.json")


def _drawings(n=40, seed=0):
    """QD-like normalized drawings (0..255 ints), some long enough to hit the length cap."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        strokes = []
        for _ in range(rng.integers(1, 6)):
            k = int(rng.integers(2, 40))
            t = np.linspace(0, rng.uniform(1, 6), k)
            x = 128 + 100 * np.cos(t + rng.uniform(0, 6)) * rng.uniform(0.3, 1)
            y = 128 + 100 * np.sin(1.3 * t) * rng.uniform(0.3, 1)
            strokes.append([x.tolist(), y.tolist()])
        out.append(simplify_like_quickdraw(strokes))
    return out


def _dataset(p=1.0, seed=0, max_len=100):
    d = _drawings()
    store = StrokeStore.pack(d)
    labels = np.arange(len(d)) % 7
    return AugmentedSeqBatches(store, labels, CFG, p=p, seed=seed, max_len=max_len), store, labels


def _check_valid(x, L, y, labels, idx, max_len):
    assert x.dtype == np.float32 and x.ndim == 3 and x.shape[2] == N_FEATURES
    assert L.dtype == np.int64 and len(L) == len(idx) == x.shape[0] and x.shape[1] == L.max()
    assert (L >= 1).all() and (L <= max_len).all()
    assert np.array_equal(y, labels[idx])
    for k in range(len(idx)):
        s = x[k, :L[k]]
        assert np.isfinite(s).all()
        assert s[0, 2] == 1.0                              # first point starts a stroke
        assert set(np.unique(s[:, 2]).tolist()) <= {0.0, 1.0}
        assert (s[:, 3:5] >= -1e-6).all() and (s[:, 3:5] <= 1 + 1e-6).all()   # absolute pos in 0..1
        assert np.allclose(np.cumsum(s[:, :2], 0), s[:, 3:5], atol=1e-5)      # offsets integrate to pos
        assert not x[k, L[k]:].any()                       # right padding is zero


def test_deterministic_and_valid():
    ds, _, labels = _dataset()
    idx = np.array([3, 0, 17, 25, 9, 39])
    a = ds[(2, 5, idx)]
    b = ds[(2, 5, idx)]
    _check_valid(*a[:3], labels, idx, 100)
    assert all(np.array_equal(u, v) for u, v in zip(a[:3], b[:3])) and a[3:] == b[3:]
    assert a[3] == len(idx) and a[4] == 0                  # p=1: all augmented, no failures
    # another (epoch, batch) -> different noise, same labels
    c = ds[(3, 5, idx)]
    assert not (c[0].shape == a[0].shape and np.array_equal(c[0], a[0]))
    assert np.array_equal(c[2], a[2])
    # a fresh dataset object with the same seed reproduces it (no hidden state)
    ds2, _, _ = _dataset()
    d = ds2[(2, 5, idx)]
    assert all(np.array_equal(u, v) for u, v in zip(a[:3], d[:3]))
    # different aug seed -> different
    ds3, _, _ = _dataset(seed=1)
    e = ds3[(2, 5, idx)]
    assert not (e[0].shape == a[0].shape and np.array_equal(e[0], a[0]))


def test_p0_is_clean_encoding():
    ds, store, labels = _dataset(p=0.0)
    idx = np.arange(len(labels))
    x, L, y, na, nf, nt, npts = ds[(1, 0, idx)]
    assert na == 0 and nf == 0
    for k, i in enumerate(idx):
        want = encode(store.get(int(i)), max_len=100)
        assert L[k] == len(want) and np.array_equal(x[k, :L[k]], want)


def test_length_cap():
    ds, _, labels = _dataset(max_len=12)
    idx = np.arange(len(labels))
    x, L, y, na, nf, nt, npts = ds[(1, 0, idx)]
    _check_valid(x, L, y, labels, idx, 12)
    assert L.max() == 12 and nt > 0


def test_worker_independent():
    """Same batches from 0 and 2 DataLoader workers (spawn): RNG depends only on (seed, epoch, batch)."""
    ds, _, _ = _dataset()
    items = [(1, b, np.arange(b, b + 8)) for b in range(6)]
    outs = []
    for w in (0, 2):
        dl = torch.utils.data.DataLoader(ds, sampler=items, batch_size=None, num_workers=w)
        outs.append([tuple(t.numpy() if torch.is_tensor(t) else t for t in o) for o in dl])
    for a, b in zip(*outs):
        assert all(np.array_equal(u, v) for u, v in zip(a, b))


def test_sampler_matches_clean_batches():
    from scripts.train.train_rnn import BucketBatchSampler, bucket_batches
    lens = np.random.default_rng(0).integers(1, 100, 3000)
    g1, g2 = torch.Generator().manual_seed(0), torch.Generator().manual_seed(0)
    s = BucketBatchSampler(lens, 64, g1)
    for ep in (1, 2):  # two epochs: generator consumption stays in lockstep
        s.epoch = ep
        got = list(s)
        want = bucket_batches(lens, 64, g2)
        assert len(got) == len(want) == len(s)
        assert all(e == ep and b == k and np.array_equal(i, w) for k, ((e, b, i), w) in enumerate(zip(got, want)))
    # max_batches truncates but still consumes the full permutation
    g3, g4 = torch.Generator().manual_seed(0), torch.Generator().manual_seed(0)
    s3 = BucketBatchSampler(lens, 64, g3, max_batches=5)
    assert len(list(s3)) == 5 == len(s3)
    bucket_batches(lens, 64, g4)
    assert torch.equal(g3.get_state(), g4.get_state())


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(tests)} tests done")
