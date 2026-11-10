"""Tests for airdraw/ml/seq.py, DoodleGRU causality and load_model / LiveClassifier dispatch.

Run: .venv\\Scripts\\python.exe tests\\test_seq.py (or pytest).
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airdraw.ml.models import DoodleCNN, DoodleGRU, load_cnn, load_model  # noqa: E402
from airdraw.ml.seq import MAX_LEN, N_FEATURES, SEQ_CONFIG, decode, encode  # noqa: E402

DRAWING = [[[0, 10, 20, 30], [0, 5, 0, 5]],  # 4 points
           [[100], [200]],                     # single-point stroke
           [[255, 250, 240], [255, 128, 0]]]   # 3 points


def test_round_trip():
    seq = encode(DRAWING)
    assert seq.shape == (8, N_FEATURES) and seq.dtype == np.float32
    assert decode(seq) == DRAWING
    # absolute channels agree with the cumulative offsets
    assert np.allclose(np.cumsum(seq[:, :2], 0), seq[:, 3:5], atol=1e-6)


def test_random_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        d = [[rng.integers(0, 256, n).tolist(), rng.integers(0, 256, n).tolist()]
             for n in rng.integers(1, 30, rng.integers(1, 6))]
        assert decode(encode(d, max_len=None)) == d


def test_pen_lift_positions():
    seq = encode(DRAWING)
    assert np.flatnonzero(seq[:, 2]).tolist() == [0, 4, 5]  # first point of each stroke
    assert set(np.unique(seq[:, 2]).tolist()) == {0.0, 1.0}
    # pen-up move into stroke 2: offset from the last point of stroke 1
    assert np.allclose(seq[4, :2] * 255, [100 - 30, 200 - 5])


def test_prefix_property():
    """Encoding of a prefix of the strokes == prefix of the encoding (stroke-START flags)."""
    full = encode(DRAWING)
    pts = [(si, j) for si, s in enumerate(DRAWING) for j in range(len(s[0]))]
    for k in range(1, len(pts) + 1):
        pre = []
        for si, j in pts[:k]:
            if len(pre) <= si:
                pre.append([[], []])
            pre[si][0].append(DRAWING[si][0][j])
            pre[si][1].append(DRAWING[si][1][j])
        assert np.array_equal(encode(pre), full[:k])


def test_empty_and_one_point():
    assert encode([]).shape == (0, N_FEATURES)
    assert encode(None).shape == (0, N_FEATURES)
    assert encode([[[], []], [[1], []]]).shape == (0, N_FEATURES)
    assert decode(np.zeros((0, N_FEATURES))) == []
    one = encode([[[12], [34], [0]]])  # t row ignored
    assert one.shape == (1, N_FEATURES) and one[0, 2] == 1
    assert decode(one) == [[[12], [34]]]


def test_max_len():
    d = [[list(range(150)), [0] * 150]]
    assert len(encode(d)) == MAX_LEN == SEQ_CONFIG["max_len"]
    assert np.array_equal(encode(d), encode(d, max_len=None)[:MAX_LEN])  # keeps the FIRST points
    assert len(encode(d, max_len=None)) == 150


def test_causality():
    torch.manual_seed(0)
    m = DoodleGRU(30).eval()
    rng = np.random.default_rng(1)
    d = [[rng.integers(0, 256, n).tolist(), rng.integers(0, 256, n).tolist()] for n in (12, 1, 20)]
    x = torch.from_numpy(encode(d))[None]
    with torch.no_grad():
        allsteps = m.forward_all(x)[0]
        for t in (1, 2, 5, 12, 13, 20, x.shape[1]):
            pre = m(x[:, :t])
            assert torch.allclose(pre[0], allsteps[t - 1], atol=1e-5), t
        # padding after the end (packed) does not change a sequence's output
        xp = torch.cat([x, torch.randn(1, 7, N_FEATURES)], 1)
        a = m(x)
        b = m(xp, torch.tensor([x.shape[1]]))
        assert torch.allclose(a, b, atol=1e-5)
        # batch of different lengths == one at a time
        x2 = torch.from_numpy(encode(d[:1]))[None]
        batch = torch.zeros(2, x.shape[1], N_FEATURES)
        batch[0], batch[1, :x2.shape[1]] = x[0], x2[0]
        out = m(batch, torch.tensor([x.shape[1], x2.shape[1]]))
        assert torch.allclose(out[0], a[0], atol=1e-5) and torch.allclose(out[1], m(x2)[0], atol=1e-5)


def _save(model, path, extra):
    torch.save({"state_dict": model.state_dict(), "class_names": [f"c{i}" for i in range(30)],
                "arch": model.arch, **extra}, path)


def test_load_model_dispatch():
    with tempfile.TemporaryDirectory() as tmp:
        g, c = DoodleGRU(30).eval(), DoodleCNN(30).eval()
        pg, pc = Path(tmp) / "g.pt", Path(tmp) / "c.pt"
        _save(g, pg, {"seq": SEQ_CONFIG})
        _save(c, pc, {"size": 28})
        mg, names, ck = load_model(pg)
        assert isinstance(mg, DoodleGRU) and not mg.training and ck["seq"]["max_len"] == MAX_LEN
        assert names == [f"c{i}" for i in range(30)]
        for a, b in zip(mg.state_dict().values(), g.state_dict().values()):
            assert torch.equal(a, b)
        mc, _, ck = load_model(pc)
        assert isinstance(mc, DoodleCNN) and ck["size"] == 28
        m2, _, size = load_cnn(pc)  # old API unchanged
        assert isinstance(m2, DoodleCNN) and size == 28

        from airdraw.ml.classifier import LiveClassifier, load_classifier
        from airdraw.metrics import StageTimer
        timer = StageTimer()
        live = load_classifier(pg, k=3, timer=timer)
        assert live.arch == "DoodleGRU" and isinstance(live, LiveClassifier)
        raw = [[[100.0, 150.0, 200.0], [100.0, 180.0, 100.0], [0, 30, 60]], [[300.0], [50.0], [90]]]
        got = live.classify(raw)
        assert len(got) == 3 and abs(live.last_probs.sum() - 1) < 1e-5
        assert len(timer.samples["preprocess"]) == 1 and len(timer.samples["cnn"]) == 1
        from airdraw.ml.strokes import prepare  # independent offline path: prepare("air") -> encode -> softmax
        with torch.no_grad():
            want = torch.softmax(g(torch.from_numpy(encode(prepare(raw, "air")))[None]), 1)[0].numpy()
        assert np.allclose(live.last_probs, want, atol=1e-6)
        assert live.classify([]) == [] and live.last_probs is None
        assert len(live.classify([[[5.0], [5.0], [0]]])) == 3  # single point
        assert LiveClassifier(pc).arch == "DoodleCNN"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(tests)} tests done")
