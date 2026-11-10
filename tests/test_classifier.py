"""Tests for airdraw/ml/classifier.py (skipped if models/cnn_28.pt is missing).

Run: .venv\\Scripts\\python.exe tests\\test_classifier.py (or pytest).
The live path must equal an independent offline computation written out step by step here, so a
change in LiveClassifier preprocessing cannot silently diverge from training.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airdraw.ml.strokes import load_ndjson, prepare, rasterize  # noqa: E402

MODEL = ROOT / "models" / "cnn_28.pt"
AIR = sorted((ROOT / "data" / "air").glob("*.ndjson"))


def _skip(reason):
    try:
        import pytest
    except ImportError:
        print(f"SKIP: {reason}")
        return True
    pytest.skip(reason)


def _air_record():
    return load_ndjson(AIR[0], limit=1)[0] if AIR else None


def test_matches_offline_computation():
    if not MODEL.exists():
        return _skip(f"{MODEL} missing")
    rec = _air_record()
    if rec is None:
        return _skip("no data/air/*.ndjson")
    import torch
    from airdraw.ml.classifier import LiveClassifier
    from airdraw.metrics import StageTimer
    from airdraw.ml.models import load_cnn

    timer = StageTimer()
    live = LiveClassifier(MODEL, k=3, timer=timer)
    got = live.classify(rec["drawing"])

    # Independent offline path: build_dataset.py (uint8 cache) + train_cnn.py (/255) + softmax.
    model, names, size = load_cnn(MODEL)
    u8 = np.round(rasterize(prepare(rec, "air"), size=size) * 255).astype(np.uint8)
    x = torch.from_numpy(u8).float().div(255.0)[None, None]
    with torch.no_grad():
        p = torch.softmax(model(x), dim=1)[0].numpy()
    order = np.argsort(-p)[:3]
    want = [(names[i], float(p[i])) for i in order]

    assert [n for n, _ in got] == [n for n, _ in want], (got, want)
    assert np.allclose([q for _, q in got], [q for _, q in want], atol=1e-6)
    assert live.last_probs.shape == (len(names),) and abs(live.last_probs.sum() - 1) < 1e-5
    assert list(live.class_names) == list(names)
    assert len(timer.samples["preprocess"]) == 1 and len(timer.samples["cnn"]) == 1
    print(f"  {AIR[0].stem}: {got}")


def test_empty_and_degenerate():
    if not MODEL.exists():
        return _skip(f"{MODEL} missing")
    from airdraw.ml.classifier import LiveClassifier

    live = LiveClassifier(MODEL)
    assert live.classify([]) == []
    assert live.classify([[[], [], []]]) == []  # pen just went down, no points yet
    one = live.classify([[[100.0], [200.0], [0]]])  # single point -> a dot, no crash
    assert len(one) == 3 and all(0 <= q <= 1 for _, q in one)
    # live references: classify copies, later appends to the caller's lists don't matter
    s = [[100.0, 150.0, 200.0], [100.0, 180.0, 100.0], [0, 30, 60]]
    a = live.classify([s])
    s[0].append(400.0), s[1].append(400.0), s[2].append(90)
    assert a == live.classify([[s[0][:3], s[1][:3], s[2][:3]]])


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(tests)} tests done")
