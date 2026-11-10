"""Tests for the Day 6 ONNX backends (skipped if the checkpoint or the export_onnx.py outputs are missing).

Run: .venv\\Scripts\\python.exe tests\\test_onnx.py (or pytest).
fp32 ONNX must reproduce the torch logits (< 1e-4); LiveClassifier(backend="onnx") must give the torch
top-3; the int8 variants only get a loose top-1 sanity check (quantization is allowed to flip a few).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airdraw.ml.strokes import load_ndjson  # noqa: E402

MODEL = ROOT / "models" / "cnn_28_aug.pt"
AIR = sorted((ROOT / "data" / "air").glob("*.ndjson"))


def _skip(reason):
    try:
        import pytest
    except ImportError:
        print(f"SKIP: {reason}")
        return True
    pytest.skip(reason)


def _missing(backend="onnx"):
    from airdraw.ml.classifier import onnx_path

    if not MODEL.exists():
        return f"{MODEL} missing"
    p = onnx_path(MODEL, backend)
    if not p.exists():
        return f"{p} missing (run scripts/train/export_onnx.py)"
    return None


def _drawings(n=6):
    out = []
    for f in AIR:
        out += [r["drawing"] for r in load_ndjson(f)]
        if len(out) >= n:
            break
    return out[:n]


def _inputs():
    """A few random images (binary-ish and uniform) plus real preprocessed air drawings, (N, 1, 28, 28)."""
    from airdraw.ml.classifier import preprocess

    rng = np.random.default_rng(0)
    xs = [rng.random((4, 1, 28, 28), dtype=np.float32),
          (rng.random((4, 1, 28, 28)) > 0.85).astype(np.float32),
          np.zeros((1, 1, 28, 28), np.float32)]
    real = [preprocess(d, 28)[None, None] for d in _drawings()]
    return np.concatenate(xs + real).astype(np.float32)


def _torch_logits(x):
    import torch
    from airdraw.ml.models import load_model

    model, _, _ = load_model(MODEL)
    with torch.inference_mode():
        return model(torch.from_numpy(x)).numpy()


def _ort_logits(backend, x):
    from airdraw.ml.classifier import make_ort_session, onnx_path

    sess = make_ort_session(onnx_path(MODEL, backend), threads=1)
    name = sess.get_inputs()[0].name
    return np.concatenate([sess.run(None, {name: x[i:i + 1]})[0] for i in range(len(x))])  # batch 1, like live


def test_fp32_logits_match_torch():
    if (why := _missing("onnx")):
        return _skip(why)
    x = _inputs()
    ref, got = _torch_logits(x), _ort_logits("onnx", x)
    diff = float(np.abs(ref - got).max())
    assert diff < 1e-4, diff
    print(f"  fp32 max |logit diff| = {diff:.2e} over {len(x)} inputs")


def test_live_classifier_onnx_same_top3():
    if (why := _missing("onnx")):
        return _skip(why)
    if not AIR:
        return _skip("no data/air/*.ndjson")
    from airdraw.ml.classifier import LiveClassifier
    from airdraw.metrics import StageTimer

    timer = StageTimer()
    t = LiveClassifier(MODEL, k=3)
    o = LiveClassifier(MODEL, k=3, backend="onnx", threads=1, timer=timer)
    assert t.backend == "torch" and o.backend == "onnx"
    draws = _drawings()
    for d in draws:
        a, b = t.classify(d), o.classify(d)
        assert [n for n, _ in a] == [n for n, _ in b], (a, b)
        assert np.allclose([q for _, q in a], [q for _, q in b], atol=1e-5)
        assert o.last_probs.shape == (len(o.class_names),) and abs(o.last_probs.sum() - 1) < 1e-5
    assert o.classify([]) == [] and o.last_probs is None
    assert len(timer.samples["preprocess"]) == len(draws) + 1 and len(timer.samples["cnn"]) == len(draws)
    print(f"  onnx top-3 == torch top-3 on {len(draws)} air drawings")


def test_int8_top1_mostly_matches():
    from airdraw.ml.classifier import LiveClassifier

    if not AIR:
        return _skip("no data/air/*.ndjson")
    draws = _drawings(20)
    for backend in ("onnx-int8", "onnx-int8dyn"):
        if (why := _missing(backend)):
            _skip(why)
            continue
        t = LiveClassifier(MODEL, k=1)
        q = LiveClassifier(MODEL, k=1, backend=backend)
        agree = np.mean([t.classify(d)[0][0] == q.classify(d)[0][0] for d in draws])
        assert agree >= 0.8, (backend, agree)
        print(f"  {backend}: top-1 agreement with torch {agree:.0%} on {len(draws)} air drawings")


def test_errors():
    if not MODEL.exists():
        return _skip(f"{MODEL} missing")
    from airdraw.ml.classifier import LiveClassifier

    try:
        LiveClassifier(MODEL, backend="tensorrt")
        raise AssertionError("unknown backend accepted")
    except ValueError:
        pass
    gru = ROOT / "models" / "rnn_seq_aug.pt"
    if gru.exists():
        try:
            LiveClassifier(gru, backend="onnx")
            raise AssertionError("GRU accepted for onnx")
        except ValueError as e:
            assert "CNN" in str(e)
    # missing export -> clear FileNotFoundError mentioning export_onnx.py (copy the .pt under a new stem)
    import shutil
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "noexport.pt"
        shutil.copy(MODEL, tmp)
        try:
            LiveClassifier(tmp, backend="onnx")
            raise AssertionError("missing onnx accepted")
        except FileNotFoundError as e:
            assert "export_onnx.py" in str(e)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(tests)} tests done")
