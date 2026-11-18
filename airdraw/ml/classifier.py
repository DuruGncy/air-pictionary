"""Live doodle classification (Day 3): air strokes -> top-k guesses from the Day 2 CNN.

The preprocessing is EXACTLY the training path (build_dataset.py + train_cnn.py):
    prepare(strokes, "air") -> rasterize(size) -> uint8 round-trip -> float32 / 255 -> (1, 1, H, W)
The uint8 round-trip matters: training images were cached as uint8, so the live input has to be
quantized the same way or the model sees slightly different pixel values than it was trained on.

Day 5: model-agnostic. The checkpoint's arch decides the path (`self.arch` = "DoodleCNN" | "DoodleGRU"):
    GRU: prepare(strokes, "air") -> airdraw.ml.seq.encode(max_len from the checkpoint) -> (1, T, 5)
Stage names stay "preprocess" and "cnn" (the forward pass, whatever the model) for the dashboard.

Day 6: `backend` = "torch" (default) | "onnx" | "onnx-int8" | "onnx-int8dyn" runs the CNN forward pass in
onnxruntime from files written by export_onnx.py next to the checkpoint (models/X.pt -> models/X.onnx,
X.int8.onnx, X.int8dyn.onnx). The .pt is still loaded for class names / size / arch. GRU: torch only.
`reference_preprocess=True` runs the pre-optimization prepare/rasterize (airdraw.ml.strokes reference=True)
for the before/after latency comparison; the default path never passes the kwarg.
"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from airdraw.ml.models import load_model
from airdraw.ml.seq import encode
from airdraw.ml.strokes import prepare, rasterize


BACKENDS = ("torch", "onnx", "onnx-int8", "onnx-int8dyn")
ONNX_SUFFIX = {"onnx": ".onnx", "onnx-int8": ".int8.onnx", "onnx-int8dyn": ".int8dyn.onnx"}


def onnx_path(pt_path, backend: str) -> Path:
    """models/cnn_28_aug.pt -> models/cnn_28_aug.onnx | .int8.onnx | .int8dyn.onnx (per backend)."""
    p = Path(pt_path)
    return p.with_name(p.stem + ONNX_SUFFIX[backend])


def _prepare(strokes, reference: bool):
    # Only pass the kwarg when asked, so the default path works with any version of airdraw.ml.strokes.
    return prepare(strokes, "air", reference=True) if reference else prepare(strokes, "air")


def preprocess(strokes, size: int, reference: bool = False) -> np.ndarray:
    """Raw strokes ([[x], [y], ([t])] camera pixels) -> (size, size) float32 in [0, 1], training-identical.
    reference=True: the pre-optimization prepare + rasterize (same output, for before/after timing)."""
    pts = _prepare(strokes, reference)
    img = rasterize(pts, size=size, reference=True) if reference else rasterize(pts, size=size)
    return np.round(img * 255).astype(np.uint8).astype(np.float32) / 255.0


def preprocess_seq(strokes, max_len: int | None, reference: bool = False) -> np.ndarray:
    """Raw strokes -> (T, 5) float32 sequence, training-identical for the GRU (train_rnn.py encodes
    prepare(record, "quickdraw") with the same `encode`)."""
    return encode(_prepare(strokes, reference), max_len=max_len)


def make_ort_session(path, threads: int | None = None):
    """onnxruntime CPU session: intra-op = threads (0 = ORT default), inter-op 1, sequential, all graph opts."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = int(threads) if threads is not None else 0
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


class LiveClassifier:
    def __init__(self, path, k: int = 3, threads: int | None = None, timer=None, backend: str = "torch",
                 reference_preprocess: bool = False):
        if backend not in BACKENDS:
            raise ValueError(f"unknown backend {backend!r}; choose one of {BACKENDS}")
        if threads is not None:
            torch.set_num_threads(int(threads))
        self.model, self.class_names, ckpt = load_model(path)
        self.arch = ckpt["arch"]["name"]
        self.backend = backend
        self.reference_preprocess = bool(reference_preprocess)
        self.session = None
        if backend != "torch":
            if self.arch != "DoodleCNN":
                raise ValueError(f"backend {backend!r} only supports the CNN; {path} is a {self.arch} "
                                 f"(use backend='torch')")
            op = onnx_path(path, backend)
            if not op.exists():
                raise FileNotFoundError(f"{op} not found: run `.venv\\Scripts\\python.exe scripts/train/export_onnx.py "
                                        f"--model {path}` first")
            self.onnx_path = op
            self.session = make_ort_session(op, threads)
            self._in_name = self.session.get_inputs()[0].name
        self.size = ckpt.get("size")  # CNN only
        self.seq_config = ckpt.get("seq")  # GRU only
        self.max_len = self.seq_config["max_len"] if self.seq_config else None
        self.k = min(k, len(self.class_names))
        self.timer = timer
        self.last_probs: np.ndarray | None = None  # softmax over all classes from the last classify()

    def _time(self, stage):
        if self.timer is None:
            return nullcontext()
        return self.timer.time(stage)

    def classify(self, strokes) -> list[tuple[str, float]]:
        """Top-k (name, prob), best first; [] if there are no points.

        `strokes` may be live references (Drawing.all_strokes()); they are copied first, so the
        caller can keep appending points. A 1-point stroke rasterizes as a dot.
        """
        with self._time("preprocess"):
            # Defensive copy (shallow per row is enough: rows are lists of numbers). Rows are cut to
            # a common length in case a row is mid-append on another thread.
            snap = []
            for s in strokes or []:
                if s is None or len(s) < 2:
                    continue
                n = min(len(s[0]), len(s[1]))
                if n:
                    snap.append([list(s[0][:n]), list(s[1][:n])])
            if not snap:
                self.last_probs = None
                return []
            ref = self.reference_preprocess
            if self.arch == "DoodleGRU":
                x = torch.from_numpy(preprocess_seq(snap, self.max_len, reference=ref))[None]  # (1, T, 5)
            else:
                x = preprocess(snap, self.size, reference=ref)[None, None]  # (1, 1, H, W) numpy
                if self.session is None:
                    x = torch.from_numpy(x)
        with self._time("cnn"):  # forward pass of whichever model (name kept for the dashboard)
            if self.session is not None:
                logits = self.session.run(None, {self._in_name: x})[0][0].astype(np.float64)
                e = np.exp(logits - logits.max())
                probs = (e / e.sum()).astype(np.float32)
            else:
                with torch.inference_mode():
                    logits = self.model(x)
                    probs = torch.softmax(logits, dim=1)[0].numpy()
        self.last_probs = probs
        top = np.argsort(-probs, kind="stable")[: self.k]
        return [(self.class_names[i], float(probs[i])) for i in top]


def load_classifier(path, **kw) -> LiveClassifier:
    """Any checkpoint (CNN or GRU) -> LiveClassifier. kw: k, threads, timer, backend
    ("torch" | "onnx" | "onnx-int8" | "onnx-int8dyn"; ONNX = CNN only), reference_preprocess.

    Use `.classify(raw_strokes) -> [(name, prob)]`, `.last_probs`, `.class_names`, `.arch`.
    """
    return LiveClassifier(path, **kw)
