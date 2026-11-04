"""Live doodle classification (Day 3): air strokes -> top-k guesses from the Day 2 CNN.

The preprocessing is EXACTLY the training path (build_dataset.py + train_cnn.py):
    prepare(strokes, "air") -> rasterize(size) -> uint8 round-trip -> float32 / 255 -> (1, 1, H, W)
The uint8 round-trip matters: training images were cached as uint8, so the live input has to be
quantized the same way or the model sees slightly different pixel values than it was trained on.
"""
from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import torch

from airdraw.models import load_cnn
from airdraw.strokes import prepare, rasterize


def preprocess(strokes, size: int) -> np.ndarray:
    """Raw strokes ([[x], [y], ([t])] camera pixels) -> (size, size) float32 in [0, 1], training-identical."""
    img = rasterize(prepare(strokes, "air"), size=size)
    return np.round(img * 255).astype(np.uint8).astype(np.float32) / 255.0


class LiveClassifier:
    def __init__(self, path, k: int = 3, threads: int | None = None, timer=None):
        if threads is not None:
            torch.set_num_threads(int(threads))
        self.model, self.class_names, self.size = load_cnn(path)
        self.class_names = list(self.class_names)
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
            x = preprocess(snap, self.size)
        with self._time("cnn"):
            with torch.inference_mode():
                logits = self.model(torch.from_numpy(x)[None, None])
                probs = torch.softmax(logits, dim=1)[0].numpy()
        self.last_probs = probs
        top = np.argsort(-probs, kind="stable")[: self.k]
        return [(self.class_names[i], float(probs[i])) for i in top]
