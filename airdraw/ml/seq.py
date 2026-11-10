"""Day 5: stroke-sequence encoding for the causal GRU (the image CNN's counterpart).

Input is the SAME representation the CNN rasterizes: `airdraw.ml.strokes.prepare(record, source)`,
i.e. a list of strokes `[xs, ys]` with int coordinates 0..255 (top-left aligned, longest side 255,
RDP-simplified). Nothing new is computed from the raw data, so a CNN-vs-GRU difference is a model
difference, not a preprocessing difference.

Encoding: one row per point, 5 float32 channels (a "stroke-3" variant plus absolute position):
    [dx/255, dy/255, new_stroke, x/255, y/255]
  * dx, dy: offset from the previous point (from (0, 0) for the very first point).
  * new_stroke = 1 on the FIRST point of every stroke (incl. the first one), else 0: "the move into
    this point was made with the pen up". Flagging stroke STARTS (not stroke ends as in the classic
    Sketch-RNN stroke-3) has one important property for a causal model: the encoding of a prefix of
    the strokes is exactly a prefix of the encoding. A stroke-end flag would change the last point
    of a partial stroke once more points arrive. (A re-`prepare`d live prefix is still re-scaled to
    255, so "prefix" here is about the encoding, not about the normalization.)
  * x, y: absolute position. Redundant with the cumulative sum of dx/dy, but a small GRU does not
    have to learn to integrate it.

Length cap: `MAX_LEN` = 100 points covers 99.0% of the Quick, Draw! train drawings (median 35,
p95 69, p99 98, max 485 points; Day 5 measurement on strokes_train_cache_28.npz). Longer drawings
are TRUNCATED to their first MAX_LEN points (the start of the drawing is kept, consistent with
"prefix" semantics; the model then classifies the first 100 points). The same cap is applied in
training and in live inference so both see the same input distribution.
"""
from __future__ import annotations

import numpy as np

MAX_LEN = 100
N_FEATURES = 5
SCALE = 255.0
SEQ_CONFIG = {"encoding": "dx,dy,new_stroke,x,y (/255; new_stroke=1 on first point of each stroke)",
              "max_len": MAX_LEN, "n_features": N_FEATURES, "scale": SCALE, "truncate": "keep first max_len points"}


def encode(strokes, max_len: int | None = MAX_LEN) -> np.ndarray:
    """Normalized strokes (0..255) -> (T, 5) float32, T <= max_len. Empty drawing -> (0, 5).

    Strokes may have extra rows (t is ignored); empty strokes are skipped. `max_len=None` disables
    the cap (used by tests and analysis only).
    """
    pts, flags = [], []
    for s in strokes or []:
        if s is None or len(s) < 2:
            continue
        n = min(len(s[0]), len(s[1]))
        if n == 0:
            continue
        p = np.stack([np.asarray(s[0][:n], np.float64), np.asarray(s[1][:n], np.float64)], axis=1)
        f = np.zeros(n, np.float64)
        f[0] = 1.0
        pts.append(p)
        flags.append(f)
    if not pts:
        return np.zeros((0, N_FEATURES), np.float32)
    p = np.concatenate(pts)
    f = np.concatenate(flags)
    if max_len is not None and len(p) > max_len:
        p, f = p[:max_len], f[:max_len]
    d = np.diff(p, axis=0, prepend=np.zeros((1, 2)))
    out = np.empty((len(p), N_FEATURES), np.float32)
    out[:, 0:2] = d / SCALE
    out[:, 2] = f
    out[:, 3:5] = p / SCALE
    return out


def decode(seq: np.ndarray) -> list[list[list[int]]]:
    """Inverse of `encode` (from the dx/dy channels + stroke flags): (T, 5) -> strokes [[xs], [ys]] (ints)."""
    seq = np.asarray(seq, np.float64)
    if len(seq) == 0:
        return []
    xy = np.rint(np.cumsum(seq[:, 0:2] * SCALE, axis=0)).astype(int)
    starts = np.flatnonzero(seq[:, 2] > 0.5).tolist()
    if not starts or starts[0] != 0:
        starts = [0] + starts
    bounds = starts + [len(seq)]
    return [[xy[a:b, 0].tolist(), xy[a:b, 1].tolist()] for a, b in zip(bounds[:-1], bounds[1:]) if b > a]


def lengths_of(strokes) -> int:
    """Number of points (before the cap) of a normalized drawing."""
    return sum(min(len(s[0]), len(s[1])) for s in strokes or [] if s is not None and len(s) >= 2)
