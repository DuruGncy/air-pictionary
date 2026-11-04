"""Shared stroke pipeline: ONE path from strokes to model input for every data source.

The headline experiment is the accuracy drop between Quick, Draw! drawings and the user's
air drawings. That number only means something if both sources go through the *identical*
pipeline; otherwise we would be measuring preprocessing differences, not drawing differences.

    Quick, Draw! simplified record  --normalize()-------------\
                                                                >-- strokes in 0..255 ints --> rasterize() / truncate() / stroke model
    air drawing (raw [[x],[y],[t]]) --simplify_like_quickdraw()/

Representation everywhere after `prepare()`: a list of strokes, each `[xs, ys]` with int
coordinates in 0..255 (top-left aligned, longest side == 255), exactly like the Quick, Draw!
"simplified" dataset. The CNN rasterizer (Day 2), the prefix rasterization for "how early does
the model guess right" (Day 5) and the stroke-sequence model (Day 5) all start from this.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

# Rasterizer defaults. The canvas is drawn at 256 + 2*PAD and downsampled with INTER_AREA.
# A 16 px line on a 288 px canvas becomes ~1.6 px at 28x28, which matches the look of the
# official 28x28 Quick, Draw! numpy bitmaps (they were made the same way: thick line at 256,
# padding, then downsample). Line width and pad are in 0..255 drawing units, so the look is
# the same at any output `size` (28, 64, ...).
LINE_WIDTH = 16
PAD = 16
_SHIFT = 4  # cv2 fixed-point bits: sub-pixel accurate centering offsets


# ----------------------------------------------------------------------------- helpers
def _clean(strokes) -> list[np.ndarray]:
    """Strokes (2 or 3 rows, any numeric type) -> list of (n, 2) float64 arrays; drops empty strokes.

    The optional third row (t in ms, air/raw format) is dropped: the image pipeline is purely
    spatial. Time-aware features are a Day 5 concern.
    """
    out = []
    for s in strokes:
        if s is None or len(s) < 2:
            continue
        xs, ys = s[0], s[1]
        n = min(len(xs), len(ys))
        if n == 0:
            continue
        pts = np.stack([np.asarray(xs[:n], dtype=np.float64), np.asarray(ys[:n], dtype=np.float64)], axis=1)
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        if len(pts):
            out.append(pts)
    return out


def _to_lists(arrs: list[np.ndarray]) -> list[list[list[int]]]:
    return [[a[:, 0].astype(int).tolist(), a[:, 1].astype(int).tolist()] for a in arrs]


def _resample(pts: np.ndarray, spacing: float = 1.0) -> np.ndarray:
    """Linear resampling along the polyline with constant arc-length spacing (keeps the end point)."""
    if len(pts) < 2:
        return pts
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total == 0:
        return pts[:1]
    s = np.arange(0.0, total, spacing)
    if total - s[-1] > 1e-9:
        s = np.append(s, total)
    # np.interp needs strictly increasing xp; duplicate points give zero-length segments, which
    # np.interp handles (it picks one of the equal knots), so no special casing needed.
    return np.stack([np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])], axis=1)


def rdp(pts: np.ndarray, epsilon: float) -> np.ndarray:
    """Ramer-Douglas-Peucker (iterative, numpy). Keeps first and last point."""
    n = len(pts)
    if n < 3:
        return pts
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        a, b = pts[i], pts[j]
        seg = pts[i + 1:j]
        d = b - a
        norm = np.hypot(d[0], d[1])
        if norm == 0:  # closed loop / coincident ends: distance to the point
            dist = np.hypot(seg[:, 0] - a[0], seg[:, 1] - a[1])
        else:
            dist = np.abs(d[0] * (seg[:, 1] - a[1]) - d[1] * (seg[:, 0] - a[0])) / norm
        k = int(np.argmax(dist))
        if dist[k] > epsilon:
            m = i + 1 + k
            keep[m] = True
            stack.append((i, m))
            stack.append((m, j))
    return pts[keep]


# ----------------------------------------------------------------------------- source adapters
def simplify_like_quickdraw(strokes, epsilon: float = 2.0) -> list[list[list[int]]]:
    """Convert a RAW drawing (e.g. an air drawing in camera pixels) to the Quick, Draw! simplified format.

    Reproduces the documented Quick, Draw! simplification so air drawings land in exactly the same
    representation as the training data:
      1. align to top-left (subtract min x / min y over all points),
      2. uniformly scale so the max coordinate is 255 (aspect ratio kept),
      3. resample every stroke with 1 px spacing,
      4. Ramer-Douglas-Peucker with `epsilon` (2.0) per stroke,
      5. round to ints.
    Input strokes may have 2 rows ([x],[y]) or 3 rows ([x],[y],[t]); t is dropped.
    Edge cases: empty strokes are dropped; a zero-size drawing (all points identical) maps to (0, 0);
    single-point strokes stay single points.

    Why reproduce it instead of just scaling: RDP removes the fingertip jitter that a mouse/touch
    trace in Quick, Draw! also lost, and the point density then matches the training strokes.
    Skipping it would let preprocessing, not drawing style, drive the air-vs-screen gap.
    """
    arrs = _clean(strokes)
    if not arrs:
        return []
    allp = np.concatenate(arrs)
    mn = allp.min(axis=0)
    extent = float((allp.max(axis=0) - mn).max())
    scale = 255.0 / extent if extent > 0 else 0.0
    out = []
    for a in arrs:
        p = (a - mn) * scale
        p = _resample(p, 1.0)
        p = rdp(p, epsilon)
        p = np.clip(np.round(p), 0, 255)
        # Rounding can create consecutive duplicates; drop them (keeps >= 1 point).
        if len(p) > 1:
            dup = np.all(p[1:] == p[:-1], axis=1)
            p = np.concatenate([p[:1], p[1:][~dup]])
        out.append(p)
    return _to_lists(out)


def normalize(strokes) -> list[list[list[int]]]:
    """Already-simplified Quick, Draw! strokes -> same representation as `simplify_like_quickdraw`.

    Near-identity on purpose (ints, empty strokes dropped, any t row dropped): the data is already
    aligned/scaled/RDP'd by Google. Running it through the simplifier again would change it (a second
    resample + RDP pass), so the fair thing is to bring air drawings to QD, not QD to something new.
    """
    return _to_lists([np.round(a) for a in _clean(strokes)])


def prepare(record: dict, source: str) -> list[list[list[int]]]:
    """Record -> normalized strokes. source='quickdraw' (simplified data) or 'air' (raw recordings).

    Air drawings are in image coordinates (y down), same as Quick, Draw!, and the app already
    mirrors the camera frame, so no flip is needed.
    """
    strokes = record["drawing"] if isinstance(record, dict) else record
    if source == "quickdraw":
        return normalize(strokes)
    if source == "air":
        return simplify_like_quickdraw(strokes)
    raise ValueError(f"unknown source {source!r} (expected 'quickdraw' or 'air')")


def load_ndjson(path, limit: int | None = None) -> list[dict]:
    """Read up to `limit` records from an ndjson file (blank lines skipped)."""
    recs = []
    with open(Path(path), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            recs.append(json.loads(line))
            if limit is not None and len(recs) >= limit:
                break
    return recs


# ----------------------------------------------------------------------------- partial drawings
def truncate(strokes, frac: float) -> list[list[list[int]]]:
    """Keep the first `frac` (0 < frac <= 1) of the drawing by point count, in drawing order.

    Used for "how early does the model guess right": rasterize the prefix and classify. The last
    kept stroke may be partial. At least one point is kept. Note: point count is a proxy for drawing
    progress that works for both sources here; Day 5 may switch to time-based fractions for air
    drawings (we have t for those, Quick, Draw! simplified data has no time).
    """
    if not 0 < frac <= 1:
        raise ValueError("frac must be in (0, 1]")
    strokes = [[list(s[0]), list(s[1])] for s in strokes if len(s) >= 2 and len(s[0])]
    total = sum(len(s[0]) for s in strokes)
    if frac >= 1 or total == 0:
        return strokes
    k = max(1, int(round(frac * total)))
    out = []
    for xs, ys in strokes:
        if k <= 0:
            break
        take = min(k, len(xs))
        out.append([xs[:take], ys[:take]])
        k -= take
    return out


# ----------------------------------------------------------------------------- rasterizer
def rasterize(strokes, size: int = 28, line_width: int = LINE_WIDTH, pad: int = PAD) -> np.ndarray:
    """Normalized strokes (0..255) -> (size, size) float32 image in [0, 1], white strokes on black.

    Drawn on a (256 + 2*pad)^2 canvas with anti-aliased lines, then INTER_AREA downsampling: the
    same thick-line-then-shrink recipe as the official Quick, Draw! bitmaps.

    The drawing is CENTERED by its bounding box. Quick, Draw! data is top-left aligned, so without
    centering a wide-but-short drawing sits at the top and the CNN learns a position bias. Centering
    is applied identically to every source, so it cannot create an air-vs-screen difference.
    """
    canvas_n = 256 + 2 * pad
    canvas = np.zeros((canvas_n, canvas_n), dtype=np.uint8)
    arrs = _clean(strokes)
    if arrs:
        allp = np.concatenate(arrs)
        mn, mx = allp.min(axis=0), allp.max(axis=0)
        offset = (canvas_n - 1) / 2.0 - (mn + mx) / 2.0
        f = 1 << _SHIFT
        for a in arrs:
            p = np.round((a + offset) * f).astype(np.int32)
            if len(p) == 1:
                cv2.circle(canvas, tuple(int(v) for v in p[0]), int(round(line_width / 2 * f)),
                           255, -1, cv2.LINE_AA, _SHIFT)
            else:
                cv2.polylines(canvas, [p.reshape(-1, 1, 2)], False, 255, line_width, cv2.LINE_AA, _SHIFT)
    img = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255.0
