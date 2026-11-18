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


def _rdp_reference(pts: np.ndarray, epsilon: float) -> np.ndarray:
    """Ramer-Douglas-Peucker (iterative, numpy). Keeps first and last point. Reference implementation."""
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
def _simplify_like_quickdraw_reference(strokes, epsilon: float = 2.0) -> list[list[list[int]]]:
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
        p = _rdp_reference(p, epsilon)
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


def prepare(record: dict, source: str, reference: bool = False) -> list[list[list[int]]]:
    """Record -> normalized strokes. source='quickdraw' (simplified data) or 'air' (raw recordings).

    Air drawings are in image coordinates (y down), same as Quick, Draw!, and the app already
    mirrors the camera frame, so no flip is needed.
    """
    strokes = record["drawing"] if isinstance(record, dict) else record
    if source == "quickdraw":
        return normalize(strokes)
    if source == "air":
        return simplify_like_quickdraw(strokes, reference=reference)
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
def _rasterize_reference(strokes, size: int = 28, line_width: int = LINE_WIDTH, pad: int = PAD) -> np.ndarray:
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


# ----------------------------------------------------------------------------- fast paths (Day 6)
# Day 6 latency work. Profiling the live preprocess (scripts/profile_preprocess.py) showed RDP at ~45-65 %
# of prepare+rasterize (one small numpy round trip per RDP split, on strokes that the 1 px resample
# inflates ~5-15x). cv2.resize INTER_AREA is a fixed ~0.33 ms of the rasterizer (OpenCV's generic
# non-integer area path); a numpy replica was bit-exact but slower, so it stays.
# Everything below is BIT-IDENTICAL to the `_reference` functions (tests/test_strokes_equiv.py checks
# every air prefix, ~2000 Quick, Draw! drawings, random drawings and edge cases): same float64 operations
# on the same operands, only batched differently. The training data path depends on it.
def _clean_concat(strokes) -> tuple[np.ndarray, list[int]]:
    """Same points as `_clean`, concatenated: (N, 2) float64 + per-stroke lengths (all > 0)."""
    xs_all: list = []
    ys_all: list = []
    lens: list[int] = []
    for s in strokes:
        if s is None or len(s) < 2:
            continue
        xs, ys = s[0], s[1]
        n = min(len(xs), len(ys))
        if n == 0:
            continue
        xs_all.extend(xs if len(xs) == n else xs[:n])
        ys_all.extend(ys if len(ys) == n else ys[:n])
        lens.append(n)
    if not lens:
        return np.zeros((0, 2), np.float64), []
    pts = np.empty((len(xs_all), 2), np.float64)
    pts[:, 0] = np.asarray(xs_all, dtype=np.float64)
    pts[:, 1] = np.asarray(ys_all, dtype=np.float64)
    ok = np.isfinite(pts).all(axis=1)
    if not ok.all():  # rare: drop non-finite points, then strokes that became empty (as `_clean`)
        cnt = np.add.reduceat(ok.astype(np.int64), np.cumsum([0] + lens[:-1]))
        pts = pts[ok]
        lens = [int(c) for c in cnt if c > 0]
    return pts, lens


def _rdp_mask(pts: np.ndarray, seg_i: np.ndarray, seg_j: np.ndarray, epsilon: float, keep: np.ndarray) -> None:
    """RDP on many independent index ranges [i, j] of `pts` at once, marking kept points in `keep`.

    Breadth-first instead of the reference's depth-first stack: every pending segment of one tree level
    is processed in a single batch of numpy calls. The split decision of a segment depends only on its
    own points, so the processing order cannot change the result. Per point the arithmetic is the
    reference's exactly (dx*(py-ay) - dy*(px-ax), abs, / hypot), and the split point is the FIRST
    maximum (np.argmax semantics).

    The loop is call-overhead bound (each numpy call costs ~2-6 us on these array sizes, a level has
    a few hundred to a few thousand points), hence the in-place ops and the tie shortcut below.
    """
    x = pts[:, 0]
    y = pts[:, 1]
    ar = np.arange(len(pts) + 1)
    gap = seg_j - seg_i
    sel = gap >= 2
    seg_i, seg_j, lens = seg_i[sel], seg_j[sel], gap[sel]
    while len(seg_i):
        lens -= 1  # interior points per segment (>= 1)
        ends = lens.cumsum()
        offs = ends - lens
        total = int(ends[-1])
        sid = ar[:len(seg_i)].repeat(lens)  # segment of every interior point
        idx = (seg_i - offs)[sid]
        idx += ar[1:total + 1]  # point index: seg_i + 1 + position within the segment
        ax, ay = x[seg_i], y[seg_i]
        dx = x[seg_j] - ax
        dy = y[seg_j] - ay
        norm = np.hypot(dx, dy)
        rx = x[idx] - ax[sid]  # px - ax
        ry = y[idx] - ay[sid]  # py - ay
        dist = dx[sid] * ry
        dist -= dy[sid] * rx
        np.abs(dist, out=dist)
        if norm.min() == 0:  # closed loop / coincident ends: distance to the point (reference branch)
            zero = norm == 0
            dist /= np.where(zero, 1.0, norm)[sid]
            zp = zero[sid]
            dist[zp] = np.hypot(rx[zp], ry[zp])
        else:
            dist /= norm[sid]
        mx = np.maximum.reduceat(dist, offs)
        split = mx > epsilon
        if not np.count_nonzero(split):
            break
        cand = np.flatnonzero(dist == mx[sid])
        if len(cand) == len(seg_i):  # no ties: exactly one maximum per segment
            first = cand[split]
        else:  # ties: the first maximum of each segment, like np.argmax
            first = np.minimum.reduceat(np.where(dist == mx[sid], ar[:total], total), offs)[split]
        m = idx[first]
        keep[m] = True
        ni = np.concatenate([seg_i[split], m])
        nj = np.concatenate([m, seg_j[split]])
        gap = nj - ni
        sel = gap >= 2
        seg_i, seg_j, lens = ni[sel], nj[sel], gap[sel]


def rdp(pts: np.ndarray, epsilon: float) -> np.ndarray:
    """Ramer-Douglas-Peucker. Keeps first and last point. Bit-identical to `_rdp_reference`, batched."""
    n = len(pts)
    if n < 3:
        return pts
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    _rdp_mask(pts, np.array([0]), np.array([n - 1]), epsilon, keep)
    return pts[keep]


def simplify_like_quickdraw(strokes, epsilon: float = 2.0, reference: bool = False) -> list[list[list[int]]]:
    """Raw drawing -> Quick, Draw! simplified format. See `_simplify_like_quickdraw_reference` for the recipe.

    Same steps and arithmetic, but all strokes share one array: one align/scale, ONE batched RDP over
    every stroke, one round/clip/dedupe and one int conversion. `reference=True` runs the old code.
    """
    if reference:
        return _simplify_like_quickdraw_reference(strokes, epsilon)
    pts, lens = _clean_concat(strokes)
    if not lens:
        return []
    mn = pts.min(axis=0)
    extent = float((pts.max(axis=0) - mn).max())
    scale = 255.0 / extent if extent > 0 else 0.0
    pts = (pts - mn) * scale
    # 1 px resample per stroke (cumsum/interp are per-stroke sequences: kept as the reference function).
    res = []
    o = 0
    for n in lens:
        res.append(_resample(pts[o:o + n], 1.0))
        o += n
    rlens = np.array([len(r) for r in res])
    allr = np.concatenate(res) if len(res) > 1 else res[0]
    starts = np.cumsum(rlens) - rlens
    stops = starts + rlens - 1
    keep = np.zeros(len(allr), dtype=bool)
    keep[starts] = True
    keep[stops] = True
    _rdp_mask(allr, starts, stops, epsilon, keep)
    kept = np.clip(np.round(allr[keep]), 0, 255)
    # per-stroke lengths after RDP, then drop consecutive duplicates WITHIN a stroke (first point kept)
    klens = np.add.reduceat(keep.astype(np.int64), starts)
    kstarts = np.cumsum(klens) - klens
    mask = np.ones(len(kept), dtype=bool)
    if len(kept) > 1:
        mask[1:] = ~np.all(kept[1:] == kept[:-1], axis=1)
    mask[kstarts] = True
    flens = np.add.reduceat(mask.astype(np.int64), kstarts).tolist()
    ints = kept[mask].astype(int)
    xs = ints[:, 0].tolist()
    ys = ints[:, 1].tolist()
    out = []
    o = 0
    for n in flens:
        out.append([xs[o:o + n], ys[o:o + n]])
        o += n
    return out


def rasterize(strokes, size: int = 28, line_width: int = LINE_WIDTH, pad: int = PAD,
              reference: bool = False) -> np.ndarray:
    """Normalized strokes (0..255) -> (size, size) float32 image in [0, 1]. See `_rasterize_reference`.

    Same drawing calls on the same int32 points; the only change is one array conversion + one
    offset/round for all strokes instead of one per stroke. `reference=True` runs the old code.
    """
    if reference:
        return _rasterize_reference(strokes, size, line_width, pad)
    canvas_n = 256 + 2 * pad
    canvas = np.zeros((canvas_n, canvas_n), dtype=np.uint8)
    pts, lens = _clean_concat(strokes)
    if lens:
        mn, mx = pts.min(axis=0), pts.max(axis=0)
        offset = (canvas_n - 1) / 2.0 - (mn + mx) / 2.0
        f = 1 << _SHIFT
        p_all = np.round((pts + offset) * f).astype(np.int32)
        o = 0
        for n in lens:
            p = p_all[o:o + n]
            o += n
            if n == 1:
                cv2.circle(canvas, tuple(int(v) for v in p[0]), int(round(line_width / 2 * f)),
                           255, -1, cv2.LINE_AA, _SHIFT)
            else:
                cv2.polylines(canvas, [p.reshape(-1, 1, 2)], False, 255, line_width, cv2.LINE_AA, _SHIFT)
    img = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255.0
