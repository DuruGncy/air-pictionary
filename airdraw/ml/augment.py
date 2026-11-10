"""Day 4: train-time augmentation that makes Quick, Draw! strokes look like air drawings.

Why: the CNN is trained on mouse/touch drawings but tested on fingertip trajectories tracked by
MediaPipe. Those differ in predictable ways: per-frame tracking jitter, slow hand drift, hooks /
overshoot where pen-down/up detection lags a few frames, occasional stray connecting segments,
imperfect proportions, and point sampling at the camera frame rate. We simulate those on the
STROKES (not on the 28x28 image), because that is where they physically happen.

Where it sits in the pipeline (the important design choice):

    QD simplified strokes (0..255 ints)
      -> float, global affine            (proportions / rotation)
      -> stroke-level edits              (drop tiny stroke, pen-up-lag connector, end hooks / trims)
      -> resample at a "frame spacing"   (the camera samples the fingertip every few units)
      -> + low-frequency wobble          (smooth drift over arc length, continuous across strokes)
      -> + high-frequency jitter         (iid per sampled point, like per-frame landmark noise)
      -> simplify_like_quickdraw()       (align, scale to 255, 1 px resample, RDP eps 2, round)
      -> rasterize()                     (unchanged shared rasterizer)

The final step is the SAME function air drawings go through at test time (`prepare(rec, "air")`).
So noise is added in the "raw" domain and then removed / shaped by RDP exactly the way real
fingertip noise is: jitter below ~2 units is mostly flattened by RDP eps 2, larger jitter survives
as extra corners. Augmenting after simplification (or on the raster) would skip that interaction
and teach the model a noise distribution the test data never shows.

Units: every magnitude is in 0..255 drawing units, i.e. relative to a drawing whose longest side is
255 (the representation both sources share). Ranges `(lo, hi)` are sampled uniformly once per
drawing, so one epoch sees everything from clean-ish to very shaky. All randomness comes from the
passed `np.random.Generator`: same generator state -> same output.

Also here: `StrokeStore`, a compact packed-array container for many drawings (cheap to pickle to
DataLoader worker processes on Windows spawn).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from .strokes import _clean, _resample, rasterize, simplify_like_quickdraw

Range = tuple[float, float]


@dataclass
class AugmentConfig:
    # --- global affine (about the bbox centre) ---------------------------------------------
    p_affine: float = 0.8
    rotate_deg: float = 10.0                 # angle ~ U(-r, r)
    scale_range: Range = (0.85, 1.15)        # x and y scale drawn independently -> anisotropic
    shear: float = 0.15                      # x-shear ~ U(-s, s)
    # --- stroke-level edits ------------------------------------------------------------------
    p_drop: float = 0.05                     # per stroke shorter than drop_max_len (never the last one left)
    drop_max_len: float = 15.0
    p_connect: float = 0.05                  # per gap: pen-up lag drags the end toward the next start
    connect_frac: Range = (0.15, 0.6)        # fraction of the gap that gets drawn
    p_hook: float = 0.25                     # per stroke end: short extension (overshoot / hook)
    hook_len: Range = (3.0, 12.0)
    hook_angle_deg: float = 60.0             # std of the extension angle vs the end tangent (0 = straight overshoot)
    p_trim: float = 0.1                      # per stroke end: lose the first/last bit (late pen-down / early pen-up)
    trim_len: Range = (2.0, 10.0)
    # --- camera sampling -----------------------------------------------------------------------
    frame_spacing: Range = (3.0, 8.0)        # distance between consecutive tracked points; (0, 0) = off
    # --- low-frequency wobble ------------------------------------------------------------------
    p_wobble: float = 0.7
    wobble_amp: Range = (0.5, 4.0)           # std of the displacement
    wobble_scale: Range = (25.0, 70.0)       # Gaussian smoothing sigma over arc length (correlation length)
    # --- high-frequency jitter -----------------------------------------------------------------
    p_jitter: float = 0.9
    jitter_sigma: Range = (0.5, 2.0)         # iid Gaussian std per sampled point
    # --- final simplification (must match the air path) ----------------------------------------
    rdp_epsilon: float = 2.0

    @classmethod
    def identity(cls) -> "AugmentConfig":
        """Everything off: augment() reduces to simplify_like_quickdraw(strokes)."""
        return cls(p_affine=0, p_drop=0, p_connect=0, p_hook=0, p_trim=0, frame_spacing=(0.0, 0.0),
                   p_wobble=0, p_jitter=0)

    def to_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: dict) -> "AugmentConfig":
        names = {f.name for f in fields(cls)}
        bad = set(d) - names
        if bad:
            raise KeyError(f"unknown augment config keys: {sorted(bad)}")
        return cls(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()})

    @classmethod
    def from_json(cls, path) -> "AugmentConfig":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls.from_dict({k: v for k, v in d.items() if not k.startswith("_")})  # "_comment" keys allowed


# ----------------------------------------------------------------------------- helpers
def _u(rng: np.random.Generator, r: Range) -> float:
    lo, hi = r
    return float(lo) if hi <= lo else float(rng.uniform(lo, hi))


def _length(p: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0


def _end_dir(p: np.ndarray, at_end: bool, back: float = 6.0) -> np.ndarray | None:
    """Unit tangent pointing OUT of the stroke at its start or end (estimated over ~`back` units)."""
    q = p[::-1] if not at_end else p  # q[-1] is the end we look at
    tip = q[-1]
    d = np.linalg.norm(q[:-1] - tip, axis=1)
    far = np.where(d >= back)[0]
    ref = q[far[-1]] if len(far) else q[0]
    v = tip - ref
    n = float(np.hypot(*v))
    return v / n if n > 1e-9 else None


def _trim(p: np.ndarray, length: float, at_end: bool) -> np.ndarray:
    """Remove `length` units of arc from one end (stroke must be > 3x longer)."""
    k = int(round(length))
    if k <= 0 or len(p) < 2 or _length(p) <= 3 * length:
        return p
    q = _resample(p, 1.0)
    if k >= len(q) - 1:
        return p
    return q[:-k] if at_end else q[k:]


def _rot(v: np.ndarray, deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _smooth_noise(rng: np.random.Generator, s: np.ndarray, sigma: float) -> np.ndarray:
    """Unit-std 2D Gaussian-filtered white noise evaluated at arc-length positions `s`."""
    h = max(sigma / 4.0, 0.5)                       # coarse grid step, 4 samples per sigma
    ks = sigma / h
    half = int(math.ceil(3 * ks))
    kern = np.exp(-0.5 * (np.arange(-half, half + 1) / ks) ** 2)
    kern /= math.sqrt(float((kern ** 2).sum()))     # filtered unit white noise -> unit std
    n = int(math.ceil(float(s[-1]) / h)) + 2 if len(s) else 2
    w = rng.standard_normal((n + 2 * half, 2))
    f = np.stack([np.convolve(w[:, 0], kern, "valid"), np.convolve(w[:, 1], kern, "valid")], axis=1)
    grid = np.arange(len(f)) * h
    return np.stack([np.interp(s, grid, f[:, 0]), np.interp(s, grid, f[:, 1])], axis=1)


# ----------------------------------------------------------------------------- main entry point
def augment_raw(strokes, cfg: AugmentConfig, rng: np.random.Generator) -> list[np.ndarray]:
    """Strokes ([[xs],[ys]] lists or arrays, 0..255) -> list of noisy float (n, 2) arrays, roughly 0..255.

    This is the "pretend it was recorded in the air" step, BEFORE simplification. Use `augment()`
    for the model-ready version.
    """
    arrs = _clean(strokes)
    if not arrs:
        return []

    # 1) global affine about the bbox centre
    if rng.random() < cfg.p_affine:
        allp = np.concatenate(arrs)
        c = (allp.min(0) + allp.max(0)) / 2.0
        a = math.radians(rng.uniform(-cfg.rotate_deg, cfg.rotate_deg))
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        S = np.diag([_u(rng, cfg.scale_range), _u(rng, cfg.scale_range)])
        Sh = np.array([[1.0, rng.uniform(-cfg.shear, cfg.shear)], [0.0, 1.0]])
        M = R @ Sh @ S
        arrs = [(p - c) @ M.T + c for p in arrs]

    # 2a) drop tiny strokes (missed pen-down); always keep at least one stroke
    if cfg.p_drop > 0 and len(arrs) > 1:
        keep = [not (_length(p) < cfg.drop_max_len and rng.random() < cfg.p_drop) for p in arrs]
        if any(keep):
            arrs = [p for p, k in zip(arrs, keep) if k]

    # 2b) end trims and hooks / overshoot
    out = []
    for p in arrs:
        if len(p) >= 2:
            for at_end in (False, True):
                if cfg.p_trim > 0 and rng.random() < cfg.p_trim:
                    p = _trim(p, _u(rng, cfg.trim_len), at_end)
                if cfg.p_hook > 0 and rng.random() < cfg.p_hook:
                    d = _end_dir(p, at_end)
                    if d is not None:
                        d = _rot(d, rng.normal(0.0, cfg.hook_angle_deg))
                        tip = p[-1] if at_end else p[0]
                        new = tip + d * _u(rng, cfg.hook_len)
                        p = np.vstack([p, new]) if at_end else np.vstack([new, p])
        out.append(p)
    arrs = out

    # 2c) pen-up lag: the end of stroke i drags part of the way toward the start of stroke i+1
    if cfg.p_connect > 0:
        for i in range(len(arrs) - 1):
            if rng.random() < cfg.p_connect:
                a, b = arrs[i][-1], arrs[i + 1][0]
                arrs[i] = np.vstack([arrs[i], a + (b - a) * _u(rng, cfg.connect_frac)])

    # 3) camera sampling at a constant arc-length spacing (one spacing per drawing)
    sp = _u(rng, cfg.frame_spacing)
    if sp > 0:
        arrs = [_resample(p, sp) for p in arrs]

    # 4) low-frequency wobble over a global "time" axis: arc length, including pen-up jumps,
    #    so the drift is continuous across strokes (a hand drifts in time, not per stroke)
    if cfg.p_wobble > 0 and rng.random() < cfg.p_wobble:
        amp, sig = _u(rng, cfg.wobble_amp), _u(rng, cfg.wobble_scale)
        if amp > 0 and sig > 0:
            ss, t = [], 0.0
            prev = None
            for p in arrs:
                if prev is not None:
                    t += float(np.hypot(*(p[0] - prev)))
                seg = np.linalg.norm(np.diff(p, axis=0), axis=1) if len(p) > 1 else np.zeros(0)
                ss.append(t + np.concatenate([[0.0], np.cumsum(seg)]))
                t = float(ss[-1][-1])
                prev = p[-1]
            disp = amp * _smooth_noise(rng, np.concatenate(ss), sig)
            k = 0
            for i, p in enumerate(arrs):
                arrs[i] = p + disp[k:k + len(p)]
                k += len(p)

    # 5) per-point jitter (landmark noise per frame)
    if cfg.p_jitter > 0 and rng.random() < cfg.p_jitter:
        sd = _u(rng, cfg.jitter_sigma)
        if sd > 0:
            arrs = [p + rng.normal(0.0, sd, p.shape) for p in arrs]
    return arrs


def augment(strokes, cfg: AugmentConfig, rng: np.random.Generator) -> list[list[list[int]]]:
    """Augment and re-simplify exactly like an air drawing -> normalized 0..255 int strokes."""
    raw = augment_raw(strokes, cfg, rng)
    return simplify_like_quickdraw([[p[:, 0], p[:, 1]] for p in raw], epsilon=cfg.rdp_epsilon)


def augment_raster(strokes, cfg: AugmentConfig, rng: np.random.Generator, size: int = 28) -> np.ndarray:
    """augment() + rasterize() -> (size, size) uint8, same encoding as the dataset cache."""
    return np.round(rasterize(augment(strokes, cfg, rng), size=size) * 255).astype(np.uint8)


# ----------------------------------------------------------------------------- packed storage
class StrokeStore:
    """Many drawings packed into 3 flat arrays (fast to pickle; ~2 bytes per coordinate).

    coords (P, 2) int16, stroke_ptr (S+1,), draw_ptr (D+1,): drawing i = strokes
    draw_ptr[i]..draw_ptr[i+1], stroke j = coords[stroke_ptr[j]:stroke_ptr[j+1]].
    """

    def __init__(self, coords, stroke_ptr, draw_ptr):
        self.coords = np.asarray(coords, np.int16)
        self.stroke_ptr = np.asarray(stroke_ptr, np.int64)
        self.draw_ptr = np.asarray(draw_ptr, np.int64)

    @classmethod
    def pack(cls, drawings) -> "StrokeStore":
        pts, sp, dp = [], [0], [0]
        for d in drawings:
            for a in _clean(d):
                pts.append(a)
                sp.append(sp[-1] + len(a))
            dp.append(len(sp) - 1)
        coords = np.concatenate(pts) if pts else np.zeros((0, 2))
        return cls(np.round(coords), sp, dp)

    def __len__(self) -> int:
        return len(self.draw_ptr) - 1

    def get(self, i: int) -> list[list[np.ndarray]]:
        """Drawing i as [[xs, ys], ...] (int arrays), the format strokes.* functions accept."""
        out = []
        for j in range(self.draw_ptr[i], self.draw_ptr[i + 1]):
            a = self.coords[self.stroke_ptr[j]:self.stroke_ptr[j + 1]]
            out.append([a[:, 0], a[:, 1]])
        return out

    def subset(self, idx) -> "StrokeStore":
        return StrokeStore.pack(self.get(int(i)) for i in idx)

    def save(self, path, **extra):
        np.savez_compressed(path, coords=self.coords, stroke_ptr=self.stroke_ptr, draw_ptr=self.draw_ptr, **extra)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["coords"], z["stroke_ptr"], z["draw_ptr"]), z


class AugmentedBatches:
    """Map-style dataset for a torch DataLoader with batch_size=None: item = (epoch, batch_no, idx).

    Returns (x uint8 (B,1,S,S), y int64 (B,), n_aug, n_fail). Each sample is augmented with
    probability `p` (otherwise the cached clean raster is reused). The RNG is seeded from
    (seed, epoch, batch_no), so the result does not depend on worker count or scheduling.
    Plain numpy/cv2 only (no torch import): cheap to pickle to spawn workers.
    """

    def __init__(self, images: np.ndarray, labels: np.ndarray, store: StrokeStore, cfg: AugmentConfig,
                 p: float = 1.0, seed: int = 0):
        assert len(images) == len(labels) == len(store)
        self.images, self.labels, self.store, self.cfg, self.p, self.seed = images, labels, store, cfg, p, seed
        self.size = images.shape[-1]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, item):
        epoch, b, idx = item
        rng = np.random.default_rng([self.seed, epoch, b])
        x = self.images[idx].copy()
        aug = rng.random(len(idx)) < self.p
        fail = 0
        for k in np.flatnonzero(aug):
            try:
                x[k] = augment_raster(self.store.get(int(idx[k])), self.cfg, rng, self.size)
            except Exception:  # never kill an hour-long run for one odd drawing; counted + reported
                fail += 1
        return x[:, None], self.labels[idx], int(aug.sum()), fail


class AugmentedSeqBatches:
    """Stroke-sequence counterpart of `AugmentedBatches` (Day 5 GRU): item = (epoch, batch_no, idx).

    Each sample is augmented with probability `p` exactly like the CNN path, but the final step is
    `airdraw.ml.seq.encode` instead of `rasterize`:
        store strokes (QD simplified 0..255) -> augment() (= augment_raw + simplify_like_quickdraw,
        the air-drawing simplification) -> encode(max_len)
    Non-augmented samples (and failures, counted) use `encode(store.get(i))`, which is exactly the
    clean training encoding. Sequences are right-padded to the longest AUGMENTED length in the batch.
    RNG seeded from (seed, epoch, batch_no): independent of worker count / scheduling.

    Returns (x float32 (B,T,5), lengths int64 (B,), y int64 (B,), n_aug, n_fail, n_trunc, n_points), with
    n_trunc / n_points counted over augmented samples before the length cap.
    """

    def __init__(self, store: StrokeStore, labels: np.ndarray, cfg: AugmentConfig, p: float = 1.0,
                 seed: int = 0, max_len: int | None = None):
        from .seq import MAX_LEN
        assert len(labels) == len(store)
        self.store, self.labels, self.cfg, self.p, self.seed = store, np.asarray(labels, np.int64), cfg, p, seed
        self.max_len = MAX_LEN if max_len is None else max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, item):
        from .seq import N_FEATURES, encode, lengths_of
        epoch, b, idx = item
        rng = np.random.default_rng([self.seed, epoch, b])
        aug = rng.random(len(idx)) < self.p
        seqs, fail, trunc, pts = [], 0, 0, 0
        for k, i in enumerate(idx):
            d = self.store.get(int(i))
            s = None
            if aug[k]:
                try:
                    a = augment(d, self.cfg, rng)
                    s = encode(a, max_len=self.max_len)
                    if len(s) == 0:
                        raise ValueError("empty augmented drawing")
                    n = lengths_of(a)
                    pts += n
                    trunc += int(n > self.max_len)
                except Exception:  # never kill a long run for one odd drawing; counted + reported
                    fail += 1
                    s = None
            if s is None:
                s = encode(d, max_len=self.max_len)
            seqs.append(s)
        L = np.array([len(s) for s in seqs], np.int64)
        x = np.zeros((len(seqs), int(L.max()), N_FEATURES), np.float32)
        for k, s in enumerate(seqs):
            x[k, :len(s)] = s
        return x, L, self.labels[np.asarray(idx)], int(aug.sum()), fail, trunc, pts


def worker_init(_):
    """DataLoader worker init: one thread per worker for OpenCV (the workers ARE the parallelism)."""
    import cv2
    cv2.setNumThreads(1)


# ----------------------------------------------------------------------------- visual check
def save_examples(drawings, names, out, cfg: AugmentConfig | None = None, n_aug: int = 6, size: int = 28,
                  seed: int = 0):
    """PNG grid: one row per drawing, column 0 = clean raster, then `n_aug` augmented rasters."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .strokes import normalize

    cfg = cfg or AugmentConfig()
    rng = np.random.default_rng(seed)
    n = len(drawings)
    fig, axes = plt.subplots(n, n_aug + 1, figsize=((n_aug + 1) * 1.0 + 1.4, n * 1.0 + 0.5))
    axes = np.atleast_2d(axes)
    for r, (d, name) in enumerate(zip(drawings, names)):
        imgs = [rasterize(normalize(d), size=size)] + [rasterize(augment(d, cfg, rng), size=size)
                                                      for _ in range(n_aug)]
        for c, im in enumerate(imgs):
            ax = axes[r, c]
            ax.imshow(im, cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(c == 0)
                s.set_color("tab:orange")
        axes[r, 0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
    axes[0, 0].set_title("clean", fontsize=8)
    for c in range(1, n_aug + 1):
        axes[0, c].set_title(f"aug {c}", fontsize=8)
    fig.suptitle(f"Air-style augmentation ({size}x{size}): clean QD vs augmented", fontsize=9)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


if __name__ == "__main__":
    # .venv\Scripts\python.exe -m airdraw.ml.augment [--size 28] [--config configs/augment.json] [--out PNG]
    import argparse

    from airdraw.categories import read_categories
    from airdraw.paths import CONFIGS, QUICKDRAW, RESULTS_TRAINING
    from .strokes import load_ndjson

    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=28)
    ap.add_argument("--config", default=None)
    ap.add_argument("--classes", default="cat,house,sun,umbrella,star,mug,fish,eyeglasses")
    ap.add_argument("--n-aug", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(RESULTS_TRAINING / "augment_examples.png"))
    a = ap.parse_args()
    cfg = AugmentConfig.from_json(a.config) if a.config else AugmentConfig()
    known = set(read_categories(CONFIGS / "categories.txt"))
    cls = [c for c in a.classes.split(",") if c in known]
    # drawings come from the TRAIN portion only is not required here (pure visualisation of QD data);
    # we take record #50 of each file to avoid always showing the very first one.
    draws = [load_ndjson(QUICKDRAW / f"{c.replace(' ', '_')}.ndjson", limit=51)[-1]["drawing"]
             for c in cls]
    print(save_examples(draws, cls, a.out, cfg, n_aug=a.n_aug, size=a.size, seed=a.seed))
