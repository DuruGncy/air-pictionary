"""Pure animation helpers: functions of time only (callers pass `now_ms`; nothing reads a clock).

Easings: clamp01, lerp, ease_out_cubic, ease_in_out, ease_out_back (overshoot), ease_out_elastic
progress(now, t0, dur)        0..1 linear progress (0 before t0, 1 after)
fade(now, t0, dur)            alias of progress, for opacity
pop(now, t0, dur=220)         scale 0 -> ~1.1 -> 1 (pop-in); 0 before t0
shake(now, t0, dur=350, amp=8) decaying horizontal offset in px; 0 before t0 and after dur
bump(now, t0, dur=400)        scale 1 -> 1.3 -> 1 (score change); 1 outside
pulse(now, period_ms)         smooth 0..1..0 loop
quantize(now, step_ms)        floor to a multiple of step_ms (cache keys that change every step)
confetti(seed, n, w, h, colors) -> Confetti   deterministic particle set
draw_confetti(dst, particles, age_ms)         draw at an age (gravity), in place, clipped; gone after LIFE_MS
"""
import math
from typing import NamedTuple

import cv2
import numpy as np

LIFE_MS = 2500


def clamp01(x):
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else float(x)


def lerp(a, b, t):
    return a + (b - a) * t


def ease_out_cubic(t):
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out(t):
    t = clamp01(t)
    return t * t * (3.0 - 2.0 * t)


def ease_out_back(t, overshoot=1.70158):
    t = clamp01(t)
    c3 = overshoot + 1.0
    return 1.0 + c3 * (t - 1.0) ** 3 + overshoot * (t - 1.0) ** 2


def ease_out_elastic(t):
    t = clamp01(t)
    if t in (0.0, 1.0):
        return t
    return 2.0 ** (-10.0 * t) * math.sin((t * 10.0 - 0.75) * (2.0 * math.pi / 3.0)) + 1.0


def progress(now_ms, t0_ms, dur_ms):
    if dur_ms <= 0:
        return 1.0 if now_ms >= t0_ms else 0.0
    return clamp01((now_ms - t0_ms) / dur_ms)


fade = progress


def pop(now_ms, t0_ms, dur_ms=220):
    if now_ms < t0_ms:
        return 0.0
    return ease_out_back(progress(now_ms, t0_ms, dur_ms))


def shake(now_ms, t0_ms, dur_ms=350, amp=8):
    p = (now_ms - t0_ms) / dur_ms if dur_ms > 0 else 1.0
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return amp * (1.0 - p) ** 2 * math.sin(p * 4.0 * 2.0 * math.pi)


def bump(now_ms, t0_ms, dur_ms=400):
    p = (now_ms - t0_ms) / dur_ms if dur_ms > 0 else 1.0
    if p <= 0.0 or p >= 1.0:
        return 1.0
    return 1.0 + 0.3 * math.sin(p * math.pi)


def pulse(now_ms, period_ms):
    return 0.5 - 0.5 * math.cos(2.0 * math.pi * (now_ms % period_ms) / period_ms)


def quantize(now_ms, step_ms):
    return int(now_ms // step_ms) * int(step_ms)


class Confetti(NamedTuple):
    x0: np.ndarray      # start x (px)
    y0: np.ndarray      # start y (px)
    vx: np.ndarray      # px / s
    vy: np.ndarray      # px / s
    color: np.ndarray   # index into `colors`
    size: np.ndarray    # px
    spin0: np.ndarray   # radians
    spin: np.ndarray    # radians / s
    delay: np.ndarray   # ms before the particle appears
    colors: np.ndarray  # (k, 3) uint8 BGR
    gravity: float      # px / s^2


def confetti(seed, n, w, h, colors):
    """Burst from the top-centre third of a w x h area, falling under gravity."""
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    cols = np.asarray(colors, np.uint8).reshape(-1, 3)
    return Confetti(
        x0=rng.uniform(w * 0.2, w * 0.8, n),
        y0=rng.uniform(-0.05 * h, 0.15 * h, n),
        vx=rng.uniform(-0.25 * w, 0.25 * w, n),
        vy=rng.uniform(0.05 * h, 0.55 * h, n),
        color=rng.integers(0, len(cols), n),
        size=rng.uniform(5, 11, n),
        spin0=rng.uniform(0, 2 * math.pi, n),
        spin=rng.uniform(-9, 9, n),
        delay=rng.uniform(0, 500, n),
        colors=cols,
        gravity=float(h) * 0.9,
    )


def draw_confetti(dst, p, age_ms):
    if age_ms < 0 or age_ms >= LIFE_MS + 500:
        return dst
    t = (age_ms - p.delay) / 1000.0
    live = (t >= 0) & (t < LIFE_MS / 1000.0)
    if not live.any():
        return dst
    t = t[live]
    x = p.x0[live] + p.vx[live] * t
    y = p.y0[live] + p.vy[live] * t + 0.5 * p.gravity * t * t
    ang = p.spin0[live] + p.spin[live] * t
    sz = p.size[live]
    c, s = np.cos(ang), np.sin(ang)
    hw, hh = sz * 0.5, sz * 0.25
    ux, uy = c * hw, s * hw      # half-length axis
    vx, vy = -s * hh, c * hh     # half-width axis
    pts = np.stack([np.stack([x - ux - vx, y - uy - vy], -1), np.stack([x + ux - vx, y + uy - vy], -1),
                    np.stack([x + ux + vx, y + uy + vy], -1), np.stack([x - ux + vx, y - uy + vy], -1)], 1)
    pts = np.round(pts).astype(np.int32)
    H, W = dst.shape[:2]
    ci = p.color[live]
    for i in range(len(x)):
        q = pts[i]
        if q[:, 0].max() < 0 or q[:, 1].max() < 0 or q[:, 0].min() >= W or q[:, 1].min() >= H:
            continue
        col = p.colors[ci[i]]
        cv2.fillConvexPoly(dst, q, (int(col[0]), int(col[1]), int(col[2])), cv2.LINE_AA)
    return dst
