"""Smoothing filters for the fingertip.

Live (Day 1): `OneEuroFilter` / `PointFilter` smooth only what you *see*; saved strokes stay raw.

Offline (Day 4): `smooth_strokes(strokes, method, **params)` replays RAW strokes
(`[[x], [y], [t_ms]]`, camera pixels) through a filter and returns strokes in the same format,
so the air-vs-screen experiment can compare filters on identical drawings. Filters run per
stroke, in camera pixels, BEFORE `prepare("air")` (align/scale/resample/RDP).

Every method keeps the number of strokes, the number of points per stroke and the t row.
"""
import math

import numpy as np


class OneEuroFilter:
    """One Euro filter (Casiez et al., 2012): a low-pass whose cutoff rises with speed.

    Slow hand -> low cutoff -> jitter removed. Fast hand -> high cutoff -> little lag.
    Uses real timestamps, so uneven frame times are handled correctly.
    """

    def __init__(self, min_cutoff: float = 1.5, beta: float = 0.02, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self._x = self._dx = self._t = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float, t_ms: float) -> float:
        if self._t is None:
            self._x, self._dx, self._t = x, 0.0, t_ms
            return x
        dt = max((t_ms - self._t) / 1000.0, 1e-3)
        self._t = t_ms
        dx = (x - self._x) / dt
        self._dx += self._alpha(self.d_cutoff, dt) * (dx - self._dx)
        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        self._x += self._alpha(cutoff, dt) * (x - self._x)
        return self._x


class PointFilter:
    """One Euro on x and y. enabled=False passes points through (for A/B comparison)."""

    def __init__(self, enabled: bool = True, **params):
        self.enabled = enabled
        self._fx, self._fy = OneEuroFilter(**params), OneEuroFilter(**params)

    def reset(self):
        self._fx.reset()
        self._fy.reset()

    def set_params(self, min_cutoff: float | None = None, beta: float | None = None):
        for f in (self._fx, self._fy):
            if min_cutoff is not None:
                f.min_cutoff = min_cutoff
            if beta is not None:
                f.beta = beta

    def __call__(self, x: float, y: float, t_ms: float) -> tuple[float, float]:
        if not self.enabled:
            return x, y
        return self._fx(x, t_ms), self._fy(y, t_ms)


# ----------------------------------------------------------------------------- offline (Day 4)
def _symmetric_weighted_smooth(values: np.ndarray, pos: np.ndarray, kernel, max_half: float) -> np.ndarray:
    """Centred smoothing of `values` (n, d) at positions `pos` (n,) (time or arc length).

    For point i the window is |pos_j - pos_i| <= h_i with h_i = min(max_half, pos_i - pos_0,
    pos_last - pos_i): the window SHRINKS SYMMETRICALLY near the ends, so the first and last point
    are kept exactly and the stroke is not shortened (a one-sided window would pull the ends
    inward). `kernel(d)` gives the weight for offset d (>= 0).
    """
    n = len(values)
    out = values.copy()
    if n < 3:
        return out
    for i in range(1, n - 1):
        h = min(max_half, pos[i] - pos[0], pos[-1] - pos[i])
        d = np.abs(pos - pos[i])
        m = d <= h + 1e-9
        w = kernel(d[m])
        sw = w.sum()
        if sw > 0:
            out[i] = (w[:, None] * values[m]).sum(axis=0) / sw
    return out


def gaussian_smooth(values: np.ndarray, pos: np.ndarray, sigma: float, truncate: float = 3.0) -> np.ndarray:
    """Gaussian smoothing of (n, d) `values` over positions `pos` (e.g. t in ms, or arc length).

    Window +-truncate*sigma, shrunk symmetrically at the ends (end points fixed). Uneven spacing
    (dropped camera frames) is handled because weights use real positions, not indices.
    """
    values = np.asarray(values, dtype=np.float64)
    pos = np.asarray(pos, dtype=np.float64)
    if sigma <= 0:
        return values.copy()
    return _symmetric_weighted_smooth(values, pos, lambda d: np.exp(-0.5 * (d / sigma) ** 2), truncate * sigma)


def _moving_average(pts: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average over `window` points (odd; even is rounded up). Near the ends the
    window shrinks symmetrically (point 0 and n-1 are unchanged, point 1 uses 3 points, ...)."""
    half = int(window) // 2
    if half <= 0:
        return pts.copy()
    n = len(pts)
    out = pts.copy()
    for i in range(1, n - 1):
        h = min(half, i, n - 1 - i)
        out[i] = pts[i - h:i + h + 1].mean(axis=0)
    return out


def _one_euro(pts: np.ndarray, ts: np.ndarray, min_cutoff: float, beta: float, d_cutoff: float) -> np.ndarray:
    """Causal One Euro, exactly the live filter (fresh state per stroke, real timestamps)."""
    f = PointFilter(enabled=True, min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
    return np.array([f(float(x), float(y), float(t)) for (x, y), t in zip(pts, ts)], dtype=np.float64).reshape(-1, 2)


SMOOTH_METHODS = ("none", "one_euro", "moving_average", "gaussian")


def smooth_strokes(strokes, method: str = "none", **params):
    """Filter RAW strokes offline. Returns a new list of strokes in the input format.

    strokes: list of `[xs, ys, ts]` (t in ms; `[xs, ys]` allowed for "none"/"moving_average").
    method / params:
      "none"            identity (copy).
      "one_euro"        min_cutoff (Hz, default 1.0), beta (default 0.05), d_cutoff (Hz, default 1.0).
                        Causal, reset per stroke, uses the real t: the same filter the live display uses
                        (play.py defaults: min_cutoff 1.0, beta 0.05). Units: camera px and seconds.
      "moving_average"  window (points, default 3). Centred; ends shrink symmetrically (end points fixed).
      "gaussian"        sigma_ms (default 64 = ~1 camera frame at 15.6 fps). Sigma is in MILLISECONDS of the
                        real t (not points), so dropped frames / uneven timing are handled; window +-3 sigma,
                        shrunk symmetrically at the ends (end points fixed).
    Point count per stroke, stroke count and the t row are always preserved.
    """
    if method not in SMOOTH_METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {SMOOTH_METHODS}")
    out = []
    for s in strokes:
        rows = [list(r) for r in s]
        n = min(len(rows[0]), len(rows[1])) if len(rows) >= 2 else 0
        if method == "none" or n < 2:
            out.append(rows)
            continue
        pts = np.stack([np.asarray(rows[0][:n], float), np.asarray(rows[1][:n], float)], axis=1)
        has_t = len(rows) >= 3 and len(rows[2]) >= n
        if method in ("one_euro", "gaussian") and not has_t:
            raise ValueError(f"method {method!r} needs a t row ([[x], [y], [t_ms]])")
        ts = np.asarray(rows[2][:n], float) if has_t else None
        if method == "one_euro":
            f = _one_euro(pts, ts, float(params.get("min_cutoff", 1.0)), float(params.get("beta", 0.05)),
                          float(params.get("d_cutoff", 1.0)))
        elif method == "moving_average":
            f = _moving_average(pts, int(params.get("window", 3)))
        else:
            f = gaussian_smooth(pts, ts, float(params.get("sigma_ms", 64.0)))
        rows[0] = f[:, 0].tolist() + rows[0][n:]
        rows[1] = f[:, 1].tolist() + rows[1][n:]
        out.append(rows)
    return out
