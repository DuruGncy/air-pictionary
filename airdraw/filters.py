"""Smoothing filters for the fingertip.

Only used for what you *see*: saved strokes stay raw so Day 4 can replay them
through different filters. This file is where those filters will live.
"""
import math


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
