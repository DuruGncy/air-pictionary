"""Drawing prefixes for early-guess replay (moved verbatim from eval_early.py).

Used by eval_early, bench_latency, profile_preprocess and tests/test_strokes_equiv.py.
"""
from __future__ import annotations

import math


def n_points(strokes) -> int:
    return sum(min(len(s[0]), len(s[1])) for s in strokes if s is not None and len(s) >= 2)


def k_for_fraction(n: int, frac: float) -> int:
    """ceil(frac * n), at least 1, at most n (tolerant to float error: 0.15 * 20 -> 3, not 4)."""
    if n <= 0:
        return 0
    return int(min(n, max(1, math.ceil(frac * n - 1e-9))))


def prefix_strokes(strokes, k: int) -> list[list[list]]:
    """The first `k` points of the drawing in drawing order; the last kept stroke is cut.

    All rows of a stroke are kept (x, y and t if present), so a model that uses time still sees it.
    Empty strokes are skipped. k >= total returns a copy of the whole drawing.
    """
    out = []
    for s in strokes:
        if s is None or len(s) < 2:
            continue
        m = min(len(r) for r in s)
        if m == 0:
            continue
        if k <= 0:
            break
        take = min(k, m)
        out.append([list(r[:take]) for r in s])
        k -= take
    return out
