"""Small statistics helpers shared by the evaluation scripts (moved verbatim from eval_air.py / eval_early.py).

`wilson`: 95% Wilson score interval (eval_air, eval_early, calibration).
`binom_two_sided`: exact two-sided sign test / exact McNemar at p = 0.5 (eval_early).
"""
from __future__ import annotations

import math


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial test p-value at p = 0.5 (sign test / exact McNemar)."""
    if n == 0:
        return 1.0
    k = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)
