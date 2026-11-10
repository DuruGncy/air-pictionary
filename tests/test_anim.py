"""Tests for airdraw/ui/anim.py (pure time functions + confetti)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airdraw.ui import anim  # noqa: E402


def test_easing_endpoints():
    for f in (anim.ease_out_cubic, anim.ease_in_out, anim.ease_out_back, anim.ease_out_elastic):
        assert abs(f(0.0)) < 1e-9 and abs(f(1.0) - 1.0) < 1e-9
    assert anim.clamp01(-1) == 0 and anim.clamp01(2) == 1
    assert anim.lerp(2, 4, 0.5) == 3
    assert max(anim.ease_out_back(t / 100) for t in range(101)) > 1.05


def test_progress_and_quantize():
    assert anim.progress(0, 100, 50) == 0 and anim.progress(125, 100, 50) == 0.5
    assert anim.progress(500, 100, 50) == 1
    assert anim.quantize(1234, 100) == 1200 and anim.quantize(99, 100) == 0


def test_pop_shake_bump_pulse():
    assert anim.pop(0, 100) == 0 and abs(anim.pop(10000, 100) - 1) < 1e-9
    assert max(anim.pop(100 + t, 100) for t in range(221)) > 1.05
    assert anim.shake(50, 100) == 0 and anim.shake(100 + 350, 100) == 0 and anim.shake(9999, 100) == 0
    assert any(abs(anim.shake(100 + t, 100)) > 1 for t in range(350))
    assert anim.bump(0, 100) == 1 and anim.bump(600, 100) == 1
    assert 1.25 < max(anim.bump(100 + t, 100) for t in range(400)) <= 1.3 + 1e-9
    vals = [anim.pulse(t, 1000) for t in range(0, 1000, 50)]
    assert 0 <= min(vals) and max(vals) <= 1 and abs(anim.pulse(0, 1000) - anim.pulse(1000, 1000)) < 1e-9


def _cf():
    return anim.confetti(7, 80, 640, 360, [(0, 0, 255), (0, 255, 0), (255, 0, 0)])


def test_confetti_deterministic():
    a, b = np.zeros((360, 640, 3), np.uint8), np.zeros((360, 640, 3), np.uint8)
    anim.draw_confetti(a, _cf(), 900)
    anim.draw_confetti(b, _cf(), 900)
    assert a.any() and np.array_equal(a, b)
    c = np.zeros_like(a)
    anim.draw_confetti(c, anim.confetti(8, 80, 640, 360, [(0, 0, 255)]), 900)
    assert not np.array_equal(a, c)


def test_confetti_gone_and_bounds():
    z = np.zeros((360, 640, 3), np.uint8)
    anim.draw_confetti(z, _cf(), 4000)
    assert not z.any()
    anim.draw_confetti(z, _cf(), -5)
    assert not z.any()
    big = np.zeros((400, 700, 3), np.uint8)
    view = big[20:380, 30:670]
    for age in (100, 600, 1500, 2400):  # particles leave the view; border must stay untouched
        anim.draw_confetti(view, anim.confetti(3, 200, 640, 360, [(255, 255, 255)]), age)
    mask = np.ones(big.shape[:2], bool)
    mask[20:380, 30:670] = False
    assert not big[mask].any()
