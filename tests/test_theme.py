"""Tests for airdraw/ui/theme.py (sprites, blit clipping, text, avatars, frames)."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airdraw.ui import theme  # noqa: E402

MOODS = ("idle", "thinking", "speaking", "happy", "sad")


def test_text_sprite_shape_cache():
    a = theme.text_sprite("Hello", 24, theme.TEXT)
    assert a.dtype == np.uint8 and a.ndim == 3 and a.shape[2] == 4
    assert a.shape[:2][::-1] == theme.text_size("Hello", 24, "bold")
    assert a.shape[2] == 4 and a[..., 3].max() > 200
    assert theme.text_sprite("Hello", 24, theme.TEXT) is a
    assert theme.text_sprite("Hello", 24, theme.TEXT, "regular") is not a
    assert theme.text_sprite("Hello", 24, theme.TEXT).flags.writeable is False


def test_shapes_cached_and_sized():
    for sp, shape in ((theme.rounded_rect(80, 40, 10, theme.PANEL, theme.OUTLINE, 2), (40, 80)),
                      (theme.pill(100, 30, theme.AI), (30, 100)),
                      (theme.ring(20, 4, theme.HUMANS), (40, 40)),
                      (theme.circle(15, theme.CORRECT), (30, 30))):
        assert sp.shape == shape + (4,) and sp.dtype == np.uint8
    assert theme.rounded_rect(80, 40, 10, theme.PANEL) is theme.rounded_rect(80, 40, 10, theme.PANEL)
    r = theme.rounded_rect(60, 30, 12, theme.WHITE)
    assert r[0, 0, 3] == 0 and r[15, 30, 3] == 255  # transparent corner, opaque centre
    o = theme.rounded_rect(60, 30, 8, None, theme.WHITE, 3)
    assert o[15, 30, 3] == 0 and o[15, 1, 3] > 0  # outline only
    for tail in ("left", "right", "down", None):
        b = theme.speech_bubble(160, 70, theme.PANEL_RAISED, tail, theme.OUTLINE, 2)
        assert b.shape == (70, 160, 4) and b[..., 3].max() == 255


def test_blit_alpha0_and_clipping():
    sp = theme.rounded_rect(30, 20, 4, theme.WHITE)
    base = np.full((100, 120, 3), 40, np.uint8)
    img = base.copy()
    theme.blit(img, sp, 10, 10, alpha=0.0)
    assert np.array_equal(img, base)
    h, w = base.shape[:2]
    for x, y in ((-10, 10), (10, -8), (w - 10, 10), (10, h - 5), (-50, -50), (w + 5, h + 5),
                 (-100, 10), (10, 500), (-15, -10), (w - 15, h - 10)):
        big = np.full((h + 20, w + 20, 3), 40, np.uint8)
        view = big[10:-10, 10:-10]
        theme.blit(view, sp, x, y)  # must not raise
        guard = np.ones(big.shape[:2], bool)
        guard[10:-10, 10:-10] = False
        assert (big[guard] == 40).all()
    img = base.copy()
    theme.blit(img, sp, 20, 20)
    assert img[30, 35, 0] == 255 and np.array_equal(img[:20], base[:20])
    half = base.copy()
    theme.blit(half, sp, 20, 20, alpha=0.5)
    assert 100 < half[30, 35, 0] < 160


def test_draw_text_max_w():
    img = np.zeros((60, 400, 3), np.uint8)
    theme.draw_text(img, "A rather long transcript line that cannot fit", 10, 10, 28, theme.TEXT, max_w=150)
    cols = np.where(img.any(axis=(0, 2)))[0]
    assert cols.size and cols.min() >= 10 and cols.max() < 10 + 150
    s, sz = theme._fit_text("A rather long transcript line that cannot fit", 28, "bold", 150)
    assert s.endswith("…") and sz < 28
    assert theme._fit_text("hi", 28, "bold", 150) == ("hi", 28)


def test_draw_text_anchors():
    img = np.zeros((100, 300, 3), np.uint8)
    theme.draw_text(img, "Mid", 150, 50, 30, theme.TEXT, anchor="mm")
    ys, xs = np.where(img.any(axis=2))
    assert abs((xs.min() + xs.max()) / 2 - 150) < 8 and abs((ys.min() + ys.max()) / 2 - 50) < 12
    img[:] = 0
    theme.draw_text(img, "R", 290, 10, 30, theme.TEXT, anchor="rt")
    assert np.where(img.any(axis=2))[1].max() < 290


def test_avatars():
    for m in MOODS:
        a = theme.robot_avatar(64, m)
        assert a.shape == (64, 64, 4) and a[32, 32, 3] == 255
    assert theme.robot_avatar(64, "happy") is theme.robot_avatar(64, "happy")
    assert not np.array_equal(theme.robot_avatar(64, "happy"), theme.robot_avatar(64, "sad"))
    h = theme.human_avatar(48, theme.HUMANS, "anna")
    assert h.shape == (48, 48, 4)
    assert (h[..., :3][h[..., 3] > 250] != np.array(theme.HUMANS)).any()  # initial is drawn on top


def test_fit_frame():
    frame = np.full((480, 640, 3), 200, np.uint8)
    base = np.full((300, 400, 3), 10, np.uint8)
    for radius in (0, 12):
        for mode in ("cover", "contain"):
            img = base.copy()
            theme.fit_frame(img, frame, (50, 40, 200, 150), radius=radius, mode=mode)
            out = np.ones(img.shape[:2], bool)
            out[40:190, 50:250] = False
            assert (img[out] == 10).all()
            assert img[115, 150, 0] == 200
    img = base.copy()
    theme.fit_frame(img, frame, (-30, -20, 100, 80), radius=8)  # partly outside: no raise
    theme.fit_frame(img, frame, (380, 280, 100, 80))
    img = base.copy()
    theme.fit_frame(img, frame, (0, 0, 200, 100), mode="contain")  # 4:3 into 2:1: side bars untouched
    assert img[50, 2, 0] == 10 and img[50, 100, 0] == 200


def test_meter():
    img = np.zeros((40, 200, 3), np.uint8)
    theme.meter(img, (10, 10, 180, 16), 0.5, theme.CORRECT, theme.PANEL)
    assert tuple(img[18, 50]) == theme.CORRECT and tuple(img[18, 170]) == theme.PANEL
    theme.meter(img, (10, 10, 180, 16), 0.0, theme.CORRECT)
    theme.meter(img, (10, 10, 180, 16), 2.0, theme.CORRECT)


def test_colour_helpers():
    assert theme.mix((0, 0, 0), (100, 200, 50), 0.5) == (50, 100, 25)
    assert theme.lighten((0, 0, 0), 1.0) == (255, 255, 255) and theme.darken((200, 100, 50), 1.0) == (0, 0, 0)


def test_perf_cached_draw_text():
    img = np.zeros((720, 1280, 3), np.uint8)
    theme.draw_text(img, "Score 3 : 2", 20, 20, 32, theme.TEXT)  # warm
    t0 = time.perf_counter()
    for i in range(200):
        theme.draw_text(img, "Score 3 : 2", 20 + (i % 5), 20, 32, theme.TEXT)
    dt = time.perf_counter() - t0
    assert dt < 0.5, f"200 cached draw_text took {dt:.3f}s (per-call Pillow render?)"
