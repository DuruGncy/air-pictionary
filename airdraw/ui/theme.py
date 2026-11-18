"""Game look + cached sprite toolkit (Pillow renders ONCE, numpy blits per frame).

Conventions: colours are BGR int tuples (what OpenCV wants). Sprites are BGRA uint8 with STRAIGHT
(non-premultiplied) alpha, read-only, and LRU-cached: asking twice with the same arguments returns the
SAME object. Never write into a sprite. All drawing helpers work in place on a BGR uint8 image.

Palette: STAGE, PANEL, PANEL_RAISED, OUTLINE, TEXT, MUTED, HUMANS (amber), AI (violet), CORRECT, WRONG,
         WHITE, BLACK.
Colour helpers:
    mix(a, b, t)                      blend two colours (t=0 -> a, t=1 -> b)
    lighten(c, t=0.2) / darken(c, t=0.2)   mix towards white / black
Text:
    font(size, weight="bold")         cached PIL font ("bold" | "regular"), Windows fonts first
    text_size(s, size, weight)        (w, h) in px of the sprite text_sprite() would make
    text_sprite(s, size, color, weight="bold")   BGRA sprite (LRU 512)
    draw_text(dst, s, x, y, size, color, weight="bold", anchor="lt", max_w=None, alpha=1.0)
                                      anchor = horizontal l|m|r + vertical t|m|b of the sprite box;
                                      max_w shrinks the size (down to 60%, min 9 px) then adds an ellipsis
Compositing:
    blit(dst, sprite, x, y, alpha=1.0)   alpha-composite BGRA sprite, clipped on all four borders
    fit_frame(dst, frame, rect, radius=0, mode="cover", bg=None)   camera frame into rect (x, y, w, h)
    meter(dst, rect, frac, color, bg=None) rounded progress bar in rect (x, y, w, h)
Shapes (all return cached BGRA sprites, anti-aliased by 4x supersampling):
    rounded_rect(w, h, radius, fill, border=None, border_w=0)   fill may be None (outline only)
    pill(w, h, fill, border=None, border_w=0)
    speech_bubble(w, h, fill, tail="left"|"right"|"down"|None, border=None, border_w=0)
                                      the sprite is exactly w x h; the tail uses TAIL px of it
                                      (left/right: at the sides, tail tip at vertical middle-ish; down: bottom)
    ring(radius, thickness, color)    sprite is 2*radius square
    circle(radius, color)
Avatars (vector, no assets):
    robot_avatar(size, mood="idle")   mood: idle | thinking | speaking | happy | sad  (AI violet)
    human_avatar(size, color, initial) filled circle with the player's initial
"""
from collections import OrderedDict
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---- palette (BGR) -------------------------------------------------------------------------------
STAGE = (29, 20, 17)
PANEL = (48, 33, 28)
PANEL_RAISED = (68, 47, 40)
OUTLINE = (98, 72, 62)
TEXT = (248, 240, 236)
MUTED = (172, 150, 140)
HUMANS = (32, 176, 255)   # amber
AI = (255, 100, 140)      # violet
CORRECT = (120, 210, 60)  # green
WRONG = (80, 80, 240)     # red
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

TAIL = 12  # px taken by a speech-bubble tail
SS = 4     # supersampling factor for shapes


def mix(a, b, t):
    t = min(1.0, max(0.0, float(t)))
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def lighten(c, t=0.2):
    return mix(c, WHITE, t)


def darken(c, t=0.2):
    return mix(c, BLACK, t)


def _rgb(c):
    return (int(c[2]), int(c[1]), int(c[0]))


def _rgba(c, a=255):
    return _rgb(c) + ((int(c[3]) if len(c) > 3 else a),)


def _ro(a):
    a.setflags(write=False)
    return a


# ---- fonts ---------------------------------------------------------------------------------------
_FONT_FILES = {
    "bold": ("segoeuib.ttf", "seguisb.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"),
    "regular": ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"),
}


@lru_cache(maxsize=128)
def font(size, weight="bold"):
    size = max(1, int(size))
    for name in _FONT_FILES.get(weight, _FONT_FILES["bold"]):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size)
    except TypeError:  # old Pillow: no size argument
        return ImageFont.load_default()


_PAD = 2


@lru_cache(maxsize=2048)
def _metrics(size, weight):
    f = font(size, weight)
    try:
        asc, desc = f.getmetrics()
    except Exception:
        asc, desc = size, size // 4
    return asc, desc


@lru_cache(maxsize=2048)
def text_size(s, size, weight="bold"):
    f = font(size, weight)
    asc, desc = _metrics(size, weight)
    return int(np.ceil(f.getlength(s))) + 2 * _PAD, asc + desc + 2 * _PAD


@lru_cache(maxsize=512)
def text_sprite(s, size, color, weight="bold"):
    """BGRA straight-alpha sprite of `s` (colour constant, alpha = glyph coverage)."""
    w, h = text_size(s, size, weight)
    mask = Image.new("L", (max(1, w), max(1, h)), 0)
    ImageDraw.Draw(mask).text((_PAD, _PAD), s, font=font(size, weight), fill=255, anchor="la")
    out = np.empty((h, w, 4), np.uint8)
    out[..., 0], out[..., 1], out[..., 2] = int(color[0]), int(color[1]), int(color[2])
    out[..., 3] = np.asarray(mask)
    return _ro(out)


# ---- blit ----------------------------------------------------------------------------------------
def blit(dst, sprite, x, y, alpha=1.0):
    """Alpha-composite BGRA `sprite` onto BGR `dst` at (x, y) in place; clipped, ROI-only math."""
    x, y = int(x), int(y)
    sh, sw = sprite.shape[:2]
    H, W = dst.shape[:2]
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + sw, W), min(y + sh, H)
    if x1 <= x0 or y1 <= y0 or alpha <= 0:
        return dst
    s = sprite[y0 - y:y1 - y, x0 - x:x1 - x]
    d = dst[y0:y1, x0:x1]
    w2 = s[..., 3].astype(np.float32)
    w2 *= float(min(alpha, 1.0)) / 255.0
    w1 = 1.0 - w2
    d[:] = cv2.blendLinear(np.ascontiguousarray(d), np.ascontiguousarray(s[..., :3]), w1, w2)
    return dst


# ---- text drawing --------------------------------------------------------------------------------
@lru_cache(maxsize=1024)
def _fit_text(s, size, weight, max_w):
    """(s2, size2) that fits max_w: shrink to 60% (min 9 px), then truncate with an ellipsis."""
    if text_size(s, size, weight)[0] <= max_w:
        return s, size
    smin = min(size, max(9, int(size * 0.6)))
    sz = size
    while sz > smin:
        sz -= 1
        if text_size(s, sz, weight)[0] <= max_w:
            return s, sz
    lo, hi = 0, len(s)  # largest prefix that fits with "..."
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if text_size(s[:mid].rstrip() + "…", sz, weight)[0] <= max_w:
            lo = mid
        else:
            hi = mid - 1
    return (s[:lo].rstrip() + "…" if lo else "…"), sz


def draw_text(dst, s, x, y, size, color, weight="bold", anchor="lt", max_w=None, alpha=1.0):
    s = str(s)
    if not s:
        return dst
    size = int(size)
    if max_w is not None:
        s, size = _fit_text(s, size, weight, int(max_w))
    sp = text_sprite(s, size, tuple(int(c) for c in color[:3]), weight)
    h, w = sp.shape[:2]
    ax, ay = anchor[0], anchor[1]
    px = x - (w // 2 if ax == "m" else w if ax == "r" else 0)
    py = y - (h // 2 if ay == "m" else h if ay == "b" else 0)
    return blit(dst, sp, px, py, alpha)


# ---- shapes --------------------------------------------------------------------------------------
def _new(w, h):
    return Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))


def _finish(img, w, h):
    img = img.resize((w, h), Image.BOX)
    a = np.asarray(img)
    return _ro(np.ascontiguousarray(a[..., [2, 1, 0, 3]]))  # RGBA -> BGRA


def _rr(d, box, r, fill, border, bw):
    """rounded rect on the supersampled canvas; box in final px (x0, y0, x1, y1 exclusive)."""
    x0, y0, x1, y1 = [v * SS for v in box]
    r = max(0, r * SS)
    ee = (x1 - 1, y1 - 1)
    if border is not None and bw > 0:
        d.rounded_rectangle([x0, y0, ee[0], ee[1]], r, fill=_rgba(border))
        b = bw * SS
        d.rounded_rectangle([x0 + b, y0 + b, ee[0] - b, ee[1] - b], max(0, r - b),
                            fill=_rgba(fill) if fill is not None else (0, 0, 0, 0))
    elif fill is not None:
        d.rounded_rectangle([x0, y0, ee[0], ee[1]], r, fill=_rgba(fill))


def _rr_image(w, h, box, r, fill, border, bw):
    img = _new(w, h)
    if border is not None and bw > 0 and fill is None:
        # outline only: draw border ring via mask subtraction
        ring_img = Image.new("L", img.size, 0)
        m = ImageDraw.Draw(ring_img)
        x0, y0, x1, y1 = [v * SS for v in box]
        b = bw * SS
        rr = max(0, r * SS)
        m.rounded_rectangle([x0, y0, x1 - 1, y1 - 1], rr, fill=255)
        m.rounded_rectangle([x0 + b, y0 + b, x1 - 1 - b, y1 - 1 - b], max(0, rr - b), fill=0)
        img.paste(Image.new("RGBA", img.size, _rgba(border)), (0, 0), ring_img)
    else:
        _rr(ImageDraw.Draw(img), box, r, fill, border, bw)
    return img


@lru_cache(maxsize=256)
def rounded_rect(w, h, radius, fill, border=None, border_w=0):
    w, h = max(1, int(w)), max(1, int(h))
    r = int(min(radius, w // 2, h // 2))
    return _finish(_rr_image(w, h, (0, 0, w, h), r, fill, border, int(border_w)), w, h)


def pill(w, h, fill, border=None, border_w=0):
    return rounded_rect(w, h, min(w, h) // 2, fill, border, border_w)


@lru_cache(maxsize=128)
def speech_bubble(w, h, fill, tail="left", border=None, border_w=0):
    w, h = max(2 * TAIL + 4, int(w)), max(TAIL + 8, int(h))
    lx = TAIL if tail == "left" else 0
    rx = w - TAIL if tail == "right" else w
    by = h - TAIL if tail == "down" else h
    r = min(14, (rx - lx) // 2, by // 2)
    img = _rr_image(w, h, (lx, 0, rx, by), r, fill, border, int(border_w))
    d = ImageDraw.Draw(img)
    col = _rgba(border if border is not None and border_w > 0 else fill)
    inner = _rgba(fill)
    if tail in ("left", "right"):
        ty = min(h - 4, max(r + TAIL, h // 2))
        if tail == "left":
            tri = [(lx + 1, ty - TAIL // 2), (0, ty + 2), (lx + 1, ty + TAIL // 2)]
        else:
            tri = [(rx - 1, ty - TAIL // 2), (w, ty + 2), (rx - 1, ty + TAIL // 2)]
    elif tail == "down":
        cx = min(w - r - TAIL, max(r + TAIL, w // 4))
        tri = [(cx - TAIL // 2, by - 1), (cx, h), (cx + TAIL // 2, by - 1)]
    else:
        tri = None
    if tri:
        d.polygon([(px * SS, py * SS) for px, py in tri], fill=col)
        if border is not None and border_w > 0:  # cover the seam where the tail joins the body
            if tail == "down":
                d.rectangle([(tri[0][0] + border_w) * SS, (by - border_w) * SS,
                             (tri[2][0] - border_w) * SS, (by + 1) * SS], fill=inner)
            else:
                xs = lx if tail == "left" else rx
                d.rectangle([(xs - border_w) * SS, (tri[0][1] + border_w) * SS,
                             (xs + border_w) * SS, (tri[2][1] - border_w) * SS], fill=inner)
    return _finish(img, w, h)


@lru_cache(maxsize=128)
def circle(radius, color):
    n = max(1, int(radius) * 2)
    img = _new(n, n)
    ImageDraw.Draw(img).ellipse([0, 0, n * SS - 1, n * SS - 1], fill=_rgba(color))
    return _finish(img, n, n)


@lru_cache(maxsize=128)
def ring(radius, thickness, color):
    n = max(2, int(radius) * 2)
    img = _new(n, n)
    ImageDraw.Draw(img).ellipse([0, 0, n * SS - 1, n * SS - 1], outline=_rgba(color),
                                width=max(1, int(thickness)) * SS)
    return _finish(img, n, n)


# ---- avatars -------------------------------------------------------------------------------------
@lru_cache(maxsize=64)
def robot_avatar(size, mood="idle"):
    n = int(size)
    S = n * SS
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    u = S / 100.0
    face = _rgba(AI)
    dark = _rgba(darken(AI, 0.55))
    light = _rgba(lighten(AI, 0.55))
    white = _rgba(WHITE)
    d.ellipse([0, 0, S - 1, S - 1], fill=_rgba(darken(AI, 0.7)))
    # antenna
    d.line([(50 * u, 22 * u), (50 * u, 12 * u)], fill=light, width=max(1, int(3 * u)))
    ball = light if mood != "thinking" else _rgba(HUMANS)
    if mood in ("speaking", "happy"):
        ball = _rgba(CORRECT)
    d.ellipse([44 * u, 5 * u, 56 * u, 17 * u], fill=ball)
    # head + ears
    d.rounded_rectangle([20 * u, 22 * u, 80 * u, 78 * u], 14 * u, fill=face)
    d.rounded_rectangle([13 * u, 40 * u, 20 * u, 58 * u], 3 * u, fill=light)
    d.rounded_rectangle([80 * u, 40 * u, 87 * u, 58 * u], 3 * u, fill=light)
    # visor
    d.rounded_rectangle([27 * u, 33 * u, 73 * u, 58 * u], 10 * u, fill=dark)
    lw = max(1, int(3.5 * u))
    for cx in (38, 62):
        if mood == "happy":
            d.arc([(cx - 6) * u, 40 * u, (cx + 6) * u, 56 * u], 200, 340, fill=white, width=lw)
        elif mood == "sad":
            d.ellipse([(cx - 4.5) * u, 42 * u, (cx + 4.5) * u, 54 * u], fill=white)
            d.line([((cx - 7) * u, (36 if cx == 38 else 40) * u),
                    ((cx + 7) * u, (40 if cx == 38 else 36) * u)], fill=light, width=lw)
        elif mood == "thinking":
            d.ellipse([(cx - 6) * u, 40 * u, (cx + 6) * u, 54 * u], fill=white)
            d.ellipse([(cx + 0.5) * u, 41 * u, (cx + 5.5) * u, 47 * u], fill=dark)
        else:
            d.ellipse([(cx - 5.5) * u, 41 * u, (cx + 5.5) * u, 54 * u], fill=white)
            d.ellipse([(cx - 2.5) * u, 45 * u, (cx + 2.5) * u, 51 * u], fill=dark)
    # mouth
    if mood == "speaking":
        d.rounded_rectangle([40 * u, 62 * u, 60 * u, 73 * u], 5 * u, fill=dark)
    elif mood == "happy":
        d.arc([38 * u, 56 * u, 62 * u, 74 * u], 15, 165, fill=dark, width=lw)
    elif mood == "sad":
        d.arc([38 * u, 66 * u, 62 * u, 82 * u], 195, 345, fill=dark, width=lw)
    elif mood == "thinking":
        d.line([(42 * u, 68 * u), (58 * u, 66 * u)], fill=dark, width=lw)
    else:
        d.line([(42 * u, 67 * u), (58 * u, 67 * u)], fill=dark, width=lw)
    if mood == "thinking":
        for i, cx in enumerate((70, 78, 86)):
            r = (2 + i * 0.6) * u
            d.ellipse([cx * u - r, (22 - i * 5) * u - r, cx * u + r, (22 - i * 5) * u + r], fill=light)
    return _finish(img, n, n)


@lru_cache(maxsize=64)
def human_avatar(size, color, initial="?"):
    n = int(size)
    S = n * SS
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse([0, 0, S - 1, S - 1], fill=_rgba(darken(color, 0.35)))
    d.ellipse([S * 0.06, S * 0.06, S * 0.94, S * 0.94], fill=_rgba(color))
    ch = (str(initial) or "?")[0].upper()
    d.text((S / 2, S / 2), ch, font=font(int(n * 0.52 * SS), "bold"),
           fill=_rgba(BLACK if _lum(color) > 140 else WHITE), anchor="mm")
    return _finish(img, n, n)


def _lum(c):
    return 0.114 * c[0] + 0.587 * c[1] + 0.299 * c[2]


# ---- frames / meters -----------------------------------------------------------------------------
@lru_cache(maxsize=64)
def _round_mask(w, h, radius):
    m = rounded_rect(w, h, radius, WHITE)
    return _ro(np.ascontiguousarray(m[..., 3]))


def fit_frame(dst, frame, rect, radius=0, mode="cover", bg=None):
    """Resize BGR `frame` into rect=(x, y, w, h) of `dst`, aspect kept, in place.
    mode "cover" crops the overflow; "contain" letterboxes (bars filled with `bg`, or left alone if None)."""
    x, y, w, h = [int(v) for v in rect]
    if w <= 0 or h <= 0 or frame is None or frame.size == 0:
        return dst
    fh, fw = frame.shape[:2]
    if mode == "contain":
        sc = min(w / fw, h / fh)
        nw, nh = max(1, round(fw * sc)), max(1, round(fh * sc))
        ox, oy = (w - nw) // 2, (h - nh) // 2
        if bg is not None:
            blit(dst, rounded_rect(w, h, radius, bg), x, y)
        x, y, w, h = x + ox, y + oy, nw, nh
        src = frame
        radius = min(radius, w // 2, h // 2)
    else:
        sc = max(w / fw, h / fh)
        cw, ch = min(fw, round(w / sc)), min(fh, round(h / sc))
        cx0, cy0 = (fw - cw) // 2, (fh - ch) // 2
        src = frame[cy0:cy0 + ch, cx0:cx0 + cw]
    interp = cv2.INTER_AREA if src.shape[1] > w else cv2.INTER_LINEAR
    patch = cv2.resize(src, (w, h), interpolation=interp)
    H, W = dst.shape[:2]
    if radius <= 0:
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
        if x1 > x0 and y1 > y0:
            dst[y0:y1, x0:x1] = patch[y0 - y:y1 - y, x0 - x:x1 - x]
        return dst
    bgra = np.empty((h, w, 4), np.uint8)
    bgra[..., :3] = patch
    bgra[..., 3] = _round_mask(w, h, int(radius))
    return blit(dst, bgra, x, y)


def meter(dst, rect, frac, color, bg=None):
    x, y, w, h = [int(v) for v in rect]
    if w <= 0 or h <= 0:
        return dst
    blit(dst, pill(w, h, bg if bg is not None else PANEL_RAISED), x, y)
    f = min(1.0, max(0.0, float(frac)))
    if f > 0:
        fw = max(h, int(round(w * f)))
        blit(dst, pill(min(fw, w), h, tuple(color)), x, y)
    return dst
