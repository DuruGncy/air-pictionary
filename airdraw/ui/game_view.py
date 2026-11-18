"""Game-style shared window: HUMANS vs AI (replaces the plain ``GuesserView`` canvas).

``GameView.render(...)`` returns a BGR uint8 frame: a versus bar (team scores, pips to first-to-N, round
number and clock), an AI panel (robot avatar, certainty meter, the words the AI said out loud), a human panel
(the guesser's live video tile with a speaking ring and what they said), the drawing stage (the drawer's
camera with the strokes, or a paper canvas) with a strip below it (who draws, card number, key bar), and
the scenes title / intro / result / match_end drawn instead of / over the stage.
``render_word_card(word, card_no)`` is the drawer's small PRIVATE window and ``render_word_strip(word=...)``
the call-mode strip below ONE copy of the frame (routed by airdraw.game.session_ui.compose_call_views): the
only two functions here that take the secret word. ``GameView.render`` never does.

Leak-safety by construction. The view reads ONLY these inputs (everything else is never looked at):
  public_info  (Game.public_round_info): state, timed, elapsed, time_left, duration, timer_frac, result,
               score_humans (fallback score_friend), score_ai, card_no (int only),
               ai_said[*].label / .t_ms / .correct (entries with correct=True are dropped unless
               state == "result"), ai_conf and ai_thinking (a bare bool: the AI decided on a word and
               says it after its reaction delay) only while state == "playing",
               target  -> ONLY when state == "result".   ai_label / ai_history are never read.
  match        phase, round_no, first_to, t_phase_ms, intro_seconds_left, drawer_name, guesser_name,
               winner, rounds[*].{round_no, outcome, word, duration_s, drawer, guesser, ai_wrong},
               fastest.{round_no, who, word, duration_s}. ``rounds`` / ``fastest`` (finished rounds, public)
               are ignored while public state == "playing" and only drawn in result / match_end.
  people       drawer, guesser (fallback names when match is None)
  human_said   [*].text / .t_ms / .correct (t_ms on the round clock like ai_said)
  voice_ui     enabled, speaking, level; last_text / last_correct only when human_said is None
  scoreboard   speaker only (scoreboard_spec), as the guesser-name fallback
  countdown    countdown_spec() (seconds, next drawer's name, paused)
  keys         keys_spec() (static strings)
  difficulty   the AI level name, kept only if it is one of airdraw.game.difficulty.names() (a constant)
  strokes / camera / guesser_cam / frame_size: pixels and geometry only.
All of it is reduced to hashable spec tuples first (``_inputs``); every panel is drawn from its spec only.

Animation is a pure function of ``now_ms`` and the timestamps in the inputs (round clock = ``elapsed``;
scene clock = ``match["t_phase_ms"]``); nothing reads a clock. Without ``t_phase_ms`` (no match) the
result-scene animations show their end state.

Caching: the frame = a base layer (background + panel frames, per layout) + disjoint parts. A cached part is
redrawn (onto a copy of the base under it) only when its key = (rect, spec) changes, then copied into the
output; animation values enter specs quantised, so idle panels never redraw. LIVE parts (camera stage,
guesser video tile, confetti) are restored from the base and redrawn every call, after the cached parts.
A long-lived GameView therefore gives exactly the pixels of a fresh one for the same final inputs.
``render`` returns an internal buffer that the next call overwrites (copy it to keep it); ``version``
increases only when the returned image changed (skip ``imshow`` when it did not).
"""
from __future__ import annotations

import math
from functools import lru_cache
from types import SimpleNamespace

import cv2
import numpy as np

from airdraw.game.difficulty import names as _level_names
from airdraw.tracking.drawing import render_strokes
from airdraw.ui import anim as A
from airdraw.ui import theme as T
from airdraw.ui.dashboard import (G_TOP_H, _canvas_geometry, _canvas_rect, _clock_text, _scale_stroke,
                                  countdown_spec, countdown_text, keys_spec, scoreboard_spec)

PHASES = ("title", "intro", "playing", "result", "match_end")
OUTCOMES = ("ai", "friend", "time_up", "skipped")
MAX_SAID = 12          # said words kept per side (older ones collapse into chips / scroll off)
MAX_ROUNDS = 30
MIN_W, MIN_H = 480, 270  # below this the frame is rendered at a larger size and scaled down
PAPER = (236, 241, 245)  # canvas colour without a camera (BGR, warm white)
PAPER_INK = (150, 140, 132)
TITLE = "AIR PICTIONARY"
THINK_MS = 300  # "thinking" dots step (the AI decided on a word and waits for its reaction delay)
LIVE = None  # part key of a part redrawn every call


# ---- whitelist -----------------------------------------------------------------------------------
def _num(v):
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _int(v):
    f = _num(v)
    return None if f is None else int(f)


def _text(v, n):
    if v is None:
        return None
    s = " ".join(str(v).split())[:n]
    return s or None


def _name(v):
    return _text(v, 16)


def _seq(v):
    return list(v) if isinstance(v, (list, tuple)) else []


def _public(public_info):
    """public_info -> namespace of the whitelisted fields (see the module docstring)."""
    info = public_info if isinstance(public_info, dict) else None
    g = (info or {}).get
    st = g("state")
    st = st if st in ("idle", "playing", "result") else None
    said = []
    for e in _seq(g("ai_said"))[-4 * MAX_SAID:]:
        if not isinstance(e, dict):
            continue
        lab = _text(e.get("label"), 24)
        corr = bool(e.get("correct"))
        if lab is None or (corr and st != "result"):  # a correct word only exists in RESULT
            continue
        said.append((lab, _num(e.get("t_ms")), corr))
    sh = _int(g("score_humans"))
    sh = _int(g("score_friend")) if sh is None else sh
    card = g("card_no")
    card = int(card) if isinstance(card, (int, np.integer)) and not isinstance(card, bool) else None
    tl = _num(g("time_left"))
    frac = _num(g("timer_frac"))
    if tl is not None and frac is None:
        dur = _num(g("duration"))
        frac = tl / dur if dur else 0.0
    conf = _num(g("ai_conf")) if st == "playing" else None
    thinking = st == "playing" and g("ai_thinking") is True
    res = g("result") if st == "result" and g("result") in OUTCOMES else None
    return SimpleNamespace(
        present=info is not None, state=st, elapsed=max(0.0, _num(g("elapsed")) or 0.0),
        timed=tl is not None, time_left=None if tl is None else max(0.0, tl),
        frac=None if frac is None else min(1.0, max(0.0, frac)),
        result=res, score_h=sh, score_ai=_int(g("score_ai")), card=card, said=tuple(said[-MAX_SAID:]),
        conf=None if conf is None else min(1.0, max(0.0, conf)), thinking=thinking,
        target=_text(g("target"), 24) if st == "result" else None)  # the ONLY read of the word


def _match(match, state):
    if not isinstance(match, dict):
        return None
    g = match.get
    rounds, fastest = (), None
    if state != "playing":  # finished rounds are public, but never even looked at while playing
        rs = []
        for r in _seq(g("rounds"))[-MAX_ROUNDS:]:
            if not isinstance(r, dict):
                continue
            rs.append((_int(r.get("round_no")), r.get("outcome") if r.get("outcome") in OUTCOMES else None,
                       _text(r.get("word"), 24), _num(r.get("duration_s")), _name(r.get("drawer")),
                       _name(r.get("guesser")),
                       tuple(w for w in (_text(x, 24) for x in _seq(r.get("ai_wrong"))[:12]) if w)))
        rounds = tuple(rs)
        f = g("fastest")
        if isinstance(f, dict) and f.get("who") in ("humans", "ai"):
            fastest = (_int(f.get("round_no")), f.get("who"), _text(f.get("word"), 24), _num(f.get("duration_s")))
    ft = _int(g("first_to"))
    rn = _int(g("round_no"))
    il = _int(g("intro_seconds_left"))
    return SimpleNamespace(
        phase=g("phase") if g("phase") in PHASES else None, round_no=rn if rn and rn > 0 else None,
        first_to=None if ft is None or ft <= 0 else min(10, ft), t_phase=_num(g("t_phase_ms")),
        intro_left=None if il is None else max(0, il), drawer=_name(g("drawer_name")),
        guesser=_name(g("guesser_name")), winner=g("winner") if g("winner") in ("humans", "ai") else None,
        rounds=rounds, fastest=fastest)


def _human(human_said, voice_ui):
    out = []
    if human_said is not None:
        for e in _seq(human_said)[-4 * MAX_SAID:]:
            if isinstance(e, dict):
                t = _text(e.get("text"), 60)
                if t:
                    out.append((t, _num(e.get("t_ms")), bool(e.get("correct"))))
    elif isinstance(voice_ui, dict) and _text(voice_ui.get("last_text"), 60):
        out.append((_text(voice_ui.get("last_text"), 60), None, bool(voice_ui.get("last_correct"))))
    return tuple(out[-MAX_SAID:])


def _voice(voice_ui):
    if not isinstance(voice_ui, dict):
        return None
    return (bool(voice_ui.get("enabled")), bool(voice_ui.get("speaking")), max(0.0, _num(voice_ui.get("level")) or 0.0))


def _frame(f):
    if not isinstance(f, np.ndarray) or f.size == 0 or f.dtype != np.uint8:
        return None
    if f.ndim == 2:
        return cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
    if f.ndim == 3 and f.shape[2] == 3:
        return f
    if f.ndim == 3 and f.shape[2] == 4:
        return np.ascontiguousarray(f[..., :3])
    return None


def _safe(fn, v):
    try:
        return fn(v)
    except (TypeError, ValueError, AttributeError, OverflowError):
        return None


def _q(v, step):
    return round(round(float(v) / step) * step, 4)


def _fs(u, s):
    return max(9, int(round(s * u)))


def _px(u, s):
    return max(1, int(round(s * u)))


def _fit(s, size, max_w, weight="bold"):
    """(s2, size2, width) as draw_text(max_w=...) would draw it."""
    s2, sz = T._fit_text(str(s), int(size), weight, max(1, int(max_w)))
    return s2, sz, T.text_size(s2, sz, weight)[0]


def _initial(name):
    return (name or "?")[0].upper()


def _scene_clock(c):
    return None if c.m is None or c.m.t_phase is None else c.now - c.m.t_phase


# ---- small drawing helpers -----------------------------------------------------------------------
@lru_cache(maxsize=64)
def _corner_masks(r):
    m = T._round_mask(2 * r, 2 * r, r).astype(np.float32) / 255.0
    q = [np.ascontiguousarray(m[:r, :r]), np.ascontiguousarray(m[:r, r:]),
         np.ascontiguousarray(m[r:, :r]), np.ascontiguousarray(m[r:, r:])]
    return tuple((a, np.ascontiguousarray(1.0 - a)) for a in q)


def _round_corners(view, under, r):
    """Blend the four r x r corners of ``view`` with ``under`` (same shape) through a rounded mask."""
    h, w = view.shape[:2]
    r = int(min(r, w // 2, h // 2))
    if r <= 0:
        return
    for (ys, xs), (m, im) in zip(((slice(0, r), slice(0, r)), (slice(0, r), slice(w - r, w)),
                                  (slice(h - r, h), slice(0, r)), (slice(h - r, h), slice(w - r, w))),
                                 _corner_masks(r)):
        view[ys, xs] = cv2.blendLinear(np.ascontiguousarray(view[ys, xs]), np.ascontiguousarray(under[ys, xs]),
                                       m, im)


def _paste_round(view, img, x, y, r):
    """Opaque ``img`` into ``view`` at (x, y) with rounded corners (blended with what is under them)."""
    h, w = img.shape[:2]
    H, W = view.shape[:2]
    x, y = int(x), int(y)
    if x < 0 or y < 0 or x + w > W or y + h > H:
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        if x1 > x0 and y1 > y0:
            view[y0:y1, x0:x1] = img[y0 - y:y1 - y, x0 - x:x1 - x]
        return
    under = view[y:y + h, x:x + w].copy()
    view[y:y + h, x:x + w] = img
    _round_corners(view[y:y + h, x:x + w], under, r)


def _blit_band(dst, sp, x, y, band):
    """Blit only the outer ``band`` px frame of a sprite whose interior is fully transparent (outlines):
    the same pixels as a full blit, at a fraction of the cost."""
    h, w = sp.shape[:2]
    b = int(min(band, h // 2, w // 2))
    if b <= 0 or 2 * b >= min(h, w):
        T.blit(dst, sp, x, y)
        return
    T.blit(dst, sp[:b], x, y)
    T.blit(dst, sp[h - b:], x, y + h - b)
    T.blit(dst, sp[b:h - b, :b], x, y + b)
    T.blit(dst, sp[b:h - b, w - b:], x + w - b, y + b)


@lru_cache(maxsize=8)
def _stage_fill(w, h):
    img = _fill(w, h, T.STAGE)
    img.flags.writeable = False
    return img


def _dim(view):
    """Darken towards the STAGE colour (the stage behind a scene card)."""
    h, w = view.shape[:2]
    view[:] = cv2.addWeighted(view, 0.34, _stage_fill(w, h), 0.66, 0.0)


def _panel(img, rect, r, fill=T.PANEL, border=T.OUTLINE, accent=None, u=1.0):
    x, y, w, h = rect
    if w < 4 or h < 4:
        return
    T.blit(img, T.rounded_rect(w, h, r, fill, border, 1), x, y)
    if accent is not None:
        aw, ah = max(4, w - 2 * r), _px(u, 4)
        T.blit(img, T.pill(aw, ah, accent), x + (w - aw) // 2, y + _px(u, 4))


def _fill(W, H, color):
    img = np.empty((H, W, 3), np.uint8)
    img[0, 0] = color
    img[0, :] = img[0, 0]
    img[:] = img[0]
    return img


def _xmark(img, cx, cy, s, color, th):
    s = max(2, int(s))
    cv2.line(img, (cx - s, cy - s), (cx + s, cy + s), color, th, cv2.LINE_AA)
    cv2.line(img, (cx - s, cy + s), (cx + s, cy - s), color, th, cv2.LINE_AA)


# ---- layout --------------------------------------------------------------------------------------
@lru_cache(maxsize=16)
def _layout(W, H):
    u = min(W / 1280.0, H / 720.0)
    p, g = max(4, round(14 * u)), max(4, round(12 * u))
    bar = (p, max(3, round(10 * u)), W - 2 * p, round(72 * u))
    top = bar[1] + bar[3] + g
    bottom = H - p
    side_w = min(round(340 * u), int(W * 0.4))
    avail = bottom - top
    ai_h = min(round(268 * u), max(40, (avail - g) // 2))
    ai = (p, top, side_w, ai_h)
    hum = (p, top + ai_h + g, side_w, bottom - (top + ai_h + g))
    sx = p + side_w + g
    strip_h = round(64 * u)
    stage = (sx, top, W - sx - p, max(20, bottom - strip_h - g - top))
    strip = (sx, bottom - strip_h, W - sx - p, strip_h)
    ip = round(14 * u)
    iw = side_w - 2 * ip
    ax, ay = ai[0] + ip, ai[1] + ip
    ai_head = (ax, ay, iw, round(28 * u))
    ai_say = (ax, ay + round(34 * u), iw, round(80 * u))
    ai_meter = (ax, ay + round(122 * u), iw, round(36 * u))
    ai_chips = (ax, ay + round(166 * u), iw, ai[1] + ai[3] - ip - (ay + round(166 * u)))
    hx, hy = hum[0] + ip, hum[1] + ip
    h_head = (hx, hy, iw, round(28 * u))
    rm = round(8 * u)
    tw = iw - 2 * rm
    th = round(tw * 9 / 16)
    havail = hum[3] - 2 * ip - round(34 * u) - round(8 * u)
    th_max = havail - round(90 * u) - 2 * rm
    if th > th_max:
        th = max(8, th_max)
        tw = min(tw, round(th * 16 / 9))
    ring = (hx, hy + round(34 * u), iw, th + 2 * rm)
    tile_local = ((iw - tw) // 2, rm, tw, th)
    tile = (ring[0] + tile_local[0], ring[1] + rm, tw, th)
    by = ring[1] + ring[3] + round(8 * u)
    h_bub = (hx, by, iw, hum[1] + hum[3] - ip - by)
    return SimpleNamespace(u=u, p=p, g=g, bar=bar, ai=ai, hum=hum, stage=stage, strip=strip, ai_head=ai_head,
                           ai_say=ai_say, ai_meter=ai_meter, ai_chips=ai_chips, h_head=h_head, ring=ring,
                           tile_local=tile_local, tile=tile, h_bub=h_bub, r=round(18 * u), tile_r=round(12 * u),
                           cam_r=round(14 * u))


def _ok(rect):
    return rect[2] >= 4 and rect[3] >= 4


# ---- part drawers (each draws ONLY from its spec) -------------------------------------------------
def _draw_vs_side(v, spec):
    side, score, first_to, bump_s, u = spec
    h, w = v.shape[:2]
    left = side == "humans"
    col = T.HUMANS if left else T.AI
    label = "HUMANS" if left else "AI"
    fs = _fs(u, 22)
    pw, ph = T.text_size(label, fs)[0] + _px(u, 28), min(h - 4, _px(u, 40))
    m = _px(u, 16)
    cy = h // 2
    px = m if left else w - m - pw
    T.blit(v, T.pill(pw, ph, col), px, cy - ph // 2)
    T.draw_text(v, label, px + pw // 2, cy, fs, T.STAGE, anchor="mm")
    dfs = _fs(u, 50)
    slot = T.text_size("00", dfs)[0]
    gap = _px(u, 16)
    dx = px + pw + gap + slot // 2 if left else px - gap - slot // 2
    T.draw_text(v, str(score), dx, cy - _px(u, 2), max(9, int(round(dfs * bump_s))), T.TEXT, anchor="mm")
    if first_to:
        r, step = max(3, _px(u, 7)), _px(u, 22)
        x0 = dx + slot // 2 + gap + r if left else dx - slot // 2 - gap - r
        for i in range(first_to):
            cx = x0 + i * step if left else x0 - i * step
            sp = T.circle(r, col) if i < score else T.ring(r, max(1, _px(u, 2)), T.OUTLINE)
            T.blit(v, sp, cx - r, cy - r)


def _draw_vs_centre(v, spec):
    round_txt, main, col, frac, u = spec
    h, w = v.shape[:2]
    cx = w // 2
    if round_txt:
        T.draw_text(v, round_txt, cx, _px(u, 6), _fs(u, 15), T.MUTED, anchor="mt", max_w=w - 8)
        T.draw_text(v, main, cx, h // 2 + _px(u, 9), _fs(u, 34), col, anchor="mm", max_w=w - 8)
    else:
        T.draw_text(v, main, cx, h // 2, _fs(u, 38), col, anchor="mm", max_w=w - 8)
    if frac is not None:
        bw = min(w - 16, _px(u, 120))
        T.meter(v, (cx - bw // 2, h - _px(u, 11), bw, _px(u, 5)), frac, col)


def _draw_ai_head(v, spec):
    status, level, hot, u = spec
    h, w = v.shape[:2]
    fs = _fs(u, 24)
    T.draw_text(v, "AI", 0, h // 2, fs, T.AI, anchor="lm")
    x = T.text_size("AI", fs)[0] + _px(u, 8)
    if level:  # small, unobtrusive level tag next to the name
        lfs = _fs(u, 12)
        lw, lh = T.text_size(level.upper(), lfs)[0] + _px(u, 14), min(h - 2, _px(u, 20))
        T.blit(v, T.pill(lw, lh, T.PANEL, T.OUTLINE, 1), x, (h - lh) // 2)
        T.draw_text(v, level.upper(), x + lw // 2, h // 2, lfs, T.MUTED, anchor="mm")
        x += lw + _px(u, 8)
    if status:
        T.draw_text(v, status, w, h // 2, _fs(u, 15), T.AI if hot else T.MUTED, "bold" if hot else "regular",
                    anchor="rm", max_w=max(8, min(w * 0.7, w - x)))


def _draw_ai_say(v, spec):
    mood, kind, word, dx, s, strike, u = spec
    h, w = v.shape[:2]
    av = min(h, _px(u, 76))
    T.blit(v, T.robot_avatar(av, mood), 0, (h - av) // 2)
    if kind is None:
        return
    bx0 = av + _px(u, 8)
    bw0, bh0 = w - bx0, min(h, _px(u, 58))
    bw, bh = max(2 * T.TAIL + 4, int(round(bw0 * s))), max(T.TAIL + 8, int(round(bh0 * s)))
    x, y = bx0 + dx, (h - bh) // 2
    if kind == "correct":
        fill, border, tcol, text, fs = T.CORRECT, None, T.STAGE, f"{word.upper()}!", _fs(u, 30)
    elif kind == "wrong":
        fill, border, tcol, text, fs = T.PANEL_RAISED, T.WRONG, T.TEXT, f"{word}?", _fs(u, 28)
    elif kind == "react":  # result mood line: the AI did not win
        fill, border, tcol, text, fs = T.PANEL_RAISED, T.OUTLINE, T.MUTED, word, _fs(u, 24)
    elif kind == "think":  # decided, waiting for its reaction delay: three dots, one lit (strike = phase)
        T.blit(v, T.speech_bubble(bw, bh, T.PANEL_RAISED, "left", T.AI, 2), x, y)
        r = max(2, _px(u, 6))
        cx0, cy = x + T.TAIL + (bw - T.TAIL) // 2, y + bh // 2
        for i in range(3):
            lit = i == int(strike)
            rr = r + (max(1, _px(u, 2)) if lit else 0)
            T.blit(v, T.circle(rr, T.AI if lit else T.mix(T.AI, T.PANEL_RAISED, 0.6)),
                   cx0 + (i - 1) * 3 * r - rr, cy - rr)
        return
    else:  # "wait": nothing said yet
        fill, border, tcol, text, fs = T.PANEL_RAISED, T.OUTLINE, T.MUTED, "…", _fs(u, 28)
    T.blit(v, T.speech_bubble(bw, bh, fill, "left", border, 2 if border else 0), x, y)
    fs = max(9, int(round(fs * min(s, 1.0))))
    xm = _px(u, 24) if kind == "wrong" else 0  # room for the red X before a wrong word
    maxw = bw - T.TAIL - _px(u, 22) - xm
    tx, ty = x + T.TAIL + (bw - T.TAIL) // 2 + xm // 2, y + bh // 2
    s2, sz, tw = _fit(text, fs, maxw)
    T.draw_text(v, s2, tx, ty, sz, tcol, anchor="mm")
    if kind == "wrong" and strike > 0:  # the X pops in (strike = 0..1 progress); the word stays readable
        _xmark(v, tx - tw // 2 - _px(u, 14), ty, max(2, int(round(_px(u, 8) * (0.4 + 0.6 * strike)))), T.WRONG,
               max(2, _px(u, 3)))


def _draw_ai_meter(v, spec):
    fill_px, thr_px, pct, hot, u = spec
    h, w = v.shape[:2]
    fs = _fs(u, 13)
    T.draw_text(v, "CERTAINTY", 0, 0, fs, T.MUTED, anchor="lt")
    if pct:
        T.draw_text(v, pct, T.text_size("CERTAINTY", fs)[0] + _px(u, 6), 0, fs, T.AI if hot else T.TEXT,
                    anchor="lt")
    bh = max(4, _px(u, 12))
    by = h - bh - _px(u, 4)
    T.blit(v, T.pill(w, bh, T.PANEL_RAISED), 0, by)
    if fill_px:
        T.blit(v, T.pill(max(bh, fill_px), bh, T.AI if hot else T.mix(T.AI, T.PANEL, 0.45)), 0, by)
    if thr_px is not None:
        cv2.rectangle(v, (thr_px - 1, by - _px(u, 4)), (thr_px, by + bh + _px(u, 3)), T.TEXT, -1)


def _chip_layout(items, w, rows, fs, ch, padx, gap, xw):
    """Largest suffix of ``items`` (+ a "+k" chip for the dropped ones) that flows into ``rows`` rows.
    A chip that does not fit the rest of the last row is shrunk to it (its text gets an ellipsis)."""
    def width(t):
        return min(w, T.text_size(t, fs)[0] + 2 * padx + xw)

    n = len(items)
    minw = 2 * padx + xw + 3 * fs
    for k in range(n, -1, -1):
        cells = ([("+%d" % (n - k), None)] if k < n else []) + list(items[n - k:])
        pos, x, row = [], 0, 0
        ok = True
        for t, kind in cells:
            cw = (min(w, T.text_size(t, fs)[0] + 2 * padx + (0 if kind else xw)) if kind is not None
                  else min(w, T.text_size(t, fs)[0] + 2 * padx))
            if x and x + cw > w:
                if row + 1 < rows:
                    row, x = row + 1, 0
                elif kind is not None and w - x >= minw:
                    cw = w - x
                else:
                    ok = False
                    break
            pos.append((t, kind, x, row * (ch + gap), cw))
            x += cw + gap
        if ok:
            return pos
    return []


def _draw_chips(v, spec):
    items, who, u, hint = spec  # items: ((text, correct), ...) oldest first; hint: text when there are no items
    h, w = v.shape[:2]
    ch, fs, gap, padx = _px(u, 28), _fs(u, 15), _px(u, 6), _px(u, 10)
    if not items and hint:
        T.draw_text(v, hint, w // 2, min(h // 2, _px(u, 26)), _fs(u, 16), T.MUTED, "regular", anchor="mm",
                    max_w=w - 2 * padx)
        return
    if h < ch:
        return
    rows = max(1, (h + gap) // (ch + gap))
    xw = _px(u, 14)  # red X before a wrong word, for both sides
    for t, kind, x, y, cw in _chip_layout(tuple((t, c) for t, c in items), w, rows, fs, ch, padx, gap, xw):
        if kind is None:  # "+k" (older words that scrolled off)
            T.blit(v, T.pill(cw, ch, T.PANEL, T.OUTLINE, 1), x, y)
            T.draw_text(v, t, x + cw // 2, y + ch // 2, fs, T.MUTED, anchor="mm")
            continue
        if kind:  # correct
            T.blit(v, T.pill(cw, ch, T.CORRECT), x, y)
            T.draw_text(v, t, x + cw // 2, y + ch // 2, fs, T.STAGE, anchor="mm", max_w=cw - 2 * padx)
            continue
        T.blit(v, T.pill(cw, ch, T.PANEL_RAISED, T.mix(T.WRONG, T.PANEL, 0.35), 1), x, y)
        tx = x + padx + xw
        s2, sz, tw = _fit(t, fs, cw - 2 * padx - xw)
        T.draw_text(v, s2, tx, y + ch // 2, sz, T.MUTED, anchor="lm")
        _xmark(v, x + padx + xw // 2 - 1, y + ch // 2, _px(u, 4), T.WRONG, max(1, _px(u, 2)))


def _draw_h_head(v, spec):
    name, mic, u = spec
    h, w = v.shape[:2]
    s2, sz, nw = _fit(name, _fs(u, 22), w * 0.55)
    T.draw_text(v, s2, 0, h // 2, sz, T.HUMANS, anchor="lm")
    T.draw_text(v, "guesses", nw + _px(u, 4), h // 2 + _px(u, 1), _fs(u, 18), T.MUTED, "regular", anchor="lm")
    if mic:
        T.draw_text(v, mic, w, h // 2, _fs(u, 14), T.MUTED, "regular", anchor="rm", max_w=w * 0.3)


def _draw_ring(v, spec):
    has_cam, initial, inten, u, tile, r = spec
    tx, ty, tw, th = tile
    if not has_cam:
        T.blit(v, T.rounded_rect(tw, th, r, T.PANEL_RAISED), tx, ty)
        av = max(8, int(th * 0.62))
        T.blit(v, T.human_avatar(av, T.HUMANS, initial), tx + (tw - av) // 2, ty + (th - av) // 2)
    gap = _px(u, 3)
    thr = max(1, int(round(_px(u, 2) + 3 * u * inten)))
    col = T.mix(T.OUTLINE, T.HUMANS, 0.3 + 0.7 * inten) if inten > 0 else T.OUTLINE
    o = gap + thr
    R = r + o
    sp = T.rounded_rect(tw + 2 * o, th + 2 * o, R, None, col, thr)
    _blit_band(v, sp, tx - o, ty - o, R + 2)


def _draw_h_bubbles(v, spec):
    kind, text, s, older, u = spec
    h, w = v.shape[:2]
    bh = min(h, _px(u, 50))
    two = kind == "hint" and "\n" in text and h >= _px(u, 76)
    if two:
        bh = min(h, _px(u, 78))
    y_chips = 0
    if kind is not None:
        bw = max(2 * T.TAIL + 4, int(round(w * s)))
        bhs = max(T.TAIL + 8, int(round(bh * s)))
        if kind == "correct":
            fill, border, tcol = T.CORRECT, None, T.STAGE
        elif kind == "wrong":
            fill, border, tcol = T.PANEL_RAISED, T.mix(T.WRONG, T.PANEL, 0.35), T.MUTED
        elif kind == "speaking":
            fill, border, tcol = T.PANEL_RAISED, T.HUMANS, T.HUMANS
        else:  # hint
            fill, border, tcol = T.PANEL, T.OUTLINE, T.MUTED
        sp = T.speech_bubble(bw, bhs, fill, "down", border, 2 if border else 0)[::-1]  # tail up, at the tile
        x = (w - bw) // 2 if s != 1.0 else 0
        T.blit(v, sp, x, 0)
        cy = T.TAIL + (bhs - T.TAIL) // 2
        weight = "regular" if kind == "hint" else "bold"
        fs = max(9, int(round((_fs(u, 17) if kind == "hint" else _fs(u, 21)) * min(1.0, s))))
        xm = _px(u, 18) if kind == "wrong" else 0
        if two:
            l1, _, l2 = text.partition("\n")
            T.draw_text(v, l1, x + bw // 2, cy - _px(u, 11), fs, T.TEXT, weight, anchor="mm",
                        max_w=bw - _px(u, 28))
            T.draw_text(v, l2, x + bw // 2, cy + _px(u, 15), _fs(u, 14), T.MUTED,
                        "regular", anchor="mm", max_w=bw - _px(u, 28))
            return
        s2, sz, tw = _fit(text, fs, bw - _px(u, 28) - xm, weight)
        T.draw_text(v, s2, x + bw // 2 + xm // 2, cy, sz, tcol, weight, anchor="mm")
        if kind == "wrong":
            _xmark(v, x + bw // 2 - tw // 2 - xm // 2 + _px(u, 2), cy, _px(u, 5), T.WRONG, max(1, _px(u, 2)))
        y_chips = bh + _px(u, 6)
    if older and h - y_chips >= _px(u, 28):
        _draw_chips(v[y_chips:], (older, "human", u, None))


def _keys_rows(keys, avail, u):
    """Pack 'k: label' entries into <= 2 rows that fit ``avail``: (font size, rows of (key, label, w))."""
    ents = []
    for k in keys:
        a, sep, b = str(k).partition(":")
        ents.append((a.strip(), b.strip()) if sep and a.strip() else (None, str(k).strip()))
    lo = _fs(u, 11)
    fs = _fs(u, 15)
    while True:
        sp = _px(u, 14) * fs // max(1, _fs(u, 15))
        rows, cur, cw = [], [], 0
        for key, lab in ents:
            kw = (max(T.text_size(key, fs)[1], T.text_size(key, fs)[0] + 8) + 5) if key else 0
            ew = kw + T.text_size(lab, fs, "regular")[0]
            if cur and cw + sp + ew > avail:
                rows.append(cur)
                cur, cw = [], 0
            cur.append((key, lab, ew))
            cw += (sp if cw else 0) + ew
        rows.append(cur)
        if len(rows) <= 2 or fs <= lo:
            return fs, sp, rows[:2]
        fs -= 1


def _draw_keys(v, keys, x0, x1, y0, y1, u, centre=False):
    avail = x1 - x0
    if avail < 40 or not keys:
        return
    fs, sp, rows = _keys_rows(keys, avail, u)
    lh = T.text_size("Hg", fs)[1] + _px(u, 3)
    ystart = y0 + ((y1 - y0) - lh * len(rows)) // 2
    for i, row in enumerate(rows):
        total = min(sum(e[2] for e in row) + sp * (len(row) - 1), avail)
        x = x0 + (avail - total) // 2 if centre else x1 - total
        cy = ystart + i * lh + lh // 2
        for key, lab, ew in row:
            if x + ew > x1 + 1:
                break
            kx = x
            if key:
                kh = T.text_size(key, fs)[1]
                kw = max(kh, T.text_size(key, fs)[0] + 8)
                T.blit(v, T.rounded_rect(kw, kh, max(2, kh // 4), T.PANEL_RAISED, T.OUTLINE, 1), x, cy - kh // 2)
                T.draw_text(v, key, x + kw // 2, cy, fs, T.TEXT, anchor="mm")
                kx = x + kw + 5
            T.draw_text(v, lab, kx, cy, fs, T.MUTED, "regular", anchor="lm")
            x += ew + sp


def _draw_strip(v, spec):
    drawer, card, paused, keys, u = spec
    h, w = v.shape[:2]
    pad, cy = _px(u, 16), h // 2
    x = pad
    if drawer:
        av = min(h - 8, _px(u, 36))
        T.blit(v, T.human_avatar(av, T.HUMANS, _initial(drawer)), x, cy - av // 2)
        x += av + _px(u, 10)
        s2, sz, nw = _fit(drawer, _fs(u, 22), _px(u, 170))
        T.draw_text(v, s2, x, cy, sz, T.HUMANS, anchor="lm")
        x += nw + _px(u, 4)
        T.draw_text(v, "draws", x, cy + _px(u, 1), _fs(u, 19), T.MUTED, "regular", anchor="lm")
        x += T.text_size("draws", _fs(u, 19), "regular")[0] + _px(u, 16)
    if card is not None:
        t = f"CARD {card}"
        fs = _fs(u, 17)
        pw, ph = T.text_size(t, fs)[0] + _px(u, 22), _px(u, 32)
        T.blit(v, T.pill(pw, ph, T.PANEL_RAISED, T.OUTLINE, 1), x, cy - ph // 2)
        T.draw_text(v, t, x + pw // 2, cy, fs, T.TEXT, anchor="mm")
        x += pw + _px(u, 16)
    if paused:
        T.draw_text(v, paused, x, cy, _fs(u, 17), T.HUMANS, anchor="lm")
        x += T.text_size(paused, _fs(u, 17))[0] + _px(u, 16)
    if keys:
        _draw_keys(v, keys, x + _px(u, 8), w - pad, 0, h, u)


# ---- stage overlays ------------------------------------------------------------------------------
@lru_cache(maxsize=16)
def _result_card(head, hcol, word, sub, cd, cw, ch, u):
    img = _fill(cw, ch, T.PANEL)
    r = _px(u, 22)
    T.blit(img, T.rounded_rect(cw, ch, r, None, hcol, max(2, _px(u, 3))), 0, 0)
    cx = cw // 2
    T.draw_text(img, head, cx, int(ch * 0.2), _fs(u, 46), hcol, anchor="mm", max_w=cw - _px(u, 40))
    if word:
        T.draw_text(img, "the word was", cx, int(ch * 0.39), _fs(u, 17), T.MUTED, "regular", anchor="mm")
        T.draw_text(img, word.upper(), cx, int(ch * 0.555), _fs(u, 54), T.TEXT, anchor="mm",
                    max_w=cw - _px(u, 40))
    if sub:
        T.draw_text(img, sub, cx, int(ch * 0.75), _fs(u, 20), T.MUTED, "regular", anchor="mm",
                    max_w=cw - _px(u, 40))
    if cd:
        T.draw_text(img, cd, cx, int(ch * 0.89), _fs(u, 18), T.HUMANS, anchor="mm", max_w=cw - _px(u, 40))
    img.setflags(write=False)
    return img, r


@lru_cache(maxsize=8)
def _simple_card(lines, cw, ch, u):
    img = _fill(cw, ch, T.PANEL)
    r = _px(u, 22)
    T.blit(img, T.rounded_rect(cw, ch, r, None, T.OUTLINE, max(1, _px(u, 2))), 0, 0)
    n = len(lines)
    for i, (t, size, col, weight) in enumerate(lines):
        T.draw_text(img, t, cw // 2, int(ch * (i + 1) / (n + 1)), _fs(u, size), col, weight, anchor="mm",
                    max_w=cw - _px(u, 32))
    img.setflags(write=False)
    return img, r


def _paste_card(view, img, r, s):
    h, w = view.shape[:2]
    if s != 1.0:
        nw, nh = max(8, int(round(img.shape[1] * s))), max(8, int(round(img.shape[0] * s)))
        img, r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR), max(1, int(r * s))
    ch, cw = img.shape[:2]
    if cw > w or ch > h:
        sc = min(w / cw, h / ch)
        img = cv2.resize(img, (max(1, int(cw * sc)), max(1, int(ch * sc))), interpolation=cv2.INTER_AREA)
        ch, cw = img.shape[:2]
        r = max(1, int(r * sc))
    _paste_round(view, img, (w - cw) // 2, (h - ch) // 2, r)


@lru_cache(maxsize=8)
def _particles(seed, w, h, color):
    return A.confetti(seed, 90, w, h, [color, T.lighten(color, 0.45), T.TEXT])


def _draw_colored_line(v, pieces, cx, cy):
    """Centred line of (text, size, colour, weight) pieces."""
    ws = [T.text_size(t, s, wt)[0] for t, s, c, wt in pieces]
    x = cx - sum(ws) // 2
    for (t, s, c, wt), pw in zip(pieces, ws):
        T.draw_text(v, t, x, cy, s, c, wt, anchor="lm")
        x += pw


def _draw_overlay(v, ov, conf=None):
    """Scene overlay on the stage; ``conf`` = (seed, colour, age_ms) confetti, drawn behind the cards."""
    if ov is None:
        return
    h, w = v.shape[:2]
    kind = ov[0]
    if kind == "hint":
        _, text, u = ov
        T.draw_text(v, text, w // 2, h // 2, _fs(u, 22), PAPER_INK, "regular", anchor="mm", max_w=w - 40)
        return
    _dim(v)
    if conf is not None:
        seed, col, a = conf
        A.draw_confetti(v, _particles(seed, w, h, col), a)
    if kind == "intro":
        _, round_txt, drawer, guesser, digit, s, u = ov
        cx = w // 2
        if round_txt:
            T.draw_text(v, round_txt, cx, int(h * 0.17), _fs(u, 42), T.TEXT, anchor="mm", max_w=w - 20)
        fs, fm = _fs(u, 26), _fs(u, 22)
        pieces = []
        if drawer:
            pieces += [(drawer, fs, T.HUMANS, "bold"), (" draws", fm, T.MUTED, "regular")]
        if guesser:
            pieces += [("   ·   " if drawer else "", fm, T.MUTED, "regular"), (guesser, fs, T.HUMANS, "bold"),
                       (" guesses", fm, T.MUTED, "regular")]
        if pieces:
            _draw_colored_line(v, pieces, cx, int(h * 0.31))
        R = max(10, int(min(_px(u, 92), h * 0.26) * s))
        cy = int(h * 0.64)
        T.blit(v, T.circle(R, T.PANEL), cx - R, cy - R)
        T.blit(v, T.ring(R, max(2, _px(u, 6)), T.HUMANS), cx - R, cy - R)
        T.draw_text(v, digit, cx, cy - _px(u, 4), max(9, int(_fs(u, 112 if len(digit) == 1 else 64) * s)),
                    T.TEXT, anchor="mm")
    elif kind == "result":
        _, head, hcol, word, sub, cd, s, u = ov
        cw, ch = min(w - _px(u, 40), _px(u, 640)), min(h - _px(u, 40), _px(u, 300))
        if cw > 20 and ch > 20:
            img, r = _result_card(head, hcol, word, sub, cd, cw, ch, u)
            _paste_card(v, img, r, s)
    elif kind == "idle":
        _, lines, u = ov
        cw, ch = min(w - _px(u, 40), _px(u, 520)), min(h - _px(u, 40), _px(u, 64) * (len(lines) + 1))
        if cw > 20 and ch > 20:
            img, r = _simple_card(lines, cw, ch, u)
            _paste_card(v, img, r, 1.0)


# ---- full scenes (title / match end) ---------------------------------------------------------------
def _scene_bg(W, H, lc, rc):
    img = _fill(W, H, T.STAGE)
    pts_l = np.array([[0, 0], [int(W * 0.56), 0], [int(W * 0.44), H], [0, H]], np.int32)
    pts_r = np.array([[int(W * 0.56), 0], [W, 0], [W, H], [int(W * 0.44), H]], np.int32)
    cv2.fillPoly(img, [pts_l], T.mix(T.STAGE, lc, 0.09), cv2.LINE_AA)
    cv2.fillPoly(img, [pts_r], T.mix(T.STAGE, rc, 0.09), cv2.LINE_AA)
    return img


def _draw_bottom_keys(img, keys, u):
    H, W = img.shape[:2]
    if keys:
        _draw_keys(img, keys, _px(u, 24), W - _px(u, 24), H - _px(u, 60), H - _px(u, 8), u, centre=True)


def _base_title(spec):
    _, W, H, first_to, drawer, guesser, keys, level = spec
    u = min(W / 1280.0, H / 720.0)
    img = _scene_bg(W, H, T.HUMANS, T.AI)
    cx = W // 2
    T.draw_text(img, TITLE, cx, int(H * 0.17), _fs(u, 84), T.TEXT, anchor="mm", max_w=W - 40)
    T.draw_text(img, "draw in the air  ·  guess out loud  ·  beat the robot", cx, int(H * 0.27), _fs(u, 20),
                T.MUTED, "regular", anchor="mm", max_w=W - 40)
    av = _px(u, 150)
    cy = int(H * 0.52)
    hx, rx = int(W * 0.27), int(W * 0.73)
    if drawer and guesser:  # the two players, overlapping
        a2 = int(av * 0.78)
        T.blit(img, T.human_avatar(a2, T.lighten(T.HUMANS, 0.25), _initial(guesser)), hx - a2 // 8, cy - a2 // 2)
        T.blit(img, T.human_avatar(a2, T.HUMANS, _initial(drawer)), hx - a2 + a2 // 8, cy - a2 // 2)
    else:
        T.blit(img, T.human_avatar(av, T.HUMANS, _initial(drawer or guesser or "H")), hx - av // 2, cy - av // 2)
    T.blit(img, T.robot_avatar(av, "idle"), rx - av // 2, cy - av // 2)
    T.draw_text(img, "VS", cx, cy, _fs(u, 72), T.TEXT, anchor="mm")
    ly = cy + av // 2 + _px(u, 30)
    T.draw_text(img, "HUMANS", hx, ly, _fs(u, 40), T.HUMANS, anchor="mm")
    T.draw_text(img, "AI", rx, ly, _fs(u, 40), T.AI, anchor="mm")
    names = " & ".join(n for n in (drawer, guesser) if n)
    if names:
        T.draw_text(img, names, hx, ly + _px(u, 36), _fs(u, 20), T.MUTED, "regular", anchor="mm",
                    max_w=int(W * 0.4))
    T.draw_text(img, "the doodle classifier", rx, ly + _px(u, 36), _fs(u, 20), T.MUTED, "regular", anchor="mm",
                max_w=int(W * 0.4))
    if level:
        T.draw_text(img, f"level: {level}", rx, ly + _px(u, 64), _fs(u, 16), T.MUTED, "regular", anchor="mm",
                    max_w=int(W * 0.4))
    if first_to:
        t = f"FIRST TO {first_to}"
        fs = _fs(u, 22)
        pw, ph = T.text_size(t, fs)[0] + _px(u, 36), _px(u, 42)
        T.blit(img, T.pill(pw, ph, T.PANEL_RAISED, T.OUTLINE, 1), cx - pw // 2, ly - ph // 2)
        T.draw_text(img, t, cx, ly, fs, T.TEXT, anchor="mm")
    _draw_bottom_keys(img, keys, u)
    return img


def _fmt_s(s):
    return _clock_text(s) if s is not None else ""


def _base_end(spec):
    _, W, H, winner, sh, sa, rounds, fastest, keys = spec
    u = min(W / 1280.0, H / 720.0)
    col = T.HUMANS if winner == "humans" else T.AI if winner == "ai" else T.MUTED
    img = _scene_bg(W, H, col if winner else T.HUMANS, col if winner else T.AI)
    cx = W // 2
    head = "HUMANS WIN!" if winner == "humans" else "AI WINS!" if winner == "ai" else "MATCH OVER"
    T.draw_text(img, head, cx, int(H * 0.11), _fs(u, 68), col, anchor="mm", max_w=W - 40)
    sy = int(H * 0.29)
    dfs = _fs(u, 92)
    gap = _px(u, 28)
    T.draw_text(img, ":", cx, sy - _px(u, 6), dfs, T.MUTED, anchor="mm")
    T.draw_text(img, str(sh), cx - gap, sy, dfs, T.HUMANS, anchor="rm")
    T.draw_text(img, str(sa), cx + gap, sy, dfs, T.AI, anchor="lm")
    av = _px(u, 104)
    off = gap + T.text_size("00", dfs)[0] + _px(u, 40)
    T.blit(img, T.human_avatar(av, T.HUMANS, "H"), cx - off - av, sy - av // 2)
    T.blit(img, T.robot_avatar(av, "happy" if winner == "ai" else "sad" if winner == "humans" else "idle"),
           cx + off, sy - av // 2)
    T.draw_text(img, "HUMANS", cx - off - av // 2, sy + av // 2 + _px(u, 14), _fs(u, 16), T.HUMANS, anchor="mm")
    T.draw_text(img, "AI", cx + off + av // 2, sy + av // 2 + _px(u, 14), _fs(u, 16), T.AI, anchor="mm")
    # per-round strip
    cw, cg = _px(u, 160), _px(u, 12)
    x0 = _px(u, 40)
    cols = max(1, (W - 2 * x0 + cg) // (cw + cg))
    shown = rounds[-2 * cols:]
    nrows = 1 if len(shown) <= cols else 2
    ch, y0 = (_px(u, 104), int(H * 0.47)) if nrows == 1 else (_px(u, 84), int(H * 0.43))
    for i, (rn, outcome, word, dur, drawer, guesser, _w) in enumerate(shown):
        row, ci = divmod(i, cols)
        n_in_row = min(cols, len(shown) - row * cols)
        rx = (W - (n_in_row * cw + (n_in_row - 1) * cg)) // 2 + ci * (cw + cg)
        ry = y0 + row * (ch + cg)
        oc = T.HUMANS if outcome == "friend" else T.AI if outcome == "ai" else T.OUTLINE
        T.blit(img, T.rounded_rect(cw, ch, _px(u, 12), T.PANEL, oc, max(1, _px(u, 2))), rx, ry)
        T.blit(img, T.pill(cw - _px(u, 24), _px(u, 5), oc), rx + _px(u, 12), ry + _px(u, 7))
        T.draw_text(img, f"ROUND {rn}" if rn else "ROUND", rx + cw // 2, ry + int(ch * 0.27), _fs(u, 12), T.MUTED,
                    anchor="mm")
        T.draw_text(img, (word or "?").upper(), rx + cw // 2, ry + int(ch * 0.52), _fs(u, 22), T.TEXT, anchor="mm",
                    max_w=cw - _px(u, 14))
        who = {"friend": "Humans", "ai": "AI", "time_up": "time's up", "skipped": "skipped"}.get(outcome, "")
        line = f"{who} {_fmt_s(dur)}".strip() if outcome in ("friend", "ai") else who
        T.draw_text(img, line, rx + cw // 2, ry + int(ch * 0.78), _fs(u, 14), oc if outcome in ("friend", "ai")
                    else T.MUTED, anchor="mm", max_w=cw - _px(u, 14))
    if not shown:
        T.draw_text(img, "no rounds played", cx, y0 + ch // 2, _fs(u, 20), T.MUTED, "regular", anchor="mm")
    ly = y0 + nrows * (ch + cg) + _px(u, 18)
    if fastest is not None:
        rn, who, word, dur = fastest
        fc = T.HUMANS if who == "humans" else T.AI
        pieces = [("Fastest guess: ", _fs(u, 20), T.MUTED, "regular"),
                  ((word or "?").upper(), _fs(u, 22), T.TEXT, "bold"),
                  (" by the " + ("Humans" if who == "humans" else "AI"), _fs(u, 20), fc, "bold"),
                  (f" in {_fmt_s(dur)}" if dur is not None else "", _fs(u, 20), T.MUTED, "regular"),
                  (f" (round {rn})" if rn else "", _fs(u, 20), T.MUTED, "regular")]
        _draw_colored_line(img, pieces, cx, ly)
        ly += _px(u, 36)
    wrong = []
    for r in rounds:
        for wd in r[6]:
            if wd not in wrong:
                wrong.append(wd)
    if wrong:
        T.draw_text(img, "The AI also guessed: " + ", ".join(wrong), cx, ly, _fs(u, 18), T.MUTED, "regular",
                    anchor="mm", max_w=W - 2 * x0)
    _draw_bottom_keys(img, keys, u)
    return img


def _draw_pulse(v, spec):
    text, alpha, col, u = spec
    h, w = v.shape[:2]
    T.draw_text(v, text, w // 2, h // 2, _fs(u, 24), col, anchor="mm", max_w=w - 8, alpha=alpha)


# ---- the view --------------------------------------------------------------------------------------
class _Part:
    __slots__ = ("name", "rect", "key", "fn")

    def __init__(self, name, rect, key, fn):
        self.name, self.rect, self.key, self.fn = name, tuple(int(v) for v in rect), key, fn


def _cached(name, rect, spec, draw):
    return _Part(name, rect, (tuple(int(v) for v in rect), spec), lambda v: draw(v, spec))


class GameView:
    """Cached game-style shared window. See the module docstring for the input whitelist and caching."""

    def __init__(self):
        self.version = 0
        self._out = None
        self._base = None
        self._base_key = None
        self._sig = None
        self._parts = {}   # name -> (key, img)
        self._on_out = {}  # name -> key currently shown in _out
        self._sc = None    # stroke canvas cache (no-camera stage)
        self._sc_ver = 0
        self._small = None

    # -- public -----------------------------------------------------------------------------------
    def render(self, strokes, public_info, *, now_ms, voice_ui=None, size=(1280, 720), frame_size=None,
               camera=None, scoreboard=None, countdown=None, keys=None, match=None, people=None,
               human_said=None, guesser_cam=None, say_threshold=0.95, difficulty=None) -> np.ndarray:
        try:
            W, H = max(1, int(size[0])), max(1, int(size[1]))
        except (TypeError, ValueError, IndexError):
            W, H = 1280, 720
        kw = dict(now_ms=now_ms, voice_ui=voice_ui, frame_size=frame_size, camera=camera, scoreboard=scoreboard,
                  countdown=countdown, keys=keys, match=match, people=people, human_said=human_said,
                  guesser_cam=guesser_cam, say_threshold=say_threshold, difficulty=difficulty)
        if W < MIN_W or H < MIN_H:
            return self._render_small(strokes, public_info, W, H, kw)
        self._small = None
        c = self._inputs(public_info, W, H, **kw)
        strokes = strokes if isinstance(strokes, (list, tuple)) else []
        base_key, base_fn, parts_fn = self._plan(c, strokes, frame_size)
        return self._compose(W, H, base_key, base_fn, parts_fn)

    # -- tiny sizes: render at >= MIN size, scale down ------------------------------------------------
    def _render_small(self, strokes, public_info, W, H, kw):
        f = max(MIN_W / W, MIN_H / H)
        bw, bh = max(MIN_W, int(math.ceil(W * f))), max(MIN_H, int(math.ceil(H * f)))
        if self._small is None:
            self._small = GameView()
        inner = self._small
        v0 = inner.version
        big = inner.render(strokes, public_info, size=(bw, bh), **kw)
        if inner.version != v0 or self._out is None or self._out.shape[:2] != (H, W):
            self._out = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)
            self._base_key = self._sig = None
            self._parts, self._on_out, self._sc = {}, {}, None
            self.version += 1
        return self._out

    # -- inputs -> whitelisted namespace -------------------------------------------------------------
    @staticmethod
    def _inputs(public_info, W, H, *, now_ms, voice_ui, frame_size, camera, scoreboard, countdown, keys, match,
                people, human_said, guesser_cam, say_threshold, difficulty):
        pub = _public(public_info)
        m = _match(match, pub.state)
        pp = people if isinstance(people, dict) else {}
        sb = _safe(scoreboard_spec, scoreboard) if isinstance(scoreboard, dict) else None
        drawer = (m.drawer if m else None) or _name(pp.get("drawer"))
        guesser = (m.guesser if m else None) or _name(pp.get("guesser")) or (_name(sb[1]) if sb else None)
        if m is not None and m.phase is not None:
            scene = m.phase
        else:
            scene = {"playing": "playing", "result": "result"}.get(pub.state, "idle")
        now = _num(now_ms) or 0.0
        thr = _num(say_threshold)
        return SimpleNamespace(
            W=W, H=H, u=min(W / 1280.0, H / 720.0), now=now, pub=pub, m=m, scene=scene, drawer=drawer,
            guesser=guesser, human=_human(human_said, voice_ui), voice=_voice(voice_ui),
            cd=_safe(countdown_spec, countdown) if isinstance(countdown, dict) else None,
            ks=_safe(keys_spec, keys) if isinstance(keys, (list, tuple)) else None,
            cam=_frame(camera), gcam=_frame(guesser_cam),
            thr=None if thr is None else min(1.0, max(0.0, thr)),
            level=difficulty if isinstance(difficulty, str) and difficulty in _level_names() else None)

    # -- composition ---------------------------------------------------------------------------------
    def _compose(self, W, H, base_key, base_fn, parts_fn):
        changed = False
        if base_key != self._base_key or self._base is None:
            self._base = base_fn()
            self._base.flags.writeable = False
            self._base_key = base_key
            self._parts, self._sig = {}, None
        parts = parts_fn()  # built after the base exists (the stroke canvas starts from a base crop)
        sig = (W, H, base_key, tuple((p.name, p.rect, p.key is LIVE) for p in parts))
        if sig != self._sig or self._out is None:
            self._out = self._base.copy()
            self._on_out = {}
            self._sig = sig
            changed = True
        out, base = self._out, self._base
        for p in parts:
            x, y, w, h = p.rect
            if w <= 0 or h <= 0:
                continue
            if p.key is LIVE:
                continue
            ent = self._parts.get(p.name)
            if ent is None or ent[0] != p.key:
                img = base[y:y + h, x:x + w].copy()
                p.fn(img)
                ent = self._parts[p.name] = (p.key, img)
            if self._on_out.get(p.name) != p.key:
                out[y:y + h, x:x + w] = ent[1]
                self._on_out[p.name] = p.key
                changed = True
        for p in parts:  # LIVE parts last: restored from the base and redrawn every call
            x, y, w, h = p.rect
            if p.key is LIVE and w > 0 and h > 0:
                p.fn(out[y:y + h, x:x + w])
                changed = True
        if changed:
            self.version += 1
        return out

    def _plan(self, c, strokes, frame_size):
        if c.scene == "title":
            return self._plan_title(c)
        if c.scene == "match_end":
            return self._plan_end(c)
        return self._plan_game(c, strokes, frame_size)

    # -- title / match end -----------------------------------------------------------------------------
    def _pulse_part(self, c, text, col):
        W, H, u = c.W, c.H, c.u
        a = _q(0.35 + 0.65 * A.pulse(c.now, 1600), 0.1)
        rect = (int(W * 0.2), int(H * 0.86) - _px(u, 22), int(W * 0.6), _px(u, 44))
        return _cached("pulse", rect, (text, a, col, u), _draw_pulse)

    def _plan_title(self, c):
        m = c.m
        key = ("title", c.W, c.H, m.first_to if m else None, c.drawer, c.guesser, c.ks, c.level)
        text = countdown_text(c.cd) or "press n to start"
        pulse = self._pulse_part(c, text, T.TEXT)
        return key, lambda: _base_title(key), lambda: [pulse]

    def _plan_end(self, c):
        m, pub = c.m, c.pub
        rounds = m.rounds
        if rounds:
            sh = sum(1 for r in rounds if r[1] == "friend")
            sa = sum(1 for r in rounds if r[1] == "ai")
        else:
            sh, sa = pub.score_h or 0, pub.score_ai or 0
        key = ("end", c.W, c.H, m.winner, sh, sa, rounds, m.fastest, c.ks)
        text = countdown_text(c.cd) or "press n for a new match"
        col = T.HUMANS if m.winner == "humans" else T.AI if m.winner == "ai" else T.MUTED
        pulse = self._pulse_part(c, text, T.TEXT)
        age = _scene_clock(c)
        if m.winner and age is not None and 0 <= age < A.LIFE_MS + 500:
            parts_spec = pulse.key[1]
            pr = pulse.rect
            seed = 7919 * (sh + 1) + 104729 * (sa + 1) + (1 if m.winner == "ai" else 0)
            W, H = c.W, c.H

            def live(view, base_ref=self):
                view[:] = base_ref._base
                _draw_pulse(view[pr[1]:pr[1] + pr[3], pr[0]:pr[0] + pr[2]], parts_spec)
                A.draw_confetti(view, _particles(seed, W, H, col), age)

            scene = _Part("scene", (0, 0, W, H), LIVE, live)
            return key, lambda: _base_end(key), lambda: [scene]
        return key, lambda: _base_end(key), lambda: [pulse]

    # -- in-game layout ----------------------------------------------------------------------------------
    def _plan_game(self, c, strokes, frame_size):
        W, H, u, pub, m, now = c.W, c.H, c.u, c.pub, c.m, c.now
        L = _layout(W, H)
        base_key = ("game", W, H)
        parts = []
        sclock = _scene_clock(c)
        outcome, word, dur = self._result_info(c)
        playing = pub.state == "playing" and c.scene in ("playing", "intro")

        # versus bar
        sh, sa = pub.score_h, pub.score_ai
        if (sh is None or sa is None) and m is not None and m.rounds:
            sh = sum(1 for r in m.rounds if r[1] == "friend") if sh is None else sh
            sa = sum(1 for r in m.rounds if r[1] == "ai") if sa is None else sa
        sh, sa = max(0, sh or 0), max(0, sa or 0)
        bh = ba = 1.0
        if c.scene == "result" and sclock is not None and outcome in ("friend", "ai"):
            b = _q(A.bump(c.now, m.t_phase + 150, 450), 0.05)
            bh, ba = (b, 1.0) if outcome == "friend" else (1.0, b)
        ft = m.first_to if m else None
        bx, by, bw, bhh = L.bar
        lw = int(bw * 0.4)
        parts.append(_cached("vs_l", (bx + 2, by + 2, lw - 2, bhh - 4), ("humans", sh, ft, bh, u), _draw_vs_side))
        parts.append(_cached("vs_r", (bx + bw - lw, by + 2, lw - 2, bhh - 4), ("ai", sa, ft, ba, u), _draw_vs_side))
        round_txt = f"ROUND {m.round_no}" if m and m.round_no else None
        live_clock = pub.state in ("playing", "result")
        if pub.timed and live_clock:
            tl = pub.time_left
            col = T.WRONG if tl < 5 else T.HUMANS if tl < 10 else T.TEXT
            centre = (round_txt, f"{int(math.ceil(tl))}", col, _q(pub.frac or 0.0, 1 / 120), u)
        else:
            centre = (round_txt, _clock_text(pub.elapsed if live_clock else 0.0), T.TEXT, None, u)
        parts.append(_cached("vs_c", (bx + lw, by + 2, bw - 2 * lw, bhh - 4), centre, _draw_vs_centre))

        # AI panel
        said = pub.said
        rms = self._round_ms(c)

        def age(t):
            return None if rms is None or t is None else rms - t

        mood = "idle"
        if c.scene == "result" or pub.state == "result":
            mood = "happy" if outcome == "ai" else "sad" if outcome == "friend" else "idle"
        elif playing and pub.thinking:
            mood = "thinking"  # decided on a word, waiting for its reaction delay
        resultish = c.scene == "result" or pub.state == "result"
        chip_words = said[:-1]
        if said and resultish and not said[-1][2]:
            # the AI did not win: its words stay as chips only; the big bubble gives way to a mood line
            chip_words = said
            react = "so close…" if outcome == "friend" else None
            say = (mood, "react" if react else None, react, 0, 1.0, 0.0, u)
        elif playing and pub.thinking:  # the said words stay as chips; the bubble shows the thinking dots
            chip_words = said
            say = (mood, "think", None, 0, 1.0, int(now // THINK_MS) % 3, u)
        elif said:
            lab, t, corr = said[-1]
            a = age(t)
            kind = "correct" if corr else "wrong"
            s = 1.0 if a is None else max(0.2, _q(A.pop(a, 0, 240), 0.05))
            dx = 0 if (a is None or corr) else int(round(A.shake(a, 200, 400, 7 * u)))
            strike = 1.0 if (a is None or corr) else _q(A.ease_out_cubic(A.progress(a, 250, 250)), 0.1)
            if playing and a is not None and a < 1200:
                mood = "speaking"
            say = (mood, kind, lab, dx, s, strike, u)
        else:
            say = (mood, "wait" if playing else None, None, 0, 1.0, 0.0, u)
        if c.scene == "result" or pub.state == "result":
            status = {"ai": "got it!", "friend": "beaten!"}.get(outcome, "round over")
        elif playing and pub.thinking:
            status = "thinking" + "." * (1 + int(now // THINK_MS) % 3)
        elif playing:
            status = "watching"
        elif c.scene == "intro":
            status = "get ready"
        else:
            status = "waiting"
        parts.append(_cached("ai_head", L.ai_head, (status, c.level, playing and pub.thinking, u), _draw_ai_head))
        parts.append(_cached("ai_say", L.ai_say, say, _draw_ai_say))
        iw = L.ai_meter[2]
        conf = pub.conf
        thr = c.thr
        hot = conf is not None and thr is not None and conf >= thr
        meter = (int(round(conf * iw)) if conf else 0, None if thr is None else min(iw - 1, int(round(thr * iw))),
                 f"{int(round(conf * 100))}%" if conf is not None else "", hot, u)
        parts.append(_cached("ai_meter", L.ai_meter, meter, _draw_ai_meter))
        if _ok(L.ai_chips):
            hint = None
            if not said:
                hint = ("warming up…" if c.scene == "intro" else "watching your drawing…" if playing
                        else "kept quiet" if resultish else None)
            parts.append(_cached("ai_chips", L.ai_chips, (tuple((lab, corr) for lab, _, corr in chip_words), "ai",
                                                           u, hint), _draw_chips))

        # human panel
        voice = c.voice
        speaking = bool(voice and voice[1]) and pub.state == "playing"
        mic = "" if voice is None else "speaking" if speaking else "listening" if voice[0] else "mic off"
        gname = c.guesser or "Guesser"
        parts.append(_cached("h_head", L.h_head, (gname, mic, u), _draw_h_head))
        inten = 0.0
        if voice is not None and voice[0]:
            inten = min(1.0, voice[2] / 0.06)
            if speaking:
                inten = max(inten, 0.45 + 0.45 * A.pulse(now, 900))
            inten = _q(inten, 0.2)
        parts.append(_cached("h_ring", L.ring, (c.gcam is not None, _initial(c.guesser), inten, u, L.tile_local,
                                                L.tile_r), _draw_ring))
        hs = c.human
        older = hs
        if speaking:
            hb = ("speaking", "•" * (1 + int(now // 350) % 3), 1.0)
        elif hs:
            text, t, corr = hs[-1]
            a = age(t)
            s = 1.0 if a is None else max(0.3, _q(A.pop(a, 0, 220), 0.05))
            hb = ("correct" if corr else "wrong", f"“{text}”", s)
            older = hs[:-1]
        elif playing:
            hb = ("hint", "say your guess out loud\nfirst right guess wins the point", 1.0)
        elif c.scene == "intro":
            hb = ("hint", "get ready to guess\nthe round starts at GO", 1.0)
        elif resultish:
            hb = ("hint", "no guess this round", 1.0)
        else:
            hb = (None, None, 1.0)
        if _ok(L.h_bub):
            parts.append(_cached("h_bub", L.h_bub, hb + (tuple((tx, cr) for tx, _, cr in older), u),
                                 _draw_h_bubbles))

        # strip
        cdt = countdown_text(c.cd)
        paused = cdt if (c.cd is not None and c.cd[0] == "paused") else None
        parts.append(_cached("strip", L.strip, (c.drawer, pub.card if pub.state != "idle" else None, paused, c.ks, u),
                             _draw_strip))

        # stage (+ the guesser's video tile): LIVE with a camera; built once the base exists
        ov, conf_live = self._overlay(c, outcome, word, dur, sclock, strokes)

        def parts_fn():
            ps = parts + [self._stage_part(c, L, strokes, frame_size, ov, conf_live)]
            if c.gcam is not None:
                tile, r, gcam = L.tile, L.tile_r, c.gcam

                def tile_live(view, self_=self):
                    x, y, w, h = tile
                    _cover(view, gcam)
                    _round_corners(view, self_._base[y:y + h, x:x + w], r)

                ps.append(_Part("tile", tile, LIVE, tile_live))
            return ps

        return base_key, lambda: _base_game(W, H), parts_fn

    @staticmethod
    def _round_ms(c):
        """Now on the round clock (ms since round start) for said-word animations; None = animations done."""
        pub, m = c.pub, c.m
        if pub.state == "playing":
            return pub.elapsed * 1000.0
        if pub.state == "result" and m is not None and m.phase == "result" and m.t_phase is not None:
            return pub.elapsed * 1000.0 + max(0.0, c.now - m.t_phase)
        return None

    @staticmethod
    def _result_info(c):
        pub, m = c.pub, c.m
        if pub.state == "result":
            return pub.result, pub.target, pub.elapsed
        if c.scene == "result" and pub.state != "playing" and m is not None and m.rounds:
            r = m.rounds[-1]
            return r[1], r[2], r[3]
        return None, None, None

    def _overlay(self, c, outcome, word, dur, sclock, strokes):
        """(overlay spec or None, confetti (seed, colour, age) or None) for the stage."""
        u, m = c.u, c.m
        if c.scene == "intro":
            il = m.intro_left if m else None
            digit = str(il) if il else "GO!"
            s = 1.0 if sclock is None else max(0.2, _q(A.pop(sclock % 1000.0, 0, 260), 0.05))
            return ("intro", f"ROUND {m.round_no}" if m and m.round_no else None, c.drawer, c.guesser, digit, s,
                    u), None
        if c.scene == "result":
            if outcome == "friend":
                head, col = "HUMANS SCORE!", T.HUMANS
                sub = f"{c.guesser or 'the humans'} got it in {_clock_text(dur)}" if dur is not None else None
            elif outcome == "ai":
                head, col = "AI SCORES!", T.AI
                sub = f"the AI got it in {_clock_text(dur)}" if dur is not None else None
            elif outcome == "time_up":
                head, col, sub = "TIME'S UP", T.WRONG, "nobody scores"
            elif outcome == "skipped":
                head, col, sub = "SKIPPED", T.MUTED, "nobody scores"
            else:
                head, col, sub = "ROUND OVER", T.MUTED, None
            s = 1.0 if sclock is None else max(0.2, _q(A.pop(sclock, 0, 320), 0.05))
            ov = ("result", head, col, word, sub, countdown_text(c.cd), s, u)
            conf = None
            if outcome in ("friend", "ai") and sclock is not None and 0 <= sclock - 150 < A.LIFE_MS + 500:
                seed = (m.round_no or 0) * 31 + (1 if outcome == "ai" else 2)
                conf = (seed, col, sclock - 150)
            return ov, conf
        if c.scene == "idle":
            lines = (("Waiting for the next round", 26, T.TEXT, "bold"),)
            cdt = countdown_text(c.cd)
            lines += ((cdt, 20, T.HUMANS, "bold"),) if cdt else (("press n to start", 20, T.MUTED, "regular"),)
            return ("idle", lines, u), None
        if c.cam is None and not any(_stroke_ok(s) for s in strokes):
            return ("hint", "draw in the air with your index finger", u), None
        return None, None

    def _stage_part(self, c, L, strokes, frame_size, ov, conf_live):
        rect = L.stage
        x, y, w, h = rect
        cam = c.cam
        items = [s for s in strokes if _stroke_ok(s)]
        frame_size = _frame_size(frame_size)
        if cam is not None and frame_size is None:
            frame_size = (cam.shape[1], cam.shape[0])
        geo = _stage_geo(w, h, items, frame_size)
        crect = _canvas_rect(geo)
        r = L.cam_r

        def finish(view):
            _draw_overlay(view, ov, conf_live)

        if cam is not None:
            def live(view, self_=self):
                base = self_._base[y:y + h, x:x + w]
                x0, y0, x1, y1 = crect
                x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
                view[:y0] = base[:y0]
                view[y1:] = base[y1:]
                view[y0:y1, :x0] = base[y0:y1, :x0]
                view[y0:y1, x1:] = base[y0:y1, x1:]
                if x1 > x0 and y1 > y0:
                    cv2.resize(cam, (x1 - x0, y1 - y0), dst=view[y0:y1, x0:x1], interpolation=cv2.INTER_LINEAR)
                    _round_corners(view[y0:y1, x0:x1], base[y0:y1, x0:x1], r)
                finish(view)

            return _Part("stage", rect, LIVE, live)
        canvas = self._canvas(rect, geo, crect, r, items)
        if conf_live is not None:
            def live2(view):
                view[:] = canvas
                finish(view)

            return _Part("stage", rect, LIVE, live2)

        def draw(view):
            view[:] = canvas
            _draw_overlay(view, ov)

        return _Part("stage", rect, ((rect, "canvas", self._sc_ver, ov)), draw)

    def _canvas(self, rect, geo, crect, r, items):
        """Paper + strokes for the no-camera stage: frozen strokes cached, the last one redrawn on a copy."""
        x, y, w, h = rect
        key = (self._base_key, rect, geo)
        sc = self._sc
        if sc is None or sc["key"] != key:
            paper = self._base[y:y + h, x:x + w].copy()
            x0, y0, x1, y1 = crect
            if x1 - x0 > 2 and y1 - y0 > 2:
                T.blit(paper, T.rounded_rect(x1 - x0, y1 - y0, r, PAPER), x0, y0)
            sc = self._sc = dict(key=key, paper=paper, frozen_img=paper, frozen=[], last=None, img=paper)
            self._sc_ver += 1
        frozen_in, last = items[:-1], (items[-1] if items else None)
        k = len(sc["frozen"])
        prefix = len(frozen_in) >= k and all(f is o and len(f[0]) == n and f[2] == st
                                             for f, (o, n, st) in zip(frozen_in, sc["frozen"]))
        changed = False
        if not prefix:
            sc["frozen_img"], sc["frozen"], k, changed = sc["paper"], [], 0, True
        if len(frozen_in) > k:
            img = sc["frozen_img"].copy()
            render_strokes(img, [_scale_stroke(s, geo) for s in frozen_in[k:]])
            sc["frozen_img"] = img
            sc["frozen"] += [(s, len(s[0]), s[2]) for s in frozen_in[k:]]
            changed = True
        prev = sc["last"]
        same_last = (last is None and prev is None) or (
            last is not None and prev is not None and last is prev[0] and len(last[0]) == prev[1]
            and last[2] == prev[2])
        if changed or not same_last:
            if last is None:
                sc["img"] = sc["frozen_img"]
            else:
                img = sc["frozen_img"].copy()
                render_strokes(img, [_scale_stroke(last, geo)])
                sc["img"] = img
            sc["last"] = None if last is None else (last, len(last[0]), last[2])
            self._sc_ver += 1
        return sc["img"]


def _stroke_ok(s):
    """A display stroke (xs, ys, (colour, thickness)) with at least one point (checked, never copied: the
    stroke canvas cache recognises strokes by identity)."""
    try:
        xs, ys, (col, th) = s
        return len(xs) > 0 and len(xs) == len(ys) and len(col) >= 3 and int(th) >= 1
    except (TypeError, ValueError):
        return False


def _frame_size(fs):
    try:
        w, h = float(fs[0]), float(fs[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    return (w, h) if math.isfinite(w) and math.isfinite(h) and w >= 1 and h >= 1 else None


def _stage_geo(w, h, strokes, frame_size):
    """dashboard._canvas_geometry (frame -> canvas, aspect kept, frame size from the strokes when unknown)
    fitted into a w x h stage in local coordinates."""
    sc, ox, oy, fw, fh = _canvas_geometry(w + 40, h + G_TOP_H + 20, 0, strokes, frame_size)
    return sc, ox - 20, oy - (G_TOP_H + 10), fw, fh


def _cover(view, frame):
    """Resize ``frame`` to fill ``view`` (crop the overflow, aspect kept)."""
    h, w = view.shape[:2]
    fh, fw = frame.shape[:2]
    sc = max(w / fw, h / fh)
    cw, ch = min(fw, max(1, round(w / sc))), min(fh, max(1, round(h / sc)))
    cx0, cy0 = (fw - cw) // 2, (fh - ch) // 2
    src = frame[cy0:cy0 + ch, cx0:cx0 + cw]
    cv2.resize(src, (w, h), dst=view, interpolation=cv2.INTER_AREA if cw > w else cv2.INTER_LINEAR)


def _base_game(W, H):
    L = _layout(W, H)
    u = L.u
    img = _fill(W, H, T.STAGE)
    _panel(img, L.bar, L.r, u=u)
    _panel(img, L.ai, L.r, accent=T.AI, u=u)
    _panel(img, L.hum, L.r, accent=T.HUMANS, u=u)
    _panel(img, L.stage, L.r, u=u)
    _panel(img, L.strip, L.r, u=u)
    return img


# ---- the drawer's private word card ---------------------------------------------------------------
def render_word_card(word, card_no=None, size=(420, 180)) -> np.ndarray:
    """The drawer's PRIVATE window: "YOUR WORD" + the word (and the card number). Never screen-share it."""
    try:
        W, H = max(1, int(size[0])), max(1, int(size[1]))
    except (TypeError, ValueError, IndexError):
        W, H = 420, 180
    u = min(W / 420.0, H / 180.0)
    img = _fill(W, H, T.STAGE)
    m = max(2, _px(u, 8))
    if W > 2 * m + 4 and H > 2 * m + 4:
        T.blit(img, T.rounded_rect(W - 2 * m, H - 2 * m, _px(u, 18), T.PANEL, T.HUMANS, max(1, _px(u, 2))), m, m)
    w = _text(word, 32)
    has_no = isinstance(card_no, (int, np.integer)) and not isinstance(card_no, bool)
    sub, sub_w = (f"CARD {int(card_no)}", "bold") if has_no else ("keep it secret", "regular")
    lab_fs, sub_fs = _fs(u, 16), _fs(u, 14)
    ws, wsz, _ = _fit((w or "?").upper(), _fs(u, 46), W - 4 * m)
    hl, hw, hs = (T.text_size(t, z, wt)[1] for t, z, wt in (("YOUR WORD", lab_fs, "bold"), (ws, wsz, "bold"),
                                                          (sub, sub_fs, sub_w)))
    gap = max(2, min(_px(u, 9), (H - 2 * m - 8 - hl - hw - hs) // 4))
    y = (H - (hl + hw + hs + 2 * gap)) // 2
    T.draw_text(img, "YOUR WORD", W // 2, y + hl // 2, lab_fs, T.MUTED, anchor="mm", max_w=W - 4 * m)
    y += hl + gap
    T.draw_text(img, ws, W // 2, y + hw // 2, wsz, T.HUMANS, anchor="mm")
    y += hw + gap
    T.draw_text(img, sub, W // 2, y + hs // 2, sub_fs, T.MUTED, sub_w, anchor="mm", max_w=W - 4 * m)
    return img


# ---- the call-mode word strip (appended below a copy of the game frame) ---------------------------
STRIP_LOOKS = ("word", "hidden", "neutral")


def render_word_strip(word=None, card_no=None, hidden_for=None, size=(1280, 64)) -> np.ndarray:
    """A horizontal strip (BGR uint8, exactly ``size`` = (w, h)) for the call-mode views, in one of 3 looks:

      word     ``word`` given: "YOUR WORD" + the word large (+ "CARD N" if ``card_no`` is an int) +
               "keep it secret". The SECRET look: only for the drawer's own view.
      hidden   no word, ``hidden_for`` given: "<hidden_for> is drawing - word hidden". Depends ONLY on
               ``hidden_for`` and ``size`` (card_no is ignored too).
      neutral  neither: the empty themed strip.

    Cached (lru_cache on the normalised args): repeated calls return the SAME read-only array; copy it
    before drawing on it."""
    try:
        W, H = max(1, int(size[0])), max(1, int(size[1]))
    except (TypeError, ValueError, IndexError):
        W, H = 1280, 64
    w = _text(word, 32)
    if w is not None:
        has_no = isinstance(card_no, (int, np.integer)) and not isinstance(card_no, bool)
        return _word_strip("word", w, int(card_no) if has_no else None, W, H)
    h = _name(hidden_for)
    if h is not None:
        return _word_strip("hidden", h, None, W, H)
    return _word_strip("neutral", None, None, W, H)


@lru_cache(maxsize=16)
def _word_strip(look, text, card_no, W, H):
    u = min(W / 1280.0, H / 64.0) if W >= 640 else H / 64.0
    img = _fill(W, H, T.STAGE)
    m = max(1, _px(u, 4))
    accent = T.HUMANS if look == "word" else T.OUTLINE
    if W < 2 * m + 64 or H < 2 * m + 16:  # too small for text: the plain fill
        img.setflags(write=False)
        return img
    T.blit(img, T.rounded_rect(W - 2 * m, H - 2 * m, _px(u, 14), T.PANEL, accent, max(1, _px(u, 2))), m, m)
    cy, pad = H // 2, m + _px(u, 18)
    if look == "word":
        x, x1 = pad, W - pad
        lab_fs, sub_fs = _fs(u, 15), _fs(u, 15)
        T.draw_text(img, "YOUR WORD", x, cy, lab_fs, T.MUTED, anchor="lm")
        x += T.text_size("YOUR WORD", lab_fs)[0] + _px(u, 16)
        sub = "keep it secret"
        sw = T.text_size(sub, sub_fs, "regular")[0]
        right = x1 - sw - _px(u, 16)
        if right - x > 4 * sw:  # room for the subtitle at the right end
            T.draw_text(img, sub, x1, cy, sub_fs, T.MUTED, "regular", anchor="rm")
            x1 = right
        if card_no is not None:
            t = f"CARD {card_no}"
            fs = _fs(u, 16)
            pw, ph = T.text_size(t, fs)[0] + _px(u, 22), min(H - 2 * m - 4, _px(u, 30))
            T.blit(img, T.pill(pw, ph, T.PANEL_RAISED, T.OUTLINE, 1), x1 - pw, cy - ph // 2)
            T.draw_text(img, t, x1 - pw // 2, cy, fs, T.TEXT, anchor="mm")
            x1 -= pw + _px(u, 16)
        ws, wsz, _ = _fit(text.upper(), _fs(u, 38), max(1, x1 - x))
        T.draw_text(img, ws, x, cy, wsz, T.HUMANS, anchor="lm")
    elif look == "hidden":
        T.draw_text(img, f"{text} is drawing - word hidden", W // 2, cy, _fs(u, 20), T.MUTED, "regular",
                    anchor="mm", max_w=W - 2 * pad)
    img.setflags(write=False)
    return img
