"""Glue for the game UI of play.py (`--ui game`): pure, testable pieces kept out of the main loop.

- `GameFlow`: the round flow with a `Match` (title -> n -> intro 3-2-1 -> round -> result -> ... -> match end
  -> n -> match 2), wired to `Game`, `CallSession` (call mode) or `Turns` (local / two-screen). It follows
  the integration recipe in airdraw/game/match.py. The app keeps its own side effects (dealing through
  `start_round`, flushing records, swapping sources); GameFlow only decides WHEN and keeps the state
  (pending auto flag, pending drawer rotation, display names).
- `human_said_view`: the guesser's spoken / keyed guesses as GameView's `human_said` (whitelisted).
- `SoundCues`: which sounds to play, from state diffs of the PUBLIC match / round info (no secret needed).
- `tile_source`, `tile_frame`, `GuesserTile`: the guesser's live video tile (display only, throttled,
  stale / black frames fall back to the avatar).
- `place_word_window`: where the drawer's private word window goes so it does not overlap a shared window.
- `word_owner`, `compose_call_views`, `CallViews`: call mode's two windows (shared + host) from ONE GameView
  frame; the single place the secret word is routed (to exactly one of them).
No cv2 window calls, no devices, no threads.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from airdraw.game.call import DRAW, GUESS
from airdraw.game.match import INTRO, MATCH_END, PLAYING as M_PLAYING, RESULT as M_RESULT, TITLE
from airdraw.game.rounds import PLAYING
from airdraw.tracking.camera import is_black
from airdraw.ui.game_view import render_word_strip

LOCAL = "local"  # key-bar role of local / two-screen play (no call)
TILE_MAX_FPS = 10.0    # the guesser tile is refreshed at most this often (display only)
TILE_MAX_AGE_S = 2.0   # an older frame (e.g. WhatsApp holding the webcam at ~1 fps, then stalling) -> avatar
TILE_MAX_W = 480       # tile frames are downscaled to this width once per refresh (the tile is ~320 px wide)
WRONG_GAP_MS = 700.0   # at most one "wrong" sound per this many ms (a burst of wrong words is not machine-gunned)
HUMAN_SAID_KEYS = ("text", "t_ms", "correct")
RESULT_SPLASH_MS = 3000.0  # the deciding round's result stays this long, then the match-end screen (= Game's
#                            default result_show_ms)
STRIP_H = 64  # px: height of the word strip appended below each call-mode view
SHARED, HOST = "shared", "host"  # the two call-mode windows (see compose_call_views)


# ---------------------------------------------------------------------------------------------- names
def call_names(call) -> tuple[str, str]:
    """(drawer, guesser) DISPLAY names for the current call role (the logs keep "you")."""
    if call.role == DRAW:
        return call.my_name, call.partner_name
    return call.partner_name, call.my_name


# ---------------------------------------------------------------------------------------------- flow
class GameFlow:
    """Round flow of the game UI around a `Match`. The app calls:

      request(now, auto)      key `n` / the auto-flow, AFTER skipping + flushing a playing round. Rotates the
                              local drawer first if a round finished since the last rotation (so the intro
                              shows the right names), then Match.request_round. Returns its result.
      intro_due(now)          every frame: True -> the app starts the Game round (start_round with
                              auto=self.pending_auto, no rotation there), then calls started(now) with the
                              SAME now.
      finished(rec, now)      for each popped Game record (after call.record / the turn names).
      auto_due(now)           call mode, every frame: None, "match_end" (the match is decided: the countdown
                              is cancelled and the match-end screen shown, no swap) or "auto" (run the app's
                              auto_next: swap, then request(auto=True)).
      cancel(now)             `x` during the intro (True if it cancelled one).
      swapped()               after a role swap (`r` / auto): refresh the displayed names (not while playing).
      n_starts_auto()         call mode: should `n` go through the auto path (swap pending, then intro)?
    """

    def __init__(self, game, match, call=None, turns=None, result_ms: float = RESULT_SPLASH_MS):
        self.game, self.match, self.call, self.turns = game, match, call, turns
        self.result_ms = float(result_ms)  # deciding round: result splash, then the match end by itself
        self.pending_auto = False   # the round being introduced was started by the countdown
        self.need_rotate = False    # local turns: a round finished since the last drawer rotation
        self.match.set_names(*self.names())

    def names(self) -> tuple[str | None, str | None]:
        if self.call is not None:
            return call_names(self.call)
        if self.turns is not None:
            return self.turns.drawer, self.turns.guesser
        return None, None

    def request(self, now_ms: float, auto: bool = False) -> str:
        m = self.match
        if self.game.state == PLAYING:
            return "busy"  # the app skips + flushes first (Match would refuse anyway)
        to_intro = m.phase in (TITLE, M_RESULT, MATCH_END) and not (m.phase == M_RESULT and m.decided)
        if to_intro and self.turns is not None and self.need_rotate:
            self.turns.advance()
            self.need_rotate = False
        res = m.request_round(now_ms, *self.names())
        if res != "match_end":
            self.pending_auto = bool(auto)
        return res

    def intro_due(self, now_ms: float) -> bool:
        return self.match.intro_due(now_ms)

    def started(self, now_ms: float) -> bool:
        return self.match.round_started(now_ms)

    def finished(self, rec: dict, now_ms: float) -> bool:
        """A popped Game record. The round that DECIDES the match cancels the call countdown at once (no
        "next round in 5" on its result card; the pending swap is kept so match 2 alternates the drawer);
        match_end_due then moves on to the match-end screen after the result splash."""
        m = self.match
        ok = m.round_finished(rec, now_ms, drawer=m.drawer_name, guesser=m.guesser_name)
        if self.turns is not None:
            self.need_rotate = True
        if ok and m.decided and self.call is not None:
            self.call.cancel_countdown()
        return ok

    def match_end_due(self, now_ms: float) -> bool:
        """Every frame, all modes: after the deciding round's result splash (`result_ms`), go to the
        match-end screen by itself (no key needed). Returns True on the frame it switched."""
        m = self.match
        if m.phase == M_RESULT and m.decided and now_ms - m.t_phase >= self.result_ms:
            return m.request_round(now_ms) == "match_end"
        return False

    def auto_due(self, now_ms: float) -> str | None:
        c = self.call
        if c is None or not c.due(now_ms, self.game):
            return None
        if self.match.blocks_auto_next:
            c.cancel_countdown()
            self.match.request_round(now_ms)  # -> "match_end" (decided) or nothing new (already there)
            return "match_end"
        return "auto"

    def n_starts_auto(self) -> bool:
        """`n` in call mode: through the auto path (swap first) while counting down, or at the match end
        while the auto-flow is on and the swap after the deciding round is still pending."""
        c = self.call
        if c is None:
            return False
        if c.counting_down:
            return True
        return self.match.phase == MATCH_END and c.auto and not c.paused and c.swap_pending

    def cancel(self, now_ms: float) -> bool:
        return self.match.cancel_intro(now_ms)

    def swapped(self) -> bool:
        return self.match.set_names(*self.names())

    @property
    def in_intro(self) -> bool:
        return self.match.phase == INTRO


# ---------------------------------------------------------------------------------------------- human said
def human_entry(text, t_ms, correct) -> dict:
    return {"text": str(text), "t_ms": None if t_ms is None else round(float(t_ms), 1), "correct": bool(correct)}


def human_said_view(log, game_state) -> list[dict]:
    """GameView `human_said` from the app's per-round log of guesses: exactly HUMAN_SAID_KEYS per entry.
    A correct entry ends the round in the same frame, so it is never shown while PLAYING (defensive: its
    text could contain the word)."""
    out = []
    for e in log or []:
        if game_state == PLAYING and e.get("correct"):
            continue
        out.append({k: e.get(k) for k in HUMAN_SAID_KEYS})
    return out


# ---------------------------------------------------------------------------------------------- sounds
class SoundCues:
    """Sound events from diffs of the public match / round state. `update` returns the names to play.

    tick       each new intro second (3, 2, 1)
    go         the round starts (match phase -> playing)
    wrong      a new wrong word in ai_said, or a new wrong human guess (rate-limited, never twice for the
               same said word)
    correct    the Humans score; ai_wins: the AI scores
    match_win / match_lose   the round that decides the match (Humans / AI), instead of correct / ai_wins
    """

    def __init__(self, wrong_gap_ms: float = WRONG_GAP_MS):
        self.wrong_gap_ms = float(wrong_gap_ms)
        self._phase = None
        self._left = None
        self._key = None        # (match_no, round_no) the wrong counters belong to
        self._ai_wrong = 0
        self._human_wrong = 0
        self._n_rounds = None   # (match_no, len(rounds))
        self._t_wrong = float("-inf")
        self.suppressed = 0     # wrong sounds dropped by the rate limit

    def update(self, now_ms: float, match_pub: dict, round_pub: dict | None, human_wrong: int = 0) -> list[str]:
        out = []
        phase = match_pub.get("phase")
        mno = match_pub.get("match_no")
        if phase == INTRO:
            left = match_pub.get("intro_seconds_left")
            if left and left != self._left:
                out.append("tick")
            self._left = left
        else:
            self._left = None
        key = (mno, match_pub.get("round_no"))
        if phase == M_PLAYING and self._phase != M_PLAYING:
            out.append("go")
            self._key, self._ai_wrong, self._human_wrong = key, 0, int(human_wrong)
        if phase == M_PLAYING and key == self._key:
            said = (round_pub or {}).get("ai_said") or []
            n_ai = sum(1 for e in said if not e.get("correct"))
            new = n_ai > self._ai_wrong or human_wrong > self._human_wrong
            self._ai_wrong, self._human_wrong = max(self._ai_wrong, n_ai), max(self._human_wrong, int(human_wrong))
            if new:
                if now_ms - self._t_wrong >= self.wrong_gap_ms:
                    out.append("wrong")
                    self._t_wrong = now_ms
                else:
                    self.suppressed += 1
        rounds = match_pub.get("rounds") or []
        n = (mno, len(rounds))
        if self._n_rounds is not None and n[0] == self._n_rounds[0] and n[1] > self._n_rounds[1]:
            outcome = rounds[-1].get("outcome")
            winner = match_pub.get("winner")
            if winner is not None:
                out.append("match_win" if winner == "humans" else "match_lose")
            elif outcome == "friend":
                out.append("correct")
            elif outcome == "ai":
                out.append("ai_wins")
        self._n_rounds = n
        self._phase = phase
        return out


# ---------------------------------------------------------------------------------------------- guesser tile
def tile_source(call, webcam, display_screen, remote_mirror: bool = True):
    """(source, mirror) of the guesser's video tile. Call role draw: the partner guesses -> the display-only
    capture of her video region; call role guess: the host guesses -> the (otherwise idle) webcam, mirrored
    like a selfie view. Local / two-screen: only the drawer's camera exists -> (None, False)."""
    if call is None:
        return None, False
    if call.role == DRAW:
        return display_screen, bool(remote_mirror)
    if call.role == GUESS:
        return webcam, True
    return None, False


def peek(source):
    """(frame, t_arrival) of a reader's newest frame without touching its counters, or None."""
    fn = getattr(source, "peek", None)
    if fn is None:
        return None
    try:
        return fn()
    except Exception:  # noqa: BLE001  (a released / failed reader)
        return None


def tile_frame(peeked, now_s: float, max_age_s: float = TILE_MAX_AGE_S, mirror: bool = False,
               max_w: int = TILE_MAX_W):
    """The frame to show in the tile, or None (-> avatar): no frame, older than max_age_s, or black."""
    if not peeked:
        return None
    frame, t_arr = peeked
    if frame is None or t_arr is None or now_s - t_arr > max_age_s or is_black(frame):
        return None
    h, w = frame.shape[:2]
    if w > max_w:
        frame = cv2.resize(frame, (max_w, max(1, round(h * max_w / w))), interpolation=cv2.INTER_AREA)
    elif not mirror:
        frame = frame.copy()  # never hand out the reader's array
    return cv2.flip(frame, 1) if mirror else frame


class GuesserTile:
    """Throttled tile frames: the source is peeked at most `max_fps` times per second; in between the last
    result is reused (but dropped once older than `max_age_s`). A new source object refreshes at once."""

    def __init__(self, max_fps: float = TILE_MAX_FPS, max_age_s: float = TILE_MAX_AGE_S, clock=time.perf_counter):
        self.period = 1.0 / max_fps if max_fps and max_fps > 0 else 0.0
        self.max_age_s = float(max_age_s)
        self.clock = clock
        self._src, self._mirror = None, False
        self._t_next = float("-inf")
        self._out, self._t_arr = None, None
        self.n_refresh = 0

    def frame(self, source, mirror: bool = False, now_s: float | None = None):
        now = self.clock() if now_s is None else now_s
        if source is None:
            self._src, self._out, self._t_arr = None, None, None
            return None
        if source is not self._src or mirror != self._mirror:
            self._src, self._mirror, self._t_next = source, mirror, float("-inf")
            self._out, self._t_arr = None, None
        if now < self._t_next:
            if self._out is not None and now - self._t_arr > self.max_age_s:
                self._out = None
            return self._out
        self._t_next = now + self.period
        self.n_refresh += 1
        p = peek(source)
        self._out = tile_frame(p, now, self.max_age_s, mirror)
        self._t_arr = p[1] if self._out is not None else None
        return self._out


# ---------------------------------------------------------------------------------------------- call views
def word_owner(role) -> str:
    """Which call-mode window may show the secret word: the DRAWER's. Role DRAW (the host draws) -> "host"
    (the private window); role GUESS (the partner draws) -> "shared" (the screen-shared window she sees)."""
    if role == DRAW:
        return HOST
    if role == GUESS:
        return SHARED
    raise ValueError(f"unknown call role {role!r}")


def _strips(width, target, card_no, role, round_active, drawer_name):
    """(shared_strip, host_strip): cached read-only strips of (STRIP_H, width, 3). The non-owner strip is
    built WITHOUT the target (hidden look from drawer_name only), so it cannot depend on it."""
    owner = word_owner(role)  # validates the role in every state
    size = (int(width), STRIP_H)
    if not round_active or target is None:
        s = render_word_strip(size=size)
        return s, s
    word = render_word_strip(word=target, card_no=card_no, size=size)
    hidden = render_word_strip(hidden_for=drawer_name or "?", size=size)
    return (word, hidden) if owner == SHARED else (hidden, word)


def _check_frame(frame):
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("frame must be a BGR uint8 array of shape (h, w, 3)")


def compose_call_views(frame, target, card_no, role, round_active, drawer_name):
    """Call mode's two windows from ONE GameView frame: (shared_img, host_img), each = `frame` with a strip
    of STRIP_H px appended at the bottom (shape (h + STRIP_H, w, 3), both always the same shape). The
    single place the secret word is routed:

      round_active and target is not None:
        the OWNER view (word_owner(role): host in role DRAW, shared in role GUESS) gets the word strip
        ("YOUR WORD" + target, + "CARD N" when card_no is not None); the other view gets the hidden strip
        "<drawer_name> is drawing - word hidden", built without target / card_no.
      otherwise: both strips neutral (identical, whatever the target).

    `round_active`: True from the moment the word is dealt (intro + PLAYING) until the round ends; after the
    round GameView's result scene already reveals the word to both, so the caller passes False then.
    The non-owner image never depends on `target` or `card_no`. `frame` is not mutated; fresh arrays are
    returned (see CallViews for the buffer-reusing version)."""
    _check_frame(frame)
    s_strip, h_strip = _strips(frame.shape[1], target, card_no, role, round_active, drawer_name)
    out = []
    for strip in (s_strip, h_strip):
        img = np.empty((frame.shape[0] + STRIP_H, frame.shape[1], 3), np.uint8)
        img[:frame.shape[0]] = frame
        img[frame.shape[0]:] = strip
        out.append(img)
    return out[0], out[1]


class CallViews:
    """`compose_call_views` with two preallocated output buffers (re-made only when the frame shape changes).

    `compose(...)` takes the same arguments and returns (shared_img, host_img); the arrays are REUSED and
    overwritten by the next call (copy them to keep them). Frame and strip are copied in on every call (the
    strip is a cached sprite, so no stale pixels survive even if the caller drew on a returned buffer)."""

    def __init__(self):
        self._shape = None
        self._bufs = None

    def compose(self, frame, target, card_no, role, round_active, drawer_name):
        _check_frame(frame)
        h, w = frame.shape[:2]
        if self._shape != frame.shape:
            self._shape = frame.shape
            self._bufs = (np.empty((h + STRIP_H, w, 3), np.uint8), np.empty((h + STRIP_H, w, 3), np.uint8))
        for buf, strip in zip(self._bufs, _strips(w, target, card_no, role, round_active, drawer_name)):
            buf[:h] = frame
            buf[h:] = strip
        return self._bufs[0], self._bufs[1]


# ---------------------------------------------------------------------------------------------- windows
def _overlap(a, b, margin=0):
    return (a[0] < b[0] + b[2] + margin and b[0] < a[0] + a[2] + margin
            and a[1] < b[1] + b[3] + margin and b[1] < a[1] + a[3] + margin)


def place_word_window(size, monitor, avoid=(), margin=30, title_h=40) -> tuple[int, int]:
    """(x, y) for the private word window of `size` on `monitor` (dict x, y, w, h) that overlaps none of the
    `avoid` rects (left, top, width, height; the title bar is counted in). Tries the four monitor corners,
    then below each avoided rect; falls back to the bottom-left corner."""
    w, h = size
    mx, my, mw, mh = monitor["x"], monitor["y"], monitor["w"], monitor["h"]
    top, bottom = my + margin + title_h, my + mh - h - margin
    cands = [(mx + margin, top), (mx + margin, bottom), (mx + mw - w - margin, bottom),
             (mx + mw - w - margin, top)]
    cands += [(a[0], a[1] + a[3] + margin) for a in avoid]
    for x, y in cands:
        r = (x, y - title_h, w, h + title_h)
        inside = x >= mx and y - title_h >= my and x + w <= mx + mw and y + h <= my + mh
        if inside and not any(_overlap(r, a) for a in avoid):
            return int(x), int(y)
    return int(cands[1][0]), int(cands[1][1])
