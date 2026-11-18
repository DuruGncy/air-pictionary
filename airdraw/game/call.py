"""Call mode (play.py --call): two players over a video call, ONE laptop, roles swap after every round.

Pure Python (no cv2, no devices), so the rules can be unit tested (tests/test_call_mode.py).

Roles (from the laptop user's point of view):
  DRAW  (role A) "I draw":   the user air-draws in front of the webcam; the partner guesses out loud and
                             is heard through WASAPI loopback (the call audio). Random target.
  GUESS (role B) "She draws": the partner air-draws in front of her camera; her call video is grabbed from
                             a screen region. The user guesses with the mic. With a `Deck` the target is
                             dealt from it: a window shows the CARD NUMBER, the partner looks the word up on
                             her card sheet (scripts/tools/make_cards.py). Without a deck (optional since the
                             two-window call view) the target is random like role A, and the word reaches the
                             partner only through the SHARED window's word strip, never the host's window
                             (airdraw.game.session_ui.compose_call_views routes it).
Role A never uses the deck: the guesser (partner) holds the card sheet, so a card number on her screen
would give the word away.

Scoring is a team score "Humans vs AI": the first correct guess wins the round's point (AI lock -> AI,
the human guesser -> Humans; skip / time_up -> nobody). `self.scores` still keeps per-player counts
("you", "partner", "ai") for the logs; the shared window's `scoreboard()` shows only Humans (you +
partner) and AI. Whoever guesses in a round gets the friend point. Scores are attributed with the role the round was DEALT in (a swap is refused
while a round is playing, so that is also the role it finished in).

Auto-flow (--auto-next SECONDS, default 5 with --call; 0 = off, manual `n` / `r` only): when a round ends
(any outcome, `x` skip included) a countdown starts; at `next_at` the roles swap (the app's full swap path)
and the next round starts (`run_auto`). `n` during the countdown does that at once; `r` during it swaps by
hand and cancels the pending swap (the round then starts in the role the user chose); `p` pauses (no
countdown; `n` / `r` still work by hand) and resuming restarts the countdown. A failed automatic swap (no
screen region, screen capture error, or an app-side rule such as a required deck) keeps the current role and PAUSES the flow, so it never loops.
`countdown()` is the whitelisted display data (seconds, next drawer's name, paused): it says nothing about
the next round's word or card, and the next card is dealt only when the round starts (`deal`).

Frame timing across a source swap (webcam <-> screen region): both sources stamp frames with
time.perf_counter(), so the app's frame clock is shared; still, a frame grabbed before the swap can be
handed out after it. `accept_frame()` drops such stale frames, and `frame_time()` makes the timestamps
fed to MediaPipe (VIDEO mode) strictly increasing in whole milliseconds, whatever the sources do.
"""
from __future__ import annotations

import math

from airdraw.game.rounds import PLAYING

DRAW, GUESS = "draw", "guess"
ROLES = (DRAW, GUESS)
YOU = "you"  # drawer/guesser value for the laptop user in logs


class CallSession:
    def __init__(self, role: str = DRAW, partner_name: str = "partner", my_name: str = "Host", deck=None,
                 auto_next_s: float = 0.0):
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}, got {role!r}")
        self.role = role
        self.partner_name = str(partner_name)
        self.my_name = str(my_name)
        self.deck = deck
        self.scores = {"you": 0, "partner": 0, "ai": 0}
        self.n_swaps = 0
        self._round_role: str | None = None  # role the current/last round was dealt in
        self.t_swap: float | None = None     # perf_counter seconds of the last swap
        self._last_ts: int | None = None     # last integer ms timestamp handed to the tracker
        # Auto-flow (all times on the app's frame clock, ms). auto_next_ms 0 = off.
        self.auto_next_ms = max(0.0, float(auto_next_s or 0.0)) * 1000.0
        self.paused = False
        self.next_at: float | None = None  # when the next round starts automatically (None = no countdown)
        self._swap_pending = False  # a round ended and no swap happened since: the countdown swaps first
        self._after_round = False   # a round ended and none started since (resume may restart the countdown)
        self._round_auto = False    # the current/last round was started by the countdown
        self.show_keys = True       # key bar in the shared window (`h`)
        self.n_auto_swaps = 0       # swaps done by the auto-flow (at the countdown's end or early with `n`)
        self.n_auto_rounds = 0      # rounds started by the countdown (not by a key)
        self.n_pauses = 0           # `p` pauses (fallbacks not included)
        self.n_auto_fallbacks = 0   # automatic swaps that failed and paused the flow

    # ------------------------------------------------------------ roles
    @property
    def drawer(self) -> str:
        """Who draws now, as logged: "you" or the partner name."""
        return YOU if self.role == DRAW else self.partner_name

    @property
    def guesser(self) -> str:
        return self.partner_name if self.role == DRAW else YOU

    @property
    def voice_source(self) -> str:
        """Where the guesser's voice comes from: the call audio (loopback) or the laptop mic."""
        return "loopback" if self.role == DRAW else "mic"

    @property
    def frame_source(self) -> str:
        """Where the drawer's hand is seen: the laptop webcam or the call video (screen region)."""
        return "webcam" if self.role == DRAW else "screen"

    @property
    def shows_dashboard(self) -> bool:
        """Role B: the user is the guesser and sees the whole screen, so the drawer dashboard (target,
        AI top-3) must not be shown at all."""
        return self.role == DRAW

    def can_swap(self, game) -> bool:
        return game is None or game.state != PLAYING

    def can_swap_to(self, role) -> bool:
        """Any known role (the deck is optional for role GUESS; the app may add its own rules)."""
        return role in ROLES

    def swap(self, game, t_now: float | None = None) -> bool:
        """Toggle the role. Refused (False) while a round is PLAYING.
        `t_now` (perf_counter s): frames that arrived at or before it are stale (see accept_frame)."""
        new = GUESS if self.role == DRAW else DRAW
        if not self.can_swap(game) or not self.can_swap_to(new):
            return False
        self.role = new
        self.n_swaps += 1
        self._swap_pending = False  # a manual swap during the countdown replaces the automatic one
        if t_now is not None:
            self.t_swap = t_now
        return True

    # ------------------------------------------------------------ frames
    def accept_frame(self, t_arrival: float) -> bool:
        """False for a frame that arrived before the last swap (stale frame of the other source)."""
        return self.t_swap is None or t_arrival > self.t_swap

    def frame_time(self, now_ms: float) -> float:
        """`now_ms`, raised if needed so that int(result) is strictly above the last returned value."""
        ts = int(now_ms)
        if self._last_ts is not None and ts <= self._last_ts:
            ts = self._last_ts + 1
            now_ms = float(ts)
        self._last_ts = ts
        return now_ms

    # ------------------------------------------------------------ rounds
    def deal(self, game, now_ms: float, rng=None, auto: bool = False) -> str:
        """Start a round. Role B with a deck: next card of the deck (card_no shown, never the word). Role A,
        or role B without a deck: random target (`rng`), card_no None.
        `auto`: started by the countdown (logged as the round's `auto` column). Ends any countdown."""
        if self.role == GUESS and self.deck is not None:
            card_no, target = self.deck.next()
            game.start(now_ms, target=target, card_no=card_no)
        else:
            game.start(now_ms, rng)
        self._round_role = self.role
        self._round_auto = bool(auto)
        self.n_auto_rounds += bool(auto)
        self.next_at, self._swap_pending, self._after_round = None, False, False
        return game.target

    def record(self, rec: dict) -> dict:
        """Annotate a finished round record (Game.pop_finished) and attribute its point.

        Adds role, drawer, guesser, card_no and source ("call_local" = webcam drawing by the user,
        "call_remote" = the partner's drawing grabbed from the call video) and auto (True = the round was
        started by the countdown). ai -> AI point,
        friend -> the guesser's point; time_up / skipped -> nobody."""
        role = self._round_role or self.role
        drawer = YOU if role == DRAW else self.partner_name
        guesser = self.partner_name if role == DRAW else YOU
        rec.setdefault("card_no", None)  # Game puts the card number of the round in its record
        rec.update(role=role, drawer=drawer, guesser=guesser, auto=self._round_auto,
                   source="call_local" if role == DRAW else "call_remote")
        if rec.get("outcome") == "ai":
            self.scores["ai"] += 1
        elif rec.get("outcome") == "friend":
            self.scores["partner" if guesser != YOU else "you"] += 1
        return rec

    def scoreboard(self) -> dict:
        """The whitelisted scoreboard for the shared window (see ui.dashboard.scoreboard_spec): the team
        score, entries [("Humans", you + partner), ("AI", ai)]; per-player counts stay in `self.scores`."""
        return dict(entries=[("Humans", self.scores["you"] + self.scores["partner"]), ("AI", self.scores["ai"])],
                    speaker=self.partner_name if self.role == DRAW else self.my_name)

    # ------------------------------------------------------------ auto-flow
    @property
    def auto(self) -> bool:
        return self.auto_next_ms > 0

    @property
    def counting_down(self) -> bool:
        return self.next_at is not None

    def round_ended(self, t_end_ms: float, game=None):
        """A round finished at `t_end_ms` (any outcome). Starts the countdown unless paused / auto off.
        Ignored when a new round is already PLAYING (the old one was ended by starting the next)."""
        if game is not None and game.state == PLAYING:
            return
        self._after_round = self._swap_pending = True
        self.next_at = t_end_ms + self.auto_next_ms if self.auto and not self.paused else None

    def due(self, now_ms: float, game=None) -> bool:
        """True once the countdown has run out (and no round is playing): call run_auto now."""
        return (self.next_at is not None and now_ms >= self.next_at
                and (game is None or game.state != PLAYING))

    def run_auto(self, do_swap, do_deal) -> str:
        """End of the countdown (or `n` during it): swap roles if still pending, then start the round.

        `do_swap()` is the app's full swap path (sources, voice, dashboard; True on success), `do_deal()`
        starts the round (the app's round:new path, which calls `deal`). The countdown is cleared first,
        so this runs once per countdown. A failed swap keeps the role, pauses the auto-flow (no retry
        loop) and starts nothing. Returns "started" or "fallback"."""
        self.next_at = None
        if self._swap_pending:
            if not do_swap():
                self.pause()
                self.n_auto_fallbacks += 1
                return "fallback"
            self._swap_pending = False
            self.n_auto_swaps += 1
        do_deal()
        return "started"

    def pause(self):
        """Pause the auto-flow without counting a `p` press (failed automatic swap, forced swap)."""
        self.paused, self.next_at = True, None

    def cancel_countdown(self):
        """Stop a running countdown WITHOUT pausing the auto-flow (--ui game: the match is decided, so no
        next round starts by itself). The pending swap is kept: the next round (a new match, `n`) still
        swaps roles first. Counts nothing."""
        self.next_at = None

    @property
    def swap_pending(self) -> bool:
        """A round ended and no swap happened since (the auto path swaps before the next round)."""
        return self._swap_pending

    def toggle_pause(self, now_ms: float, game=None) -> bool:
        """`p`: pause / resume the auto-flow. Resuming after a finished round restarts the full countdown.
        Returns the new paused state (always False, nothing changed, when the auto-flow is off)."""
        if not self.auto:
            return False
        self.paused = not self.paused
        if self.paused:
            self.n_pauses += 1
            self.next_at = None
        elif self._after_round and (game is None or game.state != PLAYING):
            self.next_at = now_ms + self.auto_next_ms
        return self.paused

    def toggle_keys(self) -> bool:
        """`h`: show / hide the key bar of the shared window."""
        self.show_keys = not self.show_keys
        return self.show_keys

    @property
    def next_drawer_name(self) -> str:
        """Display name of who draws in the next round (after the pending swap, if any)."""
        role = (GUESS if self.role == DRAW else DRAW) if self._swap_pending else self.role
        return self.my_name if role == DRAW else self.partner_name

    def countdown(self, now_ms: float) -> dict | None:
        """The whitelisted countdown for the screens (see ui.dashboard.countdown_spec): ONLY
        seconds_left (whole seconds, >= 1), next_drawer_name and paused. Nothing about the next round's
        word or card: the card is dealt when the round starts. None = nothing to show."""
        if not self.auto:
            return None
        if self.paused:
            return dict(paused=True)
        if self.next_at is None:
            return None
        return dict(seconds_left=max(1, math.ceil((self.next_at - now_ms) / 1000.0)),
                    next_drawer_name=self.next_drawer_name, paused=False)

    def stats(self) -> dict:
        """Auto-flow counters for the capture JSON `call` block."""
        return dict(auto_next_s=self.auto_next_ms / 1000.0, auto_rounds=self.n_auto_rounds,
                    auto_swaps=self.n_auto_swaps, pauses=self.n_pauses, auto_fallbacks=self.n_auto_fallbacks,
                    paused_at_end=self.paused, show_keys_at_end=self.show_keys)
