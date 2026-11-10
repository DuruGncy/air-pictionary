"""Match structure and round flow ("first to N"), beside `Game`. Pure Python: no cv2, no threads, no I/O.

Flow:  title -> intro (3-2-1, "Round 4 - Ben draws, Anna guesses") -> playing -> result -> intro -> ...
       -> (a team reaches `first_to`) result -> match_end -> (next request) intro of match 2 -> ...
All times are ms on the caller's clock (the app's frame clock). `first_to <= 0` = endless (never decided).

`Match` keeps its OWN team score for the current match (reset every match). Session totals stay in
`Game.score_ai / score_friend` and `CallSession.scores` (logs). On screen, show the MATCH score while a
match is active (`public()["score_humans"/"score_ai"]`); the session totals go to the logs only.

Integration recipe for play.py (pseudo-code):

    match = Match(first_to=args.first_to, intro_ms=3000)
    names = lambda: (turns.drawer, turns.guesser) if turns else (call_drawer_name, call_guesser_name)
    # key n (also n during the call countdown, after the swap of CallSession.run_auto):
    def request(now, auto=False):
        if game.state == PLAYING: game.skip(now); flush_rounds()   # finish the old round FIRST
        res = match.request_round(now, *names())   # "intro"|"start"|"new_match"|"match_end"|"busy"
        pending_auto = auto                        # remember for call.deal(auto=...) at intro end
    # every frame, after the key dispatch and flush_rounds():
    if match.intro_due(now):                       # also True at once for "start" / intro_ms=0
        start_round(now, auto=pending_auto)        # game.start / call.deal (+ turns.advance), flushes
        match.round_started(now)                   # AFTER start_round's flush_rounds (see below)
    # flush_rounds(): for r in game.pop_finished(): (call.record / turns names as today) then
    #     match.round_finished(r, now, drawer=r.get("drawer"), guesser=r.get("guesser"))
    # key x: playing -> game.skip(now) (the record reaches match via flush_rounds); intro -> match.cancel_intro(now)
    # key r (call) during the intro: swap_roles(...) is allowed (no Game round playing); then
    #     match.set_names(*names())
    # local turns: rotate the drawer BEFORE request_round (not at game.start) so the intro shows the
    #     right names; start_round must then not advance again.
    # auto-next (call): if call.due(now, game):
    #     if match.blocks_auto_next: call.next_at = None; match.request_round(now) -> "match_end" (no swap)
    #     else: call.run_auto(do_swap, lambda: request(now, auto=True))   # deal happens at intro end
    # key p: CallSession only (the 3 s intro is not paused; x cancels it). From match_end, n starts match 2.
    # On screen: match.public(now) (whitelisted, no current word); logs: match.summary() / all_summaries().

Record ordering: `Game.start()` ends a still-playing round as "skipped". Call `round_started` only after
those records were popped (play.py's `start_round` flushes at its end). As a guard, a record is counted
only in phase "playing", and a record whose `duration_ms` is longer than the time since `round_started`
(+ `STALE_TOL_MS`) belongs to an earlier round and is ignored.
"""
from __future__ import annotations

import math

TITLE, INTRO, PLAYING, RESULT, MATCH_END = "title", "intro", "playing", "result", "match_end"
PHASES = (TITLE, INTRO, PLAYING, RESULT, MATCH_END)
HUMANS, AI = "humans", "ai"
STALE_TOL_MS = 100.0

PUBLIC_KEYS = ("phase", "round_no", "first_to", "t_phase_ms", "intro_seconds_left", "drawer_name",
               "guesser_name", "winner", "rounds", "fastest", "score_humans", "score_ai", "match_no")


class Match:
    def __init__(self, first_to: int = 5, intro_ms: float = 3000):
        self.first_to = int(first_to)
        self.intro_ms = max(0.0, float(intro_ms))
        self.match_no = 1
        self.past: list[dict] = []  # summary() of every finished (reset) match
        self.drawer_name: str | None = None
        self.guesser_name: str | None = None
        self._reset_match()
        self.phase = TITLE
        self.t_phase = 0.0

    # ------------------------------------------------------------------ state
    def _reset_match(self):
        self.score_humans = 0
        self.score_ai = 0
        self.winner: str | None = None
        self.rounds: list[dict] = []
        self.ai_wrong_total = 0
        self.t_intro_end: float | None = None
        self.t_round_start: float | None = None

    def _enter(self, phase: str, now_ms: float):
        self.phase, self.t_phase = phase, float(now_ms)

    @property
    def endless(self) -> bool:
        return self.first_to <= 0

    @property
    def decided(self) -> bool:
        """A team reached `first_to` in this match (result of the deciding round, or match_end)."""
        return self.winner is not None

    @property
    def blocks_auto_next(self) -> bool:
        """True when the auto-flow must not start another round: the match is decided (the next request
        goes to match_end) or is at match_end (a new match needs a key)."""
        return self.decided

    def set_names(self, drawer_name=None, guesser_name=None) -> bool:
        """Update the displayed names (e.g. `r` swap during the intro). Allowed in every phase except
        "playing" (the round's names are fixed then). None keeps a name. Returns True if applied."""
        if self.phase == PLAYING:
            return False
        if drawer_name is not None:
            self.drawer_name = str(drawer_name)
        if guesser_name is not None:
            self.guesser_name = str(guesser_name)
        return True

    # ------------------------------------------------------------------ flow
    def request_round(self, now_ms: float, drawer_name=None, guesser_name=None) -> str:
        """The app asks for the next round (key `n` or the auto-flow). Returns what happened:

        "intro"     title/result -> intro; start the Game when `intro_due` turns True (after intro_ms).
        "start"     same, but due at once: intro_ms == 0, or a second request during the intro (skip).
        "new_match" from match_end: the old match is archived (`past`), scores/rounds reset, match_no += 1,
                    and the intro of round 1 begins (due at once if intro_ms == 0).
        "match_end" the match is decided (in its result): -> match_end. No round starts; wait for a key.
        "busy"      a round is playing: nothing changes (the app should skip/flush it first).
        Names (None keeps the old ones) are updated for every value except "busy".
        """
        if self.phase == PLAYING:
            return "busy"
        if self.phase != MATCH_END and self.decided:
            self._enter(MATCH_END, now_ms)
            return "match_end"
        self.set_names(drawer_name, guesser_name)
        if self.phase == INTRO:
            self.t_intro_end = float(now_ms)  # skip the countdown
            return "start"
        res = "intro"
        if self.phase == MATCH_END:
            self.past.append(self.summary())
            self.match_no += 1
            self._reset_match()
            res = "new_match"
        self._enter(INTRO, now_ms)
        self.t_intro_end = float(now_ms) + self.intro_ms
        if res == "intro" and self.intro_ms <= 0:
            res = "start"
        return res

    def intro_due(self, now_ms: float) -> bool:
        """True in the intro once its time has passed: start the Game round now, then `round_started`."""
        return self.phase == INTRO and self.t_intro_end is not None and now_ms >= self.t_intro_end

    def cancel_intro(self, now_ms: float) -> bool:
        """`x` during the intro: no round starts; back to "result" if a round was played, else "title"."""
        if self.phase != INTRO:
            return False
        self.t_intro_end = None
        self._enter(RESULT if self.rounds else TITLE, now_ms)
        return True

    def round_started(self, now_ms: float) -> bool:
        """The Game round really started. From the intro -> playing. From title/result/match_end (the app
        started a round without asking) it is accepted as an implicit request + skip (match_end / a decided
        result first opens a new match). Already playing -> ignored, returns False."""
        if self.phase == PLAYING:
            return False
        if self.phase != INTRO:
            if self.decided and self.phase != MATCH_END:
                self._enter(MATCH_END, now_ms)
            self.request_round(now_ms)
        self.t_intro_end = None
        self.t_round_start = float(now_ms)
        self._enter(PLAYING, now_ms)
        return True

    def round_finished(self, rec: dict, now_ms: float, drawer=None, guesser=None) -> bool:
        """Count a finished-round record (`Game.pop_finished`). Only in "playing", and only if the record
        is not stale (see module doc); otherwise ignored (False), nothing changes. ai -> AI point,
        friend -> Humans point, time_up / skipped -> nobody. Stores the public summary, enters "result",
        and decides the match when a team reaches `first_to`. Names: argument > rec["drawer"/"guesser"] >
        the names shown in the intro."""
        if self.phase != PLAYING or not isinstance(rec, dict):
            return False
        dur = float(rec.get("duration_ms") or 0.0)
        if self.t_round_start is not None and dur > (now_ms - self.t_round_start) + STALE_TOL_MS:
            return False
        outcome = rec.get("outcome")
        if outcome == "ai":
            self.score_ai += 1
        elif outcome == "friend":
            self.score_humans += 1
        ai_wrong = [e.get("label") for e in (rec.get("ai_said") or []) if not e.get("correct")]
        self.ai_wrong_total += len(ai_wrong)
        self.rounds.append({
            "round_no": len(self.rounds) + 1,
            "outcome": outcome,
            "word": rec.get("target"),
            "duration_s": round(dur / 1000.0, 1),
            "drawer": drawer if drawer is not None else rec.get("drawer", self.drawer_name),
            "guesser": guesser if guesser is not None else rec.get("guesser", self.guesser_name),
            "ai_wrong": ai_wrong,
        })
        if not self.endless and self.winner is None:
            if self.score_humans >= self.first_to:
                self.winner = HUMANS
            elif self.score_ai >= self.first_to:
                self.winner = AI
        self.t_round_start = None
        self._enter(RESULT, now_ms)
        return True

    # ------------------------------------------------------------------ views
    def round_no(self) -> int:
        """1-based number of the current or upcoming round: in title/intro/playing the next one
        (rounds played + 1); in result/match_end the round just finished (>= 1)."""
        if self.phase in (RESULT, MATCH_END):
            return max(1, len(self.rounds))
        return len(self.rounds) + 1

    def fastest(self) -> dict | None:
        """Fastest WON round of this match (earliest on ties), or None."""
        best = None
        for r in self.rounds:
            if r["outcome"] in ("ai", "friend") and (best is None or r["duration_s"] < best["duration_s"]):
                best = r
        if best is None:
            return None
        return {"round_no": best["round_no"], "who": AI if best["outcome"] == "ai" else HUMANS,
                "word": best["word"], "duration_s": best["duration_s"]}

    def public(self, now_ms: float) -> dict:
        """Whitelisted state for any screen (the guesser sees it). Exactly PUBLIC_KEYS. The current
        round's word is never in it: only words of FINISHED rounds (`rounds`, `fastest`)."""
        left = None
        if self.phase == INTRO and self.t_intro_end is not None:
            left = max(0, math.ceil((self.t_intro_end - now_ms) / 1000.0))
        return {
            "phase": self.phase,
            "round_no": self.round_no(),
            "first_to": self.first_to,
            "t_phase_ms": max(0.0, float(now_ms) - self.t_phase),
            "intro_seconds_left": left,
            "drawer_name": self.drawer_name,
            "guesser_name": self.guesser_name,
            "winner": self.winner,
            "rounds": [dict(r, ai_wrong=list(r["ai_wrong"])) for r in self.rounds],
            "fastest": self.fastest(),
            "score_humans": self.score_humans,
            "score_ai": self.score_ai,
            "match_no": self.match_no,
        }

    def summary(self) -> dict:
        """Stats of the current match for the capture JSON."""
        durs = [r["duration_s"] for r in self.rounds]
        outcomes: dict[str, int] = {}
        for r in self.rounds:
            outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
        return {
            "match_no": self.match_no,
            "first_to": self.first_to,
            "rounds_played": len(self.rounds),
            "score_humans": self.score_humans,
            "score_ai": self.score_ai,
            "winner": self.winner,
            "decided": self.decided,
            "outcomes": outcomes,
            "fastest": self.fastest(),
            "ai_wrong_total": self.ai_wrong_total,
            "durations_s": durs,
            "total_duration_s": round(sum(durs), 1),
            "mean_duration_s": round(sum(durs) / len(durs), 2) if durs else None,
        }

    def all_summaries(self) -> list[dict]:
        """Finished matches (`past`) plus the current one if it has rounds."""
        return [dict(s) for s in self.past] + ([self.summary()] if self.rounds else [])
