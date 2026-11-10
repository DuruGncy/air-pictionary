"""Tests for airdraw/game/match.py (match structure / round flow). Run with pytest."""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airdraw.game.match import PUBLIC_KEYS, Match  # noqa: E402
from airdraw.game.rounds import PLAYING as G_PLAYING, Game  # noqa: E402
from airdraw.game.turns import Turns  # noqa: E402

CONTRACT = {"phase", "round_no", "first_to", "t_phase_ms", "intro_seconds_left", "drawer_name",
            "guesser_name", "winner", "rounds", "fastest", "score_humans", "score_ai", "match_no"}


def rec(outcome, target="cat", duration_ms=1000.0, ai_said=None, **kw):
    return dict(target=target, outcome=outcome, duration_ms=duration_ms, ai_said=ai_said or [], **kw)


def play(m, t, outcome, target="cat", dur=1000.0, **kw):
    """One full round from title/result: request -> intro -> start -> finish. Returns the end time."""
    res = m.request_round(t, "Anna", "Ben")
    assert res in ("intro", "start", "new_match"), res
    t += m.intro_ms
    assert m.intro_due(t)
    assert m.round_started(t)
    t += dur
    assert m.round_finished(rec(outcome, target, dur, **kw), t)
    return t + 10


def test_public_keys_are_the_contract():
    assert set(PUBLIC_KEYS) == CONTRACT
    m = Match()
    assert set(m.public(0)) == CONTRACT
    p = m.public(0)
    assert p["phase"] == "title" and p["round_no"] == 1 and p["match_no"] == 1
    assert p["winner"] is None and p["fastest"] is None and p["rounds"] == []
    assert p["intro_seconds_left"] is None


def test_full_flow_humans_win():
    m = Match(first_to=3, intro_ms=3000)
    t = 0
    for i in range(3):
        t = play(m, t, "friend", target=f"w{i}", dur=1000 + i * 100)
        assert m.phase == "result"
    assert m.score_humans == 3 and m.score_ai == 0 and m.winner == "humans" and m.decided
    assert m.blocks_auto_next
    assert m.request_round(t, "Ben", "Anna") == "match_end"
    p = m.public(t + 5)
    assert p["phase"] == "match_end" and p["winner"] == "humans" and p["round_no"] == 3
    assert [r["word"] for r in p["rounds"]] == ["w0", "w1", "w2"]


def test_full_flow_ai_wins():
    m = Match(first_to=2, intro_ms=0)
    t = play(m, 0, "ai")
    t = play(m, t, "friend")
    assert not m.decided and not m.blocks_auto_next
    t = play(m, t, "ai")
    assert m.winner == "ai" and m.score_ai == 2 and m.score_humans == 1
    assert m.request_round(t) == "match_end"


def test_intro_timing_and_seconds_left():
    m = Match(intro_ms=3000)
    assert m.request_round(1000, "Anna", "Ben") == "intro"
    assert m.phase == "intro"
    left = lambda t: m.public(t)["intro_seconds_left"]  # noqa: E731
    assert left(1000) == 3 and left(1999) == 3
    assert left(2000) == 2 and left(2500) == 2 and left(3001) == 1
    assert not m.intro_due(3999)
    assert m.intro_due(4000) and left(4000) == 0
    assert m.public(1500)["t_phase_ms"] == 500
    assert m.round_started(4000)
    assert m.public(4000)["intro_seconds_left"] is None and m.phase == "playing"


def test_skip_intro_with_second_request():
    m = Match(intro_ms=3000)
    m.request_round(0, "Anna", "Ben")
    assert not m.intro_due(500)
    assert m.request_round(500) == "start"
    assert m.intro_due(500) and m.drawer_name == "Anna"


def test_intro_ms_zero():
    m = Match(intro_ms=0)
    assert m.request_round(100, "A", "B") == "start"
    assert m.intro_due(100)


def test_cancel_intro():
    m = Match()
    m.request_round(0)
    assert m.cancel_intro(10) and m.phase == "title"
    t = play(m, 20, "friend")
    m.request_round(t)
    assert m.cancel_intro(t + 1) and m.phase == "result"
    assert not m.cancel_intro(t + 2)


def test_nobody_scores_on_time_up_or_skipped():
    m = Match(first_to=1)
    t = play(m, 0, "time_up")
    t = play(m, t, "skipped")
    assert m.score_humans == m.score_ai == 0 and not m.decided
    assert [r["outcome"] for r in m.rounds] == ["time_up", "skipped"]
    assert m.fastest() is None


def test_decided_exactly_at_first_to():
    m = Match(first_to=3, intro_ms=0)
    t = 0
    for i in range(2):
        t = play(m, t, "friend")
        t = play(m, t, "ai")
        assert not m.decided
    t = play(m, t, "ai")
    assert m.decided and m.winner == "ai"
    assert m.public(t)["winner"] == "ai"  # set once decided, already in the result phase


def test_new_match_after_match_end():
    m = Match(first_to=1, intro_ms=3000)
    t = play(m, 0, "ai", ai_said=[{"label": "dog", "correct": False}, {"label": "cat", "correct": True}])
    assert m.request_round(t) == "match_end"
    assert m.request_round(t + 100, "Ben", "Anna") == "new_match"
    assert m.phase == "intro" and m.match_no == 2
    assert m.score_ai == m.score_humans == 0 and m.rounds == [] and m.winner is None
    p = m.public(t + 100)
    assert p["round_no"] == 1 and p["intro_seconds_left"] == 3 and p["drawer_name"] == "Ben"
    assert len(m.past) == 1 and m.past[0]["winner"] == "ai" and m.past[0]["ai_wrong_total"] == 1
    assert m.intro_due(t + 3100)
    s = m.all_summaries()
    assert len(s) == 1  # the new match has no rounds yet


def test_endless_mode():
    m = Match(first_to=0, intro_ms=0)
    t = 0
    for _ in range(12):
        t = play(m, t, "friend")
    assert not m.decided and not m.blocks_auto_next and m.winner is None
    assert m.request_round(t) == "start"


def test_public_never_contains_current_word():
    secret = "zebra-secret"
    m = Match(first_to=2, intro_ms=1000)
    t = play(m, 0, "friend", target="sun")
    # Next round: the app knows "zebra-secret" but never passes it to Match until the finish.
    m.request_round(t, "Anna", "Ben")
    for tt in (t, t + 500):
        assert secret not in json.dumps(m.public(tt))
    m.round_started(t + 1000)
    for tt in (t + 1000, t + 3000):
        dumped = json.dumps(m.public(tt))
        assert secret not in dumped and set(m.public(tt)) == CONTRACT
    m.round_finished(rec("ai", secret, 2000), t + 3000)
    assert secret in json.dumps(m.public(t + 3001))  # finished rounds are public


def test_ai_wrong_extraction():
    m = Match(intro_ms=0)
    said = [{"label": "dog", "t_ms": 100, "p": 0.97, "correct": False},
            {"label": "house", "t_ms": 300, "p": 0.96, "correct": False},
            {"label": "cat", "t_ms": 500, "p": 0.99, "correct": True}]
    play(m, 0, "ai", ai_said=said)
    assert m.public(5000)["rounds"][0]["ai_wrong"] == ["dog", "house"]
    assert m.summary()["ai_wrong_total"] == 2


def test_fastest_guess():
    m = Match(first_to=0, intro_ms=0)
    t = play(m, 0, "friend", target="a", dur=5000)
    t = play(m, t, "skipped", target="b", dur=500)  # not a won round
    t = play(m, t, "ai", target="c", dur=2000)
    t = play(m, t, "friend", target="d", dur=2000)  # tie: earliest wins
    assert m.public(t)["fastest"] == {"round_no": 3, "who": "ai", "word": "c", "duration_s": 2.0}
    s = m.summary()
    assert s["rounds_played"] == 4 and s["durations_s"] == [5.0, 0.5, 2.0, 2.0]
    assert s["outcomes"] == {"friend": 2, "skipped": 1, "ai": 1}


def test_names_updated_during_intro_and_round_names():
    m = Match(intro_ms=3000)
    m.request_round(0, "Anna", "Ben")
    assert m.set_names("Ben", "Anna")
    assert m.public(10)["drawer_name"] == "Ben"
    m.round_started(3000)
    assert not m.set_names("X", "Y")  # fixed while playing
    m.round_finished(rec("friend"), 4000)
    assert m.rounds[0]["drawer"] == "Ben" and m.rounds[0]["guesser"] == "Anna"
    m.request_round(5000)
    m.round_started(8000)
    m.round_finished(rec("friend", drawer="Rec"), 9000, guesser="Arg")
    assert m.rounds[1]["drawer"] == "Rec" and m.rounds[1]["guesser"] == "Arg"


def test_out_of_order_calls_do_not_corrupt():
    m = Match(first_to=1, intro_ms=3000)
    assert not m.round_finished(rec("ai"), 0)  # title
    assert m.phase == "title" and m.score_ai == 0
    m.request_round(0)
    assert not m.round_finished(rec("ai"), 100)  # intro
    assert m.phase == "intro" and m.score_ai == 0
    assert m.round_started(3000)
    assert not m.round_started(3001)  # double start
    assert m.request_round(3002) == "busy" and m.phase == "playing"
    # Stale record: a round that began before this one (Game.start skipped it), popped after round_started.
    assert not m.round_finished(rec("skipped", duration_ms=60000), 3000)
    assert m.phase == "playing" and m.rounds == []
    assert m.round_finished(rec("friend", duration_ms=2000), 5000)
    assert not m.round_finished(rec("ai", duration_ms=1), 5001)  # double finish
    assert m.score_humans == 1 and m.score_ai == 0 and m.winner == "humans"
    assert not m.round_finished("garbage", 5002)


def test_round_started_without_request():
    m = Match(first_to=1, intro_ms=3000)
    assert m.round_started(0) and m.phase == "playing" and m.public(0)["round_no"] == 1
    m.round_finished(rec("ai"), 1000)
    assert m.decided
    assert m.round_started(2000)  # decided + no request: opens match 2
    assert m.match_no == 2 and m.phase == "playing" and m.score_ai == 0


def test_sim_with_real_game_three_rounds():
    names = ["cat", "dog", "sun", "house"]
    game = Game(names, duration_ms=0, threshold=0.5, lock_frames=3)
    match = Match(first_to=2, intro_ms=3000)
    turns = Turns(["Anna", "Ben"])
    rng = random.Random(0)
    t = 0.0
    secrets = []

    def flush(now):
        for r in game.pop_finished():
            r.update(drawer=turns.drawer, guesser=turns.guesser)
            match.round_finished(r, now, drawer=r["drawer"], guesser=r["guesser"])

    def begin(now, first):
        if not first:
            turns.advance()
        assert match.request_round(now, turns.drawer, turns.guesser) == "intro"
        now += 3000
        assert match.intro_due(now)
        secrets.append(game.start(now, rng))
        flush(now)
        assert match.round_started(now)
        live = {k: v for k, v in match.public(now).items() if k not in ("rounds", "fastest")}
        assert secrets[-1] not in json.dumps(live)  # finished rounds may hold the same word by chance
        assert len(match.public(now)["rounds"]) == len(secrets) - 1
        return now

    # Round 1: AI locks.
    t = begin(t, True)
    for _ in range(3):
        t += 100
        game.update(t, [(game.target, 0.9)], 50)
    flush(t)
    assert match.phase == "result" and match.score_ai == 1
    # Round 2: the AI says a wrong word, then the friend guesses.
    t = begin(t + 1000, False)
    wrong = next(n for n in names if n != game.target)
    for _ in range(3):
        t += 100
        game.update(t, [(wrong, 0.97)], 40)
    assert game.state == G_PLAYING
    t += 500
    game.friend_guessed(t)
    flush(t)
    assert match.score_humans == 1 and match.rounds[1]["ai_wrong"] == [wrong]
    assert match.rounds[1]["drawer"] == "Ben"
    # Round 3: friend again -> humans reach 2.
    t = begin(t + 1000, False)
    t += 1200
    game.friend_guessed(t)
    flush(t)
    assert match.winner == "humans" and match.blocks_auto_next
    assert match.request_round(t + 1000) == "match_end"
    p = match.public(t + 1000)
    assert [r["word"] for r in p["rounds"]] == secrets
    assert (p["score_humans"], p["score_ai"]) == (2, 1)
    assert (game.score_friend, game.score_ai) == (2, 1)  # session totals agree here
    assert match.summary()["rounds_played"] == 3
