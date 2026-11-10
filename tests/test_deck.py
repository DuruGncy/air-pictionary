"""Plain-assert tests for airdraw/game/deck.py + card_no in rounds. Run: .venv/Scripts/python.exe tests/test_deck.py"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airdraw.game.deck import Deck, card_target, make_deck  # noqa: E402
from airdraw.game.rounds import PLAYING, Game  # noqa: E402

CATS = [f"word{i}" for i in range(12)]


def test_deterministic_and_seed_dependent():
    assert make_deck("s", CATS) == make_deck("s", CATS)
    assert make_deck("s", CATS) != make_deck("t", CATS)
    assert make_deck("s", CATS, 0) != make_deck("s", CATS, 1)


def test_cycles_are_permutations():
    d = Deck("s", CATS)
    for c in range(3):
        cards = [d.next() for _ in CATS]
        assert [n for n, _ in cards] == list(range(c * 12 + 1, c * 12 + 13))
        assert sorted(t for _, t in cards) == sorted(CATS)


def test_deck_matches_sheet_mapping():
    d = Deck("secret", CATS)
    for _ in range(40):
        n, t = d.next()
        assert t == card_target("secret", CATS, n)
    sheet = sum((make_deck("secret", CATS, c) for c in range(4)), [])
    d2 = Deck("secret", CATS)
    assert [d2.next()[1] for _ in range(48)] == sheet


def test_rounds_with_deck():
    g = Game(CATS)
    d = Deck("s", CATS)
    assert g.public_round_info(0)["card_no"] is None
    for i in range(30):
        n, t = d.next()
        assert g.start(i * 1000, target=t, card_no=n) == t
        assert g.target == t and g.card_no == n
        pub = g.public_round_info(i * 1000 + 5)
        assert pub["state"] == PLAYING and pub["card_no"] == n
        assert "target" not in pub
        assert all(v != t for v in pub.values()), pub
        g.skip(i * 1000 + 10)
    # default behaviour unchanged
    g2 = Game(CATS)
    g2.start(0, random.Random(0))
    assert g2.card_no is None and g2.public_round_info(1)["card_no"] is None


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
