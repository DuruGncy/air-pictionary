"""Secret card deck for remote play (guesser-side word lookup).

The drawer sees only a CARD NUMBER on the shared screen and looks the word up on a printed/sent card
sheet generated once from a secret seed (`scripts/tools/make_cards.py`); the other player never opens it.

Numbering: cycle `c` (0, 1, 2, ...) is a permutation of all N categories, shuffled from (seed, c).
Card numbers keep INCREASING across cycles: cycle c holds cards c*N+1 .. (c+1)*N. So the sheet for
`cycles=3` covers cards 1..3N. A game that deals past the sheet's last card (e.g. > 90 cards of 30
categories) would show a number the sheet does not list; keep `--cycles` big enough for a session.
Pure Python, deterministic (sha256, not the salted builtin hash()).
"""
from __future__ import annotations

import hashlib
import random


def _rng(seed: str, cycle: int) -> random.Random:
    digest = hashlib.sha256(f"{seed}|{cycle}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest, "big"))


def make_deck(seed: str, categories, cycle: int = 0) -> list[str]:
    """Deterministic shuffle of `categories` for (seed, cycle)."""
    cards = list(categories)
    _rng(str(seed), cycle).shuffle(cards)
    return cards


def card_target(seed: str, categories, card_no: int) -> str:
    """Word for a 1-based global card number (the sheet mapping)."""
    n = len(list(categories))
    cycle, pos = divmod(card_no - 1, n)
    return make_deck(seed, categories, cycle)[pos]


class Deck:
    """Deals cards in order: `next()` -> (card_no, target), card_no from 1, continuing across cycles."""

    def __init__(self, seed: str, categories):
        self.seed = str(seed)
        self.categories = list(categories)
        if not self.categories:
            raise ValueError("need at least one category")
        self.dealt = 0
        self._cycle = -1
        self._cards: list[str] = []

    def next(self) -> tuple[int, str]:
        n = len(self.categories)
        cycle, pos = divmod(self.dealt, n)
        if cycle != self._cycle:
            self._cards, self._cycle = make_deck(self.seed, self.categories, cycle), cycle
        self.dealt += 1
        return self.dealt, self._cards[pos]
