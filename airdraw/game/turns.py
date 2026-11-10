"""Turn order for the local / two-screen modes: who draws, who guesses. Pure Python, unit tested.

The game is "Humans vs AI": one human draws, the other human(s) and the AI race to guess, and the first
correct guess wins the point (see airdraw/game/rounds.py). The drawer rotates after EVERY round, skipped
rounds included, so turns always alternate. With more than two players the guesser is the next player in
the list; the others may shout too, and any correct human guess counts for the Humans team.
"""
from __future__ import annotations


class Turns:
    def __init__(self, players=("Player 1", "Player 2")):
        names = [str(p).strip() for p in (players or ())]
        names = [n for n in names if n]
        if len(names) < 2:
            raise ValueError(f"need at least 2 player names, got {names!r}")
        self.players = names
        self._index = 0
        self.n_turns = 0  # number of advance() calls (finished turns)

    @property
    def index(self) -> int:
        """Index of the current drawer in `players`."""
        return self._index

    @property
    def drawer(self) -> str:
        return self.players[self._index]

    @property
    def guesser(self) -> str:
        """The next player in order after the drawer."""
        return self.players[(self._index + 1) % len(self.players)]

    def advance(self) -> str:
        """Rotate the drawer to the next player (call after every round). Returns the new drawer."""
        self._index = (self._index + 1) % len(self.players)
        self.n_turns += 1
        return self.drawer
