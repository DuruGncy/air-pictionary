"""Rule-based gestures from hand landmarks, plus a debouncer.

DRAW  = only the index finger extended        -> pen down
HOVER = index + middle extended ("peace")     -> pen up, cursor still moves
PALM  = all four fingers extended, held       -> clear canvas
NONE  = no hand visible
OTHER = anything else (transitional poses)
"""
from enum import Enum

import numpy as np

WRIST = 0
# (tip, pip) landmark indices per finger. The thumb is ignored on purpose:
# it is the noisiest finger and none of our gestures need it.
FINGERS = {"index": (8, 6), "middle": (12, 10), "ring": (16, 14), "pinky": (20, 18)}
INDEX_TIP = 8


class Gesture(str, Enum):
    NONE = "none"
    DRAW = "draw"
    HOVER = "hover"
    PALM = "palm"
    OTHER = "other"


def fingers_extended(lm: np.ndarray, prev: dict[str, bool] | None = None,
                     on: float = 1.15, off: float = 1.0) -> dict[str, bool]:
    """A finger is extended if its tip is clearly farther from the wrist than its PIP joint.

    Distance-based instead of "tip.y < pip.y", so it still works when the hand is tilted.
    Expects pixel coordinates (normalized x/y have different scales).

    Hysteresis: with `prev`, a finger that was extended stays extended until the
    ratio drops below `off`; a curled finger needs more than `on`. Pointing a bit
    toward the camera shortens the finger in 2D, and a single threshold would
    flicker right at the edge (= broken strokes). Without `prev`: the Day 1 single
    threshold of 1.1.
    """
    wrist = lm[WRIST, :2]
    out = {}
    for name, (tip, pip) in FINGERS.items():
        d_tip = np.linalg.norm(lm[tip, :2] - wrist)
        d_pip = np.linalg.norm(lm[pip, :2] - wrist)
        if prev is None:
            ratio = 1.1
        else:
            ratio = off if prev[name] else on
        out[name] = bool(d_tip > ratio * d_pip)
    return out


def classify(lm: np.ndarray | None, ext: dict[str, bool] | None = None) -> Gesture:
    if lm is None:
        return Gesture.NONE
    if ext is None:
        ext = fingers_extended(lm)
    n = sum(ext.values())
    if ext["index"] and n == 1:
        return Gesture.DRAW
    if ext["index"] and ext["middle"] and n == 2:
        return Gesture.HOVER
    if n == 4:
        return Gesture.PALM
    return Gesture.OTHER


class GestureClassifier:
    """classify() with per-finger hysteresis; remembers the previous frame's fingers.

    hysteresis / on / off are plain attributes so the UI can change them live.
    last_ext holds the latest per-finger result (None when no hand), for display.
    """

    def __init__(self, hysteresis: bool = True, on: float = 1.15, off: float = 1.0):
        self.hysteresis, self.on, self.off = hysteresis, on, off
        self._prev = None
        self.last_ext = None

    def __call__(self, lm: np.ndarray | None) -> Gesture:
        if lm is None:
            self._prev = self.last_ext = None  # hand lost: start fresh when it comes back
            return Gesture.NONE
        ext = fingers_extended(lm, self._prev if self.hysteresis else None, self.on, self.off)
        self._prev = ext if self.hysteresis else None
        self.last_ext = ext
        return classify(lm, ext)


class Debouncer:
    """Switch state only after a new gesture is seen k frames in a row.

    Without this, a single misclassified frame splits one stroke into two,
    which changes what the classifier sees. Cost: k-1 frames of extra latency
    at each transition. day1_draw.py compensates on both ends: the points before
    pen-down are backfilled, the points before pen-up (hand already changing pose)
    are dropped. k=1 disables debouncing.
    """

    def __init__(self, k: int = 3):
        self.k = max(1, k)
        self.state = Gesture.NONE
        self._cand = None
        self._count = 0

    def update(self, g: Gesture) -> Gesture:
        if g == self.state:
            self._cand, self._count = None, 0
            return self.state
        if g == self._cand:
            self._count += 1
        else:
            self._cand, self._count = g, 1
        if self._count >= self.k:
            self.state, self._cand, self._count = g, None, 0
        return self.state
