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


def fingers_extended(lm: np.ndarray, ratio: float = 1.1) -> dict[str, bool]:
    """A finger is extended if its tip is clearly farther from the wrist than its PIP joint.

    Distance-based instead of "tip.y < pip.y", so it still works when the hand is tilted.
    Expects pixel coordinates (normalized x/y have different scales).
    """
    wrist = lm[WRIST, :2]
    out = {}
    for name, (tip, pip) in FINGERS.items():
        d_tip = np.linalg.norm(lm[tip, :2] - wrist)
        d_pip = np.linalg.norm(lm[pip, :2] - wrist)
        out[name] = bool(d_tip > ratio * d_pip)
    return out


def classify(lm: np.ndarray | None) -> Gesture:
    if lm is None:
        return Gesture.NONE
    ext = fingers_extended(lm)
    n = sum(ext.values())
    if ext["index"] and n == 1:
        return Gesture.DRAW
    if ext["index"] and ext["middle"] and n == 2:
        return Gesture.HOVER
    if n == 4:
        return Gesture.PALM
    return Gesture.OTHER


class Debouncer:
    """Switch state only after a new gesture is seen k frames in a row.

    Without this, a single misclassified frame splits one stroke into two,
    which changes what the classifier sees. Cost: k-1 frames of extra latency
    at each transition (we backfill those points for pen-down, see day1_draw.py).
    k=1 disables debouncing.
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
