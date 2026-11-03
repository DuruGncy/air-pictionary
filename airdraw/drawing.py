"""Stroke storage in the Quick, Draw! *raw* format.

Each stroke is [[x0, x1, ...], [y0, y1, ...], [t0, t1, ...]] with t in ms since the
first point of the drawing. Storing raw, unsmoothed points with timestamps lets us
replay the exact same air drawings through different filters on Day 4.
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np


class Drawing:
    def __init__(self):
        self.strokes: list[list[list[float]]] = []
        self._current = None
        self._t0 = None

    @property
    def is_drawing(self) -> bool:
        return self._current is not None

    def is_empty(self) -> bool:
        return not self.strokes and not self._current

    def pen_down(self):
        self._current = [[], [], []]

    def add_point(self, x: float, y: float, t_ms: float):
        if self._current is None:
            self.pen_down()
        if self._t0 is None:
            self._t0 = t_ms
        xs, ys, ts = self._current
        xs.append(round(float(x), 1))
        ys.append(round(float(y), 1))
        ts.append(int(round(t_ms - self._t0)))

    def pen_up(self):
        # Drop 1-point strokes: they are almost always gesture glitches.
        if self._current is not None and len(self._current[0]) >= 2:
            self.strokes.append(self._current)
        self._current = None

    def undo(self):
        if self._current is not None:
            self._current = None
        elif self.strokes:
            self.strokes.pop()

    def clear(self):
        self.strokes, self._current, self._t0 = [], None, None

    def all_strokes(self):
        return self.strokes + ([self._current] if self._current else [])

    def to_record(self, word: str, frame_size: tuple[int, int], **meta) -> dict:
        return {
            "word": word,
            "source": "air",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "frame_size": list(frame_size),  # (w, h): needed to normalize later
            "drawing": self.all_strokes(),
            **meta,
        }


def append_ndjson(record: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def render_strokes(img: np.ndarray, strokes, color=(0, 0, 255), thickness=4):
    for xs, ys, _ in strokes:
        if len(xs) < 2:
            continue
        pts = np.stack([xs, ys], axis=1).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], False, color, thickness, cv2.LINE_AA)
