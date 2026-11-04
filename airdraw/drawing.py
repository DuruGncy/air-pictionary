"""Stroke storage in the Quick, Draw! *raw* format.

Each stroke is [[x0, x1, ...], [y0, y1, ...], [t0, t1, ...]] with t in ms since the
first point of the drawing. Storing raw, unsmoothed points with timestamps lets us
replay the exact same air drawings through different filters on Day 4.

Next to each raw stroke we keep a *display* stroke (smoothed points + brush style).
It is only used for rendering and is never saved.
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np

DEFAULT_STYLE = ((0, 0, 255), 4)  # (BGR colour, thickness)


class Drawing:
    def __init__(self):
        self.strokes: list[list[list[float]]] = []
        self._display: list[tuple[list, list, tuple]] = []  # parallel to strokes: (xs, ys, style)
        self._current = None
        self._current_display = None
        self._t0 = None
        # Bumped by every change that can alter all_strokes() (add_point, pen_up, undo, clear), so
        # the live classifier can skip frames where nothing changed. A counter, not a (strokes,
        # points) signature: undo + redraw back to the same counts must still count as a change.
        self.version = 0

    @property
    def is_drawing(self) -> bool:
        return self._current is not None

    def is_empty(self) -> bool:
        return not self.strokes and not self._current

    def pen_down(self, style=DEFAULT_STYLE):
        self._current = [[], [], []]
        self._current_display = ([], [], style)

    def add_point(self, x: float, y: float, t_ms: float, display: tuple[float, float] | None = None):
        """Store the raw point; `display` is the smoothed point to draw (defaults to raw)."""
        if self._current is None:
            self.pen_down()
        if self._t0 is None:
            self._t0 = t_ms
        xs, ys, ts = self._current
        xs.append(round(float(x), 1))
        ys.append(round(float(y), 1))
        ts.append(int(round(t_ms - self._t0)))
        dx, dy = display if display is not None else (x, y)
        self._current_display[0].append(float(dx))
        self._current_display[1].append(float(dy))
        self.version += 1

    def pen_up(self):
        # Drop 1-point strokes: they are almost always gesture glitches.
        if self._current is not None and len(self._current[0]) >= 2:
            self.strokes.append(self._current)
            self._display.append(self._current_display)
        if self._current is not None:
            self.version += 1  # a dropped 1-point stroke disappears from all_strokes()
        self._current = self._current_display = None

    def undo(self):
        if self._current is not None:
            self._current = self._current_display = None
            self.version += 1
        elif self.strokes:
            self.strokes.pop()
            self._display.pop()
            self.version += 1

    def clear(self):
        self.strokes, self._current, self._t0 = [], None, None
        self._display, self._current_display = [], None
        self.version += 1

    def all_strokes(self):
        """Raw strokes (what gets saved)."""
        return self.strokes + ([self._current] if self._current else [])

    def n_points(self) -> int:
        return sum(len(s[0]) for s in self.all_strokes())

    def display_strokes(self):
        """Smoothed strokes with style (what gets drawn)."""
        return self._display + ([self._current_display] if self._current_display else [])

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


def catmull_rom(pts: np.ndarray, samples: int = 4) -> np.ndarray:
    """Upsample a polyline with a Catmull-Rom spline (passes through every point)."""
    if len(pts) < 3:
        return pts
    p = np.vstack([pts[:1], pts, pts[-1:]])  # repeat ends so every segment has 4 control points
    p0, p1, p2, p3 = p[:-3, None], p[1:-2, None], p[2:-1, None], p[3:, None]
    t = np.linspace(0, 1, samples, endpoint=False)[None, :, None]
    curve = 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
                   + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3)
    return np.vstack([curve.reshape(-1, 2), pts[-1:]])


def render_strokes(img: np.ndarray, strokes):
    """Draw display strokes: (xs, ys, (colour, thickness))."""
    for xs, ys, (color, thickness) in strokes:
        if not xs:
            continue
        if len(xs) == 1:  # stroke just started: show a dot so pen-down feels instant
            cv2.circle(img, (int(xs[0]), int(ys[0])), max(1, thickness // 2), color, -1, cv2.LINE_AA)
            continue
        pts = catmull_rom(np.stack([xs, ys], axis=1).astype(np.float32))
        pts = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], False, color, thickness, cv2.LINE_AA)
