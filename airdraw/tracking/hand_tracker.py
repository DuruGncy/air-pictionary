"""Thin wrapper around MediaPipe's HandLandmarker (Tasks API).

Why a wrapper: the rest of the code only sees numpy arrays, so on Day 6 we
can swap the backend or time it without touching the game logic.
"""
from pathlib import Path
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from airdraw.paths import MODELS

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = MODELS / "hand_landmarker.task"


def ensure_model(path: Path = MODEL_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading hand landmarker model to {path} ...")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


class HandTracker:
    """Returns hands as (21, 3) arrays in *pixel* coordinates (x, y) plus MediaPipe's relative z.

    After each process() call, also available (same order as the returned hands):
      last_world:  list of (21, 3) world landmarks in metres (origin near the hand's
                   centre). Metric 3D, so finger angles from these don't suffer from
                   foreshortening when a finger points toward the camera.
      last_scores: list of handedness scores (float, NaN if unavailable).

    Confidences (MediaPipe defaults 0.5):
      min_det:      palm detector threshold, used when (re)acquiring a hand;
      min_presence: hand-presence score below which tracking is considered lost
                    and the detector runs again;
      min_track:    landmark tracking threshold (box-to-box), below which the
                    detector runs again on the next frame.
    `min_conf` is kept for backward compatibility: if given, it sets all three.
    """

    def __init__(self, num_hands: int = 1, model_path: Path = MODEL_PATH, min_conf: float | None = None,
                 min_det: float = 0.5, min_presence: float = 0.5, min_track: float = 0.5):
        if min_conf is not None:
            min_det = min_presence = min_track = min_conf
        self.min_det, self.min_presence, self.min_track = min_det, min_presence, min_track
        ensure_model(model_path)
        options = vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
            # VIDEO mode is synchronous and reuses tracking between frames
            # (cheaper than detecting from scratch). It is also easy to time.
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_det,
            min_hand_presence_confidence=min_presence,
            min_tracking_confidence=min_track,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1
        self.last_world: list[np.ndarray] = []
        self.last_scores: list[float] = []

    def process(self, frame_bgr: np.ndarray, timestamp_ms: float) -> list[np.ndarray]:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # VIDEO mode requires strictly increasing timestamps.
        ts = max(int(timestamp_ms), self._last_ts + 1)
        self._last_ts = ts
        result = self._landmarker.detect_for_video(image, ts)
        hands = []
        for hand in result.hand_landmarks:
            arr = np.array([[lm.x * w, lm.y * h, lm.z] for lm in hand], dtype=np.float32)
            hands.append(arr)
        self.last_world = [
            np.array([[lm.x, lm.y, lm.z] for lm in hand], dtype=np.float32)
            for hand in (result.hand_world_landmarks or [])
        ]
        scores = []
        for i in range(len(hands)):
            try:
                scores.append(float(result.handedness[i][0].score))
            except (AttributeError, IndexError, TypeError):
                scores.append(float("nan"))
        self.last_scores = scores
        return hands

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
