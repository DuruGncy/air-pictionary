"""Render every scene of the game UI (airdraw/ui/game_view.py) to PNG, offscreen: no window, no camera.

Realistic, deterministic inputs (fixed now_ms, synthetic stand-ins for the camera frame and the guesser's
video tile: a soft gradient with a drawn house / a head-and-shoulders silhouette, never noise).
Also writes a 2x2 contact sheet for the README (playing mid, intro, result, match end).

Example: python scripts/tools/preview_ui.py            -> docs/img/ui/*.png + docs/img/game_ui.png
         python scripts/tools/preview_ui.py --out some/dir --no-sheet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # repo root: scripts/<stage>/<name>.py
sys.path.insert(0, str(ROOT))

from airdraw.paths import DOCS_IMG  # noqa: E402
from airdraw.tracking.drawing import render_strokes  # noqa: E402
from airdraw.ui.game_view import GameView, render_word_card  # noqa: E402

FRAME = (640, 480)
KEYS = ["n: new round", "x: skip", "y: guessed it", "r: swap roles", "p: pause", "u: undo", "c: clear",
        "w: camera", "h: hide keys", "q: quit"]
VOICE_QUIET = dict(enabled=True, status="ready", listening=True, level=0.01, speaking=False, last_text=None,
                   last_match=None, last_correct=False)
VOICE_SPEAKING = dict(VOICE_QUIET, level=0.05, speaking=True)
RED, BLUE = ((60, 60, 235), 5), ((235, 140, 60), 5)


def house_strokes():
    """A house in camera-frame coordinates, as display strokes (xs, ys, (colour, thickness))."""
    return [([200, 200, 440, 440, 200], [260, 400, 400, 260, 260], RED),          # walls
            ([180, 320, 460], [270, 130, 270], RED),                              # roof
            ([290, 290, 350, 350], [400, 320, 320, 400], BLUE),                   # door
            ([380, 380, 420, 420, 380], [290, 330, 330, 290, 290], BLUE)]         # window


def camera_frame(with_strokes=True, strokes=None, seed=0):
    """Stand-in for the drawer's mirrored camera frame: soft gradient room + a head silhouette."""
    w, h = FRAME
    img = np.empty((h, w, 3), np.uint8)
    img[..., 0] = np.linspace(120, 70, w, dtype=np.float32)[None, :]
    img[..., 1] = np.linspace(135, 95, h, dtype=np.float32)[:, None]
    img[..., 2] = np.linspace(150, 100, h, dtype=np.float32)[:, None]
    cv2.ellipse(img, (90 + seed, 420), (110, 150), 0, 180, 360, (90, 105, 130), -1, cv2.LINE_AA)   # shoulders
    cv2.circle(img, (90 + seed, 290), 52, (150, 175, 205), -1, cv2.LINE_AA)                          # head
    img = cv2.GaussianBlur(img, (0, 0), 6)
    if with_strokes:
        render_strokes(img, strokes if strokes is not None else house_strokes())
    return img


def guesser_tile(seed=0):
    """Stand-in for the guesser's video tile (320x180): soft gradient + head and shoulders."""
    img = np.empty((180, 320, 3), np.uint8)
    img[..., 0] = np.linspace(95, 60, 320, dtype=np.float32)[None, :]
    img[..., 1] = np.linspace(105, 75, 180, dtype=np.float32)[:, None]
    img[..., 2] = np.linspace(120, 85, 180, dtype=np.float32)[:, None]
    cv2.ellipse(img, (160 + seed, 190), (80, 80), 0, 180, 360, (150, 120, 90), -1, cv2.LINE_AA)
    cv2.circle(img, (160 + seed, 90), 34, (150, 175, 210), -1, cv2.LINE_AA)
    return cv2.GaussianBlur(img, (0, 0), 3)


def info(state, **kw):
    base = dict(state=state, timed=False, time_left=None, duration=None, timer_frac=None, score_ai=1,
                score_friend=2, score_humans=2, ai_locked=False, card_no=7, elapsed=0.0, ai_said=[], ai_conf=None)
    base.update(kw)
    return base


AI_WRONG = [dict(label="barn", t_ms=9000.0, correct=False), dict(label="tree", t_ms=15400.0, correct=False)]
ROUNDS = [dict(round_no=1, outcome="friend", word="cat", duration_s=12.3, drawer="Ben", guesser="Anna",
               ai_wrong=["dog"]),
          dict(round_no=2, outcome="ai", word="house", duration_s=8.1, drawer="Anna", guesser="Ben", ai_wrong=[]),
          dict(round_no=3, outcome="friend", word="tree", duration_s=21.7, drawer="Ben", guesser="Anna",
               ai_wrong=["barn"]),
          dict(round_no=4, outcome="skipped", word="bicycle", duration_s=40.0, drawer="Anna", guesser="Ben",
               ai_wrong=["clock"]),
          dict(round_no=5, outcome="friend", word="umbrella", duration_s=9.4, drawer="Ben", guesser="Anna",
               ai_wrong=[])]
MATCH = dict(round_no=6, first_to=3, t_phase_ms=0.0, intro_seconds_left=None, drawer_name="Ben",
             guesser_name="Anna", winner=None, rounds=[], fastest=None)
FASTEST = dict(round_no=2, who="ai", word="house", duration_s=8.1)


def scenes():
    """name -> (render kwargs, size). The first positional pair (strokes, public_info) is inside the kwargs."""
    cam = camera_frame()
    clean_cam = camera_frame(with_strokes=False)
    gt = guesser_tile()
    hs_wrong = [dict(text="is it a castle", t_ms=17000.0, correct=False)]
    play = info("playing", elapsed=17.9, ai_conf=0.62, ai_said=AI_WRONG)
    result_h = info("result", result="friend", elapsed=21.7, target="house", score_humans=3, score_friend=3,
                    ai_said=AI_WRONG)
    result_a = info("result", result="ai", elapsed=8.1, target="house", score_ai=2,
                    ai_said=[dict(label="house", t_ms=8100.0, correct=True)])
    result_s = info("result", result="skipped", elapsed=40.0, target="bicycle", ai_said=AI_WRONG)
    end_rounds = ROUNDS
    S = {}

    def add(name, strokes, pub, now, size=(1280, 720), **kw):
        S[name] = (dict(strokes=strokes, public_info=pub, now_ms=now, size=size, frame_size=FRAME, keys=KEYS, **kw),
                   size)

    people = {"drawer": "Ben", "guesser": "Anna"}
    add("01_title", [], info("idle", card_no=None), 600.0,
        match={**MATCH, "phase": "title", "round_no": None}, countdown={"seconds_left": 3, "next_drawer_name": "Ben"})
    add("02_intro_3", [], info("idle", card_no=None), 1100.0, camera=clean_cam, guesser_cam=gt, voice_ui=VOICE_QUIET,
        match={**MATCH, "phase": "intro", "t_phase_ms": 1000.0, "intro_seconds_left": 3})
    add("03_intro_1", [], info("idle", card_no=None), 3150.0, camera=clean_cam, guesser_cam=gt, voice_ui=VOICE_QUIET,
        match={**MATCH, "phase": "intro", "t_phase_ms": 1000.0, "intro_seconds_left": 1})
    add("04_playing_early", [], info("playing", elapsed=3.2, ai_conf=0.12), 8000.0, camera=clean_cam,
        guesser_cam=gt, voice_ui=VOICE_QUIET, match={**MATCH, "phase": "playing", "t_phase_ms": 4800.0})
    add("05_playing_mid", house_strokes(), play, 22000.0, camera=cam, guesser_cam=gt, voice_ui=VOICE_SPEAKING,
        human_said=hs_wrong, match={**MATCH, "phase": "playing", "t_phase_ms": 4100.0}, say_threshold=0.5)
    add("06_result_humans", house_strokes(), result_h, 26000.0, camera=cam, guesser_cam=gt, voice_ui=VOICE_QUIET,
        human_said=hs_wrong + [dict(text="house", t_ms=21700.0, correct=True)],
        match={**MATCH, "phase": "result", "t_phase_ms": 25000.0, "rounds": ROUNDS[:2] + [
            dict(ROUNDS[2], word="house", duration_s=21.7)]},
        countdown={"seconds_left": 4, "next_drawer_name": "Anna"})
    add("07_result_ai", house_strokes(), result_a, 26000.0, camera=cam, guesser_cam=gt, voice_ui=VOICE_QUIET,
        match={**MATCH, "phase": "result", "t_phase_ms": 25000.0, "rounds": [ROUNDS[1]]},
        countdown={"seconds_left": 4, "next_drawer_name": "Anna"})
    add("08_result_skipped", house_strokes(), result_s, 27000.0, camera=cam, guesser_cam=gt, voice_ui=VOICE_QUIET,
        match={**MATCH, "phase": "result", "t_phase_ms": 25000.0, "rounds": [ROUNDS[3]]},
        countdown={"seconds_left": 4, "next_drawer_name": "Anna"})
    add("09_match_end_humans", [], info("idle", card_no=None, score_humans=3, score_ai=1), 30000.0,
        match={**MATCH, "phase": "match_end", "t_phase_ms": 27000.0, "winner": "humans", "rounds": end_rounds,
               "fastest": dict(FASTEST, who="humans", word="umbrella", duration_s=9.4, round_no=5)},
        countdown=None)
    add("10_match_end_ai", [], info("idle", card_no=None, score_humans=1, score_ai=3), 30000.0,
        match={**MATCH, "phase": "match_end", "t_phase_ms": 27000.0, "winner": "ai",
               "rounds": [ROUNDS[1], ROUNDS[0], dict(ROUNDS[1], round_no=3, word="cat"), ROUNDS[3],
                          dict(ROUNDS[1], round_no=5, word="clock", duration_s=6.6)],
               "fastest": dict(FASTEST, word="clock", duration_s=6.6, round_no=5)},
        countdown=None)
    add("11_playing_960x540", house_strokes(), play, 22000.0, size=(960, 540), camera=cam, guesser_cam=gt,
        voice_ui=VOICE_QUIET, human_said=hs_wrong, match={**MATCH, "phase": "playing", "t_phase_ms": 4100.0},
        say_threshold=0.5)
    add("12_playing_canvas", house_strokes(), play, 22000.0, voice_ui=VOICE_QUIET, human_said=hs_wrong,
        match={**MATCH, "phase": "playing", "t_phase_ms": 4100.0}, people=people, say_threshold=0.5)
    return S


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=DOCS_IMG / "ui", help="folder for the per-scene PNGs")
    ap.add_argument("--sheet", type=Path, default=DOCS_IMG / "game_ui.png", help="2x2 contact sheet path")
    ap.add_argument("--no-sheet", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    written, frames = [], {}
    for name, (kw, _size) in scenes().items():
        strokes, pub = kw.pop("strokes"), kw.pop("public_info")
        # a fresh view per scene; strokes are already drawn in the camera frame in camera mode
        img = GameView().render([] if kw.get("camera") is not None else strokes, pub, **kw).copy()
        p = args.out / f"{name}.png"
        cv2.imwrite(str(p), img)
        frames[name] = img
        written.append(p)
    card = render_word_card("house", 7)
    p = args.out / "13_word_card.png"
    cv2.imwrite(str(p), card)
    written.append(p)
    if not args.no_sheet:
        tiles = [cv2.resize(frames[k], (960, 540), interpolation=cv2.INTER_AREA) for k in
                 ("05_playing_mid", "03_intro_1", "06_result_humans", "09_match_end_humans")]
        sheet = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        args.sheet.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.sheet), sheet)
        written.append(args.sheet)
    for p in written:
        print(p)


if __name__ == "__main__":
    main()
