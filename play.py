"""Air Pictionary: draw in the air with your index finger, the Day 2 CNN guesses live (Day 3).

Gestures:  index only = draw | index+middle = move without drawing | open palm (hold) = clear
Keys:      s = save drawing (needs a label that is one of the loaded model's classes;
               configs/categories.txt with --no-classifier)
           u = undo stroke   c = clear   q/Esc = quit
           w = reopen the webcam (release + open again with the same settings): a capture that
               dropped to ~1 fps while another app (WhatsApp) also had the camera stays slow after
               that app lets go, until it is reopened. --camera-reopen auto does it by itself.
           [ / ] = thinner / thicker brush    b = next colour   (display only, saved data is raw)
Rounds:    n = new round (random target, clears the drawing)   y = friend guessed it   x = skip
           Humans vs AI: one human draws, the other human and the AI race; the FIRST correct guess
           wins the point for its team (Humans or AI). Untimed by default: a stuck round ends only
           with x (skip, nobody scores). --round-seconds 20 restores the old timed game (time_up).
           The drawer rotates after every finished round, skips included (--players "Anna,Ben",
           local and --two-screen; --call swaps its own roles); the first round is the first player's.
           With --voice (Day 5) the mic listens during a round only; the friend's spoken guesses
           are transcribed locally (faster-whisper) and matched to a category (airdraw/game/matching.py).
           The target wins the round for the friend; a wrong category is shown in orange.
           `y` stays as a manual fallback.
           The AI SAYS a word (any label) once it is its top-1 guess with p >= 0.95 (the same on every
           level; --threshold overrides) for --lock-frames (3) consecutive
           classifications, each word at most once per round; saying the target wins the round. AI level (--difficulty easy|normal|hard, default normal;
           airdraw/game/difficulty.py) = WHICH MODEL classifies: the same CNN trained on less data
           (easy models/cnn_28_easy.pt, 100 images per class; normal models/cnn_28_normal.pt, 300) or
           the full live model (hard models/cnn_28_aug.pt, 6000). All three are loaded and warmed up at
           startup; l = next available level (easy -> normal -> hard), only between rounds, swaps the
           classifier. --model PATH overrides the starting level's model. The say rule (0.95 x 3, no
           delay) is the same on every level (results/training/learning_curve.md); explicit
           --threshold / --lock-frames / --ai-delay stay in force across level changes. --ai-delay
           SECONDS (default 0 = off) makes the AI "think" before saying a decided word (a new top-1 or
           a cleared drawing cancels it; a human guess before it is due wins). Finished rounds (not
           skipped) are saved to --rounds-out, never to data/air (the frozen test set).
Two screens (--two-screen): the drawer keeps this window (camera, word, timer); a second window
           "Guesser" (fullscreen on the second monitor if there is one, --guesser-screen N to pick
           it) shows the live camera with the drawing on it, i.e. the drawer's camera view
           (--no-guesser-camera: the drawing on a clean white canvas), the timer (if timed), the
           team score Humans : AI with the guesser's name, and the guesser's own voice transcript. That camera image only ever has the strokes and
           the cursor drawn on it, never guesses, the word or probabilities. The AI's guesses are hidden on BOTH screens until it locks; the word and
           the AI's guess timeline are revealed on the guesser screen only after the round.
           Keys work in either window. Closing the Guesser window just stops showing it.
Call mode (--call): play over a WhatsApp video call on ONE laptop. A normal window titled
           "air-pictionary - share this window" (1280x720, --guesser-size) is the window to
           screen-share in the call: the drawer's video with the strokes, the timer, the CARD number,
           and a scoreboard you / --partner-name / AI. Two roles, swapped AUTOMATICALLY after every round
           (--auto-next SECONDS, default 5: the result stays up with "Next round in 5 - <name> draws",
           then the roles swap and the next round starts by itself; `n` starts it at once, `r` during
           the countdown swaps by hand and the round starts in the role you chose, `p` pauses / resumes
           the auto-flow (paused: `n` / `r` by hand, as with --auto-next 0); a failed automatic swap,
           e.g. no screen region, or no --deck for role guess with --ui classic, keeps the role and pauses). `h` hides / shows the key bar at
           the bottom of the shared window (role-dependent: u / c / w only in role draw). Roles:
           --role draw  (A, "I draw"): you air-draw with the webcam, your dashboard works as in
                        --two-screen (word visible to you, AI hidden until it locks); she guesses out
                        loud, heard through WASAPI loopback (the call audio). Random target, no card.
           --role guess (B, "she draws"): her call video is grabbed from a screen region
                        (results/remote/region.json; --select-region to pick it again; mirrored, see
                        --remote-mirror) and tracked like the webcam. --ui game: a random word, shown to
                        her in the shared window's word strip only (--deck SEED optional: the word comes
                        from the card sheet and the strip adds "CARD N"). --ui classic: the target comes
                        from --deck SEED (needed): the shared window shows only the card number, she looks
                        the word up on her card sheet (scripts/tools/make_cards.py). You guess with the
                        mic. Your dashboard is CLOSED: nothing on your screen shows the word or the AI's
                        guesses while a round is playing (keys still work in the game windows).
           --ui game: TWO windows, the same game frame with a word strip below each:
             "air-pictionary - share this window"  -> share it in WhatsApp; the word only while SHE draws
             "air-pictionary - my view (do NOT share)" -> never share it; the word only while YOU draw
           --share-cover on (default): your view sits exactly on top of the shared window and stays always
           on top, so you never see her word (WhatsApp captures the covered window; do not minimise it).
           --share-cover off: side by side / stacked (debugging: you can see her word). No word window.
           Closing a game window quits. Logs are tagged _call and get role/drawer/guesser/card_no/auto
           columns (auto = started by the countdown), the capture JSON's call block counts automatic
           rounds / swaps, pauses and fallbacks; round drawings go to --rounds-out with meta source call_local / call_remote.
           WhatsApp and the game share the webcam at ~1 fps each: once the window is shared, turn
           the WhatsApp camera off. --camera-reopen auto (default with --call) then reopens the
           webcam when it delivers < 3 usable fps (black frames do not count) over 2 s, at most
           every 5 s, backing off to 30 s while it stays bad; `w` reopens it by hand. Only the webcam
           (role draw) is watched, never the screen region of role guess. Reopens (time, reason,
           fps before/after) are logged under camera_reopen in results/live/capture_*.json.
Game UI (--ui game, the default): every mode shows the HUMANS vs AI game window (airdraw/ui/game_view.py)
           instead of the dashboard: local = one game window, --two-screen = the guesser window + the same
           view on the laptop, --call = the shared window + your private view (see Call mode). Local and
           --two-screen: the drawer also gets a small PRIVATE window "your word (private)" (never share
           it; --call has none, the word is in the private view's strip). Matches: title -> n -> 3-2-1
           intro (--intro-seconds) -> round -> result -> ... first to --first-to points (0 = endless) ->
           match end -> n = next match. x during the intro cancels it; n during it starts at once. In a
           call the auto-flow countdown leads to the next intro and stops at the match end. The
           engineering dashboard opens with --debug or key d (never in call role guess); its sliders still
           drive the gestures while hidden. Sounds (--sound on|off) mute the voice listener while they
           play. --ui classic = the Day 1-7 windows exactly (latency before/after reference). Logs of the
           game UI are tagged _game; the capture JSON gets ui, sounds, ducking and the match summaries.
Gesture eval (ground truth while you hold a pose):
           1 = draw  2 = hover  3 = palm  4 = no hand  0 = stop labelling

The window is a dashboard (airdraw/ui/dashboard.py): gesture state and fingers on the left,
live settings on the right (debounce, hysteresis, One Euro, brush), latency at the
bottom. The CLI flags only set starting values; everything can be changed live,
including the save label.

Examples:
  python play.py
  python play.py --label cat          # save air drawings to data/air/cat.ndjson
  python play.py --debounce 1         # no debouncing (for the comparison)
  python play.py --no-smooth          # show the raw, unfiltered line
  python play.py --no-hysteresis      # Day 1 single-threshold finger detection
  python play.py --no-classifier      # without the CNN (results tag _nocls)
  python play.py --threads 1          # CNN with one torch thread (tag _cls_threads1)
  python play.py --voice              # friend guesses by voice, whisper base.en (tag _voice_base.en)
  python play.py --voice --whisper-size tiny.en --stt-threads 1
  python play.py --record             # demo video of the window -> recordings/<run tag>.mp4
  python play.py --voice --voice-source loopback   # friend's voice = laptop audio output (WhatsApp call)
  python play.py --voice --two-screen # drawer + guesser screens (tag _twoscreen)
  python play.py --voice --two-screen --record   # video = drawer | guesser side by side
  python play.py --call --partner-name Anna   # call mode, you draw first (tag _call), two windows
  python play.py --call --role guess --select-region   # she draws first, pick her video
  python play.py --call --deck MYSEED --partner-name Anna   # same, her words from the card sheet (CARD N)
  python play.py --call --ui classic --deck MYSEED --role guess   # classic: one window, card numbers only
  python play.py --call --deck MYSEED --auto-next 0   # call mode without the auto-flow (n / r by hand)

Capture before/after (each change measurable on its own; results are tagged per config):
  1) python play.py --fourcc none --fps 0 --capture sync   # Day 1 baseline
  2) python play.py --capture sync                         # MJPG + 30 fps
  3) python play.py                                        # MJPG + 30 fps + threaded capture

Tracking / finger-test variants (tag gets a suffix only for non-default values):
  python play.py --min-det 0.3 --min-presence 0.3 --min-track 0.3   # _det0.3_pres0.3_track0.3
  python play.py --finger-method angle3d                            # _angle3d
  python play.py --hold-frames 4    # bridge hand dropouts of <= 4 frames  -> _hold4

While gesture labelling is on, every frame's landmarks (image + world) are also kept
and written to results/gestures/landmarks_<tag>.npz at quit, so finger tests, hold-N and
debouncing can be compared offline with scripts/eval/eval_gestures_offline.py (no re-recording).
"""
import argparse
import csv
import json
import random
import time
from datetime import datetime
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from airdraw.categories import DEFAULT_PATH as DEFAULT_CATEGORIES, read_categories
from airdraw.game import difficulty as levels
from airdraw.game.call import DRAW, GUESS, CallSession
from airdraw.game.match import INTRO as M_INTRO, Match
from airdraw.game.rounds import IDLE, PLAYING, Game, format_ai_history, format_ai_said
from airdraw.game.session_ui import (LOCAL, STRIP_H, CallViews, GameFlow, GuesserTile, SoundCues, call_names,
                                     human_entry, human_said_view, place_word_window, tile_source)
from airdraw.game.turns import Turns
from airdraw.metrics import StageTimer
from airdraw.paths import RESULTS, RESULTS_GESTURES, RESULTS_LIVE
from airdraw.tracking.camera import (CameraOpenError, FpsWatchdog, SyncCamera, ThreadedCamera,
                                     format_reported, is_black, open_camera)
from airdraw.tracking.drawing import Drawing, append_ndjson, render_strokes
from airdraw.tracking.filters import PointFilter
from airdraw.tracking.gestures import INDEX_TIP, METHODS, Debouncer, Gesture, GestureClassifier
from airdraw.tracking.hand_tracker import HandTracker
from airdraw.ui.dashboard import STATE_COLORS, Dashboard, GuesserView, render_guesser_view
from airdraw.ui.recorder import Recorder

WINDOW = "Air Pictionary"
DEBUG_WINDOW = "Air Pictionary - debug"  # --ui game: the engineering dashboard (--debug / key d)
WORD_WINDOW = "your word (private)"      # --ui game: the drawer's private word card (never share it)
WORD_SIZE = (420, 180)
GAME_SIZE = (1280, 720)                  # --ui game: local game window (follows user resizes)
LAPTOP_GAME_SIZE = (960, 540)            # --ui game --two-screen: the drawer's copy of the guesser's view
GUESSER_WINDOW = "Guesser"
SHARE_WINDOW = "air-pictionary - share this window"  # --call: the window to share in the video call
SHARE_SIZE = (1280, 720)  # --call default GameView size (physical px: the process is DPI aware); both call
#                           windows are STRIP_H px taller (the word strip, airdraw/game/session_ui.py)
HOST_WINDOW = "air-pictionary - my view (do NOT share)"  # --call --ui game: the host's private window
WINDOW_TITLE_H = 40  # approx. title bar height (physical px) used when laying windows out
WINDOW_MARGIN = 30
GUESSER_WINDOWED_SIZE = (960, 540)  # single-monitor fallback: window and frame are created at this size
GUESSER_RECT_EVERY_S = 0.5  # re-read the Guesser window's client size this often (follows user resizes)
RECORD_HEIGHT = 720  # --two-screen --record: drawer and guesser are scaled to this height, side by side
RECORD_GUESSER_W = 1280  # ... the guesser sits in a FIXED 1280x720 box (letterboxed), so the video size
#                          cannot change when the Guesser window is resized
# The only voice_ui keys the guesser view may see (whitelist; everything else is dropped).
GUESSER_VOICE_KEYS = ("enabled", "status", "listening", "level", "speaking", "last_text", "last_match",
                      "last_correct")
CLEAR_HOLD_MS = 1000
BRUSH_COLORS = [(0, 0, 255), (255, 80, 0), (0, 170, 0), (20, 20, 20), (0, 140, 255)]  # BGR
# Keys map to the same action names the dashboard buttons send.
KEY_ACTIONS = {
    ord("q"): "quit", 27: "quit", ord("c"): "clear", ord("u"): "undo", ord("s"): "save",
    ord("["): "thinner", ord("]"): "thicker", ord("b"): "colour", ord("0"): "gt:off",
    ord("1"): "gt:draw", ord("2"): "gt:hover", ord("3"): "gt:palm", ord("4"): "gt:none",
    ord("n"): "round:new", ord("y"): "round:friend", ord("x"): "round:skip",
    ord("r"): "call:swap", ord("w"): "camera:reopen", ord("p"): "call:pause", ord("h"): "call:keys",
    ord("d"): "ui:debug",  # --ui game: show / hide the engineering dashboard (ignored in --ui classic)
    ord("l"): "ai:level",  # next AI difficulty level (easy -> normal -> hard), only while no round is playing
}
# --call key bar at the bottom of the shared window (`h` hides it): ONE table, checked against KEY_ACTIONS
# below so the bar never drifts from the real bindings. (key, action, label, roles it is listed in).
KEY_BAR = (
    ("n", "round:new", "new round", (DRAW, GUESS)),   # during the countdown: start it now
    ("x", "round:skip", "skip", (DRAW, GUESS)),
    ("y", "round:friend", "guessed it", (DRAW, GUESS)),
    ("r", "call:swap", "swap roles", (DRAW, GUESS)),
    ("p", "call:pause", "pause", (DRAW, GUESS)),  # only listed when --auto-next is on
    ("u", "undo", "undo", (DRAW,)),                      # role guess: her strokes, not yours
    ("c", "clear", "clear", (DRAW,)),
    ("w", "camera:reopen", "camera", (DRAW,)),          # role guess does not use the webcam
    ("h", "call:keys", "hide keys", (DRAW, GUESS)),
    ("q", "quit", "quit", (DRAW, GUESS)),
)
assert all(KEY_ACTIONS.get(ord(k)) == a for k, a, _, _ in KEY_BAR), "KEY_BAR out of sync with KEY_ACTIONS"
# --ui game key bar (strip under the stage, title / match-end scenes); same format, plus the role LOCAL
# (local / --two-screen play, `h` hides it there too). KEY_BAR above stays the --ui classic bar.
GAME_KEY_BAR = (
    ("n", "round:new", "next round", (DRAW, GUESS, LOCAL)),  # intro: start now; countdown: swap + go
    ("x", "round:skip", "skip", (DRAW, GUESS, LOCAL)),       # intro: cancel it
    ("y", "round:friend", "guessed it", (DRAW, GUESS, LOCAL)),
    ("r", "call:swap", "swap roles", (DRAW, GUESS)),
    ("p", "call:pause", "pause", (DRAW, GUESS)),
    ("u", "undo", "undo", (DRAW, LOCAL)),
    ("c", "clear", "clear", (DRAW, LOCAL)),
    ("w", "camera:reopen", "camera", (DRAW,)),
    ("l", "ai:level", "AI level", (DRAW, GUESS, LOCAL)),     # between rounds only (the host's game counts)
    ("h", "call:keys", "hide keys", (DRAW, GUESS, LOCAL)),
    ("q", "quit", "quit", (DRAW, GUESS, LOCAL)),
)
assert all(KEY_ACTIONS.get(ord(k)) == a for k, a, _, _ in GAME_KEY_BAR), "GAME_KEY_BAR out of sync with KEY_ACTIONS"
# Webcam reopen (--camera-reopen auto, `w`): see airdraw/tracking/camera.py FpsWatchdog.
REOPEN_MIN_FPS = 3.0      # usable (non-black) frames per second below which the webcam is reopened
REOPEN_WINDOW_S = 2.0     # ... measured over this sliding window
REOPEN_BACKOFF_S = 5.0    # at most one automatic reopen per 5 s, doubling while it stays bad ...
REOPEN_MAX_BACKOFF_S = 30.0  # ... up to once per 30 s
MESSAGE_MS = 3000  # how long a status message stays on screen
ROUND_CSV_COLS = ["target", "outcome", "duration_ms", "t_first_correct_ms", "t_lock_ms",
                  "frac_points_first_correct", "n_points", "top1_final", "p_top1_final", "ai_history",
                  "drawer", "guesser", "timed", "threshold", "lock_frames", "ai_said"]
# Day 5 (voice): the Day 3 columns plus the friend's side. Times are on the round clock (ms).
# t_friend_correct_ms = end of the correct utterance (when the friend finished saying it);
# t_friend_recognized_ms = when STT + matching delivered it (when the game could react).
VOICE_CSV_COLS = ROUND_CSV_COLS + ["friend_via", "t_friend_correct_ms", "t_friend_recognized_ms",
                                   "n_utterances", "n_wrong_guesses", "n_late_utterances",
                                   "stt_ms_median", "transcripts"]
# --call: appended to both round CSVs (role draw = you drew, guess = the partner drew).
# auto = the round was started by the --auto-next countdown (false: by a key).
CALL_CSV_COLS = ["role", "drawer", "guesser", "card_no", "auto"]
# drawer / guesser are already round columns: call mode appends only the rest (no duplicate columns).
CALL_EXTRA_COLS = [c for c in CALL_CSV_COLS if c not in ROUND_CSV_COLS]
# AI difficulty level of the round (airdraw/game/difficulty.py): appended LAST to both round CSVs (after the
# call columns too), so readers of the older column order keep working. model = the checkpoint stem that
# classified the round (the level's model, or the --model override on the starting level).
LEVEL_CSV_COLS = ["difficulty", "say_delay_ms", "model"]


def team_scoreboard(game, turns) -> dict | None:
    """--two-screen guesser view scoreboard (ui.dashboard.scoreboard_spec): team score Humans : AI and the
    current guesser's name. Scores and a player name only: nothing about the target or the AI's guesses."""
    if game is None or turns is None:
        return None
    return dict(entries=[("Humans", game.score_friend), ("AI", game.score_ai)], speaker=turns.guesser)


def _csv_cell(r, c):
    """One round-CSV cell: '' for None, 4 decimals for floats, ai_history in its compact form."""
    v = r.get(c)
    if c == "ai_history":
        return format_ai_history(v)
    if c == "ai_said":
        return format_ai_said(v)
    if isinstance(v, bool):
        return "true" if v else "false"
    return "" if v is None else (f"{v:.4f}" if isinstance(v, float) else v)


def guesser_voice(voice_ui, game):
    """voice_ui reduced to what the guesser may see (whitelisted keys).

    voice_ui never holds the target while PLAYING except as a correct match, and a correct match
    ends the round before rendering (flush_rounds runs first). Defensive anyway: if the round is
    still playing and the shown match equals the target, the match is dropped.
    """
    if voice_ui is None:
        return None
    v = {k: voice_ui.get(k) for k in GUESSER_VOICE_KEYS}
    if game is not None and game.state == PLAYING and v["last_match"] == game.target:
        v.update(last_match=None, last_correct=False)
    return v


def key_bar(role, auto=True, ui="classic") -> list[str]:
    """The key bar for a role ("n: new round", ...): --ui classic from KEY_BAR (call mode only), --ui game
    from GAME_KEY_BAR (roles DRAW / GUESS in a call, LOCAL otherwise). `p` only with the auto-flow."""
    table = GAME_KEY_BAR if ui == "game" else KEY_BAR
    return [f"{k}: {label}" for k, a, label, roles in table if role in roles and (auto or a != "call:pause")]


def shared_view_args(game, drawing, voice_ui, now_ms, call=None, turns=None) -> dict:
    """The ONLY inputs the guesser / shared window may get (two-screen and call mode).

    Strokes, Game.public_round_info (no target and no AI guesses while PLAYING; card_no is a number),
    the whitelisted voice fields (guesser_voice), the scoreboard (call mode: the session's; --two-screen:
    team_scoreboard from `turns`; names + scores + the guesser's name), the auto-flow countdown (seconds, next drawer's name, paused: nothing
    about the next round's word or card) and the static key bar (`h` hides it). Never game.info(),
    game.target, the classifier's guesses or probabilities.
    """
    return dict(strokes=drawing.display_strokes(),
                public_info=game.public_round_info(now_ms) if game is not None else None,
                voice_ui=guesser_voice(voice_ui, game),
                scoreboard=call.scoreboard() if call is not None else team_scoreboard(game, turns),
                countdown=call.countdown(now_ms) if call is not None else None,
                keys=key_bar(call.role, call.auto) if call is not None and call.show_keys else None)


# The ONLY keys game_view_args returns (GameView.render keyword arguments besides size / frame / camera /
# guesser_cam / now_ms). Pinned by tests/test_call_mode.py.
GAME_VIEW_KEYS = ("strokes", "public_info", "voice_ui", "human_said", "match", "people", "countdown", "keys",
                  "say_threshold", "difficulty")


def game_view_args(game, match, drawing, voice_ui, human_log, now_ms, call=None, turns=None,
                   show_keys=True) -> dict:
    """The ONLY inputs the game window (GameView) may get, in every mode (it is the shared window).

    Strokes; Game.public_round_info (no target / AI guesses while PLAYING) as a COPY whose score fields are
    the MATCH scores (session totals stay in the logs); Match.public (finished rounds only); the whitelisted
    voice fields (guesser_voice); human_said (human_said_view: correct entries never while PLAYING); the
    display names; the call countdown (seconds, next drawer, paused); the static key bar; the AI's say
    threshold (read live from the Game: the ACTIVE level's, constant within a round, follows an `l` switch)
    and difficulty level name (a constant per round; public_info carries the bare ai_thinking
    flag). Never game.info(), game.target, the deck, classifier guesses or probabilities."""
    pub = game.public_round_info(now_ms) if game is not None else None
    mpub = match.public(now_ms) if match is not None else None
    if pub is not None and mpub is not None:
        pub = dict(pub, score_humans=mpub["score_humans"], score_friend=mpub["score_humans"],
                   score_ai=mpub["score_ai"])
    if call is not None:
        drawer, guesser = call_names(call)
        role, auto, keys_on = call.role, call.auto, call.show_keys
    else:
        drawer, guesser = (turns.drawer, turns.guesser) if turns is not None else (None, None)
        role, auto, keys_on = LOCAL, False, show_keys
    return dict(strokes=drawing.display_strokes(), public_info=pub, voice_ui=guesser_voice(voice_ui, game),
                human_said=human_said_view(human_log, game.state if game is not None else None),
                match=mpub, people=dict(drawer=drawer, guesser=guesser),
                # decided match: no "next round in N" (the match-end screen follows by itself)
                countdown=call.countdown(now_ms) if call is not None and not (match and match.decided) else None,
                keys=key_bar(role, auto, ui="game") if keys_on else None,
                say_threshold=game.threshold if game is not None else None,
                difficulty=game.difficulty if game is not None else None)


def fit_frame(img, w, h):
    """img as a w x h frame: as is if it already has that size, else letterboxed (fixed record size)."""
    return img if img.shape[1] == w and img.shape[0] == h else letterbox(img, w, h)


def play_sounds(player, names, voice=None, counts=None) -> float:
    """Play each cue (SoundPlayer.play: async, priority rule) and duck the voice listener for what really
    started, so loopback / the mic do not hear our own beeps. counts[name] += 1 per sound started.
    player None (--sound off) plays nothing and ducks nothing. Returns the total ducked duration (ms)."""
    total = 0.0
    if player is None:
        return total
    for name in names:
        dur = player.play(name)
        if dur > 0:
            if counts is not None:
                counts[name] = counts.get(name, 0) + 1
            if voice is not None:
                voice.duck(dur)
                total += dur
    return total


def dashboard_visible(call) -> bool:
    """Is the drawer dashboard (target word, AI top-3) shown on this laptop's screen?
    Not in call mode role B: the user is the guesser there and sees the whole screen."""
    return call is None or call.shows_dashboard


def needs_deck(role, has_deck, ui) -> bool:
    """Is a --deck required for this call role? Only role GUESS with --ui classic: its single shared window
    can show the partner nothing but a card number. --ui game routes the word to the shared window's strip
    instead (two windows, compose_call_views), so no deck is needed there."""
    return role == GUESS and not has_deck and ui != "game"


def call_word_args(game, call, match=None) -> dict:
    """The keyword arguments for CallViews.compose (minus the frame): what the two call windows' word strips
    show. round_active is True from the moment the word is dealt (game PLAYING) and during the 3-2-1 intro
    before it (match phase intro), False when idle / after the round (the result scene reveals the word to
    both anyway). target / card_no are passed only while the round is PLAYING: in the intro of the game UI the
    next word is not dealt yet and game.target still holds the PREVIOUS round's word, so the strips stay
    neutral there ("<drawer> is drawing" needs a word). drawer_name is the display name (call_names)."""
    playing = game is not None and game.state == PLAYING
    intro = match is not None and match.phase == M_INTRO
    drawer, _ = call_names(call)
    return dict(target=game.target if playing else None, card_no=game.card_no if playing else None,
                role=call.role, round_active=bool(playing or intro), drawer_name=drawer)


def call_window_layout(mon, size, cover, margin=WINDOW_MARGIN, title_h=WINDOW_TITLE_H) -> dict:
    """Where the two --call windows go on the primary monitor `mon` (dict x, y, w, h), both of client size
    `size` (w, h; GameView + the word strip). -> dict(shared=(x, y), host=(x, y), layout) with moveWindow
    (outer) positions:
      cover    (--share-cover on): the host window exactly on top of the shared one, at the right edge.
      side     (off): host left of shared, both at the top right, when two widths fit the monitor;
      stack    (off): else host below shared, when two heights (+ title bars) fit;
      overlap  (off): neither fits: shared at the right edge, host at the left edge (they overlap).
    The shared window is always at the top right (as before), so warn_overlap / the call layout do not change
    for it."""
    w, h = size
    sx = mon["x"] + max(0, mon["w"] - w - margin)
    sy = mon["y"] + title_h
    if cover:
        return dict(shared=(sx, sy), host=(sx, sy), layout="cover")
    if 2 * w + 3 * margin <= mon["w"]:
        return dict(shared=(sx, sy), host=(sx - w - margin, sy), layout="side")
    if 2 * (h + title_h) + 2 * margin <= mon["h"]:
        return dict(shared=(sx, sy), host=(sx, sy + h + title_h + margin // 2), layout="stack")
    return dict(shared=(sx, sy), host=(mon["x"] + margin, sy), layout="overlap")


def letterbox(img, w, h):
    """img scaled to fit a fixed w x h black box (aspect kept, centred)."""
    sc = min(w / img.shape[1], h / img.shape[0])
    rw, rh = max(1, int(round(img.shape[1] * sc))), max(1, int(round(img.shape[0] * sc)))
    box = np.zeros((h, w, 3), np.uint8)
    x0, y0 = (w - rw) // 2, (h - rh) // 2
    box[y0:y0 + rh, x0:x0 + rw] = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA)
    return box


def rects_overlap(a, b) -> bool:
    """(left, top, width, height) rectangles share at least one pixel."""
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def side_by_side(left, right, height=RECORD_HEIGHT, right_w=RECORD_GUESSER_W):
    """Drawer scaled to `height`, guesser letterboxed into a fixed right_w x height box, concatenated.

    The output width depends only on the drawer frame (constant) and right_w, never on the guesser
    frame's size or aspect, so a recording keeps one size even if the Guesser window is resized.
    """
    lw = max(2, int(round(left.shape[1] * height / left.shape[0])) // 2 * 2)  # even width for codecs
    lf = cv2.resize(left, (lw, height), interpolation=cv2.INTER_AREA)
    return cv2.hconcat([lf, letterbox(right, right_w, height)])


def window_client_size(name):
    """Client size (w, h) of an OpenCV window, or None if the call fails or returns nonsense."""
    try:
        _, _, w, h = cv2.getWindowImageRect(name)
    except cv2.error:
        return None
    return (int(w), int(h)) if w > 0 and h > 0 else None


def window_rect(name):
    """Client rect (x, y, w, h) of an OpenCV window in screen px, or None (closed / nonsense)."""
    try:
        x, y, w, h = cv2.getWindowImageRect(name)
    except cv2.error:
        return None
    return (int(x), int(y), int(w), int(h)) if w > 0 and h > 0 else None


def parse_size(s):
    """'WxH' -> (W, H) for argparse."""
    try:
        w, h = (int(v) for v in s.lower().split("x"))
        if w > 0 and h > 0:
            return w, h
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(f"expected WxH, e.g. 1920x1080, got {s!r}")


WARMUP_FRAMES = 30  # same as StageTimer.summary(skip_first): model init, auto exposure
FPS_WINDOW = 30     # loop FPS shown live = frames over the last N iterations' wall-clock time


def label_vocab(cnn, config_categories) -> list[str]:
    """Labels `s` may save under: the loaded model's classes (so air drawings for the new words of a
    bigger model can be collected), else the config list (--no-classifier)."""
    return list(cnn.class_names) if cnn is not None else list(config_categories)


ONNX_FALLBACK_HINT = "  -> falling back to torch (run scripts/train/export_onnx.py to enable onnx)"


def load_auto(path, backend, load_fn, load_kw, log=print):
    """Load one classifier -> (classifier, backend). backend None = auto: ONNX for CNN checkpoints; a GRU
    (ValueError) or a missing .onnx (FileNotFoundError) falls back to torch with a printed message."""
    if backend is not None:
        return load_fn(path, backend=backend, **load_kw), backend
    try:
        return load_fn(path, backend="onnx", **load_kw), "onnx"
    except ValueError as e:
        log(f"backend: onnx not available for {path} ({e}); using torch")
    except FileNotFoundError as e:
        log(f"backend: {e}\n{ONNX_FALLBACK_HINT}")
    return load_fn(path, backend="torch", **load_kw), "torch"


def load_levels(start, start_path, start_cls, start_backend, backend_req, load_fn, load_kw, *, override=False,
                models_dir=None, log=print):
    """The classifiers of all AI levels (airdraw/game/difficulty.py) -> (LevelSet, info).

    `start_cls` (from `start_path`, the level's model or the --model override) is already loaded. Every other
    level loads its own checkpoint through load_auto with the user's --backend (`backend_req`, None = auto)
    and the same load_kw (threads, timer, reference_preprocess). A missing checkpoint makes that level
    UNAVAILABLE (the `l` key skips it); a GRU starting model makes all other levels unavailable (levels
    switch CNN checkpoints). Different class_names between the levels' OWN models -> ValueError (LevelSet,
    refuse to start); with a --model override (`override`), a level whose classes differ from it is made
    unavailable instead, so e.g. the 50-class model still starts. info = {models, paths,
    backends, unavailable: {level: reason}, override} for the capture JSON."""
    start_path = Path(start_path)
    models = {start: start_path.stem}
    paths = {start: str(Path(_shown(start_path)))}
    backends = {start: start_backend}
    unavailable = {}
    classifiers = {start: start_cls}
    gru = getattr(start_cls, "arch", "DoodleCNN") != "DoodleCNN"
    for name in levels.names():
        if name == start:
            continue
        p = levels.checkpoint_path(name, models_dir)
        if gru:
            unavailable[name] = f"starting model {start_path.name} is a {start_cls.arch}: levels switch CNN models"
            continue
        if not p.exists():
            unavailable[name] = f"{_shown(p)} missing"
            continue
        try:
            same = p.resolve() == start_path.resolve()
        except OSError:
            same = False
        if same:  # e.g. --difficulty normal --model models/cnn_28_aug.pt: reuse the loaded classifier
            classifiers[name], backends[name] = start_cls, start_backend
        else:
            c, b = load_auto(p, backend_req, load_fn, load_kw, log=log)
            if override and list(c.class_names) != list(start_cls.class_names):
                # --model with other classes (e.g. the 50-class model): keep it, turn this level off.
                # Without an override a mismatch between the levels' own models refuses to start (LevelSet).
                unavailable[name] = (f"{_shown(p)} has other class names than --model {start_path.name} "
                                     f"({len(c.class_names)} vs {len(start_cls.class_names)} classes)")
                continue
            classifiers[name], backends[name] = c, b
        models[name], paths[name] = p.stem, str(Path(_shown(p)))
    lv = levels.LevelSet(classifiers, start, models=models)
    lv.unavailable_reasons = dict(unavailable)
    info = dict(models={n: models.get(n) for n in levels.names()}, paths=paths, backends=backends,
                unavailable=unavailable, override=bool(override))
    return lv, info


def switch_level_action(lv, game) -> tuple[str | None, str]:
    """Key `l`: -> (new level or None, message). Refused while a round is PLAYING; skips unavailable levels.
    On success the active classifier AND game's level / model label have both changed (LevelSet.switch)."""
    if lv is None or game is None:
        return None, "AI levels need the classifier (started with --no-classifier)"
    if game.state == PLAYING:
        return None, "finish or skip (x) the round first, then l changes the AI level"
    if lv.next_level() is None:
        reasons = getattr(lv, "unavailable_reasons", None) or {n: "unavailable" for n in lv.unavailable}
        why = "; ".join(f"{n}: {r}" for n, r in reasons.items())
        return None, f"AI level stays {lv.active}: no other level available ({why})"
    nxt = lv.switch(game)
    if nxt is None:
        return None, f"AI level stays {lv.active}"
    return nxt, f"AI level: {nxt} (model {lv.model}, says at p >= {game.threshold:g})"


def category_files(default=DEFAULT_CATEGORIES) -> list[Path]:
    """configs/categories*.txt, the default file first (candidates for the card sheet's word list)."""
    default = Path(default)
    return [default] + sorted(p for p in default.parent.glob("categories*.txt") if p != default)


def _shown(path) -> str:
    """Repo-relative posix path when inside the repo (for copy-paste commands), else as given."""
    p = Path(path)
    try:
        return p.resolve().relative_to(Path(__file__).resolve().parent).as_posix()
    except ValueError:
        return p.as_posix()


def deck_sheet_check(class_names, files, model_path):
    """Which make_cards.py word list matches a deck dealt from `class_names` (order matters: make_deck
    shuffles the given list, so the sheet must be built from the same list in the same order).

    -> (hint, warning). Both None when the default categories file (files[0]) matches, i.e. the
    current 30-class behaviour. hint names the matching --categories file; warning means no file
    lists the classes in this order (the sheet must then be made with --model)."""
    names = list(class_names)
    same_set = None
    for i, f in enumerate(files):
        f = Path(f)
        if not f.exists():
            continue
        cats = read_categories(f)
        if cats == names:
            if i == 0:
                return None, None
            return (f"card sheet for this {len(names)}-class model: python scripts/tools/make_cards.py "
                    f"--seed <SEED> --categories {_shown(f)}"), None
        if same_set is None and sorted(cats) == sorted(names):
            same_set = f
    why = (f"{_shown(same_set)} has the same words in a DIFFERENT order" if same_set is not None
           else "no configs/categories*.txt lists the model's classes")
    return None, (f"--deck: {why}, so a sheet made with --categories would not match the deck. "
                  f"Make it from the model: python scripts/tools/make_cards.py --seed <SEED> "
                  f"--model {_shown(model_path)}")


def write_voice_rounds(path, rounds, cols=VOICE_CSV_COLS):
    """results/live/voice_rounds_<tag>.csv: Day 3 round columns + the friend's voice columns
    (+ CALL_CSV_COLS in call mode)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(cols)
        for r in rounds:
            utts = r.get("voice_utterances") or []
            in_round = [u for u in utts if not u.get("late")]
            stt = [u["stt_ms"] for u in utts]
            row = {**r, **dict(
                n_utterances=len(in_round),
                n_wrong_guesses=sum(1 for u in in_round if u["category"] and not u["correct"]),
                n_late_utterances=len(utts) - len(in_round),
                stt_ms_median=float(np.median(stt)) if stt else None,
                transcripts=" | ".join(
                    f"{u['t_speech_end_ms'] / 1000:.1f}s{' late' if u.get('late') else ''}: "
                    f"{u['text']} -> {u['category'] or '-'}" for u in utts))}
            wr.writerow([_csv_cell(row, c) for c in cols])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--debounce", type=int, default=3, help="frames; 1 = off")
    ap.add_argument("--label", type=str, default=None, help="category name for saved drawings")
    ap.add_argument("--out", type=Path, default=Path("data/air"))
    ap.add_argument("--results", type=Path, default=RESULTS,
                    help="results root; run logs go to <results>/live, gesture logs to <results>/gestures")
    ap.add_argument("--no-smooth", action="store_true", help="draw raw points (no One Euro filter)")
    ap.add_argument("--min-cutoff", type=float, default=1, help="One Euro: lower = smoother when slow")
    ap.add_argument("--beta", type=float, default=0.05, help="One Euro: higher = less lag when fast")
    ap.add_argument("--no-hysteresis", action="store_true", help="single finger threshold (Day 1)")
    ap.add_argument("--fourcc", default="MJPG", help='camera pixel format; "none" = driver default')
    ap.add_argument("--fps", type=float, default=30, help="requested camera fps; 0 = don't set")
    ap.add_argument("--capture", choices=["sync", "threaded"], default="threaded",
                    help="sync = cap.read() in the loop (Day 1); threaded = background reader")
    ap.add_argument("--camera-reopen", choices=("auto", "off"), default=None,
                    help="auto = reopen the webcam when it delivers < 3 usable fps (black frames do not "
                         "count) over 2 s, at most every 5 s, backing off to 30 s while it stays bad "
                         "(a capture shared with WhatsApp stays at ~1 fps until reopened). Default: auto "
                         "with --call, off otherwise. `w` reopens by hand in both modes")
    ap.add_argument("--manual-exposure", type=float, default=None,
                    help="fixed exposure value (DSHOW scale, e.g. -6); default = auto exposure")
    ap.add_argument("--min-det", type=float, default=0.5, help="MediaPipe min hand detection confidence")
    ap.add_argument("--min-presence", type=float, default=0.5, help="MediaPipe min hand presence confidence")
    ap.add_argument("--min-track", type=float, default=0.5, help="MediaPipe min tracking confidence")
    ap.add_argument("--finger-method", choices=METHODS, default="distance",
                    help="distance = 2D tip/PIP distance ratio (Day 1); angle3d = PIP joint angle "
                         "from 3D world landmarks")
    ap.add_argument("--hold-frames", type=int, default=0,
                    help="bridge hand dropouts of up to N frames by reusing the last gesture "
                         "(no stroke points are added for held frames); 0 = off")
    ap.add_argument("--model", type=Path, default=None,
                    help="override the STARTING level's model with this checkpoint (default: the level decides, "
                         "see --difficulty; Day 2 baseline is models/cnn_28.pt). Logged as an override; a GRU "
                         "checkpoint turns the other levels off")
    ap.add_argument("--no-classifier", action="store_true", help="no live guesses and no rounds")
    ap.add_argument("--difficulty", choices=levels.names(), default=levels.DEFAULT,
                    help="AI level = which model classifies (airdraw/game/difficulty.py): easy "
                         "models/cnn_28_easy.pt, normal models/cnn_28_normal.pt (default), hard "
                         "models/cnn_28_aug.pt (the full live model); easy / normal are the same CNN trained on "
                         "less data (100 / 300 / 6000 images per class). The say rule is the same on every level "
                         "(p >= 0.95 x 3 frames). Key l switches to the next available level "
                         "between rounds (a level whose model file is missing is skipped). Tag _d<level>")
    ap.add_argument("--threshold", type=float, default=None,
                    help="override (kept on every level): the AI says a word (any label) once it is its top-1 "
                         "guess with p >= this (default: the level's threshold, 0.95 on every level; "
                         "Day 3-7 logs used 0.5) ...")
    ap.add_argument("--lock-frames", type=int, default=None,
                    help="override (kept on every level): ... for this many consecutive classifications (level "
                         "default 3); saying the target wins the round, a wrong word is said once, the round "
                         "goes on")
    ap.add_argument("--ai-delay", type=float, default=None, metavar="SECONDS",
                    help="the AI's reaction delay between deciding on a word and saying it (default 0 = off, "
                         "says it at once; kept on every level). Tag _delay<S>s")
    ap.add_argument("--round-seconds", type=float, default=0,
                    help="round length in s; 0 = untimed, first correct guess wins (default)")
    ap.add_argument("--players", default=None,
                    help='comma-separated player names, e.g. "Anna,Ben" (default "Player 1,Player 2"); the '
                         "drawer rotates after every round, the next player guesses. Local and --two-screen "
                         "only (--call uses --my-name / --partner-name)")
    ap.add_argument("--threads", type=int, default=1,
                    help="torch intra-op threads for the CNN (default: 1, Day 6: more torch/ORT threads slow MediaPipe hand tracking by ~3 ms)")
    ap.add_argument("--backend", choices=["torch", "onnx", "onnx-int8", "onnx-int8dyn"], default=None,
                    help="classifier inference backend (ONNX = CNN only) (default: onnx for CNN checkpoints, torch for GRU; "
                         "if the .onnx file is missing or the model is a GRU, falls back to torch with a message; "
                         "an explicit value never falls back. Day 6: onnx 4-5x faster forward, identical predictions)")
    ap.add_argument("--reference-preprocess", action="store_true",
                    help="use the old (pre-optimization) slower preprocessing, for the before/after comparison")
    ap.add_argument("--rounds-out", type=Path, default=Path("data/air_rounds"),
                    help="where finished round drawings go (never data/air: that is the frozen test set)")
    ap.add_argument("--voice", action="store_true",
                    help="friend guesses out loud: local STT (faster-whisper) + word matching")
    ap.add_argument("--whisper-size", default="tiny.en",
                    help="faster-whisper model (tiny.en, base.en, small.en); default tiny.en: best on the real-voice bench (results/stt/stt_bench.md); downloaded to models/whisper")
    ap.add_argument("--stt-threads", type=int, default=2,
                    help="CTranslate2 threads for STT (leave cores for MediaPipe and torch)")
    ap.add_argument("--mic", type=int, default=None,
                    help="sounddevice input device index (default: system default mic)")
    ap.add_argument("--voice-source", choices=("mic", "loopback"), default=None,
                    help="--voice input (default mic): microphone, or WASAPI loopback of the default output "
                         "device (what plays on the laptop, e.g. a WhatsApp call; needs `pip install "
                         "soundcard`). Not with --call (the role picks it: draw = loopback, guess = mic)")
    ap.add_argument("--record", action="store_true",
                    help="record the window (camera + drawing + guesses + timer + dashboard, exactly what "
                         "cv2.imshow shows) to a real-time mp4 (see --record-path). Encoding runs in a "
                         "background thread; the loop only pays a frame copy, timed as its own stage "
                         "'record'. NOTE: that cost is inside 'busy' (busy = t_end - t_got), so busy is "
                         "slightly higher than in a run without --record")
    ap.add_argument("--record-path", type=Path, default=None,
                    help="output video (default recordings/<start stamp>_<model>_<backend>.mp4; falls back to MJPG .avi if mp4v fails)")
    ap.add_argument("--record-fps", type=float, default=30, help="fixed output fps of the recording")
    ap.add_argument("--two-screen", action="store_true",
                    help="two players, two screens: a second 'Guesser' window (fullscreen on the second "
                         "monitor if found) shows the live camera with the drawing on top, timer, scores "
                         "and the guesser's voice transcript; the AI's top-3 is hidden on both screens until it locks. Rendering "
                         "it is timed as stage 'render_guesser' (inside 'busy'). Tag _twoscreen")
    ap.add_argument("--guesser-screen", type=int, default=None,
                    help="monitor index for the Guesser window (0 = primary; default: first non-primary)")
    ap.add_argument("--guesser-size", type=parse_size, default=None,
                    help="force the Guesser frame size WxH (default: the window's real client size, "
                         "followed when resized: the monitor size when fullscreen on a second monitor, "
                         "else 960x540. A frame that differs from the window is scaled by Windows on "
                         "paint, which makes cv2.waitKey ~7 ms slower)")
    ap.add_argument("--no-guesser-camera", action="store_true",
                    help="--two-screen: show the drawing on a clean white canvas instead of over the live "
                         "camera on the guesser screen")
    ap.add_argument("--call", action="store_true",
                    help="play over a video call on ONE laptop (see the module doc): a shared window to "
                         "screen-share ('share this window') plus, with --ui game, your private view ('my view "
                         "(do NOT share)', see --share-cover); roles draw/guess swapped after every round (--auto-next) or with r, "
                         "voice implied; keys: p pause auto-flow, h hide key bar. Tag _call")
    ap.add_argument("--role", choices=(DRAW, GUESS), default=DRAW,
                    help="--call starting role: draw = you draw (webcam, her voice via loopback), guess = "
                         "she draws (her call video from a screen region, your mic; --ui classic needs --deck)")
    ap.add_argument("--deck", default=None, metavar="SEED",
                    help="--call: secret seed of the card sheet (scripts/tools/make_cards.py --seed SEED); "
                         "role guess deals its targets from it and shows the card number. Optional with --ui "
                         "game (her word is in the shared window's strip; with a deck the strip adds CARD N); "
                         "required for role guess with --ui classic")
    ap.add_argument("--share-cover", choices=("on", "off"), default=None,
                    help="--call --ui game: on (default) = your private window 'my view (do NOT share)' sits "
                         "exactly on top of the shared window, always on top, so you never see the word she "
                         "draws (WhatsApp still captures the covered shared window: keep it NOT minimised); "
                         "off = the two windows side by side (or stacked), so you can see both (debugging only: "
                         "the shared window shows her word in role guess)")
    ap.add_argument("--partner-name", default="partner", help="--call: name shown for the other player")
    ap.add_argument("--my-name", default="Host",
                    help="--call: your name on the shared scoreboard (logs always say 'you')")
    ap.add_argument("--auto-next", type=float, default=None, metavar="SECONDS",
                    help="--call: after a round, show the result with a countdown of SECONDS, then swap roles "
                         "and start the next round by itself (n = start now, r = swap by hand, p = pause / "
                         "resume, h = hide the key bar). Default 5 with --call; 0 = off (n / r by hand only)")
    ap.add_argument("--remote-mirror", choices=("on", "off"), default="on",
                    help="--call role guess: mirror the grabbed call video (default on, as verified by "
                         "scripts/bench/bench_remote_tracking.py)")
    ap.add_argument("--select-region", action="store_true",
                    help="--call: pick the call-video screen region at startup (saved to "
                         "results/remote/region.json); done automatically when none is saved and role guess "
                         "is needed")
    ap.add_argument("--ui", choices=("game", "classic"), default="game",
                    help="game (default) = the HUMANS vs AI game window (airdraw/ui/game_view.py) with matches "
                         "(--first-to), an intro countdown, sounds and the drawer's private word window; the "
                         "engineering dashboard only with --debug / key d. classic = the Day 1-7 dashboard + "
                         "guesser view, exactly as before (reference for before/after latency rows). Tag _game")
    ap.add_argument("--debug", action="store_true",
                    help="--ui game: also open the engineering dashboard (sliders, latency, AI top-3); key d "
                         "toggles it (never in call role guess)")
    ap.add_argument("--first-to", type=int, default=5,
                    help="--ui game: a match ends when a team reaches N points (0 = endless)")
    ap.add_argument("--intro-seconds", type=float, default=3,
                    help="--ui game: 3-2-1 intro before each round (0 = start at once)")
    ap.add_argument("--sound", choices=("on", "off"), default="on",
                    help="--ui game: sound effects (assets/sounds; the voice listener is muted while they play)")
    ap.add_argument("--max-seconds", type=float, default=0,
                    help="quit by itself after this many seconds (smoke runs / benchmarks; 0 = off)")
    args = ap.parse_args()
    game_ui = args.ui == "game"
    if not game_ui and args.debug:
        ap.error("--debug is for --ui game (the classic UI always shows the dashboard)")
    if args.first_to < 0 or args.intro_seconds < 0 or args.max_seconds < 0:
        ap.error("--first-to / --intro-seconds / --max-seconds must be >= 0")
    run_stamp = datetime.now().strftime("%Y%m%d-%H%M%S")  # taken at program start; ends every result file name
    if args.call:
        # --call is a one-monitor variant of the two-screen machinery; --two-screen means a fullscreen
        # guesser window on a SECOND monitor in a DPI-unaware process, so the two do not combine.
        if args.two_screen:
            ap.error("--call and --two-screen are exclusive (--call already opens a shared guesser window)")
        if args.guesser_screen is not None:
            ap.error("--guesser-screen is for --two-screen; --call places the shared window on the primary monitor")
        if args.voice_source is not None:
            ap.error("--voice-source is not used with --call (draw = loopback, guess = mic, switched with the role)")
        if args.no_classifier:
            ap.error("--call needs rounds, which need the classifier (drop --no-classifier)")
        if needs_deck(args.role, args.deck is not None, args.ui):
            ap.error("--role guess with --ui classic needs --deck SEED (the target must stay secret from you; "
                     "--ui game shows her the word in the shared window instead)")
        if args.players is not None:
            ap.error("--players is for local / --two-screen play; --call uses --my-name and --partner-name")
        if args.share_cover is not None and not game_ui:
            ap.error("--share-cover is for --ui game (--ui classic has one shared window)")
        if args.share_cover is None:
            args.share_cover = "on"
        if args.auto_next is None:
            args.auto_next = 5.0
        if args.auto_next < 0:
            ap.error("--auto-next must be >= 0 (0 = off)")
        args.voice = True
    else:
        for flag, bad in (("--deck", args.deck is not None), ("--role", args.role != DRAW),
                          ("--share-cover", args.share_cover is not None),
                          ("--select-region", args.select_region), ("--partner-name", args.partner_name != "partner"),
                          ("--my-name", args.my_name != "Host"), ("--remote-mirror", args.remote_mirror != "on"),
                          ("--auto-next", args.auto_next is not None)):
            if bad:
                ap.error(f"{flag} needs --call")
    if args.round_seconds < 0:
        ap.error("--round-seconds must be >= 0 (0 = untimed)")
    # Levels own the model and their say settings (difficulty.LEVELS; currently 0.95 x 3 on all). Explicit --threshold / --lock-frames /
    # --ai-delay are overrides that stay in force across `l` level changes (LevelSet.overrides).
    args.say_overrides = dict(threshold=args.threshold, lock_frames=args.lock_frames,
                              say_delay_ms=None if args.ai_delay is None else args.ai_delay * 1000.0)
    args.level_overrides = [f for f, v in (("--model", args.model), ("--threshold", args.threshold),
                                           ("--lock-frames", args.lock_frames), ("--ai-delay", args.ai_delay))
                            if v is not None]
    args.model_override = args.model is not None
    if args.model is None:  # the starting level decides (models/<stem>.pt under airdraw.paths.MODELS)
        args.model = levels.checkpoint_path(args.difficulty)
    say = levels.say_settings(args.difficulty, args.say_overrides)
    args.threshold, args.lock_frames = say["threshold"], say["lock_frames"]
    args.ai_delay = say["say_delay_ms"] / 1000.0
    if args.ai_delay < 0 or args.lock_frames < 1:
        ap.error("--ai-delay must be >= 0 and --lock-frames >= 1")
    turns = None  # local / --two-screen turn order (None with --call: CallSession swaps the roles)
    if not args.call:
        try:
            turns = Turns((args.players or "Player 1,Player 2").split(","))
        except ValueError as e:
            ap.error(f"--players: {e}")
    args.voice_source = args.voice_source or "mic"
    if args.voice_source != "mic" and not args.voice:
        ap.error("--voice-source needs --voice")
    if args.voice and args.no_classifier:
        ap.error("--voice needs rounds, which need the classifier (drop --no-classifier)")
    if not args.no_classifier and not args.model.exists():
        if args.model_override:
            ap.error(f"model {args.model} not found (train it with scripts/train/train_cnn.py, or use "
                     "--no-classifier)")
        ap.error(levels.missing_model_message(args.difficulty, _shown(args.model)))
    if (args.guesser_screen is not None or args.guesser_size is not None
            or args.no_guesser_camera) and not (args.two_screen or args.call):
        ap.error("--guesser-screen / --guesser-size / --no-guesser-camera need --two-screen (or --call)")
    if args.rounds_out.resolve() == args.out.resolve():
        ap.error("--rounds-out must differ from --out: round drawings must not enter the frozen test set")
    fourcc = None if args.fourcc.lower() == "none" else args.fourcc
    fps_req = args.fps or None
    if args.camera_reopen is None:
        args.camera_reopen = "auto" if args.call else "off"
    shared = args.two_screen or args.call  # a guesser / shared window exists
    gwin = SHARE_WINDOW if args.call else GUESSER_WINDOW

    region = None  # --call: (left, top, width, height) of the call video, physical screen pixels
    if args.call:
        from airdraw.tracking.screen_source import (DEFAULT_REGION_PATH, ScreenRegionSource, load_region,
                                                    save_region, select_region, set_dpi_aware)
        # mss makes the process per-monitor DPI aware; do it now, BEFORE any OpenCV window exists, so all
        # windows and coordinates are physical pixels from the start (see screen_source.py).
        set_dpi_aware()
        try:
            region = load_region()
        except FileNotFoundError:
            region = None
        if args.select_region or (region is None and args.role == GUESS):
            print("call: select her video in the call window (drag a box, Enter = OK, c = cancel)")
            picked = select_region()
            if picked is not None:
                region = picked
                print(f"call: region {region} saved to {save_region(DEFAULT_REGION_PATH, region)}")
            elif region is None and args.role == GUESS:
                ap.error("--role guess needs a screen region (selection cancelled)")
        if region is not None:
            print(f"call: her video region (physical px) left={region[0]} top={region[1]} "
                  f"{region[2]}x{region[3]}. Keep the shared window OFF this region in role guess.")

    # Kept for reopening the webcam with exactly the same settings (`w`, --camera-reopen auto).
    cam_open_kw = dict(index=args.camera, width=args.width, height=args.height, fourcc=fourcc, fps=fps_req,
                       manual_exposure=args.manual_exposure)
    cap, reported = open_camera(**cam_open_kw)
    print(f"requested: fourcc={fourcc or 'default'} fps={fps_req or 'default'} capture={args.capture}")
    print(format_reported(reported))
    timer = StageTimer()
    categories = read_categories()
    # cnn = the ACTIVE level's classifier: the only reference the loop classifies with. Key `l` swaps it
    # (and the Game's level) through `lv` (airdraw/game/difficulty.py LevelSet); nothing else holds one.
    cnn, game, lv, level_info = None, None, None, None
    if not args.no_classifier:
        from airdraw.ml.classifier import load_classifier  # imports torch: only when needed
        load_kw = dict(k=3, threads=args.threads, timer=timer, reference_preprocess=args.reference_preprocess)
        backend_req = args.backend
        cnn, args.backend = load_auto(args.model, backend_req, load_classifier, load_kw)
        try:
            lv, level_info = load_levels(args.difficulty, args.model, cnn, args.backend, backend_req,
                                         load_classifier, load_kw, override=args.model_override)
        except ValueError as e:  # the levels' own models were trained on different class names
            cap.release()
            raise SystemExit(f"error: {e}")
        lv.overrides = {k: v for k, v in args.say_overrides.items() if v is not None}  # kept on every level
        for c in {id(c): c for c in lv.classifiers.values() if c is not None}.values():
            levels.warm_up(c)  # timer detached: no warm-up samples in preprocess / cnn
        game = Game(cnn.class_names, duration_ms=args.round_seconds * 1000, threshold=args.threshold,
                    lock_frames=args.lock_frames, say_delay_ms=args.ai_delay * 1000.0, difficulty=args.difficulty,
                    model=lv.model)
        shape = f"{cnn.size}x{cnn.size}" if cnn.size else f"{cnn.arch}, max_len {cnn.max_len}"
        print(f"classifier: {_shown(args.model)} ({len(cnn.class_names)} classes, {shape}) | backend {args.backend} "
              f"| preprocess {'reference (old)' if args.reference_preprocess else 'optimized'}")
        print("rounds: " + (f"timed, {args.round_seconds:g} s (time_up when nobody guesses)" if game.timed
                            else "untimed, first correct guess wins (x skips a stuck round)")
              + (f" | players {', '.join(turns.players)}: drawer rotates every round" if turns else ""))
        print(f"AI level: {args.difficulty} = model {lv.model}"
              + (" (--model override)" if args.model_override else "")
              + f" | says at p >= {args.threshold:g} x {args.lock_frames}"
              + (f", {args.ai_delay:g} s after deciding" if args.ai_delay > 0 else "")
              + (f" | overrides {', '.join(args.level_overrides)}" if args.level_overrides else ""))
        print("AI levels loaded: " + ", ".join(f"{n} = {lv.models[n]} ({level_info['backends'][n]}, "
                                               f"p >= {lv.say_settings(n)['threshold']:g})"
                                               for n in lv.available)
              + (" | l = next level between rounds" if len(lv.available) > 1 else ""))
        if lv.unavailable:
            print("AI levels UNAVAILABLE (l skips them): "
                  + "; ".join(f"{n}: {level_info['unavailable'][n]}" for n in lv.unavailable))
    categories = label_vocab(cnn, categories)  # save-label check follows the loaded model's classes
    call = None  # --call session: role, scoreboard, deck, frame-time guard
    if args.call:
        from airdraw.game.deck import Deck
        deck = None
        if args.deck is not None:
            # Dealt from the model's classes (a 50-class model deals all 50 words), in the model's order:
            # the card sheet from scripts/tools/make_cards.py must use the same list in the same order.
            deck = Deck(args.deck, cnn.class_names)
            hint, warning = deck_sheet_check(cnn.class_names, category_files(), args.model)
            if hint:
                print(f"call: {hint}")
            if warning:
                print(f"WARNING: {warning}")
        call = CallSession(args.role, partner_name=args.partner_name, my_name=args.my_name, deck=deck,
                           auto_next_s=args.auto_next)
        if call.auto:  # the result banner stays up for the whole countdown
            game.result_show_ms = max(game.result_show_ms, call.auto_next_ms)
        args.voice_source = call.voice_source
        flow = (f"roles swap and the next round starts {args.auto_next:g} s after each round "
                "(n = now, p = pause, r = swap by hand)" if call.auto else "r swaps roles between rounds")
        if deck or game_ui:
            nodeck = "" if deck else " (no --deck: her word is shown to her in the shared window only)"
        else:
            nodeck = (" (role guess needs --deck: the first automatic swap will pause)" if call.auto
                      else " (role guess needs --deck)")
        print(f"call: starting as role {call.role} ({'you draw' if call.role == DRAW else 'she draws'}); "
              + flow + nodeck + "; h hides the key bar")
    voice, matcher = None, None  # Day 5: spoken guesses (None without --voice)
    if args.voice:
        from airdraw.game.matching import GuessMatcher
        from airdraw.game.speech import VoiceListener  # imports sounddevice; the model loads in the background
        matcher = GuessMatcher.from_config(cnn.class_names)
        voice = VoiceListener(args.whisper_size, cnn.class_names, cpu_threads=args.stt_threads,
                              device=args.mic, source=args.voice_source)
        if voice.start(listening=False):
            src = (f"loopback of {voice.loopback_name}" if args.voice_source == "loopback"
                   else f"mic open ({args.mic if args.mic is not None else 'default'} device)")
            print(f"voice: {src}, "
                  f"loading whisper {args.whisper_size}...")
    voice_ui = None if voice is None else dict(enabled=voice.mic_ok, status=voice.state, listening=False,
                                               level=0.0, speaking=False, last_text=None, last_match=None,
                                               last_correct=False, stt_ms=None)
    round_utts = []  # utterances heard during the current round (dicts, round clock)
    last_round = None  # record of the last finished round (late STT results are attached to it)
    rng = random.Random()
    classifier = GestureClassifier(hysteresis=not args.no_hysteresis, method=args.finger_method)
    debouncer = Debouncer(args.debounce)
    drawing = Drawing()
    filter_params = dict(enabled=not args.no_smooth, min_cutoff=args.min_cutoff, beta=args.beta)
    pen_filter = PointFilter(**filter_params)     # smooths the stroke, reset at every pen-down
    cursor_filter = PointFilter(**filter_params)  # smooths the cursor dot while hovering
    # --ui game state (all None / unused with --ui classic, which runs exactly the Day 1-7 code path).
    match = flow = None
    if game_ui and game is not None:
        match = Match(first_to=args.first_to, intro_ms=args.intro_seconds * 1000.0)
        flow = GameFlow(game, match, call=call, turns=turns)
    human_log = []      # this round's guesses for the human panel: human_entry dicts (reset at round start / swap)
    show_keys = True    # --ui game local / two-screen: `h` hides the key bar (call mode: CallSession.show_keys)
    debug_on = game_ui and args.debug  # --ui game: the engineering dashboard is shown (key d)
    sound_counts = {}   # sound name -> times started
    cues = SoundCues() if game_ui else None
    player = None
    if game_ui and args.sound == "on":
        from airdraw.ui.sound import SoundPlayer
        player = SoundPlayer(True)
        if not player.enabled:
            player = None
    tile = GuesserTile()  # --ui game --call: the guesser's live video tile (display only)
    tile_screen = None    # --ui game --call role draw: display-only capture of her video region (10 fps)

    def dash_visible() -> bool:
        """Is the engineering dashboard on this screen? classic: as Day 1-7 (not in call role guess);
        game: only when debug is on (and never in call role guess: it shows the word and the AI top-3)."""
        return dashboard_visible(call) and (debug_on if game_ui else True)

    dash = Dashboard(DEBUG_WINDOW if game_ui else WINDOW, dict(
        debounce=debouncer.k, hysteresis=classifier.hysteresis, on=classifier.on, off=classifier.off,
        clear_hold_ms=CLEAR_HOLD_MS, smooth=not args.no_smooth, min_cutoff=args.min_cutoff,
        beta=args.beta, brush=0, thickness=4,
    ), BRUSH_COLORS, label=args.label, voice=voice is not None, ai_hidden=shared,
        show=dash_visible())
    guesser_open, guesser_size, guesser_forced, t_guesser_rect = False, None, False, 0.0  # --two-screen / --call
    # Cached guesser renderer (same pixels as render_guesser_view, redraws only what changed) and the
    # GuesserView.version last passed to imshow: an unchanged frame is not shown again.
    guesser_view, guesser_shown = GuesserView(), None
    guesser_camera = shared and not args.no_guesser_camera  # live camera behind the guesser's drawing
    game_view, game_shown = None, None  # --ui game: cached GameView and the version last shown
    if game_ui:
        from airdraw.ui.game_view import GameView, render_word_card
        game_view = GameView()
        guesser_camera = not args.no_guesser_camera  # every mode: the drawer's camera behind the strokes

    def initial_view(size, scoreboard=None, keys=None):
        """First image of the guesser / shared window (before the loop runs)."""
        if game_ui:
            return game_view.render(**game_view_args(game, match, drawing, None, [], 0.0, call, turns, show_keys),
                                    now_ms=0.0, size=size)
        return render_guesser_view([], game.public_round_info(0.0) if game else None, None, size=size,
                                   scoreboard=scoreboard, keys=keys)

    main_size, main_open, t_main_rect = None, False, 0.0  # --ui game local / two-screen: the game window
    if game_ui and not args.call:
        main_size = LAPTOP_GAME_SIZE if args.two_screen else GAME_SIZE
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, *main_size)
        cv2.moveWindow(WINDOW, 30, 30)
        cv2.imshow(WINDOW, initial_view(main_size))
        cv2.waitKey(30)
        main_size = window_client_size(WINDOW) or main_size
        main_open = True
    word_open, word_key = False, None  # --ui game: the private word window and what it shows
    word_pos = None  # where it goes (computed once the other windows exist)
    # --call --ui game: shared + host window from ONE GameView frame (CallViews routes the word to exactly one).
    call_views = CallViews() if (game_ui and args.call) else None
    cover = call_views is not None and args.share_cover == "on"
    call_words = None   # call_word_args last composed (a change redraws both windows)
    call_shared = None  # last composed shared image (CallViews buffer, valid until the next compose)
    win_off = {}        # window name -> (dx, dy) client rect minus moveWindow position
    if args.call:
        # One monitor: a NORMAL window (not fullscreen, not minimised: WhatsApp cannot share those) on the
        # primary monitor, at the right edge so the dashboard (left) and the call stay visible.
        from airdraw.ui.screens import list_monitors
        monitors = list_monitors(dpi_aware=True)  # physical px, like mss and the (DPI-aware) windows
        mon = next((m for m in monitors if m["primary"]), None) or dict(x=0, y=0, w=1920, h=1080, primary=True)
        guesser_forced = args.guesser_size is not None
        guesser_size = args.guesser_size or SHARE_SIZE
        if call_views is None:  # --ui classic: the one shared window, exactly as before
            cv2.namedWindow(gwin, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(gwin, *guesser_size)
            cv2.moveWindow(gwin, mon["x"] + max(0, mon["w"] - guesser_size[0] - 30), mon["y"] + 40)
            cv2.imshow(gwin, initial_view(guesser_size, scoreboard=call.scoreboard(),
                                          keys=key_bar(call.role, call.auto) if call.show_keys else None))
            cv2.waitKey(30)
            if not guesser_forced:
                guesser_size = window_client_size(gwin) or guesser_size
            print(f"call: share the window titled '{gwin}' in the WhatsApp video call "
                  f"({guesser_size[0]}x{guesser_size[1]} px, primary monitor {mon['w']}x{mon['h']}); keep it "
                  "visible (not minimised)")
        else:
            # --ui game: TWO windows from one GameView frame + a word strip (CallViews). The shared window
            # first, then the host's, so the host window ends on top (and, with --share-cover on, stays on
            # top of the shared one: the host never sees the word she draws).
            win_size = (guesser_size[0], guesser_size[1] + STRIP_H)
            lay = call_window_layout(mon, win_size, cover)
            first = initial_view(guesser_size)
            s_img, h_img = call_views.compose(first, **call_word_args(game, call, match))
            for name, pos, img in ((gwin, lay["shared"], s_img), (HOST_WINDOW, lay["host"], h_img)):
                cv2.namedWindow(name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(name, *win_size)
                cv2.moveWindow(name, *pos)
                cv2.imshow(name, img)
                cv2.waitKey(30)
                r = window_rect(name)  # outer -> client offset, to place the window by its client rect later
                if r is not None:
                    win_off[name] = (r[0] - pos[0], r[1] - pos[1])
            if cover:
                cv2.setWindowProperty(HOST_WINDOW, cv2.WND_PROP_TOPMOST, 1)
                cv2.waitKey(1)
            r = window_rect(HOST_WINDOW if cover else gwin)
            if not guesser_forced and r is not None and r[3] > STRIP_H:
                guesser_size = (r[2], r[3] - STRIP_H)
            print(f"call: two windows ({guesser_size[0]}x{guesser_size[1] + STRIP_H} px each, primary monitor "
                  f"{mon['w']}x{mon['h']}, layout {lay['layout']}):\n"
                  f"  SHARE  '{gwin}' in the WhatsApp video call (she sees it; shows the word only while SHE "
                  "draws); keep it NOT minimised\n"
                  f"  NEVER share '{HOST_WINDOW}' (your view; shows the word only while YOU draw)"
                  + ("\n  --share-cover on: your view covers the shared window and stays on top"
                     if cover else "\n  --share-cover off: WARNING, the shared window shows her word on your "
                     "screen while she draws (look away)"))
        guesser_open = True
    if args.two_screen:
        from airdraw.ui.screens import list_monitors, pick_guesser_monitor, place_window
        monitors = list_monitors()
        print("monitors: " + (", ".join(
            f"[{i}] {m['w']}x{m['h']} at ({m['x']},{m['y']}){' primary' if m['primary'] else ''}"
            for i, m in enumerate(monitors)) or "none found"))
        mon = pick_guesser_monitor(monitors, args.guesser_screen)
        if args.guesser_screen is not None and mon is None:
            print(f"two-screen: --guesser-screen {args.guesser_screen} does not exist")
        # The frame is rendered at the window's real client size: if image size != client size, Windows
        # scales on paint and cv2.waitKey(1) costs ~10 ms instead of ~3 ms. --guesser-size forces a size.
        guesser_forced = args.guesser_size is not None
        if guesser_forced:
            guesser_size = args.guesser_size
        elif mon is not None:
            guesser_size = (mon["w"], mon["h"])  # refined from the real client rect below
        else:
            guesser_size = GUESSER_WINDOWED_SIZE
        cv2.namedWindow(GUESSER_WINDOW, cv2.WINDOW_NORMAL)
        if mon is not None:
            place_window(GUESSER_WINDOW, mon, fullscreen=True)
            for _ in range(3):  # let the window settle, then read what it really is
                cv2.imshow(GUESSER_WINDOW, initial_view(guesser_size, scoreboard=team_scoreboard(game, turns)))
                cv2.waitKey(30)
                if not guesser_forced:
                    guesser_size = window_client_size(GUESSER_WINDOW) or guesser_size
            print(f"two-screen: Guesser fullscreen on monitor {monitors.index(mon)} "
                  f"({mon['w']}x{mon['h']}), frame {guesser_size[0]}x{guesser_size[1]}"
                  + (" (forced)" if guesser_forced else " (window client size)"))
        else:
            cv2.resizeWindow(GUESSER_WINDOW, *guesser_size)
            cv2.moveWindow(GUESSER_WINDOW, 80, 80)
            cv2.imshow(GUESSER_WINDOW, initial_view(guesser_size, scoreboard=team_scoreboard(game, turns)))
            cv2.waitKey(30)
            if not guesser_forced:
                guesser_size = window_client_size(GUESSER_WINDOW) or guesser_size
            print("two-screen: only ONE monitor found -> the Guesser window is a normal resizable window "
                  f"({guesser_size[0]}x{guesser_size[1]}) on this screen (drag it where the guesser can "
                  "see it, the drawer should not)")
        guesser_open = True
    s = dash.values  # live settings, edited by the dashboard
    pending = []  # points seen while pen-down was waiting for debounce
    tail = []  # points seen while pen-up was waiting for debounce (dropped unless drawing resumes)
    palm_since, cleared_this_hold = None, False
    gt, gesture_rows = None, []
    # Per-frame landmarks while labelling, for scripts/eval/eval_gestures_offline.py.
    lm_log = dict(t_ms=[], gt=[], image=[], world=[], detected=[], score=[], raw=[], hand=[])
    nan21 = np.full((21, 3), np.nan, dtype=np.float32)
    # Dropout bridging (--hold-frames): last real gesture and frames held since the last detection.
    last_raw, last_cursor, missed = Gesture.NONE, None, None
    saved, fps_loop = 0, 0.0
    recorder = None
    if args.record:
        rec_path = args.record_path or Path("recordings") / (
            f"{run_stamp}_" + (f"{args.model.stem}_{args.backend}" if cnn else "nocls")
            + ("_twoscreen" if args.two_screen else "") + ("_call" if args.call else "")
            + ("_game" if game_ui else "") + ".mp4")
        recorder = Recorder(rec_path, fps=args.record_fps)
        print(f"record: {rec_path} at {args.record_fps:g} fps (records "
              + (f"the shared window incl. its word strip (what the call sees), letterboxed to "
                 f"{RECORD_GUESSER_W}x{RECORD_HEIGHT}" if game_ui and args.call else
                 f"the game window, letterboxed to {RECORD_GUESSER_W}x{RECORD_HEIGHT}" if game_ui else
                 "drawer | guesser side by side" if args.two_screen else
                 "the shared window (what the call sees), letterboxed to 1280x720" if args.call
                 else "the dashboard window as shown") + ")")
    guesses = [] if cnn else None  # latest top-3 [(name, prob)]; None = classifier disabled
    cls_version = drawing.version  # Drawing.version at the last classification
    n_classified, rounds_saved = 0, 0
    message, message_until = None, 0.0
    t_ends = deque(maxlen=FPS_WINDOW + 1)  # wall-clock end of recent iterations
    cam_fps, t_cam_fps = None, 0.0
    n_frames, n_warm, t_warm = 0, 0, None
    # t_start before the reader exists, so every frame's arrival time is >= t_start.
    t_start = time.perf_counter()
    make_reader = ThreadedCamera if args.capture == "threaded" else SyncCamera
    webcam = make_reader(cap)
    # Webcam reopen state. The watchdog is always fed (the fps before a manual reopen is logged too);
    # only --camera-reopen auto lets it trigger reopens.
    watchdog = FpsWatchdog(REOPEN_MIN_FPS, REOPEN_WINDOW_S, REOPEN_BACKOFF_S, REOPEN_MAX_BACKOFF_S)
    reopen_auto = args.camera_reopen == "auto"
    reopen_events = []      # one dict per reopen, saved under camera_reopen in capture_*.json
    level_changes = []      # `l`: {"t_s", "level"} per AI level change (capture JSON ai_level.changes)
    old_webcam_stats = []   # stats() of released webcam readers (after the warm-up), summed at the end
    t_reopen = float("-inf")  # frames that arrived before the last reopen are dropped
    last_seq = None         # webcam seq of the last observed frame (None: next frame counts as 1)
    skip_samples = False    # the first frame after a reopen: no capture / frame_age / busy samples
    print(f"camera reopen: {args.camera_reopen} (w = reopen by hand"
          + (f"; auto below {REOPEN_MIN_FPS:g} usable fps over {REOPEN_WINDOW_S:g} s, backoff "
             f"{REOPEN_BACKOFF_S:g}-{REOPEN_MAX_BACKOFF_S:g} s)" if reopen_auto else ")"))
    screen = None  # --call role guess: ScreenRegionSource of her call video (opened per role-B stint)
    cam = webcam  # the current frame source (same interface)
    if call is not None and call.role == GUESS:
        screen = cam = ScreenRegionSource(region)

    def move_client(name, x, y):
        """Move a window so its CLIENT area's top-left lands at (x, y) (win_off measured at creation)."""
        dx, dy = win_off.get(name, (0, 0))
        cv2.moveWindow(name, int(x - dx), int(y - dy))

    def sync_call_windows():
        """--call --ui game, every GUESSER_RECT_EVERY_S: keep the two windows consistent and follow user
        resizes. Cover on: the HOST window is the one the user sees and drags, so the shared window follows its
        client rect (position + size). Cover off: the host window follows the shared window's size. The
        GameView size = the leading window's client size minus the strip (unless --guesser-size forces it)."""
        nonlocal guesser_size
        lead = window_rect(HOST_WINDOW if cover else gwin)
        other_name = gwin if cover else HOST_WINDOW
        other = window_rect(other_name)
        if lead is None:
            return
        if other is not None:
            if lead[2:] != other[2:]:
                cv2.resizeWindow(other_name, lead[2], lead[3])
            if cover and (abs(lead[0] - other[0]) > 2 or abs(lead[1] - other[1]) > 2):
                move_client(gwin, lead[0], lead[1])
        if not guesser_forced and lead[3] > STRIP_H:
            guesser_size = (lead[2], lead[3] - STRIP_H)

    def warn_overlap():
        """Role guess: no game window may cover the grabbed region (it would film itself; role draw's tile
        grab too). --ui game: BOTH call windows are checked (the host window covers the screen like any
        other); with --share-cover on they move together. An overlapping window is moved once to the other
        side of the primary monitor; warn if it still overlaps."""
        if region is None or not guesser_open:
            return
        if call_views is not None:
            if cover:
                sync_call_windows()  # the shared window sits exactly under the host window first
            names = (HOST_WINDOW,) if cover else (gwin, HOST_WINDOW)  # cover: the shared one follows the host
            moved = []
            for name in names:
                r = window_rect(name)
                if r is None or not rects_overlap(r, region):
                    continue
                left = region[0] + region[2] / 2 > mon["x"] + mon["w"] / 2
                move_client(name, mon["x"] + (WINDOW_MARGIN if left else max(0, mon["w"] - r[2] - WINDOW_MARGIN)),
                            r[1])
                moved.append(name)
            if cover and moved:
                cv2.waitKey(1)
                r = window_rect(HOST_WINDOW)
                if r is not None:
                    move_client(gwin, r[0], r[1])
            if moved:
                cv2.waitKey(1)
            for name in (gwin, HOST_WINDOW):
                r = window_rect(name)
                if r is not None and rects_overlap(r, region):
                    print(f"WARNING call: the window '{name}' ({r[0]},{r[1]} {r[2]}x{r[3]}) overlaps her video "
                          f"region {region}; move it off the call video (or pick a new region with "
                          "--select-region)")
                elif r is not None and (name in moved or (cover and moved)):
                    print(f"call: moved '{name}' to ({r[0]},{r[1]}) so it does not cover her video")
            return
        for attempt in range(2):
            try:
                x, y, w, h = cv2.getWindowImageRect(gwin)
            except cv2.error:
                return
            if w <= 0 or h <= 0 or not rects_overlap((x, y, w, h), region):
                if attempt:
                    print(f"call: moved the shared window to ({x},{y}) so it does not cover her video")
                return
            if attempt == 0:  # left edge if the region is on the right half, else right edge
                left = region[0] + region[2] / 2 > mon["x"] + mon["w"] / 2
                cv2.moveWindow(gwin, mon["x"] + (30 if left else max(0, mon["w"] - w - 30)), mon["y"] + 40)
                cv2.waitKey(1)
        print(f"WARNING call: the shared window ({x},{y} {w}x{h}) overlaps her video region {region}; "
              "move it off the call video (or pick a new region with --select-region)")

    if call is not None and (call.role == GUESS or call_views is not None):
        warn_overlap()  # --ui game: role draw's guesser tile grabs the same region

    def open_tile_screen():
        """--ui game --call role draw: a display-only grab of her video region for the guesser tile (10 fps,
        newest frame only, never tracked). No region / a failed capture -> None (the avatar is shown)."""
        nonlocal tile_screen
        if not game_ui or call is None or region is None or tile_screen is not None:
            return
        try:
            tile_screen = ScreenRegionSource(region, fps=10)
        except RuntimeError as e:
            tile_screen = None
            print(f"call: guesser tile capture failed ({e}); her avatar is shown instead")

    def close_tile_screen():
        nonlocal tile_screen
        if tile_screen is not None:
            tile_screen.release()
            tile_screen = None

    if call is not None and call.role == DRAW:
        open_tile_screen()

    def show_word(on):
        """--ui game: the drawer's PRIVATE word window (never the shared one). Local / two-screen play only;
        never opened in call mode (the word is in the host window's strip there, compose_call_views)."""
        nonlocal word_open, word_key, word_pos
        if not on:
            if word_open:
                try:
                    cv2.destroyWindow(WORD_WINDOW)
                except cv2.error:
                    pass
            # placed again when it comes back: the shared window may have moved meanwhile (warn_overlap)
            word_open, word_key, word_pos = False, None, None
            return
        if word_open:
            return
        if word_pos is None:
            from airdraw.ui.screens import list_monitors
            mons = list_monitors(dpi_aware=args.call)  # call mode is DPI aware (physical px)
            m0 = next((m for m in mons if m["primary"]), None) or dict(x=0, y=0, w=1920, h=1080)
            avoid = []
            for wn, is_open in ((gwin, guesser_open), (WINDOW, main_open)):
                if is_open:
                    try:
                        x, y, ww, hh = cv2.getWindowImageRect(wn)
                        if ww > 0 and hh > 0:
                            avoid.append((x, y - 40, ww, hh + 40))  # + the title bar
                    except cv2.error:
                        pass
            if call is not None and region is not None:
                avoid.append(tuple(region))  # keep her call video visible too
            word_pos = place_word_window(WORD_SIZE, m0, avoid)
        cv2.namedWindow(WORD_WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(WORD_WINDOW, *word_pos)
        word_open = True

    def reopen_webcam(reason, now_ms, canvas=None):
        """Release the webcam reader + VideoCapture and open a new one with the same settings
        (cam_open_kw). Synchronous (a DSHOW open took 2.4-3.6 s while the camera was held
        elsewhere): a note is drawn on the dashboard first, the next frame's capture / frame_age / frame_total / busy samples are skipped, the loop FPS
        window restarts, and frames of the old capture can no longer come out (new reader, plus the
        t_reopen guard). Timestamps stay monotonic: new frames arrive after the reopen. A failed open
        leaves a released reader (reads fail at once) and is retried after the backoff."""
        nonlocal webcam, cam, t_reopen, last_seq, skip_samples
        t0 = time.perf_counter()
        fps_before, black_before = watchdog.fps(t0), watchdog.black_frac(t0)
        fb = "n/a" if fps_before is None else f"{fps_before:.1f}"
        print(f"camera: reopening #{len(reopen_events) + 1} ({reason}; usable fps before {fb}"
              + ("" if black_before is None else f", black {100 * black_before:.0f}%") + ")...")
        if canvas is not None and dash_visible():  # --ui game: canvas is the debug dashboard (if shown)
            note = canvas.copy()
            for col, th in (((0, 0, 0), 5), ((0, 220, 255), 2)):
                cv2.putText(note, "reopening camera...", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, th)
            cv2.imshow(dash.window, note)
            cv2.waitKey(1)
        was_current = cam is webcam
        if n_frames >= WARMUP_FRAMES:  # before that, the counters are reset at warm-up anyway
            old_webcam_stats.append(webcam.stats())
        webcam.release()
        err, rep = None, None
        try:
            new_cap, rep = open_camera(**cam_open_kw)
        except CameraOpenError as e:
            err = str(e)
        t_reopen = time.perf_counter()  # the new reader's frames all arrive after this
        if err is None:
            webcam = make_reader(new_cap)
        if was_current:
            cam = webcam  # a failed open: the released reader, whose reads fail -> retried later
        watchdog.reopened(t_reopen, manual=reason == "manual")
        last_seq, skip_samples = None, True
        t_ends.clear()
        open_ms = (t_reopen - t0) * 1000.0
        reopen_events.append(dict(
            n=len(reopen_events) + 1, t_s=round(t0 - t_start, 2), reason=reason,
            fps_before=None if fps_before is None else round(fps_before, 2),
            black_frac_before=None if black_before is None else round(black_before, 3),
            open_ms=round(open_ms, 1), ok=err is None, error=err, fps_after=None,
            reported=rep, next_auto_reopen_after_s=round(watchdog.next_allowed - t_reopen, 1)))
        if err is None:
            show_message(f"camera reopened ({reason}) in {open_ms:.0f} ms; fps before {fb}", now_ms)
            print("  " + format_reported(rep))
        else:
            show_message(f"camera reopen failed ({err}); retry in "
                         f"{watchdog.next_allowed - t_reopen:.0f} s or press w", now_ms)

    def add_point(x, y, t):
        drawing.add_point(x, y, t, display=pen_filter(x, y, t))

    def show_message(msg, now):
        nonlocal message, message_until
        message, message_until = msg, now + MESSAGE_MS
        print(msg)

    def save(w, h, now):
        nonlocal saved
        if not dash.label:
            print("Type a label in the dashboard (or start with --label <category>) to save drawings.")
        elif dash.label not in categories:  # a typo would silently create a new class file (model's classes)
            show_message(f"label '{dash.label}' not in categories", now)
        elif drawing.is_empty():
            print("Nothing to save.")
        else:
            drawing.pen_up()
            rec = drawing.to_record(dash.label, (w, h), debounce=debouncer.k,
                                    hysteresis=classifier.hysteresis,
                                    finger_method=classifier.method, hold_frames=args.hold_frames)
            append_ndjson(rec, args.out / f"{dash.label}.ndjson")
            saved += 1
            print(f"Saved {dash.label} #{saved} ({len(rec['drawing'])} strokes)")
            drawing.clear()

    def flush_rounds(w, h):
        """Save the drawing of every round that just ended (skipped rounds and empty drawings are not saved).

        Round drawings go to --rounds-out, never to data/air: they stop when the AI locks or time
        runs out (truncated, and biased towards what the CNN already recognizes).
        """
        nonlocal rounds_saved, round_utts, last_round
        for r in game.pop_finished():
            if call is not None:  # role / drawer / guesser / card_no / auto / source + the scoreboard point
                call.record(r)
                call.round_ended(game.t_end, game)  # --auto-next countdown (not if a new round is playing)
            elif turns is not None:  # local / --two-screen: the turn the round was played in
                r.update(drawer=turns.drawer, guesser=turns.guesser)
            if flow is not None:  # --ui game: the match score / result scene (display names)
                flow.finished(r, now_ms)
            if voice is not None:  # attach the friend's side before the record is written
                friend_voice = [u for u in round_utts if u["correct"] and u["used"]]
                r.update(friend_via=("voice" if friend_voice else "key") if r["outcome"] == "friend" else None,
                         t_friend_correct_ms=friend_voice[0]["t_speech_end_ms"] if friend_voice else None,
                         t_friend_recognized_ms=friend_voice[0]["t_recognized_ms"] if friend_voice else None,
                         voice_utterances=round_utts, whisper_size=args.whisper_size)
                round_utts, last_round = [], r
            print(f"Round over: target={r['target']!r} outcome={r['outcome']} "
                  f"t_lock_ms={r['t_lock_ms']} top1={r['top1_final']}")
            if r["outcome"] == "skipped" or drawing.n_points() == 0:
                continue
            meta = {k: v for k, v in r.items() if k not in ("target", "outcome", "model")}
            # Stroke t values count from the first point; guess_history / t_lock_ms from round start.
            t_draw_start = round(drawing._t0 - game.t_start, 1) if drawing._t0 is not None else None
            # model = checkpoint path of the model that classified THIS round (its level's; levels only
            # change between rounds), as before a path string.
            mpath = (level_info or {}).get("paths", {}).get(r.get("difficulty")) or str(args.model)
            rec = drawing.to_record(r["target"], (w, h), mode="round", round_outcome=r["outcome"],
                                    t_draw_start_ms=t_draw_start, model=mpath, **meta,
                                    debounce=debouncer.k, hysteresis=classifier.hysteresis,
                                    finger_method=classifier.method, hold_frames=args.hold_frames)
            append_ndjson(rec, args.rounds_out / f"{r['target']}.ndjson")
            rounds_saved += 1

    def handle_voice(now_ms):
        """Listen only while PLAYING; turn finished transcriptions into friend guesses."""
        playing = game.state == PLAYING
        if playing and not voice.listening:
            voice.resume()
        elif not playing and voice.listening:
            voice.pause()
        for r in voice.poll():
            with timer.time("match"):
                j = matcher.judge(r["text"], game.target)
            timer.add("stt", r["stt_ms"])
            current = r["gen"] == voice.gen and game.state == PLAYING
            # perf_counter seconds -> frame clock ms -> round clock ms
            u = dict(text=r["text"], category=j["category"], how=j["how"], correct=j["correct"],
                     t_speech_end_ms=round((r["t_speech_end"] - t_start) * 1000.0 - game.t_start, 1),
                     t_recognized_ms=round(now_ms - game.t_start, 1), stt_ms=round(r["stt_ms"], 1),
                     audio_ms=round(r["audio_ms"]), used=False)
            if current:
                round_utts.append(u)
                if j["category"]:  # --ui game human panel: recognised guesses only (no "um ...")
                    human_log.append(human_entry(r["text"], u["t_recognized_ms"], j["correct"]))
                if j["correct"]:
                    u["used"] = game.friend_guessed(now_ms)
            elif last_round is not None and r["gen"] == voice.gen:
                # spoken during the round that just ended, recognised after it ended (e.g. the AI
                # locked while the friend's answer was still being transcribed): logged, no score
                u["late"] = True
                last_round.setdefault("voice_utterances", []).append(u)
            verdict = ("CORRECT" if j["correct"] else f"wrong ({j['category']})" if j["wrong"]
                       else "no category")
            print(f"voice: {r['text']!r} -> {verdict} [{j['how'] or '-'}] stt {r['stt_ms']:.0f} ms"
                  + ("" if current else " (not in a round)"))
            if r["gen"] == voice.gen:  # results of an older round do not overwrite the display
                voice_ui.update(last_text=r["text"], last_match=j["category"], last_correct=j["correct"],
                                stt_ms=r["stt_ms"])
        voice_ui.update(enabled=voice.mic_ok and voice.state != "error",
                        status=voice.error if (voice.state == "error" or not voice.mic_ok) else voice.state,
                        listening=voice.listening and voice.state == "ready", level=voice.level,
                        speaking=voice.in_speech)

    def swap_roles(now_ms, w, h, force=False, auto=False):
        """--call `r` / the auto-flow: draw <-> guess. Refused while a round is PLAYING (force: skip it
        first, used when the screen capture fails). `auto` (countdown): never opens the interactive region
        picker; a missing region just fails (CallSession.run_auto then pauses the auto-flow). Switches the frame source (webcam <-> screen region; frames that arrived
        before the swap are dropped, so no stale frame of the other source is processed), the voice source
        (loopback <-> mic, same Whisper model), shows / closes the dashboard, clears the drawing and resets
        the gesture state."""
        nonlocal cam, screen, region, palm_since, cleared_this_hold, last_raw, last_cursor, missed
        nonlocal guesses, round_utts, last_round, last_seq
        if game.state == PLAYING:
            if not force:
                show_message("finish or skip (x) the round first, then r swaps roles", now_ms)
                return False
            game.skip(now_ms)
            flush_rounds(w, h)
        new_role = GUESS if call.role == DRAW else DRAW
        if not call.can_swap_to(new_role) or needs_deck(new_role, call.deck is not None, args.ui):
            # --ui classic only (one window can show her nothing but a card number); auto: run_auto pauses
            show_message("role guess with --ui classic needs --deck SEED (restart with it)", now_ms)
            return False
        t_now = time.perf_counter()  # frames that arrived before this belong to the old role
        new_screen = None
        if new_role == GUESS:
            if region is None:
                if auto:
                    show_message("no screen region for her video: press r to pick one", now_ms)
                    return False
                print("call: select her video in the call window (drag a box, Enter = OK, c = cancel)")
                if cover:  # the always-on-top host window would hide the picker
                    cv2.setWindowProperty(HOST_WINDOW, cv2.WND_PROP_TOPMOST, 0)
                try:
                    region = select_region()
                finally:
                    if cover:
                        cv2.setWindowProperty(HOST_WINDOW, cv2.WND_PROP_TOPMOST, 1)
                if region is None:
                    show_message("no screen region selected: staying in role draw", now_ms)
                    return False
                print(f"call: region {region} saved to {save_region(DEFAULT_REGION_PATH, region)}")
            try:
                new_screen = ScreenRegionSource(region)
            except RuntimeError as e:
                show_message(f"screen capture failed ({e}): staying in role draw", now_ms)
                return False
        if not call.swap(game, t_now):
            if new_screen is not None:
                new_screen.release()
            return False
        if call.role == GUESS:
            close_tile_screen()  # --ui game: the tile shows the host's webcam now (peeked, display only)
            screen = cam = new_screen
            dash.close_window()  # the user is the guesser now: no target / AI on this screen
            if game_ui:
                show_word(False)  # never open in a call (defensive: nothing about the word on the host's screen)
            warn_overlap()
        else:
            if screen is not None:
                screen.release()
            screen, cam = None, webcam
            # The webcam was not observed during role guess: restart the fps window so the gap does not
            # look like a low frame rate (and the role-guess frames are not counted as delivered).
            watchdog.reset(time.perf_counter())
            last_seq = None
            if dash_visible():
                dash.open_window()
            open_tile_screen()  # --ui game: her video region again, display only (no-op in classic)
            # (--ui game: no word window in a call any more: the word is in the host window's strip)
        if cover:
            cv2.setWindowProperty(HOST_WINDOW, cv2.WND_PROP_TOPMOST, 1)  # re-assert (a picker may have been up)
        if call_views is not None and call.role == DRAW:
            warn_overlap()  # role draw's guesser tile grabs her region too
        if flow is not None:
            flow.swapped()  # the intro / result shows the new drawer and guesser
        human_log.clear()
        if voice is not None:
            if voice.set_source(call.voice_source):
                print(f"voice: now {call.voice_source}" + (f" ({voice.loopback_name})"
                                                           if call.voice_source == "loopback" else ""))
            voice_ui.update(last_text=None, last_match=None, last_correct=False)
        drawing.clear()
        pending.clear()
        tail.clear()
        classifier.reset()
        debouncer.state, debouncer._cand, debouncer._count = Gesture.NONE, None, 0
        pen_filter.reset()
        cursor_filter.reset()
        palm_since, cleared_this_hold = None, False
        last_raw, last_cursor, missed = Gesture.NONE, None, None
        guesses = [] if cnn else None
        round_utts, last_round = [], None
        show_message(f"role {call.role}: " + ("you draw (webcam), she guesses" if call.role == DRAW
                                               else f"{call.partner_name} draws, you guess (mic)"), now_ms)
        return True

    def start_round(now_ms, w, h, auto=False, rotate=True):
        """`n` / the auto-flow: start a round. A round still playing ends as "skipped" (not saved). Call
        mode: role guess deals the next card (word secret from the user), role draw a random word;
        `auto` = started by the countdown (round CSV column auto). rotate=False (--ui game): the drawer
        already rotated when the intro was requested (GameFlow.request)."""
        nonlocal round_utts, last_round
        if call is not None:
            call.deal(game, now_ms, rng, auto=auto)
        else:
            # Local / --two-screen turns: a round still playing is skipped and flushed FIRST, so its
            # record keeps the old drawer / guesser; then the drawer rotates if any round of this run
            # has finished (skips included), so the first round is players[0]'s.
            if game.skip(now_ms):
                flush_rounds(w, h)
            if rotate and turns is not None and game.rounds:
                turns.advance()
            game.start(now_ms, rng)
        flush_rounds(w, h)
        round_utts, last_round = [], None
        human_log.clear()
        if voice_ui is not None:
            voice_ui.update(last_text=None, last_match=None, last_correct=False)
        # Cleared at the START of a round, not at the end, so the result banner still
        # shows the finished drawing.
        drawing.clear()
        pending.clear()
        tail.clear()
        how = " (auto)" if auto else ""
        if call is not None and call.role == GUESS:  # the terminal is on the user's screen too: never the word
            print(f"New round{how}: {call.partner_name} draws (word hidden"
                  + (f", card {game.card_no}" if game.card_no is not None else "") + "), you guess")
        else:
            print(f"New round{how}: draw '{game.target}'")
        if turns is not None:
            show_message(f"{turns.drawer} draws - {turns.guesser} guesses", now_ms)

    def auto_next(now_ms, w, h, early=False):
        """--auto-next: the countdown ran out (or `n` during it, `early`): swap roles through the full
        swap path (sources, voice, dashboard, drawing), THEN deal the round, so the next card exists
        only once the round starts. A failed swap keeps the role and pauses the flow (no loop)."""
        msg0 = (message, message_until)
        # --ui game: the round is dealt at the END of the intro (request_next -> intro -> start_round)
        deal = ((lambda: request_next(now_ms, w, h, auto=not early)) if flow is not None
                else (lambda: start_round(now_ms, w, h, auto=not early)))
        res = call.run_auto(lambda: swap_roles(now_ms, w, h, auto=True), deal)
        if res == "fallback":  # swap_roles says why (no deck / no region / capture error)
            why = message if (message, message_until) != msg0 and message else "automatic swap failed"
            show_message(f"{why}; auto-next paused (n = round in this role, p resumes)", now_ms)

    def request_next(now_ms, w, h, auto=False):
        """--ui game `n` / the auto-flow: finish a playing round first (skip + flush: Match refuses while
        playing), then ask the Match for the next round (intro, or match end when decided). The Game round
        itself starts when the intro is over (main loop: flow.intro_due -> start_round + flow.started)."""
        if game.skip(now_ms):
            flush_rounds(w, h)
        res = flow.request(now_ms, auto=auto)
        if res == "match_end":
            print(f"Match {match.match_no} over: Humans {match.score_humans} : {match.score_ai} AI "
                  "(n = new match)")
        elif res == "new_match":
            print(f"Match {match.match_no}: first to {args.first_to}" if args.first_to else
                  f"Match {match.match_no} (endless)")
        return res

    def render_game_ui(frame, frame_wh, dash_info, now_ms):
        """--ui game, inside stage "render": the debug dashboard (stage render_debug, only when shown), the
        GameView (stage render_game: shared / guesser / local game window, plus the laptop's copy with
        --two-screen) and the private word card (stage render_word, only when its word changed).
        `frame` carries the strokes + cursor only. Returns (game frame, dashboard image or None)."""
        nonlocal guesser_size, t_guesser_rect, main_size, t_main_rect, game_shown, word_key, call_words
        nonlocal call_shared
        canvas = None
        if dash_visible():
            with timer.time("render_debug"):
                canvas = dash.render(frame, dash_info())
                cv2.imshow(dash.window, canvas)
        with timer.time("render_game"):
            t = time.perf_counter()
            if call_views is not None:  # --call: two windows (cover: positions too, even with --guesser-size)
                if guesser_open and t - t_guesser_rect > GUESSER_RECT_EVERY_S:
                    t_guesser_rect = t
                    sync_call_windows()
            elif guesser_open and not guesser_forced and t - t_guesser_rect > GUESSER_RECT_EVERY_S:
                t_guesser_rect = t  # follow user resizes of the window
                guesser_size = window_client_size(gwin) or guesser_size
            if main_open and t - t_main_rect > GUESSER_RECT_EVERY_S:
                t_main_rect = t
                main_size = window_client_size(WINDOW) or main_size
            src, mirror = tile_source(call, webcam, tile_screen, args.remote_mirror == "on")
            # Game-safe inputs ONLY (game_view_args): never game.info(), the target, the deck or guesses.
            # gframe is GameView's reused buffer: valid until the next render call.
            gframe = game_view.render(
                **game_view_args(game, match, drawing, voice_ui, human_log, now_ms, call, turns, show_keys),
                now_ms=now_ms, size=guesser_size if shared else main_size, frame_size=frame_wh,
                camera=frame if guesser_camera else None, guesser_cam=tile.frame(src, mirror))
            if call_views is None and game_view.version != game_shown:
                if guesser_open:
                    cv2.imshow(gwin, gframe)
                if main_open:  # local: the game window; --two-screen: the drawer's (scaled) copy
                    cv2.imshow(WINDOW, gframe if not shared else fit_frame(gframe, *main_size))
                game_shown = game_view.version
        if call_views is not None:
            # --call: the shared + host windows = the SAME game frame + a word strip each. The word goes to
            # exactly one of them (CallViews / compose_call_views: the drawer's window). Redrawn when the frame
            # or the routing inputs change. Stage render_host = compose + both imshows.
            with timer.time("render_host"):
                words = call_word_args(game, call, match)
                if game_view.version != game_shown or words != call_words or call_shared is None:
                    call_shared, host_img = call_views.compose(gframe, **words)
                    if guesser_open:
                        cv2.imshow(gwin, call_shared)
                        cv2.imshow(HOST_WINDOW, host_img)
                    game_shown, call_words = game_view.version, words
            gframe = call_shared  # recorded: what the call sees (incl. its strip)
        if word_open:
            with timer.time("render_word"):
                live = game is not None and game.state != IDLE
                wk = (game.target if live else None, game.card_no if live else None)
                if wk != word_key:
                    cv2.imshow(WORD_WINDOW, render_word_card(*wk, size=WORD_SIZE))
                    word_key = wk
        return gframe, canvas

    now_ms, w, h = 0.0, args.width, args.height  # last frame's time and size (for a forced swap)
    canvas = None  # last dashboard image (the reopen note is drawn on a copy)
    gframe = None  # last guesser / shared / game image
    if game_ui and call is None:  # --call: the word is in the host window's strip (no word window)
        show_word(True)
    if game_ui:
        print("ui: game" + (f" | first to {args.first_to}" if args.first_to else " | endless match")
              + f" | intro {args.intro_seconds:g} s | sound {'on' if player else 'off'}"
              + (" | debug dashboard" if debug_on else " | d = debug dashboard") + " | n starts the match")
    try:
        with HandTracker(num_hands=1, min_det=args.min_det, min_presence=args.min_presence,
                         min_track=args.min_track) as tracker:
            while True:
                t_frame = time.perf_counter()

                # sync: the read itself; threaded: waiting for a frame we haven't processed yet.
                ok, frame, cinfo = cam.read()
                t_got = time.perf_counter()  # frame in hand: everything after this is work, not waiting
                if not ok:
                    if call is not None and call.role == GUESS:
                        print(f"call: screen capture failed ({screen.error or 'no new frame'}); back to role draw")
                        swap_roles(now_ms, w, h, force=True)
                        if call.auto and not call.paused:  # do not swap straight back into a failing grab
                            call.pause()
                            show_message("screen capture failed: back to role draw, auto-next paused (p resumes)",
                                         now_ms)
                        continue
                    if cam is webcam and (reopen_auto or reopen_events):
                        # No frame (the camera is held elsewhere, or a reopen failed): reopen when the
                        # backoff allows (auto), else keep the windows alive and listen for q / w.
                        if reopen_auto and watchdog.due(time.perf_counter(), stalled=True):
                            reopen_webcam("no_frame", now_ms, canvas)
                        else:
                            act = KEY_ACTIONS.get(cv2.waitKey(30) & 0xFF)
                            if act == "quit":
                                break
                            if act == "camera:reopen":
                                reopen_webcam("manual", now_ms, canvas)
                        continue
                    print("Camera read failed (no new frame).")
                    break
                if call is not None and not call.accept_frame(cinfo["t_arrival"]):
                    continue  # arrived before the last role swap: a stale frame of the other source
                if cinfo["t_arrival"] <= t_reopen:
                    continue  # a frame of the capture released by the last reopen
                if cam is webcam:  # the webcam only, never the role-guess screen region
                    watchdog.observe(cinfo["t_arrival"], 1 if last_seq is None else cinfo["seq"] - last_seq,
                                     black=is_black(frame))
                    last_seq = cinfo["seq"]
                    ev = reopen_events[-1] if reopen_events else None
                    if (ev is not None and ev["ok"] and ev["fps_after"] is None
                            and watchdog.window_full(cinfo["t_arrival"])):
                        ev["fps_after"] = round(watchdog.fps(cinfo["t_arrival"]), 2)
                        print(f"camera: usable fps after reopen #{ev['n']}: {ev['fps_after']:.1f} "
                              f"(before {ev['fps_before']})")
                skip_frame_samples, skip_samples = skip_samples, False
                if not skip_frame_samples:  # the first frame after a reopen waited for the open
                    timer.add("capture", cinfo["wait_ms"])
                    # How old the frame is when processing starts (threaded: it may have waited).
                    timer.add("frame_age", cinfo["age_ms"])
                if call is None or call.role == DRAW or args.remote_mirror == "on":
                    frame = cv2.flip(frame, 1)  # mirror: moving right draws right
                h, w = frame.shape[:2]
                # Time of the frame, not of processing: MediaPipe tracking, the One Euro dt
                # and the saved stroke t values all describe when the hand was seen.
                now_ms = (cinfo["t_arrival"] - t_start) * 1000.0
                if call is not None:  # strictly increasing whole ms across source swaps (VIDEO mode)
                    now_ms = call.frame_time(now_ms)

                with timer.time("hand_tracking"):
                    hands = tracker.process(frame, now_ms)

                with timer.time("logic"):
                    debouncer.k = s["debounce"]
                    classifier.hysteresis, classifier.on, classifier.off = s["hysteresis"], s["on"], s["off"]
                    for f in (pen_filter, cursor_filter):
                        f.enabled = s["smooth"]
                        f.set_params(min_cutoff=s["min_cutoff"], beta=s["beta"])

                    lm = hands[0] if hands else None
                    world = tracker.last_world[0] if tracker.last_world else None
                    if lm is not None:
                        hand = "detected"
                        raw = classifier(lm, world)
                        last_raw, missed = raw, 0
                    elif missed is not None and missed < args.hold_frames:
                        # Short dropout (often motion blur): keep the last gesture, so the
                        # stroke pauses instead of breaking. The classifier keeps its
                        # hysteresis state; no landmarks -> no tip -> no stroke points.
                        hand = "held"
                        raw = last_raw
                        missed += 1
                    else:
                        hand = "none"
                        raw = classifier(None)
                        missed = None
                    state = debouncer.update(raw)
                    tip = (float(lm[INDEX_TIP, 0]), float(lm[INDEX_TIP, 1])) if lm is not None else None

                    # Pen logic. Debouncing delays both transitions by k-1 frames:
                    # - pen-down: backfill those frames so the start isn't cut off;
                    # - pen-up: hold them in `tail` and drop them, because the hand is
                    #   already changing pose (otherwise every stroke ends in a hook).
                    if raw == Gesture.DRAW and state != Gesture.DRAW and tip:
                        pending.append((*tip, now_ms))
                    elif raw != Gesture.DRAW:
                        pending.clear()

                    if state == Gesture.DRAW:
                        if tip is not None:  # brief tracking dropouts: just skip the point
                            if not drawing.is_drawing:
                                drawing.pen_down((BRUSH_COLORS[s["brush"]], s["thickness"]))
                                pen_filter.reset()
                                tail.clear()
                                for p in pending:
                                    add_point(*p)
                                pending.clear()
                            if raw == Gesture.DRAW:
                                for p in tail:  # it was only a glitch: keep those points
                                    add_point(*p)
                                tail.clear()
                                add_point(*tip, now_ms)
                            else:
                                tail.append((*tip, now_ms))
                    elif drawing.is_drawing:
                        tail.clear()
                        drawing.pen_up()

                    if tip is None and hand == "held":
                        cursor = last_cursor  # freeze the dot during a bridged dropout
                    elif tip is None:
                        cursor = None
                        cursor_filter.reset()
                    else:
                        cursor = cursor_filter(*tip, now_ms)
                        if drawing.is_drawing and drawing.display_strokes()[-1][0]:
                            xs, ys, _ = drawing.display_strokes()[-1]
                            cursor = (xs[-1], ys[-1])  # keep the dot on the end of the line

                    # Clear: palm must be held, so a passing open hand doesn't wipe the drawing.
                    if state == Gesture.PALM:
                        palm_since = palm_since or now_ms
                        if not cleared_this_hold and now_ms - palm_since > s["clear_hold_ms"]:
                            drawing.clear()
                            cleared_this_hold = True
                    else:
                        palm_since, cleared_this_hold = None, False

                    last_cursor = cursor

                    if gt is not None:
                        gesture_rows.append([f"{now_ms:.1f}", gt.value, raw.value, state.value, hand])
                        lm_log["t_ms"].append(now_ms)
                        lm_log["gt"].append(gt.value)
                        lm_log["image"].append(lm if lm is not None else nan21)
                        lm_log["world"].append(world if (lm is not None and world is not None) else nan21)
                        lm_log["detected"].append(lm is not None)
                        lm_log["score"].append(tracker.last_scores[0] if (lm is not None and tracker.last_scores)
                                               else np.nan)
                        lm_log["raw"].append(raw.value)
                        lm_log["hand"].append(hand)

                # Live guesses: outside the "logic" timer so preprocess / cnn are their own stages, and
                # only when the drawing changed since the last classification (Drawing.version).
                if cnn is not None:
                    if drawing.version != cls_version:
                        cls_version = drawing.version
                        n_pts = drawing.n_points()
                        guesses = cnn.classify(drawing.all_strokes()) if n_pts else []
                        n_classified += 1 if n_pts else 0
                        if game.state == PLAYING:
                            game.update(now_ms, guesses, n_pts)
                    game.tick(now_ms)
                    flush_rounds(w, h)
                if voice is not None:
                    handle_voice(now_ms)
                    flush_rounds(w, h)  # a correct spoken guess just ended the round
                if message is not None and now_ms > message_until:
                    message = None

                with timer.time("render"):
                    render_strokes(frame, drawing.display_strokes())
                    if cursor:
                        cv2.circle(frame, (int(cursor[0]), int(cursor[1])), 8, STATE_COLORS[state], -1)
                    palm_frac = None
                    if palm_since and not cleared_this_hold:
                        palm_frac = min(1.0, (now_ms - palm_since) / s["clear_hold_ms"])
                    canvas = None
                    if game_ui:  # --ui game: game window(s) + private word card (+ debug dashboard)
                        gframe, canvas = render_game_ui(frame, (w, h), lambda: dict(
                            state=state, raw=raw, ext=classifier.last_ext, palm_frac=palm_frac, gt=gt,
                            saved=saved, strokes=len(drawing.display_strokes()), fps=fps_loop,
                            cam_fps=cam_fps, latency={st: timer.recent(st) for st in timer.samples},
                            guesses=guesses, round=game.info(now_ms) if game else None, message=message,
                            voice=voice_ui, countdown=call.countdown(now_ms) if call is not None else None,
                            difficulty=game.difficulty if game else None,
                        ), now_ms)
                    elif dashboard_visible(call):  # call mode role guess: no dashboard at all (target, AI)
                        canvas = dash.render(frame, dict(
                            state=state, raw=raw, ext=classifier.last_ext, palm_frac=palm_frac, gt=gt,
                            saved=saved, strokes=len(drawing.display_strokes()), fps=fps_loop,
                            cam_fps=cam_fps, latency={st: timer.recent(st) for st in timer.samples},
                            guesses=guesses, round=game.info(now_ms) if game else None, message=message,
                            voice=voice_ui, countdown=call.countdown(now_ms) if call is not None else None,
                            difficulty=game.difficulty if game else None,
                        ))
                        cv2.imshow(WINDOW, canvas)
                    if not game_ui:
                        gframe = None
                    if shared and not game_ui:  # nested in "render" (render = both windows + waitKey)
                        with timer.time("render_guesser"):
                            if (guesser_open and not guesser_forced
                                    and time.perf_counter() - t_guesser_rect > GUESSER_RECT_EVERY_S):
                                t_guesser_rect = time.perf_counter()  # follow user resizes of the window
                                guesser_size = window_client_size(gwin) or guesser_size
                            # Guesser-safe inputs ONLY (shared_view_args): strokes, public_round_info
                            # (no target / AI guesses while playing), whitelisted voice fields and the
                            # call scoreboard. Never game.info(), game.target, guesses or cnn
                            # probabilities. `frame` (guesser camera) only carries the strokes + cursor
                            # drawn above: guesses / target live in the dashboard panels, never on
                            # `frame`. Keep it that way.
                            # gframe is GuesserView's reused buffer: valid until the next render call.
                            gframe = guesser_view.render(
                                **shared_view_args(game, drawing, voice_ui, now_ms, call, turns),
                                size=guesser_size, frame_size=(w, h),
                                camera=frame if guesser_camera else None)
                            if guesser_open and guesser_view.version != guesser_shown:
                                cv2.imshow(gwin, gframe)
                                guesser_shown = guesser_view.version
                    key = cv2.waitKey(1) & 0xFF  # once per loop: services both windows

                if recorder is not None:  # own stage; inside "busy" by definition (t_end - t_got)
                    with timer.time("record"):
                        if game_ui:  # the game window (call: what the call sees), fixed 1280x720
                            recorder.add(fit_frame(gframe, RECORD_GUESSER_W, RECORD_HEIGHT))
                        elif args.call:  # what the call sees, fixed size whatever the window / role
                            recorder.add(letterbox(gframe, RECORD_GUESSER_W, RECORD_HEIGHT))
                        else:
                            recorder.add(canvas if gframe is None else side_by_side(canvas, gframe))

                t_end = time.perf_counter()
                if not skip_frame_samples:
                    timer.add("frame_total", (t_end - t_frame) * 1000.0)
                    # busy = time from "frame in hand" (just after cam.read() returns) to the end of the
                    # iteration, i.e. frame_total minus the camera wait, measured directly with two
                    # timestamps (exact; includes untimed bookkeeping and cv2.waitKey).
                    timer.add("busy", (t_end - t_got) * 1000.0)
                # With threaded capture, 1/frame_ms is not the FPS (capture overlaps
                # processing), so count frames over wall-clock time instead.
                t_ends.append(t_end)
                if len(t_ends) > 1:
                    fps_loop = (len(t_ends) - 1) / (t_ends[-1] - t_ends[0])
                if t_end - t_cam_fps > 0.5:  # median over up to 10k intervals: not every frame
                    cam_fps, t_cam_fps = cam.stats()["camera_fps"], t_end
                n_frames += 1
                if n_frames == WARMUP_FRAMES:
                    webcam.reset_stats()  # the capture summary is the webcam's
                    if screen is not None:
                        screen.reset_stats()
                    t_warm, n_warm = time.perf_counter(), n_frames

                actions = dash.pop_actions()
                if not dash.handle_key(key) and key in KEY_ACTIONS:
                    actions.append(KEY_ACTIONS[key])
                # closed with the X button (call mode role guess: the dashboard is closed on purpose)
                if not game_ui:
                    if dashboard_visible(call) and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        actions.append("quit")
                else:
                    if main_open and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        actions.append("quit")  # local / two-screen: the game window is the app
                    if dash_visible() and cv2.getWindowProperty(dash.window, cv2.WND_PROP_VISIBLE) < 1:
                        debug_on = False  # the debug dashboard closed by hand: just stop showing it
                        dash.close_window()
                    if word_open and cv2.getWindowProperty(WORD_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        show_word(False)
                        print("word window closed")
                if args.max_seconds and time.perf_counter() - t_start >= args.max_seconds:
                    actions.append("quit")
                if (guesser_open and call_views is not None
                        and cv2.getWindowProperty(HOST_WINDOW, cv2.WND_PROP_VISIBLE) < 1):
                    guesser_open = False  # --call --ui game: either window closed -> quit (no imshow re-creates it)
                    print("call: your view window closed -> quit")
                    actions.append("quit")
                if guesser_open and cv2.getWindowProperty(gwin, cv2.WND_PROP_VISIBLE) < 1:
                    guesser_open = False  # closed alone: stop showing it (imshow would re-create it)
                    if args.call:  # the shared window IS the game in a call (and role guess has no other)
                        print("call: shared window closed -> quit")
                        actions.append("quit")
                    else:
                        print("two-screen: Guesser window closed; the game goes on (still rendered for --record)")
                if "quit" in actions:
                    break
                for action in actions:
                    if action == "clear":
                        drawing.clear()
                    elif action == "undo":
                        drawing.undo()
                    elif action == "thinner":
                        dash.nudge("thickness", -1)
                    elif action == "thicker":
                        dash.nudge("thickness", +1)
                    elif action == "colour":
                        s["brush"] = (s["brush"] + 1) % len(BRUSH_COLORS)
                    elif action == "save":
                        save(w, h, now_ms)
                    elif action == "camera:reopen":
                        if cam is webcam:
                            reopen_webcam("manual", now_ms, canvas)
                        else:
                            show_message("role guess: the webcam is not in use (w works in role draw)", now_ms)
                    elif action == "call:swap":
                        if call is None:
                            show_message("r swaps roles in --call mode only", now_ms)
                        else:
                            swap_roles(now_ms, w, h)  # during the countdown: replaces the automatic swap
                    elif action == "ui:debug":
                        if not game_ui:
                            pass  # --ui classic: the dashboard is the main window already
                        elif not dashboard_visible(call):
                            show_message("role guess: no debug dashboard (it shows the word and the AI)", now_ms)
                        else:
                            debug_on = not debug_on
                            dash.open_window() if debug_on else dash.close_window()
                    elif action == "ai:level":
                        nxt, msg = switch_level_action(lv, game)
                        if nxt is not None:
                            cnn = lv.classifier  # the ONE classifier reference the loop uses
                            cls_version = None   # re-classify the current drawing with the new model
                            # Latency stages keep their names (preprocess / cnn); the sample counts at the
                            # change split the latency CSV per model offline (frame column = sample index).
                            level_changes.append(dict(
                                t_s=round(now_ms / 1000.0, 1), level=nxt, model=lv.model,
                                threshold=game.threshold, lock_frames=game.lock_frames,
                                preprocess_samples=len(timer.samples.get("preprocess", [])),
                                cnn_samples=len(timer.samples.get("cnn", []))))
                            print(msg)
                        show_message(msg, now_ms)
                    elif action == "call:keys" and call is None and game_ui:
                        show_keys = not show_keys  # local / two-screen game window key bar
                    elif action in ("call:pause", "call:keys") and call is None:
                        show_message("p / h work in --call mode only", now_ms)
                    elif action == "call:pause":
                        if not call.auto:
                            show_message("auto-next is off (--auto-next 0): n starts a round, r swaps", now_ms)
                        elif call.toggle_pause(now_ms, game):
                            show_message("auto-next paused: n / r by hand, p resumes", now_ms)
                        else:
                            show_message("auto-next resumed" + (f": next round in {args.auto_next:g} s"
                                                                if call.counting_down else ""), now_ms)
                    elif action == "call:keys":
                        call.toggle_keys()
                    elif action.startswith("round:") and game is None:
                        show_message("rounds need the classifier (started with --no-classifier)", now_ms)
                    elif action == "round:new" and flow is not None:
                        # --ui game: intro first (the round starts at its end); countdown / match end with
                        # a pending call swap: swap first (the auto path), then the intro
                        if flow.n_starts_auto():
                            auto_next(now_ms, w, h, early=True)
                        else:
                            request_next(now_ms, w, h)
                    elif action == "round:new":
                        if call is not None and call.counting_down:  # skip the countdown: swap + start now
                            auto_next(now_ms, w, h, early=True)
                        else:
                            start_round(now_ms, w, h)
                    elif action == "round:friend":
                        t_round = now_ms - game.t_start
                        if game.friend_guessed(now_ms) and game_ui:  # the human panel turns green
                            who = (match.guesser_name if match is not None else None) or "guesser"
                            human_log.append(human_entry(f"{who} got it", t_round, True))
                    elif action == "round:skip":
                        if flow is not None and flow.cancel(now_ms):  # x during the intro: no round
                            show_message("intro cancelled (n = next round)", now_ms)
                        else:
                            game.skip(now_ms)
                    elif action == "gt:off":
                        gt = None
                    elif action.startswith("gt:"):
                        gt = Gesture(action[3:])
                if game is not None:
                    flush_rounds(w, h)  # save before the next frame can change the drawing
                if flow is not None:  # --ui game round flow (after the key dispatch and the flush)
                    due = flow.auto_due(now_ms)
                    if due == "auto":  # countdown over: swap, then the intro
                        auto_next(now_ms, w, h)
                    elif due == "match_end" or flow.match_end_due(now_ms):  # decided: result splash, then
                        # the match-end screen by itself (no swap, no round); n starts the next match
                        print(f"Match {match.match_no} over: Humans {match.score_humans} : {match.score_ai} AI "
                              "(n = new match)")
                    if flow.intro_due(now_ms):  # game.start and match.round_started with the same now
                        start_round(now_ms, w, h, auto=flow.pending_auto, rotate=False)
                        flow.started(now_ms)
                    if player is not None:
                        play_sounds(player, cues.update(now_ms, match.public(now_ms), game.public_round_info(now_ms),
                                                        sum(1 for e in human_log if not e["correct"])),
                                    voice, sound_counts)
                elif call is not None and call.due(now_ms, game):  # --auto-next: countdown over
                    auto_next(now_ms, w, h)
                # Auto reopen: after this iteration's samples, so the open time is in no stage.
                if reopen_auto and cam is webcam and watchdog.due(time.perf_counter()):
                    reopen_webcam("auto", now_ms, canvas)
    finally:
        if recorder is not None:
            dur, nw, nd = recorder.close()
            print(f"record: {recorder.path} | {dur:.1f} s | {nw} frames written, {nd} dropped"
                  + (f" | write error: {recorder.error}" if recorder.error else ""))

    t_stop = time.perf_counter()
    if player is not None:
        player.close()
    close_tile_screen()
    duck_stats = (dict(duck_count=voice.duck_count, ducked_ms=round(voice.ducked_ms, 1))
                  if voice is not None else dict(duck_count=0, ducked_ms=0.0))
    if voice is not None:
        voice.stop()
    # Capture summary = the webcam (in call mode it also idled during role guess; the screen grab of a
    # role-guess stint is timed as stage "capture" like the webcam).
    cstats = webcam.stats()
    sstats = None
    if screen is not None:
        sstats = screen.stats()
        screen.release()
    webcam.release()
    cv2.destroyAllWindows()

    live_dir = args.results / RESULTS_LIVE.name          # results/live
    gest_dir = args.results / RESULTS_GESTURES.name      # results/gestures
    live_dir.mkdir(parents=True, exist_ok=True)
    # Tag with the settings at quit time (they can be changed live) plus the capture
    # config, so before/after runs don't overwrite each other.
    tag = (f"debounce{args.debounce}" + ("_hyst" if classifier.hysteresis else "")
           + f"_{fourcc or 'default'}" + (f"_fps{fps_req:g}" if fps_req else "")
           + f"_{args.capture}"
           + (f"_det{args.min_det:g}" if args.min_det != 0.5 else "")
           + (f"_pres{args.min_presence:g}" if args.min_presence != 0.5 else "")
           + (f"_track{args.min_track:g}" if args.min_track != 0.5 else "")
           + (f"_{args.finger_method}" if args.finger_method != "distance" else "")
           + (f"_hold{args.hold_frames}" if args.hold_frames > 0 else "")
           + (("_cls" + (f"_threads{args.threads}" if args.threads else "")
               # the STARTING model (level changes are in the capture JSON ai_level block)
               + f"_{args.model.stem}_{args.backend}" + ("_refprep" if args.reference_preprocess else "")
               # AI word rule: _t<100 x the STARTING level's effective threshold> (_t95 on every level
               # unless --threshold; old 0.5 runs have no _t tag), _lfN if not 3
               + f"_t{round(args.threshold * 100):d}"
               + (f"_lf{args.lock_frames}" if args.lock_frames != 3 else "")
               # starting AI level (_dnormal); --ai-delay > 0 adds _delayXs (levels have no delay)
               + f"_d{args.difficulty}"
               + (f"_delay{args.ai_delay:g}s" if args.ai_delay * 1000.0
                  != levels.settings(args.difficulty)["say_delay_ms"] else ""))
              if cnn else "_nocls")
           + (f"_voice_{args.whisper_size}" + (f"_stt{args.stt_threads}" if args.stt_threads != 2 else "")
              if voice is not None else "")
           + ("_twoscreen" if args.two_screen else "")
           + ("_call" if args.call else "")
           + ("_game" if game_ui else "")).lower() + f"_{run_stamp}"  # --ui classic: no ui part (as before)
    # Never overwrite: if any file of this run's tag exists, suffix _2, _3, ... (same tag everywhere).
    _pats = [(live_dir, "latency_{}.csv"), (live_dir, "capture_{}.json"), (live_dir, "rounds_{}.csv"),
             (live_dir, "voice_rounds_{}.csv"), (gest_dir, "log_{}.csv"), (gest_dir, "landmarks_{}.npz")]
    base_tag, n_dup = tag, 1
    while any((d / p.format(tag)).exists() for d, p in _pats):
        n_dup += 1
        tag = f"{base_tag}_{n_dup}"
    timer.save_csv(live_dir / f"latency_{tag}.csv")
    print("\n" + timer.to_markdown())
    _sm = timer.summary()
    _part = lambda st: (f"{st} {_sm[st]['median']:.1f}/{_sm[st]['p95']:.1f}" if st in _sm else f"{st} n/a")
    _fps = f"{(n_frames - n_warm) / (t_stop - t_warm):.1f}" if t_warm and t_stop > t_warm else "n/a"
    print("Summary (median/p95 ms): " + " | ".join(_part(st) for st in
          ("hand_tracking", "preprocess", "cnn", "busy")) + f" | loop FPS {_fps}")
    if cnn is not None:
        print(f"\nClassifications: {n_classified} over {n_frames} frames (only when the drawing changed)")
    if game is not None and game.rounds:
        rpath = live_dir / f"rounds_{tag}.csv"
        extra = CALL_EXTRA_COLS if call is not None else []
        with open(rpath, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(ROUND_CSV_COLS + extra + LEVEL_CSV_COLS)
            for r in game.rounds:
                wr.writerow([_csv_cell(r, c) for c in ROUND_CSV_COLS + extra + LEVEL_CSV_COLS])
        outc = [r["outcome"] for r in game.rounds]
        locks = [r["t_lock_ms"] for r in game.rounds if r["t_lock_ms"] is not None]
        med_lock = f"{np.median(locks) / 1000:.1f} s" if locks else "n/a"
        print(f"Humans {game.score_friend} : {game.score_ai} AI")
        by_level = {}
        for r in game.rounds:
            d = by_level.setdefault(r.get("difficulty") or "-", [0, 0])
            d[0] += r["outcome"] == "ai"
            d[1] += r["outcome"] == "friend"
        print("By AI level (AI wins / human wins): "
              + ", ".join(f"{k} {a}/{h}" for k, (a, h) in by_level.items()))
        print(f"Rounds: {len(outc)} | AI wins {outc.count('ai')} | human wins {outc.count('friend')} "
              + (f"| time up {outc.count('time_up')} " if game.timed or outc.count("time_up") else "")
              + f"| skipped {outc.count('skipped')} | median t_lock {med_lock}")
        if turns is not None:
            drew = {p: sum(1 for r in game.rounds if r.get("drawer") == p) for p in turns.players}
            print("Rounds drawn: " + ", ".join(f"{p} {n}" for p, n in drew.items()))
        print(f"Round log: {rpath}  ({rounds_saved} round drawings saved to {args.rounds_out})")
        if voice is not None:
            vpath = live_dir / f"voice_rounds_{tag}.csv"
            write_voice_rounds(vpath, game.rounds, VOICE_CSV_COLS + extra + LEVEL_CSV_COLS)
            fv = sum(1 for r in game.rounds if r.get("friend_via") == "voice")
            print(f"Voice round log: {vpath}  (friend wins by voice: {fv}; mic overflows "
                  f"{voice.n_overflows}, dropped utterances {voice.n_dropped_utts})")
        if call is not None:
            sb = call.scores
            print(f"Call scoreboard: you ({args.my_name}) {sb['you']} | {call.partner_name} {sb['partner']} "
                  f"| AI {sb['ai']} | role swaps {call.n_swaps} (auto {call.n_auto_swaps}) | auto rounds "
                  f"{call.n_auto_rounds} | pauses {call.n_pauses} | auto fallbacks {call.n_auto_fallbacks}")

    # Capture summary (steady state: counters were reset after the warm-up frames).
    loop_fps = (n_frames - n_warm) / (t_stop - t_warm) if t_warm and t_stop > t_warm else None
    if old_webcam_stats:  # counters summed over every webcam reader of the run (one per reopen)
        cstats = dict(cstats, **{k: sum(st[k] for st in old_webcam_stats + [cstats])
                                 for k in ("delivered", "consumed", "dropped", "duplicates")})
    consumed_plus_dropped = cstats["consumed"] + cstats["dropped"]
    summary = dict(
        tag=tag, capture=args.capture,
        requested=dict(fourcc=fourcc, fps=fps_req, manual_exposure=args.manual_exposure),
        reported=reported, warmup_frames=WARMUP_FRAMES,
        loop_fps=loop_fps, camera_fps=cstats["camera_fps"],
        delivered=cstats["delivered"], consumed=cstats["consumed"], dropped=cstats["dropped"],
        dropped_pct=100.0 * cstats["dropped"] / consumed_plus_dropped if consumed_plus_dropped else 0.0,
        duplicates=cstats["duplicates"],
        # camera_fps above = the LAST webcam reader (since the last reopen); counts = all readers.
        camera_reopen=dict(mode=args.camera_reopen, min_fps=REOPEN_MIN_FPS, window_s=REOPEN_WINDOW_S,
                           backoff_s=REOPEN_BACKOFF_S, max_backoff_s=REOPEN_MAX_BACKOFF_S,
                           count=len(reopen_events), events=reopen_events),
    )
    if args.call:
        summary["call"] = dict(final_role=call.role, role_swaps=call.n_swaps, scores=dict(call.scores),
                               region=list(region) if region else None, remote_mirror=args.remote_mirror,
                               screen_last_stint=sstats, **call.stats())
    summary["ui"] = args.ui
    if game is not None:  # AI level at the start (model + effective say rule), models per level, every `l` change
        summary["ai_level"] = dict(start=args.difficulty, start_model=args.model.stem,
                                   model_override=args.model_override,
                                   models=level_info["models"], paths=level_info["paths"],
                                   backends=level_info["backends"], unavailable=level_info["unavailable"],
                                   threshold=args.threshold, lock_frames=args.lock_frames,
                                   say_delay_ms=args.ai_delay * 1000.0, overrides=args.level_overrides,
                                   at_end=game.difficulty, model_at_end=game.model,
                                   say_delay_ms_at_end=game.say_delay_ms, threshold_at_end=game.threshold,
                                   lock_frames_at_end=game.lock_frames,
                                   # latency stages keep their names across models: *_samples = sample
                                   # counts of preprocess / cnn at each change (split the latency CSV there)
                                   changes=level_changes)
    if game_ui:
        summary["game_ui"] = dict(
            first_to=args.first_to, intro_seconds=args.intro_seconds, sound=args.sound,
            sound_available=player is not None, sounds=dict(sound_counts),
            wrong_suppressed=cues.suppressed if cues is not None else 0, **duck_stats,
            debug_at_end=debug_on, guesser_tile_refreshes=tile.n_refresh,
            matches=match.all_summaries() if match is not None else [])
        if match is not None:
            ms = match.all_summaries()
            print(f"Matches: {len(ms)} | " + ", ".join(
                f"#{m['match_no']} {m['score_humans']}:{m['score_ai']}"
                + (f" {m['winner']} win" if m["winner"] else "") for m in ms) if ms else "Matches: none played")
            print("Sounds: " + (", ".join(f"{k} {v}" for k, v in sorted(sound_counts.items())) or "none")
                  + f" | ducked {duck_stats['duck_count']}x, {duck_stats['ducked_ms']:.0f} ms of audio")
    fmt = lambda v: "n/a" if v is None else f"{v:.1f}"
    print(f"\nCapture: {args.capture} | fourcc {fourcc or 'default'} -> {reported['fourcc']} "
          f"| fps {fps_req or 'default'} -> {reported['fps']:g}"
          f"\n  loop fps {fmt(loop_fps)} | camera delivery fps {fmt(cstats['camera_fps'])}"
          f"\n  delivered {summary['delivered']} | consumed {summary['consumed']} "
          f"| dropped {summary['dropped']} ({summary['dropped_pct']:.1f}%) "
          f"| duplicates {summary['duplicates']}"
          + ("\n  camera reopens " + ", ".join(
              f"#{e['n']} {e['reason']}@{e['t_s']:.0f}s {e['fps_before']}->{e['fps_after']} fps"
              for e in reopen_events) if reopen_events else ""))
    cap_path = live_dir / f"capture_{tag}.json"
    cap_path.write_text(json.dumps(summary, indent=2))
    print(f"Capture summary: {cap_path}")
    if gesture_rows:
        gest_dir.mkdir(parents=True, exist_ok=True)
        path = gest_dir / f"log_{tag}.csv"
        with open(path, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["t_ms", "gt", "raw", "debounced", "hand"])
            wr.writerows(gesture_rows)
        print(f"\nGesture log: {path}  ->  python scripts/eval/analyze_gestures.py {path}")
    if lm_log["t_ms"]:
        gest_dir.mkdir(parents=True, exist_ok=True)
        lm_path = gest_dir / f"landmarks_{tag}.npz"
        np.savez_compressed(
            lm_path,
            t_ms=np.asarray(lm_log["t_ms"], dtype=np.float64),
            gt=np.asarray(lm_log["gt"], dtype="U8"),
            image=np.stack(lm_log["image"]).astype(np.float32),   # (N, 21, 3) pixel x, y + relative z
            world=np.stack(lm_log["world"]).astype(np.float32),   # (N, 21, 3) metres
            detected=np.asarray(lm_log["detected"], dtype=bool),
            score=np.asarray(lm_log["score"], dtype=np.float32),  # handedness score (NaN = no hand)
            raw_live=np.asarray(lm_log["raw"], dtype="U8"),       # live raw gesture (incl. held frames)
            hand_live=np.asarray(lm_log["hand"], dtype="U8"),     # detected / held / none
            frame_size=np.asarray([w, h], dtype=np.int32),
            meta=np.asarray(json.dumps(dict(
                tag=tag, finger_method=classifier.method, hysteresis=classifier.hysteresis,
                on=classifier.on, off=classifier.off, angle_on=classifier.angle_on,
                angle_off=classifier.angle_off, debounce=debouncer.k, hold_frames=args.hold_frames,
                min_det=args.min_det, min_presence=args.min_presence, min_track=args.min_track))),
        )
        print(f"Landmarks:   {lm_path}  ->  python scripts/eval/eval_gestures_offline.py {lm_path}")


if __name__ == "__main__":
    main()
