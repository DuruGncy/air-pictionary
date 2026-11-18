"""Dashboard around the camera: status on the left, live settings on the right,
latency and keys at the bottom. Plain OpenCV drawing plus a mouse callback.

The camera frame is pasted in the middle as-is (the caller only draws strokes and
the cursor on it), so landmark pixel coordinates never mix with UI coordinates.

The loop reads settings from `Dashboard.values` every frame, and button clicks
come back as action names from `pop_actions()` (same names as the keyboard keys).
"""
import cv2
import numpy as np

from airdraw.tracking.gestures import Gesture

FONT = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA
# BGR
BG = (30, 27, 25)
PANEL = (46, 42, 39)
RAISED = (64, 59, 55)
LINE = (84, 78, 73)
TEXT = (238, 238, 238)
MUTED = (150, 145, 140)
ACCENT = (255, 175, 70)
GOOD, WARN, BAD = (110, 200, 90), (60, 170, 255), (80, 80, 235)
STATE_COLORS = {
    Gesture.DRAW: (0, 0, 255),
    Gesture.HOVER: (0, 200, 0),
    Gesture.PALM: (255, 128, 0),
    Gesture.OTHER: (160, 160, 160),
    Gesture.NONE: (160, 160, 160),
}

LEFT_W, RIGHT_W, HEADER_H, FOOTER_H, PAD = 270, 300, 40, 64, 12
MIN_BODY_H = 580
VOICE_H = 84  # extra body height for the FRIEND (voice) block, only when voice is on
DEFAULT_HINT = "Hover a setting to see what it does. Changes apply instantly, no restart needed."
LATENCY_STAGES = [("capture", "capture"), ("frame_age", "age"), ("hand_tracking", "track"),
                  ("preprocess", "prep"), ("cnn", "cnn"), ("stt", "stt"),
                  ("logic", "logic"), ("render", "render"), ("frame_total", "frame")]
KEYS_HELP = ("s save  u undo  c clear  [ ] size  b colour  1-4 GT  0 GT off  "
             "n round  y friend  x skip  q quit")
GUESS_BAR, TARGET_COL, LOCK_COL = (200, 160, 110), (110, 200, 90), (80, 80, 235)
RESULT_TEXT = {"ai": "AI got it: {t}", "friend": "Humans got it: {t}",
               "time_up": "Time's up! It was {t}", "skipped": "Skipped"}
RESULT_COL = {"ai": (60, 60, 200), "friend": (60, 150, 60), "time_up": (40, 120, 220), "skipped": (110, 100, 95)}
PIPELINE = ("Each frame: camera -> MediaPipe hand landmarks -> which fingers are extended -> "
            "gesture -> debounce -> pen up/down. Saved strokes are the raw fingertip points; "
            "smoothing only changes what you see.")
LEGEND = [
    (Gesture.DRAW, "index only", "draw"),
    (Gesture.HOVER, "index + middle", "move, pen up"),
    (Gesture.PALM, "open palm, hold", "clear"),
    (Gesture.OTHER, "anything else", "ignored"),
]


def text(img, s, org, scale=0.45, color=TEXT, thick=1):
    cv2.putText(img, s, (int(org[0]), int(org[1])), FONT, scale, color, thick, AA)


def text_w(s, scale=0.45, thick=1) -> int:
    return cv2.getTextSize(s, FONT, scale, thick)[0][0]


def wrap(s: str, width: int, scale=0.45) -> list[str]:
    lines, cur = [], ""
    for word in s.split():
        trial = f"{cur} {word}".strip()
        if cur and text_w(trial, scale) > width:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    return lines + [cur] if cur else lines


def inside(rect, x, y) -> bool:
    rx, ry, rw, rh = rect
    return rx <= x < rx + rw and ry <= y < ry + rh


def box(img, rect, color, border=None):
    x, y, w, h = rect
    cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), color, -1)
    if border is not None:
        cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), border, 1)


class Widget:
    H = 0

    def __init__(self, key: str, label: str, help: str = ""):
        self.key, self.label, self.help = key, label, help
        self.rect = (0, 0, 0, 0)


class Slider(Widget):
    H = 34

    def __init__(self, key, label, lo, hi, step, fmt="{}", help=""):
        super().__init__(key, label, help)
        self.lo, self.hi, self.step, self.fmt = lo, hi, step, fmt

    def _track(self):
        x, y, w, _ = self.rect
        return x + 8, y + 25, w - 16

    def value_at(self, mx):
        tx, _, tw = self._track()
        t = min(max((mx - tx) / tw, 0.0), 1.0)
        v = self.lo + round(t * (self.hi - self.lo) / self.step) * self.step
        return int(v) if isinstance(self.step, int) else round(v, 4)

    def clamp(self, v):
        return min(max(v, self.lo), self.hi)

    def draw(self, img, v, hot):
        x, y, w, _ = self.rect
        text(img, self.label, (x, y + 13), color=TEXT if hot else MUTED)
        s = self.fmt.format(v)
        text(img, s, (x + w - text_w(s), y + 13), color=ACCENT)
        tx, ty, tw = self._track()
        kx = int(tx + (v - self.lo) / (self.hi - self.lo) * tw)
        cv2.line(img, (tx, ty), (tx + tw, ty), LINE, 4, AA)
        cv2.line(img, (tx, ty), (kx, ty), ACCENT, 4, AA)
        cv2.circle(img, (kx, ty), 8 if hot else 6, TEXT, -1, AA)


class Toggle(Widget):
    H = 28

    def draw(self, img, v, hot):
        x, y, _, _ = self.rect
        b = (x, y + 5, 18, 18)
        box(img, b, ACCENT if v else RAISED, TEXT if hot else LINE)
        if v:
            cv2.polylines(img, [np.array([[x + 4, y + 14], [x + 8, y + 18], [x + 14, y + 9]])],
                          False, BG, 2, AA)
        text(img, self.label, (x + 28, y + 19), color=TEXT if hot else MUTED)


class Button(Widget):
    H = 30

    def draw(self, img, active=False, enabled=True, hot=False):
        x, y, w, h = self.rect
        fill = ACCENT if active else (RAISED if not hot or not enabled else LINE)
        box(img, self.rect, fill, TEXT if hot and enabled else LINE)
        color = BG if active else (TEXT if enabled else MUTED)
        tw = text_w(self.label)
        text(img, self.label, (x + (w - tw) // 2, y + h // 2 + 5), color=color)


class Swatches(Widget):
    H = 34
    R = 11

    def __init__(self, key, label, colors, help=""):
        super().__init__(key, label, help)
        self.colors = colors

    def _centers(self):
        x, y, _, _ = self.rect
        return [(x + 70 + i * 32, y + 17) for i in range(len(self.colors))]

    def index_at(self, mx, my):
        for i, (cx, cy) in enumerate(self._centers()):
            if (mx - cx) ** 2 + (my - cy) ** 2 <= (self.R + 3) ** 2:
                return i
        return None

    def draw(self, img, v, hot):
        x, y, _, _ = self.rect
        text(img, self.label, (x, y + 22), color=TEXT if hot else MUTED)
        for i, (c, center) in enumerate(zip(self.colors, self._centers())):
            if i == v:
                cv2.circle(img, center, self.R + 4, TEXT, 2, AA)
            cv2.circle(img, center, self.R, c, -1, AA)


class TextField(Widget):
    H = 30


class Dashboard:
    def __init__(self, window: str, values: dict, brush_colors, label: str | None = None,
                 voice: bool = False, ai_hidden: bool = False, show: bool = True):
        self.window = window  # show=False: no window until open_window() (call mode, role B start)
        # Two-screen mode: hide the AI's top-3 while a round is PLAYING (until it locks / RESULT).
        self.ai_hidden = ai_hidden
        self.voice = voice  # reserve room for the FRIEND (voice) block in the left panel
        self.values = dict(values)
        self.label = label or ""
        self.editing = False
        self.mouse = (-1, -1)
        self._drag = None
        self._actions = []
        self._cam = None
        self._headers = []  # (text, x, y) section titles in the right panel

        self.settings = [
            ("GESTURES", [
                Slider("debounce", "Debounce (frames)", 1, 10, 1, "{}",
                       "A new gesture must be seen this many frames in a row before the state switches. "
                       "Fewer flickers, but (k-1) frames of extra latency. 1 = off."),
                Toggle("hysteresis", "Finger hysteresis",
                       "Two thresholds per finger instead of one: an extended finger stays extended until "
                       "it clearly curls. Stops flicker at the edge (= broken strokes)."),
                Slider("on", "Extend ratio (on)", 1.00, 1.50, 0.01, "{:.2f}",
                       "A curled finger counts as extended when tip-to-wrist > ratio x PIP-to-wrist. "
                       "Higher = finger must be straighter."),
                Slider("off", "Curl ratio (off)", 0.80, 1.20, 0.01, "{:.2f}",
                       "With hysteresis, an extended finger counts as curled when the ratio drops below "
                       "this. Keep it below the extend ratio."),
                Slider("clear_hold_ms", "Palm hold to clear", 200, 3000, 100, "{} ms",
                       "How long the open palm must be held before the canvas is wiped, so a passing "
                       "hand doesn't erase the drawing."),
            ]),
            ("SMOOTHING  (One Euro filter)", [
                Toggle("smooth", "Smooth the line",
                       "Display only: saved strokes are always raw. Off shows the raw, jittery fingertip."),
                Slider("min_cutoff", "min_cutoff", 0.1, 5.0, 0.1, "{:.1f}",
                       "Cutoff frequency when the hand is slow. Lower = smoother when slow, but more lag."),
                Slider("beta", "beta", 0.0, 0.3, 0.005, "{:.3f}",
                       "How fast the cutoff rises with speed. Higher = less lag on fast moves, more jitter."),
            ]),
            ("BRUSH", [
                Swatches("brush", "Colour", brush_colors, "Brush colour (display only). Key: b"),
                Slider("thickness", "Thickness", 1, 20, 1, "{} px", "Brush thickness (display only). Keys: [ ]"),
            ]),
        ]
        self.undo_btn = Button("undo", "Undo", "Remove the last stroke. Key: u")
        self.clear_btn = Button("clear", "Clear", "Wipe the canvas. Key: c (or hold an open palm)")
        self.gt_btns = [Button(f"gt:{g.value}", g.value, f"Ground truth: you are holding '{g.value}' now. "
                               f"Logged per frame to results/gestures/ for scripts/eval/analyze_gestures.py. Key: {i + 1}")
                        for i, g in enumerate([Gesture.DRAW, Gesture.HOVER, Gesture.PALM, Gesture.NONE])]
        self.gt_btns.append(Button("gt:off", "off", "Stop ground-truth labelling. Key: 0"))
        self.label_field = TextField("label", "Label",
                                     "Category saved drawings go to (data/air/<label>.ndjson). Click, type, Enter.")
        self.save_btn = Button("save", "Save drawing", "Append the raw strokes to data/air/<label>.ndjson. Key: s")

        if show:
            self.open_window()

    def open_window(self):
        """(Re)create the window and its mouse callback (call mode: after close_window())."""
        cv2.namedWindow(self.window, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.window, self._on_mouse)

    def close_window(self):
        """Destroy the window (call mode role B: the user must not see the drawer's dashboard)."""
        try:
            cv2.destroyWindow(self.window)
        except cv2.error:
            pass
        self.mouse, self._drag, self.editing = (-1, -1), None, False

    # ---- layout -------------------------------------------------------------

    def _widgets(self):
        for _, ws in self.settings:
            yield from ws
        yield from (self.undo_btn, self.clear_btn, *self.gt_btns, self.label_field, self.save_btn)

    def _layout(self, cam_w, cam_h):
        self._cam = (cam_w, cam_h)
        self.cam_xy = (LEFT_W, HEADER_H + PAD)
        self.W = LEFT_W + cam_w + RIGHT_W
        self.body_h = max(cam_h + 2 * PAD + 60, MIN_BODY_H) + (VOICE_H if self.voice else 0)
        self.H = HEADER_H + self.body_h + FOOTER_H
        # Static background built once and copied each frame: filling a 3-channel colour
        # with numpy broadcasting costs ~6 ms per frame, np.copyto ~0.1 ms.
        self._bg = np.tile(np.array(BG, np.uint8), (self.H, self.W, 1))
        box(self._bg, (0, HEADER_H, LEFT_W - 4, self.body_h), PANEL)
        box(self._bg, (LEFT_W + cam_w + 4, HEADER_H, RIGHT_W - 4, self.body_h), PANEL)
        self._img = np.empty_like(self._bg)

        x, w = LEFT_W + cam_w + PAD, RIGHT_W - 2 * PAD
        y = HEADER_H + PAD
        self._headers = []
        for title, ws in self.settings:
            self._headers.append((title, x, y + 12))
            y += 22
            for wd in ws:
                wd.rect = (x, y, w, wd.H)
                y += wd.H + 2
            y += 6
        self._headers.append(("ACTIONS", x, y + 12))
        y += 22
        half = (w - 8) // 2
        self.undo_btn.rect = (x, y, half, Button.H)
        self.clear_btn.rect = (x + half + 8, y, w - half - 8, Button.H)
        y += Button.H + 10
        self._headers.append(("GROUND TRUTH  (gesture eval)", x, y + 12))
        y += 20
        bw = (w - 4 * 4) // 5
        for i, b in enumerate(self.gt_btns):
            b.rect = (x + i * (bw + 4), y, bw, Button.H)

        # Left panel: the dataset block sits at the bottom.
        lx, lw = PAD, LEFT_W - 2 * PAD
        bottom = HEADER_H + self.body_h - PAD
        self.save_btn.rect = (lx, bottom - Button.H, lw, Button.H)
        self.label_field.rect = (lx + 52, bottom - Button.H - 10 - TextField.H, lw - 52, TextField.H)

    def _hit(self, x, y):
        for wd in self._widgets():
            if inside(wd.rect, x, y):
                return wd
        return None

    # ---- input --------------------------------------------------------------

    def _set(self, wd, v):
        self.values[wd.key] = wd.clamp(v) if isinstance(wd, Slider) else v

    def nudge(self, key, delta):
        wd = next(w for w in self._widgets() if w.key == key)
        self._set(wd, self.values[key] + delta)

    def _on_mouse(self, event, x, y, flags, _):
        self.mouse = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            wd = self._hit(x, y)
            self.editing = wd is self.label_field
            if isinstance(wd, Slider):
                self._drag = wd
                self._set(wd, wd.value_at(x))
            elif isinstance(wd, Toggle):
                self._set(wd, not self.values[wd.key])
            elif isinstance(wd, Swatches):
                i = wd.index_at(x, y)
                if i is not None:
                    self._set(wd, i)
            elif isinstance(wd, Button) and (wd is not self.save_btn or self.label):
                self._actions.append(wd.key)
        elif event == cv2.EVENT_MOUSEMOVE and self._drag is not None:
            self._set(self._drag, self._drag.value_at(x))
        elif event == cv2.EVENT_LBUTTONUP:
            self._drag = None

    def handle_key(self, key: int) -> bool:
        """Typing into the label field. Returns True if the key was consumed."""
        if not self.editing or key == 255:
            return False
        if key in (13, 10, 27):  # Enter / Esc: done
            self.editing = False
        elif key == 8:
            self.label = self.label[:-1]
        elif chr(key).isalnum() or chr(key) in "_- ":
            self.label = (self.label + chr(key))[:24]
        return True

    def pop_actions(self) -> list[str]:
        out, self._actions = self._actions, []
        return out

    # ---- render -------------------------------------------------------------

    def render(self, frame: np.ndarray, info: dict) -> np.ndarray:
        """info: state, raw, ext, palm_frac, gt, saved, strokes, latency, fps, cam_fps (optional).

        The returned image is reused on the next call: show or copy it before then.
        """
        h, w = frame.shape[:2]
        if self._cam != (w, h):
            self._layout(w, h)
        img = self._img
        np.copyto(img, self._bg)
        hot = self._hit(*self.mouse)

        self._draw_header(img, info)

        cx, cy = self.cam_xy
        img[cy:cy + h, cx:cx + w] = frame
        cv2.rectangle(img, (cx - 2, cy - 2), (cx + w + 1, cy + h + 1), STATE_COLORS[info["state"]], 2)
        help_text = hot.help if hot is not None and hot.help else DEFAULT_HINT
        msg = info.get("message")
        hy = cy + h + 26
        if msg:
            text(img, msg, (cx + 4, hy), 0.55, WARN, 2)
            hy += 22
        for i, line in enumerate(wrap(help_text, w - 8)[:2 if msg else 3]):
            text(img, line, (cx + 4, hy + i * 20), color=TEXT if hot is not None else MUTED)
        self._draw_banner(img, info.get("round"), cx, cy, w, h)

        self._draw_left(img, info, hot)
        self._draw_right(img, info, hot)
        self._draw_footer(img, info)
        return img

    def _draw_banner(self, img, rnd, cx, cy, w, h):
        if not rnd or rnd.get("state") != "result" or rnd.get("result") not in RESULT_TEXT:
            return
        res = rnd["result"]
        msg = RESULT_TEXT[res].format(t=(rnd.get("target") or "?").upper())
        sh = 64
        y0 = cy + h // 2 - sh // 2
        roi = img[y0:y0 + sh, cx:cx + w]
        cv2.addWeighted(roi, 0.35, np.full_like(roi, RESULT_COL[res]), 0.65, 0, dst=roi)
        scale = 1.0
        while scale > 0.5 and text_w(msg, scale, 2) > w - 24:
            scale -= 0.1
        text(img, msg, (cx + (w - text_w(msg, scale, 2)) // 2, y0 + sh // 2 + int(10 * scale)),
             scale, (255, 255, 255), 2)

    def _draw_header(self, img, info):
        text(img, "Air Pictionary", (PAD, 27), 0.65, ACCENT, 2)
        w, h = self._cam
        right = f"camera {w}x{h}"
        rx = self.W - PAD - text_w(right)
        if info["gt"] is not None:
            rec = f"REC ground truth = {info['gt'].value}"
            rx = self.W - PAD - text_w(rec) - text_w(right) - 40
            cv2.circle(img, (rx - 12, 21), 6, BAD, -1, AA)
            text(img, rec, (rx, 26), color=TEXT)
            rx -= 24
        text(img, right, (self.W - PAD - text_w(right), 26), color=MUTED)

        rnd = info.get("round")
        x = PAD + text_w("Air Pictionary", 0.65, 2) + 30
        if not rnd:
            text(img, "draw in the air with your index finger", (x, 26), color=MUTED)
            return
        hs = rnd.get("score_humans")
        hs = rnd.get("score_friend", 0) if hs is None else hs
        score = f"Humans {hs or 0} : {rnd.get('score_ai', 0) or 0} AI"
        if info.get("difficulty"):  # AI level name (play.py passes it; airdraw/game/difficulty.py)
            score += f" ({info['difficulty']})"
        if rnd.get("state") == "playing":
            tgt = f"DRAW: {(rnd.get('target') or '?').upper()}"
            text(img, tgt, (x, 27), 0.65, TEXT, 2)
            x += text_w(tgt, 0.65, 2) + 16
            if rnd.get("time_left") is None:  # untimed: elapsed clock, no bar
                clock = _clock_text(rnd.get("elapsed"))
                text(img, clock, (x, 26), 0.5, TEXT, 1)
                x += text_w(clock, 0.5) + 24
            else:
                tl, dur = max(0.0, rnd.get("time_left") or 0.0), max(1e-6, rnd.get("duration") or 20.0)
                col = BAD if tl < 5 else WARN if tl < 10 else GOOD
                bw = 150
                box(img, (x, 12, bw, 16), RAISED, LINE)
                box(img, (x, 12, max(1, int(bw * min(1.0, tl / dur))), 16), col)
                x += bw + 8
                secs = f"{tl:.1f}s"
                text(img, secs, (x, 26), 0.5, col, 1)
                x += text_w(secs, 0.5) + 24
        else:
            # call mode auto-flow: "Next round in 3 - Anna draws" / "Paused (p)" (CallSession.countdown)
            cd = countdown_text(countdown_spec(info.get("countdown")))
            hint = cd or "press n for a round"
            text(img, hint, (x, 26), 0.5 if cd else 0.45, ACCENT if cd else MUTED, 1)
            x += text_w(hint, 0.5 if cd else 0.45) + 24
        sx = min(x, rx - 24 - text_w(score, 0.5, 1) - 12)
        text(img, score, (sx, 26), 0.5, TEXT, 1)

    def _section(self, img, title, x, y):
        text(img, title, (x, y), 0.42, ACCENT)

    def _draw_left(self, img, info, hot):
        x, w = PAD, LEFT_W - 2 * PAD
        y = HEADER_H + PAD + 12
        state, raw = info["state"], info["raw"]

        self._section(img, "GESTURE STATE", x, y)
        y += 10
        box(img, (x, y, w, 46), STATE_COLORS[state])
        s = state.value.upper()
        text(img, s, (x + (w - text_w(s, 0.9, 2)) // 2, y + 33), 0.9, (255, 255, 255), 2)
        y += 66
        text(img, "raw this frame:", (x, y), color=MUTED)
        text(img, raw.value, (x + 125, y), color=STATE_COLORS[raw] if raw != state else TEXT)
        if raw != state:
            text(img, "settling...", (x + w - text_w("settling..."), y), color=WARN)

        y += 30
        self._section(img, "FINGERS EXTENDED", x, y)
        y += 10
        ext = info["ext"]
        bw = (w - 3 * 6) // 4
        for i, (name, short) in enumerate([("index", "index"), ("middle", "middle"),
                                           ("ring", "ring"), ("pinky", "pinky")]):
            on = bool(ext and ext[name])
            r = (x + i * (bw + 6), y, bw, 30)
            box(img, r, GOOD if on else RAISED, None if on else LINE)
            text(img, short, (r[0] + (bw - text_w(short, 0.4)) // 2, y + 20), 0.4, BG if on else MUTED)
        if ext is None:
            text(img, "no hand", (x + w - text_w("no hand", 0.42), y - 10), 0.42, WARN)
        y += 56
        self._section(img, "HOLD PALM TO CLEAR", x, y)
        y += 10
        frac = info["palm_frac"] or 0.0
        box(img, (x, y, w, 12), RAISED, LINE)
        if frac:
            box(img, (x, y, max(1, int(w * frac)), 12), STATE_COLORS[Gesture.PALM])
        y += 34
        text(img, f"strokes on canvas: {info['strokes']}", (x, y), color=MUTED)

        y += 30
        self._section(img, "AI GUESSES", x, y)
        self._draw_guesses(img, info, x, y + 8, w)
        if self.voice:
            self._draw_voice(img, info.get("voice"), x, y + 8 + 3 * 42 + 4 + 28 + 26, w)

        # Dataset block (rects come from _layout)
        lf = self.label_field
        fx, fy, fw, fh = lf.rect
        self._section(img, "DATASET", x, fy - 14)
        text(img, "label", (x, fy + 20), color=MUTED)
        box(img, lf.rect, BG, ACCENT if self.editing else (TEXT if hot is lf else LINE))
        shown = self.label + ("|" if self.editing else "")
        text(img, shown or "click to type...", (fx + 8, fy + 20), color=TEXT if shown else MUTED)
        saved = f"saved {info['saved']}"
        text(img, saved, (fx + fw - text_w(saved) - 8, fy + 20), color=MUTED)
        self.save_btn.draw(img, enabled=bool(self.label), hot=hot is self.save_btn)

    def _draw_guesses(self, img, info, x, y, w):
        guesses = info.get("guesses")
        rnd = info.get("round") or {}
        if guesses is None:
            text(img, "classifier off", (x, y + 22), color=MUTED)
            return
        if not guesses:
            text(img, "draw something...", (x, y + 22), color=MUTED)
            return
        if self.ai_hidden and rnd.get("state") == "playing" and not rnd.get("ai_locked"):
            text(img, "AI hidden", (x, y + 22), 0.5, MUTED)
            return
        target = (rnd.get("target") or "").lower() if rnd.get("state") == "playing" else ""
        for i, (name, p) in enumerate(guesses[:3]):
            is_t = bool(target) and name.lower() == target
            ry = y + i * 42
            if is_t:
                box(img, (x - 4, ry, w + 8, 40), RAISED)
            text(img, name, (x, ry + 16), 0.5, TARGET_COL if is_t else TEXT)
            ps = f"{p * 100:.0f}%"
            text(img, ps, (x + w - text_w(ps, 0.5), ry + 16), 0.5, MUTED if not is_t else TARGET_COL)
            box(img, (x, ry + 24, w, 10), BG, LINE)
            box(img, (x, ry + 24, max(1, int(w * min(1.0, max(0.0, p)))), 10),
                TARGET_COL if is_t else GUESS_BAR)
        ly = y + 3 * 42 + 4
        if rnd.get("ai_locked"):
            lock = f"AI: {guesses[0][0]}!"
            box(img, (x, ly, w, 28), LOCK_COL)
            text(img, lock, (x + (w - text_w(lock, 0.6, 2)) // 2, ly + 20), 0.6, (255, 255, 255), 2)
        elif target and not any(n.lower() == target for n, _ in guesses[:3]):
            text(img, "target not in top 3", (x, ly + 14), 0.42, MUTED)

    def _draw_voice(self, img, v, x, y, w):
        """FRIEND (voice): listening state + mic level, last transcript, its match (y = title baseline)."""
        self._section(img, "FRIEND (voice)", x, y)
        if not v or not v.get("enabled"):
            status, scol = ("voice off" if not v else (v.get("status") or "voice off")), BAD
        elif v.get("status") == "loading":
            status, scol = "loading model...", WARN
        elif v.get("listening"):
            status, scol = ("hearing..." if v.get("speaking") else "listening"), GOOD
        else:
            status, scol = "paused (no round)", MUTED
        text(img, status, (x + w - text_w(status, 0.42), y), 0.42, scol)
        by = y + 8
        box(img, (x, by, w, 8), BG, LINE)
        if v and v.get("listening"):
            # rms on a log scale: 0.001 (silence) .. 0.3 (shouting)
            lv = float(np.clip((np.log10(max(v.get("level") or 0.0, 1e-4)) + 3.0) / 2.5, 0.0, 1.0))
            if lv > 0:
                box(img, (x, by, max(1, int(w * lv)), 8), GOOD if v.get("speaking") else GUESS_BAR)
        if not v:
            return
        last = v.get("last_text")
        ty = by + 28
        if last is None:
            text(img, "say a guess out loud", (x, ty), 0.42, MUTED)
            return
        shown = f'"{last}"'
        while len(shown) > 4 and text_w(shown, 0.45) > w:
            shown = shown[:-5] + '..."'
        text(img, shown, (x, ty), 0.45, TEXT)
        cat = v.get("last_match")
        if cat is None:
            res, col = "no category", MUTED
        elif v.get("last_correct"):
            res, col = f"{cat}  CORRECT", GOOD
        else:
            res, col = f"{cat}  (wrong)", WARN
        text(img, res, (x, ty + 22), 0.5, col, 1 if cat is None else 2)
        if v.get("stt_ms") is not None:
            ms = f"stt {v['stt_ms']:.0f} ms"
            text(img, ms, (x + w - text_w(ms, 0.4), ty + 22), 0.4, MUTED)

    def _draw_right(self, img, info, hot):
        for title, hx, hy in self._headers:
            self._section(img, title, hx, hy)
        for _, ws in self.settings:
            for wd in ws:
                wd.draw(img, self.values[wd.key], hot is wd or self._drag is wd)
        # Brush preview next to the thickness slider label, at real size.
        sw = self.settings[2][1][0]
        px, py = sw.rect[0] + sw.rect[2] - 14, sw.rect[1] + 17
        cv2.circle(img, (px, py), 14, (255, 255, 255), -1, AA)
        cv2.circle(img, (px, py), max(1, self.values["thickness"] // 2),
                   sw.colors[self.values["brush"]], -1, AA)
        self.undo_btn.draw(img, hot=hot is self.undo_btn)
        self.clear_btn.draw(img, hot=hot is self.clear_btn)
        gt = info["gt"]
        for b in self.gt_btns:
            active = (gt is None and b.key == "gt:off") or (gt is not None and b.key == f"gt:{gt.value}")
            b.draw(img, active=active, hot=hot is b)

    def _draw_footer(self, img, info):
        y0 = HEADER_H + self.body_h + 6
        cells = [(name, info["latency"].get(stage), "ms") for stage, name in LATENCY_STAGES]
        cells.append(("FPS", info["fps"], ""))
        cells.append(("cam fps", info.get("cam_fps"), ""))  # camera delivery rate
        n = len(cells)
        cw = (self.W - 2 * PAD - (n - 1) * 8) // n
        for i, (name, v, unit) in enumerate(cells):
            r = (PAD + i * (cw + 8), y0, cw, 30)
            box(img, r, PANEL)
            text(img, name, (r[0] + 8, y0 + 20), 0.42, MUTED)
            if v is None:
                continue
            if name == "frame":
                color = GOOD if v < 34 else WARN if v < 50 else BAD
            elif name in ("FPS", "cam fps"):
                color = GOOD if v > 28 else WARN if v > 20 else BAD
            else:
                color = TEXT
            s = f"{v:.1f}"
            text(img, s, (r[0] + cw - 8 - text_w(s, 0.5), y0 + 21), 0.5, color)
        text(img, "latency (ms): rolling median of the last 60 frames", (PAD, y0 + 50), 0.4, MUTED)
        text(img, KEYS_HELP, (self.W - PAD - text_w(KEYS_HELP, 0.4), y0 + 50), 0.4, MUTED)


# ---- guesser view (second screen, two-screen mode) ---------------------------------------------

G_BG, G_INK, G_MUTED, G_LINE = (246, 244, 240), (40, 36, 34), (130, 124, 118), (210, 206, 200)
G_BAR_BG = (226, 222, 216)
G_GOOD, G_WARN, G_BAD, G_ACCENT = (70, 160, 60), (30, 140, 235), (60, 60, 210), (200, 130, 40)
G_BANNER = {"ai": ("AI got it!", G_BAD), "friend": ("Humans got it!", G_GOOD),
            "time_up": ("Time's up!", G_WARN), "skipped": ("Skipped", (120, 112, 105))}


def _clock_text(elapsed) -> str:
    """Elapsed seconds -> "m:ss" (whole seconds, floor)."""
    t = max(0, int(float(elapsed or 0.0)))
    return f"{t // 60}:{t % 60:02d}"


def time_ms_now() -> float:
    import time
    return time.monotonic() * 1000.0


def _fit_text(img, s, org, scale, color, thick, max_w):
    while scale > 0.5 and text_w(s, scale, thick) > max_w:
        scale -= 0.1
    text(img, s, org, scale, color, thick)


# Layout of the guesser view: header rows [0, G_TOP_H], footer rows [H - bot_h, H).
G_TOP_H = 110
G_BAND_PAD = 4  # GuesserView: rows this far from the two divider lines belong to header / footer
_BG_CACHE: dict = {}


def _g_bg(W, H) -> np.ndarray:
    """Read-only (H, W, 3) image filled with G_BG (``img[:] = colour`` costs ~10 ms at 1280x720)."""
    bg = _BG_CACHE.get((W, H))
    if bg is None:
        bg = np.empty((H, W, 3), np.uint8)
        bg[0, 0] = G_BG
        bg[0, :] = bg[0, 0]  # broadcast of a uint8 row/plane: fast memcpy-like fills
        bg[:] = bg[0]
        bg.flags.writeable = False
        _BG_CACHE[(W, H)] = bg
    return bg


G_KEYS_LINE_H = 26  # key bar (call mode): up to two text lines ...
G_KEYS_H = 2 * G_KEYS_LINE_H + 10  # ... in a fixed-height strip at the very bottom (stable layout)
G_KEYS_SCALE, G_KEYS_MIN_SCALE, G_KEYS_TH = 0.7, 0.45, 2
G_KEYS_SEP = "     "


def _g_base_h(state) -> int:
    return 190 if state == "result" else 130


def _g_bot_h(state, keys=False) -> int:
    """Footer height: the round footer, plus the key bar strip when ``keys`` (keys_spec) is shown."""
    return _g_base_h(state) + (G_KEYS_H if keys else 0)


KEYS_MAX, KEY_TEXT_MAX = 14, 24  # key bar: entries shown at most, characters per entry


def keys_spec(keys) -> tuple | None:
    """Whitelist of the optional ``keys`` argument of the guesser view (call mode key bar).

    ``keys``: None / empty, or a sequence of short static strings ("n: new round"). Each becomes a str of
    at most 24 characters, at most 14 entries. Hashable (cache key); None = no key bar."""
    if not keys:
        return None
    return tuple(str(k)[:KEY_TEXT_MAX] for k in list(keys)[:KEYS_MAX])


def countdown_spec(countdown) -> tuple | None:
    """Whitelist of the optional ``countdown`` argument (call mode auto-flow, CallSession.countdown()).

    ``countdown``: None, or a dict with ONLY these keys read:
      paused            True: the auto-flow is paused ("Paused (p)")
      seconds_left      whole seconds until the next round starts
      next_drawer_name  who draws in the next round (a player name), or None
    Everything else is ignored, so nothing about the next round's word or card can ride along.
    Returns ("paused",) / ("next", seconds, name_or_None) / None."""
    if not countdown:
        return None
    if countdown.get("paused"):
        return ("paused",)
    s = countdown.get("seconds_left")
    if s is None:
        return None
    name = countdown.get("next_drawer_name")
    return ("next", max(0, int(np.ceil(float(s)))), str(name)[:16] if name else None)


PAUSED_TEXT = "Paused (p)"


def countdown_text(spec) -> str | None:
    """countdown_spec() -> the line shown on screen (shared window and drawer dashboard)."""
    if spec is None:
        return None
    if spec[0] == "paused":
        return PAUSED_TEXT
    return f"Next round in {spec[1]}" + (f" - {spec[2]} draws" if spec[2] else "")


def _key_lines(keys, W) -> tuple:
    """Key bar entries packed into at most two lines that fit W - 60: (scale, lines)."""
    avail = W - 60
    scale = G_KEYS_SCALE
    while True:
        lines, cur = [], ""
        for k in keys:
            cand = k if not cur else cur + G_KEYS_SEP + k
            if cur and text_w(cand, scale, G_KEYS_TH) > avail:
                lines.append(cur)
                cur = k
            else:
                cur = cand
        lines.append(cur)
        if len(lines) <= 2 or scale <= G_KEYS_MIN_SCALE + 1e-9:
            return scale, tuple(lines[:2])
        scale = round(scale - 0.05, 2)


def _draw_keys(img, keys, ky, W):
    """Key bar strip with its divider line at row ``ky`` (static text: never round data)."""
    cv2.rectangle(img, (0, ky), (W, ky + G_KEYS_H), G_BAR_BG, -1)
    cv2.line(img, (0, ky), (W, ky), G_LINE, 2)
    scale, lines = _key_lines(keys, W)
    y0 = ky + (G_KEYS_H - G_KEYS_LINE_H * len(lines)) // 2  # one or two lines, centred in the strip
    for i, line in enumerate(lines):
        text(img, line, (30, y0 + G_KEYS_LINE_H * (i + 1) - 7), scale, G_INK, G_KEYS_TH)


SCOREBOARD_MAX = 4  # entries shown at most


def scoreboard_spec(scoreboard) -> tuple:
    """Whitelist of the optional ``scoreboard`` argument of the guesser view (call mode).

    ``scoreboard``: None, or a dict with ONLY these keys read:
      entries  sequence of (name, score) pairs, e.g. [("Host", 2), ("Anna", 1), ("AI", 3)]
      speaker  name of the player whose voice is transcribed (the guesser), or None
    Everything else in the dict is ignored. Names become short strings (<= 16 chars), scores ints.
    Returns (entries_tuple, speaker_or_None) or None: hashable, used in the cache keys.
    """
    if not scoreboard:
        return None
    entries = tuple((str(n)[:16], int(s or 0)) for n, s in list(scoreboard.get("entries") or ())[:SCOREBOARD_MAX])
    sp = scoreboard.get("speaker")
    return entries, (str(sp)[:16] if sp else None)


def _score_text(info, sb) -> str:
    if sb is not None and sb[0]:
        return "   ".join(f"{n} {s}" for n, s in sb[0])
    hs = info.get("score_humans")
    hs = info.get("score_friend") if hs is None else hs
    return f"Humans {int(hs or 0)} : {int(info.get('score_ai') or 0)} AI"


def _header_spec(public_info, W, sb=None) -> tuple:
    """Everything the header draws, as a hashable tuple (the cache key). Never reads the target.
    ``sb``: scoreboard_spec() output (None = the classic "Humans x : y AI")."""
    info = public_info or {}
    state = info.get("state")
    if public_info is None or state not in ("playing", "result"):
        msg = "Waiting for the next round..." if public_info is not None else "Waiting for a game..."
        if sb is not None and sb[0]:
            return ("wait_sb", msg, _score_text(info, sb))
        return ("wait", msg)
    if "time_left" in info and info.get("time_left") is None:
        # untimed: elapsed clock "m:ss", no bar; the key changes once per displayed second
        clock = _clock_text(info.get("elapsed"))
        if sb is not None and sb[0]:
            return ("elapsed_sb", clock, _score_text(info, sb))
        return ("elapsed", clock, _score_text(info, None))
    if "time_left" in info:
        tl = float(info.get("time_left") or 0.0)
        dur = float(info.get("duration") or 20.0)
    else:
        tl = float(info.get("remaining_ms") or 0.0) / 1000.0
        dur = float(info.get("duration_ms") or 20000.0) / 1000.0
    tl, dur = max(0.0, tl), max(1e-6, dur)
    col = G_BAD if tl < 5 else G_WARN if tl < 10 else G_GOOD
    bw = W - 600
    fill = max(1, int(bw * min(1.0, tl / dur)))
    if sb is not None and sb[0]:  # scoreboard: a narrower bar leaves room for the longer text
        bw = max(40, W - 30 - (30 + text_w("00", 2.8, 6) + 30) - 30 - _sb_width(_score_text(info, sb), W))
        return ("clock_sb", f"{tl:.0f}", col, max(1, int(bw * min(1.0, tl / dur))), bw, _score_text(info, sb))
    return ("clock", f"{tl:.0f}", col, fill, _score_text(info, None))


def _sb_scale(s, W) -> float:
    """Scoreboard text scale: 1.1 if it fits in ~45 % of the width, else smaller (>= 0.6)."""
    scale = 1.1
    while scale > 0.6 and text_w(s, scale, 2) > 0.45 * W:
        scale -= 0.1
    return scale


def _sb_width(s, W) -> int:
    return text_w(s, _sb_scale(s, W), 2)


def _draw_header(img, spec, W):
    if spec[0] == "wait":
        text(img, spec[1], (30, 70), 1.6, G_MUTED, 3)
    elif spec[0] == "wait_sb":
        _, msg, score = spec
        sc = _sb_scale(score, W)
        text(img, score, (W - 30 - text_w(score, sc, 2), 68), sc, G_INK, 2)
        _fit_text(img, msg, (30, 70), 1.3, G_MUTED, 3, W - 90 - text_w(score, sc, 2))
    elif spec[0] in ("elapsed", "elapsed_sb"):
        _, clock, score = spec
        text(img, clock, (30, 82), 2.8, G_INK, 6)
        if spec[0] == "elapsed_sb":
            sc = _sb_scale(score, W)
            text(img, score, (W - 30 - text_w(score, sc, 2), 68), sc, G_INK, 2)
        else:
            text(img, score, (W - 30 - text_w(score, 1.4, 3), 72), 1.4, G_INK, 3)
    else:
        if spec[0] == "clock_sb":
            _, tl_s, col, fill, bw, score = spec
        else:
            _, tl_s, col, fill, score = spec
            bw = W - 600
        text(img, tl_s, (30, 82), 2.8, col, 6)
        bx = 30 + text_w("00", 2.8, 6) + 30
        cv2.rectangle(img, (bx, 35), (bx + bw, 75), G_BAR_BG, -1)
        cv2.rectangle(img, (bx, 35), (bx + fill, 75), col, -1)
        cv2.rectangle(img, (bx, 35), (bx + bw, 75), G_LINE, 2)
        if spec[0] == "clock_sb":
            sc = _sb_scale(score, W)
            text(img, score, (W - 30 - text_w(score, sc, 2), 68), sc, G_INK, 2)
        else:
            text(img, score, (W - 30 - text_w(score, 1.4, 3), 72), 1.4, G_INK, 3)
    cv2.line(img, (0, G_TOP_H), (W, G_TOP_H), G_LINE, 2)


def _timeline_steps(history) -> tuple:
    steps = []  # collapse consecutive repeats of the same label (keep the first time)
    for h in history or []:
        lab = h.get("label")
        if lab is None or (steps and steps[-1][0] == lab):
            continue
        steps.append((lab, float(h.get("t_ms") or 0.0) / 1000.0))
    return tuple(steps)


def _draw_timeline(img, steps, locked, x0, y0, w):
    """Label-change strip: boxes 'house 1.2s' joined by arrows; the last one marked (locked)."""
    if not steps:
        text(img, "AI had no guess", (x0, y0 + 30), 0.9, G_MUTED, 2)
        return
    sc, th, bh, gap = 0.8, 2, 44, 34
    x, y = x0, y0
    for i, (lab, t) in enumerate(steps):
        last = i == len(steps) - 1
        s = f"{lab} {t:.1f}s" + (" (locked)" if last and locked else "")
        bw = text_w(s, sc, th) + 24
        if x + bw > x0 + w and x > x0:
            x, y = x0, y + bh + 14
        fill = G_BAD if (last and locked) else G_BAR_BG
        cv2.rectangle(img, (x, y), (x + bw, y + bh), fill, -1)
        cv2.rectangle(img, (x, y), (x + bw, y + bh), G_LINE, 1)
        text(img, s, (x + 12, y + bh - 14), sc, (255, 255, 255) if (last and locked) else G_INK, th)
        x += bw
        if not last:
            text(img, ">", (x + 8, y + bh - 12), 1.0, G_MUTED, 2)
            x += gap


def _ai_timeline(img, history, locked, x0, y0, w):
    _draw_timeline(img, _timeline_steps(history), locked, x0, y0, w)


def _footer_spec(public_info, voice_ui, now_ms=None, sb=None, cd=None, keys=None) -> tuple:
    """Everything the footer draws, as a hashable tuple (the cache key).

    The target is read ONLY in RESULT, so while PLAYING the key (and the image) cannot depend on it.
    The "AI is watching..." dots enter the key as their phase (0..2, steps every 400 ms).
    While PLAYING, ``card_no`` (a number from public_round_info, never the word) is shown on the right.
    ``sb`` (scoreboard_spec) only contributes its speaker name ("<speaker> said", "<speaker> got it!").
    ``cd`` (countdown_spec) and ``keys`` (keys_spec) are whitelisted already; they add the countdown /
    paused line and the key bar."""
    info = public_info or {}
    state = info.get("state")
    voice = voice_ui or {}
    speaker = sb[1] if sb is not None else None
    if state == "playing":
        now_ms = time_ms_now() if now_ms is None else now_ms
        card = info.get("card_no")
        card = int(card) if isinstance(card, (int, np.integer)) and not isinstance(card, bool) else None
        main = ("playing", 1 + int(now_ms / 400) % 3) + ((card,) if card is not None else ())
    elif state == "result":
        head, hcol = G_BANNER.get(info.get("result"), ("Round over", G_MUTED))
        if speaker and info.get("result") == "friend":
            head = f"{speaker} got it!"
        word = info.get("target")  # RESULT only: the one place the word is revealed
        banner = f"{head}  It was: {str(word).upper()}" if word else head
        main = ("result", banner, hcol, _timeline_steps(info.get("ai_history")), bool(info.get("ai_locked")))
    else:
        main = ("other",)
    vline = None
    if state != "result":
        last = voice.get("last_text")
        if last:
            vline = ("said", str(last), voice.get("last_match"), bool(voice.get("last_correct")))
        elif voice:
            vline = ("hint",)
        if vline is not None and speaker:
            vline += (speaker,)
    return main, vline, countdown_text(cd), keys


def _draw_footer(img, spec, by, W):
    """Footer with its divider line at row ``by`` of ``img`` (key bar strip at the bottom, if any)."""
    main, vline, cd, keys = spec
    cv2.line(img, (0, by), (W, by), G_LINE, 2)
    if main[0] == "playing":
        watch = "AI is watching" + "." * main[1]
        text(img, watch, (30, by + 45), 1.2, G_ACCENT, 3)
        right = W - 30
        if len(main) > 2:  # card number (call mode with a deck)
            card = f"CARD {main[2]}"
            right -= text_w(card, 1.4, 3)
            text(img, card, (right, by + 50), 1.4, G_INK, 3)
        if cd:  # only "Paused (p)" can be set while playing; drawn if it fits between the two
            x0 = 30 + text_w("AI is watching...", 1.2, 3) + 40
            sc = 0.9
            while sc > 0.5 and x0 + text_w(cd, sc, 2) > right - 30:
                sc -= 0.1
            if x0 + text_w(cd, sc, 2) <= right - 30:
                text(img, cd, (x0, by + 43), sc, G_MUTED, 2)
    elif main[0] == "result":
        _, banner, hcol, steps, locked = main
        cv2.rectangle(img, (0, by + 1), (W, by + 60), hcol, -1)
        cw = 0
        if cd:  # countdown / paused on the right of the banner
            sc = 1.0
            while sc > 0.5 and text_w(cd, sc, 2) > W // 2 - 30:
                sc -= 0.1
            cw = text_w(cd, sc, 2) + 30
            text(img, cd, (W - 30 - text_w(cd, sc, 2), by + 42), sc, (255, 255, 255), 2)
        _fit_text(img, banner, (30, by + 45), 1.5, (255, 255, 255), 3, W - 60 - cw)
        _draw_timeline(img, steps, locked, 30, by + 72, W - 60)
    elif cd:
        _fit_text(img, cd, (30, by + 45), 1.2, G_MUTED if cd == PAUSED_TEXT else G_ACCENT, 3, W - 60)
    else:
        text(img, "Get ready to guess", (30, by + 45), 1.2, G_MUTED, 3)
    if keys:
        _draw_keys(img, keys, by + _g_base_h("result" if main[0] == "result" else None), W)
    vy = by + 100
    if vline is not None and vline[0] == "said":
        _, last, cat, correct = vline[:4]
        who = vline[4] if len(vline) > 4 else "You"
        if cat is None:
            tail, tcol = "no match", G_MUTED
        elif correct:
            tail, tcol = f"{cat}: CORRECT", G_GOOD
        else:
            tail, tcol = f"{cat}: not it", G_WARN
        line = f'{who} said: "{last}"'
        while len(line) > 8 and text_w(line, 1.0, 2) > W - 100 - text_w(tail, 1.0, 2):
            line = line[:-5] + '..."'
        text(img, line, (30, vy), 1.0, G_INK, 2)
        text(img, tail, (W - 30 - text_w(tail, 1.0, 2), vy), 1.0, tcol, 2)
    elif vline is not None:
        hint = f"{vline[1]}: say your guess out loud" if len(vline) > 1 else "say your guess out loud"
        text(img, hint, (30, vy), 1.0, G_MUTED, 2)


def _canvas_geometry(W, H, bot_h, strokes, frame_size):
    """(sc, ox, oy, fw, fh): camera frame -> guesser canvas, scaled to fit, aspect preserved."""
    ax, ay, aw, ah = 20, G_TOP_H + 10, W - 40, H - G_TOP_H - bot_h - 20
    if frame_size is None:
        xs_all = [x for xs, _, _ in strokes for x in xs]
        ys_all = [y for _, ys, _ in strokes for y in ys]
        frame_size = (max(xs_all + [640]) + 1, max(ys_all + [480]) + 1)
    fw, fh = float(frame_size[0]), float(frame_size[1])
    sc = min(aw / fw, ah / fh)
    return sc, ax + (aw - fw * sc) / 2, ay + (ah - fh * sc) / 2, fw, fh


def _draw_canvas(img, geo):
    sc, ox, oy, fw, fh = geo
    cv2.rectangle(img, (int(ox), int(oy)), (int(ox + fw * sc), int(oy + fh * sc)), (255, 255, 255), -1)
    cv2.rectangle(img, (int(ox), int(oy)), (int(ox + fw * sc), int(oy + fh * sc)), G_LINE, 2)


G_CAM_INTERP = cv2.INTER_LINEAR  # camera -> canvas resize (see docs/ENGINEERING_LOG.md two-screen: cheaper than AREA)


def _canvas_rect(geo) -> tuple:
    sc, ox, oy, fw, fh = geo
    return int(ox), int(oy), int(ox + fw * sc), int(oy + fh * sc)


def _draw_camera_canvas(img, geo, camera):
    """Camera image scaled into the canvas rect (instead of the white fill) + the same border."""
    x0, y0, x1, y1 = _canvas_rect(geo)
    if x1 > x0 and y1 > y0:
        cv2.resize(camera, (x1 - x0, y1 - y0), dst=img[y0:y1, x0:x1], interpolation=G_CAM_INTERP)
    cv2.rectangle(img, (x0, y0), (x1, y1), G_LINE, 2)


def _scale_stroke(stroke, geo):
    xs, ys, (c, t) = stroke
    sc, ox, oy = geo[:3]
    return [x * sc + ox for x in xs], [y * sc + oy for y in ys], (c, max(2, int(round(t * sc))))


def render_guesser_view(strokes, public_info, voice_ui=None, size=(1280, 720), frame_size=None,
                        camera=None, scoreboard=None, countdown=None, keys=None) -> np.ndarray:
    """Second-screen view for the guesser (BGR uint8, size=(W, H)), rendered from scratch.

    Shows only public information: the drawing, timer, scores, the guesser's own voice transcript and,
    after the round, the word and the AI's label timeline. The target word is read ONLY in RESULT.
    Strokes are in camera-frame coordinates of the already mirrored frame, so no extra flip is needed.
    ``camera``: optional mirrored camera frame WITH the strokes (and cursor) already drawn on it, i.e.
    the drawer's view (BGR uint8; it must never carry guesses, the target or probabilities). It is
    scaled into the canvas rect instead of the white fill, and ``strokes`` are then NOT drawn again
    (they are in the image; strokes outside the camera frame are not shown). ``frame_size`` defaults
    to its (w, h).
    ``scoreboard`` (call mode, optional): per-player scores + the guesser's name, see scoreboard_spec()
    for the only keys read. None keeps the classic "Humans x : y AI" header and "You said" footer.
    While PLAYING a ``card_no`` in public_info is shown as "CARD n" (the number only).
    ``countdown`` (call mode auto-flow, optional): "Next round in 3 - <name> draws" / "Paused (p)", see
    countdown_spec() for the only keys read (seconds, next drawer's name, paused: never the next word).
    ``keys`` (call mode, optional): static "key: label" strings for the key bar at the bottom (one or
    two lines in a fixed strip, see keys_spec()); None = no key bar (the classic layout).
    This is the uncached reference; the live app uses ``GuesserView`` (same pixels, ~10x cheaper).
    """
    from airdraw.tracking.drawing import render_strokes  # local import: keep ui.py import-light

    W, H = int(size[0]), int(size[1])
    img = _g_bg(W, H).copy()
    state = (public_info or {}).get("state")
    ks, cd = keys_spec(keys), countdown_spec(countdown)
    bot_h = _g_bot_h(state, ks is not None)
    sb = scoreboard_spec(scoreboard)
    _draw_header(img, _header_spec(public_info, W, sb), W)
    strokes = strokes or []
    if camera is not None and frame_size is None:
        frame_size = (camera.shape[1], camera.shape[0])
    geo = _canvas_geometry(W, H, bot_h, strokes, frame_size)
    if camera is not None:
        _draw_camera_canvas(img, geo, camera)  # the strokes are already in the camera image
    else:
        _draw_canvas(img, geo)
        render_strokes(img, [_scale_stroke(s, geo) for s in strokes if len(s[0])])
    _draw_footer(img, _footer_spec(public_info, voice_ui, sb=sb, cd=cd, keys=ks), H - bot_h, W)
    return img


class GuesserView:
    """Cached ``render_guesser_view``: the same pixels for the same inputs, at a fraction of the cost.

    The frame is three row bands: header [0, bt), canvas [bt, bb), footer [bb, H).
    - Header / footer are redrawn only when their key changes: a tuple of everything they show (timer
      text, bar fill, scores, state, dots phase, voice line, countdown / paused line, key bar; the
      target only in RESULT) plus the
      strokes that reach into them (a finger above the camera frame draws over the header).
    - The canvas keeps a base layer (background + frame + all strokes but the last). The last, growing
      stroke is updated incrementally: only a box around its changed tail is restored from the base
      and redrawn. Display strokes are append-only (``Drawing``), so a stroke is recognised by
      identity + point count + style; anything else (undo, clear, new objects) rebuilds the base.
    Partial redraws draw into a work copy a few pixels larger than the region written back, and only
    the segments that can touch it (in their original order), so clipping never shows.
    Camera mode (``camera=`` the drawer's frame, strokes already on it): the canvas changes every frame,
    so the camera is resized into the canvas rect (+ border) on every call, no strokes are drawn and
    ``version`` increases every call. Header / footer caching is unchanged (no strokes touch them).

    ``render`` returns an internal buffer that the next call overwrites: copy it to keep it.
    ``version`` increases whenever the returned image changed (skip ``imshow`` when it did not).
    """

    _SLACK = 8  # work-box margin beyond the written-back region

    def __init__(self):
        self.version = 0
        self._layout = None
        self._out = None
        self._reset_layers()

    def _reset_layers(self):
        self._hkey = self._fkey = None
        self._base = None   # full-size image; rows [bt, bb) = bg + canvas + frozen strokes
        # Strokes as (obj, n_points, style, pts, draw_style): style is the stroke's own (for identity
        # checks), draw_style the brush scaled to the guesser canvas, pts the int32 polyline.
        self._frozen = []   # drawn into _base, in order
        self._cur = None    # drawn on top of _base in _out
        self._mid_ok = False  # _out[bt:bb] == _base[bt:bb] + _cur

    def render(self, strokes, public_info, voice_ui=None, size=(1280, 720), frame_size=None,
               camera=None, scoreboard=None, countdown=None, keys=None) -> np.ndarray:
        W, H = int(size[0]), int(size[1])
        strokes = strokes or []
        state = (public_info or {}).get("state")
        ks, cd = keys_spec(keys), countdown_spec(countdown)
        bot_h = _g_bot_h(state, ks is not None)
        sb = scoreboard_spec(scoreboard)
        if camera is not None and frame_size is None:
            frame_size = (camera.shape[1], camera.shape[0])
        geo = _canvas_geometry(W, H, bot_h, strokes, frame_size)
        bt, bb = G_TOP_H + G_BAND_PAD, H - bot_h - G_BAND_PAD
        if bb - bt < 2 * self._SLACK:  # degenerate tiny frame: no independent bands, render from scratch
            self._layout = self._out = None
            self.version += 1
            return render_guesser_view(strokes, public_info, voice_ui, size, frame_size, camera, scoreboard,
                                       countdown, keys)
        layout = (W, H, bot_h, geo, camera is not None)
        if layout != self._layout:
            self._layout, self._out = layout, _g_bg(W, H).copy()
            self._reset_layers()
        out, bg, S = self._out, _g_bg(W, H), self._SLACK

        if camera is not None:
            # The canvas rect is the only part of the band that changes (the rest stays bg since the
            # layout reset); strokes are already in the camera image, so none are drawn here.
            _draw_camera_canvas(out, geo, camera)
            changed, drawn = True, []  # the camera changes every frame
        else:
            changed = self._update_middle([s for s in strokes if len(s[0])], geo, bg, bt, bb)
            drawn = self._frozen + ([self._cur] if self._cur else [])
        hk = (_header_spec(public_info, W, sb), self._touching(drawn, -1, bt + S))
        if hk != self._hkey:
            work = bg[:bt + S].copy()
            _draw_header(work, hk[0], W)
            for *_, p, ds in hk[1]:  # strokes are drawn after the header
                self._draw_runs(work, ds, p, (0, 0, W, bt + S), 0)
            out[:bt] = work[:bt]
            self._hkey, changed = hk, True
        fk = (_footer_spec(public_info, voice_ui, sb=sb, cd=cd, keys=ks), self._touching(drawn, bb - S, H + 1))
        if fk != self._fkey:
            work = bg[bb - S:].copy()
            for *_, p, ds in fk[1]:  # ... and before the footer
                self._draw_runs(work, ds, p, (0, bb - S, W, H), bb - S)
            _draw_footer(work, fk[0], H - bot_h - (bb - S), W)
            out[bb:] = work[S:]
            self._fkey, changed = fk, True
        if changed:
            self.version += 1
        return out

    @staticmethod
    def _touching(drawn, y_lo, y_hi) -> tuple:
        """Strokes whose pixels can reach rows (y_lo, y_hi), as _Touch entries in drawing order.
        The key compares (obj, n): append-only strokes, and holding obj keeps its id from being reused."""
        out = []
        for o, n, st, p, ds in drawn:
            m = ds[1] + 4
            ys = p[:, 0, 1]
            if int(ys.min()) - m < y_hi and int(ys.max()) + m > y_lo:
                out.append(_Touch(o, n, st, p, ds))
        return tuple(out)

    @staticmethod
    def _pts(stroke, geo):
        from airdraw.tracking.drawing import catmull_rom
        xs, ys, (c, t) = _scale_stroke(stroke, geo)
        if len(xs) == 1:  # same as render_strokes: a dot (int() truncation, like render_strokes)
            return (c, t), np.array([[[int(xs[0]), int(ys[0])]]], np.int32)
        pts = catmull_rom(np.stack([xs, ys], axis=1).astype(np.float32))
        return (c, t), np.round(pts).astype(np.int32).reshape(-1, 1, 2)

    @staticmethod
    def _draw(img, style, pts):
        c, t = style
        if len(pts) == 1:
            cv2.circle(img, (int(pts[0, 0, 0]), int(pts[0, 0, 1])), max(1, t // 2), c, -1, cv2.LINE_AA)
        else:
            cv2.polylines(img, [pts], False, c, t, cv2.LINE_AA)

    @staticmethod
    def _draw_runs(img, style, pts, box, y_off, x_off=0):
        """Draw onto ``img`` (whose pixel (0, 0) is (x_off, y_off)) only the segments of a stroke that
        can touch ``box`` = (X0, Y0, X1, Y1). The cost of thick antialiased lines is per segment even
        when clipped, so this is what makes partial redraws cheap. Each run of consecutive segments is
        one polyline, in the original order; a run's extra start cap sits on a vertex of a skipped
        segment, i.e. more than half a brush outside ``box``, so it never shows inside it."""
        X0, Y0, X1, Y1 = box
        m = style[1] + 4  # > half the brush + antialiasing
        off = np.array([x_off, y_off], np.int32)
        v = pts[:, 0]
        if len(v) == 1:
            if X0 - m <= v[0, 0] < X1 + m and Y0 - m <= v[0, 1] < Y1 + m:
                GuesserView._draw(img, style, pts - off)
            return
        lo, hi = np.minimum(v[:-1], v[1:]) - m, np.maximum(v[:-1], v[1:]) + m
        idx = np.flatnonzero((hi[:, 0] >= X0) & (lo[:, 0] < X1) & (hi[:, 1] >= Y0) & (lo[:, 1] < Y1))
        if idx.size:
            cut = np.flatnonzero(np.diff(idx) > 1)
            starts, ends = np.r_[idx[0], idx[cut + 1]], np.r_[idx[cut], idx[-1]]
            cv2.polylines(img, [pts[s:e + 2] - off for s, e in zip(starts, ends)], False,
                          style[0], style[1], cv2.LINE_AA)

    def _redraw_box(self, style, pts, x0, y0, x1, y1):
        """_out[y0:y1, x0:x1] = _base there + the stroke (drawn in a slightly larger work box)."""
        H, W = self._out.shape[:2]
        S = self._SLACK
        X0, Y0, X1, Y1 = max(0, x0 - S), max(0, y0 - S), min(W, x1 + S), min(H, y1 + S)
        work = self._base[Y0:Y1, X0:X1].copy()
        self._draw_runs(work, style, pts, (X0, Y0, X1, Y1), Y0, X0)
        self._out[y0:y1, x0:x1] = work[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]

    def _update_middle(self, items, geo, bg, bt, bb) -> bool:
        """Bring _out[bt:bb] up to date; True if it changed."""
        out = self._out
        W = out.shape[1]
        frozen, last = items[:-1], (items[-1] if items else None)
        k = len(self._frozen)
        prefix = (self._base is not None and len(frozen) >= k
                  and all(f is o and len(f[0]) == n and f[2] == st
                          for f, (o, n, st, *_) in zip(frozen, self._frozen)))
        changed = False
        if not prefix:  # undo / clear / different objects: rebuild the base layer
            self._base = bg.copy()
            _draw_canvas(self._base, geo)
            self._frozen, k, self._mid_ok, changed = [], 0, False, True
        new = frozen[k:]
        if new:
            changed = True
            cur = self._cur
            if (self._mid_ok and cur is not None and new[0] is cur[0] and len(new[0][0]) == cur[1]
                    and new[0][2] == cur[2]):
                # The stroke just finished is exactly what _out shows on top of the base: adopt it.
                self._base[bt:bb] = out[bt:bb]  # rows outside the band are never written back
                self._frozen.append(cur)
                self._cur, new = None, new[1:]
            for s in new:
                style, pts = self._pts(s, geo)
                self._draw(self._base, style, pts)
                self._frozen.append((s, len(s[0]), s[2], pts, style))
                self._mid_ok = False
        if not self._mid_ok:
            out[bt:bb] = self._base[bt:bb]
            self._cur, self._mid_ok, changed = None, True, True
        cur = self._cur
        if last is None:
            if cur is not None:
                out[bt:bb] = self._base[bt:bb]
                self._cur, changed = None, True
            return changed
        n = len(last[0])
        if cur is not None and last is cur[0] and last[2] == cur[2] and n == cur[1]:
            return changed  # nothing new
        style, pts = self._pts(last, geo)
        if cur is not None and last is cur[0] and last[2] == cur[2] and cur[1] >= 3 and n > cur[1]:
            # Catmull-Rom: adding points only changes the curve from the start of the old last
            # segment (vertex 4 * (n_old - 2)) on: redraw a box around the old and new tails.
            j0 = 4 * (cur[1] - 2)
            tail = np.concatenate([cur[3][j0:, 0], pts[j0:, 0]])
            m = style[1] + 4
            x0, y0 = tail.min(axis=0) - m
            x1, y1 = tail.max(axis=0) + m + 1
            x0, y0, x1, y1 = max(0, int(x0)), max(bt, int(y0)), min(W, int(x1)), min(bb, int(y1))
            if x1 > x0 and y1 > y0:
                self._redraw_box(style, pts, x0, y0, x1, y1)
        else:
            self._redraw_box(style, pts, 0, bt, W, bb)
        self._cur = (last, n, last[2], pts, style)
        return True


class _Touch(tuple):
    """(obj, n, style, pts, draw_style); equal = same obj (identity), n and style (cheap cache keys)."""

    def __new__(cls, o, n, st, p, ds):
        return super().__new__(cls, (o, n, st, p, ds))

    def __eq__(self, other):
        return (isinstance(other, _Touch) and self[0] is other[0] and self[1] == other[1]
                and self[2] == other[2])

    def __ne__(self, other):
        return not self.__eq__(other)

    __hash__ = None
