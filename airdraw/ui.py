"""Dashboard around the camera: status on the left, live settings on the right,
latency and keys at the bottom. Plain OpenCV drawing plus a mouse callback.

The camera frame is pasted in the middle as-is (the caller only draws strokes and
the cursor on it), so landmark pixel coordinates never mix with UI coordinates.

The loop reads settings from `Dashboard.values` every frame, and button clicks
come back as action names from `pop_actions()` (same names as the keyboard keys).
"""
import cv2
import numpy as np

from airdraw.gestures import Gesture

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
RESULT_TEXT = {"ai": "AI got it: {t}", "friend": "Friend got it: {t}",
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
                 voice: bool = False):
        self.window = window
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
                               f"Logged per frame to results/ for analyze_day1.py. Key: {i + 1}")
                        for i, g in enumerate([Gesture.DRAW, Gesture.HOVER, Gesture.PALM, Gesture.NONE])]
        self.gt_btns.append(Button("gt:off", "off", "Stop ground-truth labelling. Key: 0"))
        self.label_field = TextField("label", "Label",
                                     "Category saved drawings go to (data/air/<label>.ndjson). Click, type, Enter.")
        self.save_btn = Button("save", "Save drawing", "Append the raw strokes to data/air/<label>.ndjson. Key: s")

        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window, self._on_mouse)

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
        score = f"AI {rnd.get('score_ai', 0)} : {rnd.get('score_friend', 0)} Friend"
        if rnd.get("state") == "playing":
            tl, dur = max(0.0, rnd.get("time_left", 0.0)), max(1e-6, rnd.get("duration", 20.0))
            tgt = f"DRAW: {(rnd.get('target') or '?').upper()}"
            text(img, tgt, (x, 27), 0.65, TEXT, 2)
            x += text_w(tgt, 0.65, 2) + 16
            col = BAD if tl < 5 else WARN if tl < 10 else GOOD
            bw = 150
            box(img, (x, 12, bw, 16), RAISED, LINE)
            box(img, (x, 12, max(1, int(bw * min(1.0, tl / dur))), 16), col)
            x += bw + 8
            secs = f"{tl:.1f}s"
            text(img, secs, (x, 26), 0.5, col, 1)
            x += text_w(secs, 0.5) + 24
        else:
            hint = "press n for a round"
            text(img, hint, (x, 26), color=MUTED)
            x += text_w(hint) + 24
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
