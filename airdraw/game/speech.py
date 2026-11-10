"""Always-on local speech-to-text for the friend's spoken guesses (Day 5).

Pipeline (three threads, none of them the camera loop):

  sounddevice callback (or WASAPI loopback thread, source="loopback") --(30 ms blocks)--> segmenter thread (EnergyVAD) --(utterances)-->
  transcriber thread (faster-whisper) --(result dicts)--> results queue, drained by the app

- The audio callback only copies the block and timestamps it (PortAudio calls it on its own
  thread; any real work there causes dropouts). While paused it drops the audio at once.
- VAD: a simple energy VAD with an adaptive noise floor, run on 30 ms frames. Why not
  faster-whisper's built-in Silero VAD: it works on a finished audio array (whole-file VAD), so
  for an always-on stream we would still need our own segmentation to decide WHEN to call Whisper,
  and Silero would then run a second time inside every transcribe call. The energy VAD costs
  ~microseconds per frame and needs no model. Whisper itself is called with vad_filter=False
  (the segment is already speech; Silero can also trim short single words). Weakness: loud
  non-speech (a cough, a chair) also triggers a segment; that only wastes one STT call, and the
  matcher turns non-words into "no category".
- STT: faster-whisper (CTranslate2), int8 on CPU, English-only model (".en"), greedy decoding,
  no timestamps, no conditioning on previous text, a single temperature (no fallback re-decodes,
  bounded latency). The initial_prompt lists the 30 category names so rare words ("eyeglasses",
  "moustache", "envelope") come out spelled like the vocabulary.
- Threads: `cpu_threads` (default 2) caps CTranslate2 so it does not take every core from
  MediaPipe and torch while the friend talks.

source="loopback" (Windows, `pip install soundcard`) captures what the default OUTPUT device plays
(e.g. the friend's voice in a WhatsApp call) instead of the mic. A thread reads ~30 ms blocks from the
loopback recorder at 48 kHz, downmixes to mono and pushes them down the same queue as the mic
callback, so VAD and Whisper are shared. Loopback has no mic noise floor (digital silence between
words): the VAD's noise floor is adaptive and min_start_rms / min_stop_rms are absolute floors, so
quiet call audio below ~0.006 rms will not trigger; raise the Windows output volume if so.

Result dicts on `results` (see VoiceListener.poll):
  text, t_speech_start, t_speech_end, t_done (time.perf_counter() seconds), stt_ms (model time),
  audio_ms (utterance length incl. pre-roll/hangover), rms (mean speech rms), gen (listening
  generation, bumped by every resume(): results from an older round can be ignored),
  no_speech_prob, avg_logprob, rejected_text (segments dropped as no-speech, see NO_SPEECH_MAX),
  cut (True when the 4 s max length forced the split), ducked_ms (audio inside the utterance that fell in
  a duck window, 0.0 normally).

VoiceListener.duck(duration_ms) mutes the VAD while our own sound effects play (they reach loopback
capture digitally and the mic through the speakers): see duck() and EnergyVAD for the exact semantics;
`duck_count`, `ducked_frames`, `ducked_ms` count what was muted.
"""
from __future__ import annotations

import os
import queue
import threading
import time
import wave
from collections import deque
from pathlib import Path

import numpy as np

from airdraw.paths import MODELS

SR = 16000
FRAME = 480  # 30 ms at 16 kHz

DEFAULT_DOWNLOAD_ROOT = MODELS / "whisper"
# Hallucination guards (measured Day 5 with SAPI audio): a steady 100 Hz hum made base.en, primed by
# the category prompt, output "The sun, the sun, ..." (no_speech_prob 0.945, 6.6 s of decoding).
# Real speech stayed <= 0.25. Segments above NO_SPEECH_MAX are dropped (Whisper's own default
# threshold, but here without its avg_logprob condition: the repeated prompt word is "confident").
# MAX_NEW_TOKENS caps a runaway repetition loop; a spoken guess (<= 4 s) is far shorter.
NO_SPEECH_MAX = 0.6
MAX_NEW_TOKENS = 32
# VoiceListener.duck: extra mute after the sound effect (output latency + room echo), and a cap on one
# duck so a bad duration can never mute the voice for long (windows are absolute times: they expire).
DUCK_TAIL_MS = 120.0
MAX_DUCK_MS = 5000.0


# --------------------------------------------------------------------------- VAD (pure numpy)
class EnergyVAD:
    """Frame-by-frame energy VAD with an adaptive noise floor.

    feed(frame, t) -> list of finished utterances, each dict(audio, t_start, t_end, speech_ms, rms,
    cut). `t` is the capture time of the frame's LAST sample (perf_counter seconds).

    - noise floor: follows the rms quickly downwards and slowly upwards, only while not in speech;
    - start: `start_frames` consecutive frames with rms > max(start_ratio * noise, min_start_rms);
    - stop: `hangover_ms` of frames below max(stop_ratio * noise, min_stop_rms);
    - `preroll_ms` of audio before the start is kept (word onsets are quiet);
    - utterances with less than `min_speech_ms` of voiced frames are dropped (clicks, taps);
    - an utterance reaching `max_ms` is emitted as is (cut=True) and a new one starts at once.

    Ducking (`feed(..., muted=True)`, driven by VoiceListener.duck while our own sound effects play):
    - not in speech: a muted frame cannot start an utterance (the start counter is reset), does not
      update the noise floor and is not kept as pre-roll (the pre-roll is cleared, so a beep never
      leaks into the next utterance's pre-roll);
    - in speech (the utterance started BEFORE the duck): the utterance is FROZEN, not cut: the frame's
      audio is appended (the partner may be saying the answer over our beep; losing a real guess is
      worse than some extra audio), but it neither extends the speech (no voiced count, no t_end
      update) nor advances the hangover. After the window the normal voiced/hangover logic resumes, so
      a word spanning the beep stays one utterance. `max_ms` still bounds it. At emit, muted frames
      count towards `min_speech_ms`, so a word started just before the beep is not dropped as a click.
    - `ducked_frames` counts muted frames (cumulative, not cleared by reset()); utterances carry
      `ducked_ms` (muted audio inside them).
    """

    def __init__(self, sr=SR, frame=FRAME, start_ratio=3.0, stop_ratio=1.8, min_start_rms=0.006,
                 min_stop_rms=0.004, start_frames=2, hangover_ms=400, preroll_ms=300,
                 min_speech_ms=250, max_ms=4000, noise_init=0.002):
        self.sr, self.frame = sr, frame
        self.frame_ms = 1000.0 * frame / sr
        self.start_ratio, self.stop_ratio = start_ratio, stop_ratio
        self.min_start_rms, self.min_stop_rms = min_start_rms, min_stop_rms
        self.start_frames = start_frames
        self.hang_frames = max(1, round(hangover_ms / self.frame_ms))
        self.pre_frames = max(0, round(preroll_ms / self.frame_ms))
        self.min_voiced = max(1, round(min_speech_ms / self.frame_ms))
        self.max_frames = max(1, round(max_ms / self.frame_ms))
        self.noise_init = noise_init
        self.ducked_frames = 0  # cumulative muted frames (never reset)
        self.reset()

    def reset(self, keep_noise=True):
        noise = getattr(self, "noise", self.noise_init) if keep_noise else self.noise_init
        self.noise = noise
        self.level = 0.0
        self.in_speech = False
        self._pre = deque(maxlen=self.pre_frames + self.start_frames)
        self._above = 0
        self._frames: list[np.ndarray] = []
        self._voiced = 0
        self._silent = 0
        self._rms_sum = 0.0
        self._ducked = 0  # muted frames inside the current utterance
        self._t_start = self._t_last_voiced = 0.0

    @property
    def start_thr(self):
        return max(self.start_ratio * self.noise, self.min_start_rms)

    @property
    def stop_thr(self):
        return max(self.stop_ratio * self.noise, self.min_stop_rms)

    def feed(self, frame: np.ndarray, t: float, muted: bool = False) -> list[dict]:
        if muted:
            return self._feed_muted(frame, t)
        rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))
        self.level = rms
        out = []
        if not self.in_speech:
            self._pre.append(frame)
            if rms > self.start_thr:
                self._above += 1
            else:
                self._above = 0
                # adaptive floor: fast down, slow up (speech-free frames only)
                a = 0.1 if rms < self.noise else 0.01
                self.noise = (1 - a) * self.noise + a * rms
            if self._above >= self.start_frames:
                self.in_speech = True
                self._frames = list(self._pre)
                self._pre.clear()
                self._voiced = self._above
                self._rms_sum = rms * self._above
                self._silent = 0
                self._t_start = t - self.start_frames * self.frame_ms / 1000.0
                self._t_last_voiced = t
                self._above = 0
            return out
        self._frames.append(frame)
        if rms > self.stop_thr:
            self._silent = 0
            self._voiced += 1
            self._rms_sum += rms
            self._t_last_voiced = t
        else:
            self._silent += 1
        if self._silent >= self.hang_frames:
            out += self._emit(cut=False)
        elif len(self._frames) >= self.max_frames:
            out += self._emit(cut=True)
            self.in_speech, self._t_start, self._t_last_voiced = True, t, t  # keep listening
        return out

    def _feed_muted(self, frame: np.ndarray, t: float) -> list[dict]:
        """One frame inside a duck window (see the class docstring)."""
        self.ducked_frames += 1
        self.level = 0.0
        if not self.in_speech:
            self._above = 0
            self._pre.clear()
            return []
        self._frames.append(frame)
        self._ducked += 1
        if len(self._frames) >= self.max_frames:
            out = self._emit(cut=True)
            self.in_speech, self._t_start, self._t_last_voiced = True, t, t  # keep listening
            return out
        return []

    def _emit(self, cut: bool) -> list[dict]:
        frames, voiced, rms_sum, ducked = self._frames, self._voiced, self._rms_sum, self._ducked
        t_start, t_end = self._t_start, self._t_last_voiced
        self._frames, self._voiced, self._rms_sum, self._silent, self._ducked = [], 0, 0.0, 0, 0
        self.in_speech = False
        if voiced == 0 or voiced + ducked < self.min_voiced:
            return []
        return [dict(audio=np.concatenate(frames).astype(np.float32), t_start=t_start, t_end=t_end,
                     speech_ms=voiced * self.frame_ms, rms=rms_sum / voiced, cut=cut,
                     ducked_ms=ducked * self.frame_ms)]


# --------------------------------------------------------------------------- audio helpers
def resample(x: np.ndarray, sr_in: int, sr_out: int = SR) -> np.ndarray:
    """Linear-interpolation resample (good enough for speech into Whisper's 16 kHz)."""
    if sr_in == sr_out or len(x) == 0:
        return x.astype(np.float32, copy=False)
    n = int(round(len(x) * sr_out / sr_in))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def read_wav(path) -> np.ndarray:
    """16-bit (or 8/32-bit) PCM WAV -> mono float32 at 16 kHz."""
    with wave.open(str(path), "rb") as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[sw]
    x = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    x = (x - 128.0) / 128.0 if sw == 1 else x / float(np.iinfo(dtype).max)
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return resample(x, sr)


def write_wav(path, audio: np.ndarray, sr: int = SR):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def build_prompt(categories) -> str:
    return "Pictionary guesses: " + ", ".join(categories) + "."


# --------------------------------------------------------------------------- listener
class VoiceListener:
    """Always-on mic -> utterances -> text. Thread-safe; never blocks the caller.

    start() opens the mic and loads the model in the background (state "loading" -> "ready").
    set_source("mic" | "loopback") switches the audio source at runtime and keeps the model.
    pause()/resume(): listen only while a round is playing; paused audio is dropped in the callback.
    poll() returns the finished results (non-blocking).
    duck(duration_ms) mutes the VAD while one of our sound effects plays (call it from the game loop).
    transcribe_file()/transcribe() go through the same model synchronously (tests, benchmarks).
    """

    def __init__(self, model_size="tiny.en", categories=(), cpu_threads=2, device=None,
                 download_root=DEFAULT_DOWNLOAD_ROOT, beam_size=1, vad: EnergyVAD | None = None,
                 max_pending=4, verbose=True, no_speech_max=NO_SPEECH_MAX, max_new_tokens=MAX_NEW_TOKENS,
                 source="mic", duck_tail_ms=DUCK_TAIL_MS, max_duck_ms=MAX_DUCK_MS, clock=time.perf_counter):
        if source not in ("mic", "loopback"):
            raise ValueError(f"source must be 'mic' or 'loopback', got {source!r}")
        self.source = source
        self.loopback_name: str | None = None
        self.model_size = model_size
        self.no_speech_max = no_speech_max
        self.max_new_tokens = max_new_tokens
        self.prompt = build_prompt(categories) if categories else None
        self.cpu_threads = int(cpu_threads)
        self.device = device  # sounddevice input device (index or name); None = default
        self.download_root = str(download_root) if download_root else None
        self.beam_size = int(beam_size)
        self.vad = vad or EnergyVAD()
        self.verbose = verbose

        self.state = "off"      # off | loading | ready | error
        self.error: str | None = None
        self.mic_ok = False
        self.listening = False
        self.gen = 0
        self.load_ms: float | None = None
        self.warmup_ms: float | None = None
        self.n_dropped_utts = 0
        self.n_overflows = 0
        self.mic_sr = SR

        self._model = None
        self._model_threads = None
        self._model_lock = threading.Lock()
        self._audio_q: queue.Queue = queue.Queue()
        self._utt_q: queue.Queue = queue.Queue(maxsize=max_pending)
        self.results: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._reset_vad = threading.Event()
        self._stream = None
        self._threads: list[threading.Thread] = []        # VAD + STT workers (survive set_source)
        self._cap_thread: threading.Thread | None = None  # loopback reader (one per capture)
        self._cap_stop = threading.Event()
        self._reset_noise = False  # set_source: the next VAD reset also forgets the noise floor
        # duck(): mute windows [start, end] in capture-clock seconds (the clock of the frame timestamps)
        self._clock = clock
        self.duck_tail_ms = float(duck_tail_ms)
        self.max_duck_ms = float(max_duck_ms)
        self._duck_lock = threading.Lock()
        self._duck_windows: list[tuple[float, float]] = []
        self.duck_count = 0

    # ---------------------------------------------------------------- model
    def load(self):
        """Load (or reload after set_threads) the Whisper model. Blocking; idempotent."""
        with self._model_lock:
            if self._model is not None and self._model_threads == self.cpu_threads:
                return self._model
            # Windows without Developer Mode: the HF cache copies instead of symlinking; just say it once
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            from faster_whisper import WhisperModel  # heavy import: only when voice is used
            t = time.perf_counter()
            self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8",
                                       cpu_threads=self.cpu_threads, num_workers=1,
                                       download_root=self.download_root)
            self._model_threads = self.cpu_threads
            self.load_ms = (time.perf_counter() - t) * 1000.0
            t = time.perf_counter()
            self._run(np.zeros(SR, np.float32))  # first call allocates buffers: keep it out of stats
            self.warmup_ms = (time.perf_counter() - t) * 1000.0
            return self._model

    def set_threads(self, n: int):
        """CTranslate2 fixes its thread count at load: the model is reloaded before the next utterance."""
        self.cpu_threads = max(1, int(n))

    def _run(self, audio: np.ndarray) -> dict:
        segments, _ = self._model.transcribe(
            audio, language="en", beam_size=self.beam_size, best_of=1, temperature=0.0,
            initial_prompt=self.prompt, condition_on_previous_text=False, without_timestamps=True,
            vad_filter=False, max_new_tokens=self.max_new_tokens)
        texts, rejected, nsp, lp = [], [], [], []
        for s in segments:  # the generator does the decoding
            (rejected if s.no_speech_prob > self.no_speech_max else texts).append(s.text.strip())
            nsp.append(s.no_speech_prob)
            lp.append(s.avg_logprob)
        return dict(text=" ".join(t for t in texts if t).strip(),
                    rejected_text=" ".join(t for t in rejected if t).strip(),
                    no_speech_prob=max(nsp) if nsp else None, avg_logprob=min(lp) if lp else None)

    def transcribe(self, audio: np.ndarray) -> dict:
        """16 kHz mono float32 -> dict(text, stt_ms, audio_ms, no_speech_prob, avg_logprob)."""
        self.load()
        with self._model_lock:
            t = time.perf_counter()
            r = self._run(np.asarray(audio, np.float32))
            r["stt_ms"] = (time.perf_counter() - t) * 1000.0
        r["audio_ms"] = 1000.0 * len(audio) / SR
        return r

    def transcribe_file(self, wav_path) -> dict:
        return self.transcribe(read_wav(wav_path))

    # ---------------------------------------------------------------- streaming
    def start(self, listening=False) -> bool:
        """Open the audio source and start the worker threads. Returns False (voice disabled) without one."""
        self._stop.clear()
        self.listening = listening
        if not self._open_capture():
            self.state = "error"
            return False
        self._start_workers()
        return True

    def _open_capture(self) -> bool:
        """Open the capture for `self.source` (mic stream or loopback thread). False + error on failure."""
        return self._start_loopback() if self.source == "loopback" else self._open_mic()

    def _open_mic(self) -> bool:
        try:
            import sounddevice as sd
            try:
                self._stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                                              blocksize=FRAME, device=self.device,
                                              callback=self._callback)
                self.mic_sr = SR
            except Exception:  # device cannot do 16 kHz: open at its native rate and resample
                sr = int(sd.query_devices(self.device, "input")["default_samplerate"])
                self._stream = sd.InputStream(samplerate=sr, channels=1, dtype="float32",
                                              blocksize=int(round(FRAME * sr / SR)),
                                              device=self.device, callback=self._callback)
                self.mic_sr = sr
            self._stream.start()
            self.mic_ok, self.error = True, None
        except Exception as e:  # no mic, no PortAudio, device busy...
            self.error, self.mic_ok = f"no microphone: {e}", False
            self._stream = None
            print(f"WARNING: voice disabled ({self.error})")
            return False
        return True

    def _close_capture(self):
        """Stop the current capture (mic stream or loopback thread); the VAD/STT threads keep running."""
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._cap_thread is not None:
            self._cap_stop.set()
            self._cap_thread.join(timeout=3)
            self._cap_thread = None
        self.mic_ok = False

    def set_source(self, source: str) -> bool:
        """Switch between "mic" and "loopback" at runtime WITHOUT reloading the Whisper model.

        Stops the old capture, bumps `gen` (queued audio, utterances and results of the old source become
        stale: the VAD / STT threads and the app drop anything with an older gen), drains the audio and
        utterance queues, fully resets the VAD (a mic and digital call audio have very different noise
        floors), then opens the new capture. The model and the VAD / STT threads are kept; `listening` is
        unchanged. Returns False if the new source cannot be opened (`error` says why; a later switch can
        recover). Call after start().
        """
        if source not in ("mic", "loopback"):
            raise ValueError(f"source must be 'mic' or 'loopback', got {source!r}")
        if source == self.source and self.mic_ok:
            return True
        self._close_capture()
        self.source = source
        self.gen += 1  # everything still in flight came from the old source
        for q in (self._audio_q, self._utt_q):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        self._reset_noise = True
        self._reset_vad.set()
        if not self._open_capture():
            return False
        if not self._threads and not self._stop.is_set():  # the first source never opened: start now
            self._start_workers()
        return True

    def _start_workers(self):
        self.state = "loading"
        self._threads = [threading.Thread(target=self._segment_loop, name="vad", daemon=True),
                         threading.Thread(target=self._transcribe_loop, name="stt", daemon=True)]
        for th in self._threads:
            th.start()

    def _start_loopback(self) -> bool:
        """Open the default output device in WASAPI loopback mode (lazy import of `soundcard`) and start
        the thread that reads it."""
        try:
            import soundcard as sc
        except ImportError:
            self.mic_ok = False
            self.error = "loopback needs the 'soundcard' package (pip install soundcard)"
            print(f"WARNING: voice disabled ({self.error})")
            return False
        try:
            self._lb_sc = sc
            self._lb_rec = self._open_loopback()
            self.mic_ok, self.error = True, None
        except Exception as e:  # no output device, no WASAPI, not Windows...
            self.error, self.mic_ok = f"no loopback device: {e}", False
            print(f"WARNING: voice disabled ({self.error})")
            return False
        self._cap_stop = threading.Event()  # one per capture thread: an old thread never sees a new event
        self._cap_thread = threading.Thread(target=self._loopback_loop, args=(self._cap_stop,),
                                            name="loopback", daemon=True)
        self._cap_thread.start()
        return True

    def _open_loopback(self):
        """Open (and enter) a recorder on the current default output device."""
        sc = self._lb_sc
        name = str(sc.default_speaker().name)
        mic = sc.get_microphone(id=name, include_loopback=True)
        self.mic_sr = 48000
        self._lb_block = int(round(FRAME * self.mic_sr / SR))
        rec = mic.recorder(samplerate=self.mic_sr, channels=2, blocksize=self._lb_block)
        rec.__enter__()
        self.loopback_name = name
        return rec

    def _feed_native(self, data: np.ndarray, t: float | None = None):
        """(n,) or (n, ch) float block at `mic_sr` -> mono -> the queue the mic callback feeds."""
        if data.ndim > 1:
            data = data.mean(axis=1)
        if self.listening:
            self._audio_q.put_nowait((time.perf_counter() if t is None else t,
                                      np.ascontiguousarray(data, dtype=np.float32), self.gen))

    def _loopback_loop(self, cap_stop: threading.Event | None = None):
        """Read ~30 ms blocks; if the default output changes (headphones plugged in), reopen.
        Ends on stop(), or when `cap_stop` is set (set_source switching away from loopback)."""
        cap_stop = cap_stop or threading.Event()
        rec, last_check = self._lb_rec, time.monotonic()
        while not self._stop.is_set() and not cap_stop.is_set():
            try:
                self._feed_native(rec.record(numframes=self._lb_block))
                if time.monotonic() - last_check > 2.0:
                    last_check = time.monotonic()
                    if str(self._lb_sc.default_speaker().name) != self.loopback_name:
                        rec.__exit__(None, None, None)
                        rec = self._lb_rec = self._open_loopback()
            except Exception as e:
                self.n_overflows += 1
                if self.verbose:
                    print(f"voice: loopback error ({e}); retrying")
                time.sleep(1.0)
                try:
                    rec.__exit__(None, None, None)
                except Exception:
                    pass
                try:
                    rec = self._lb_rec = self._open_loopback()
                except Exception:
                    pass
        try:
            rec.__exit__(None, None, None)
        except Exception:
            pass

    def stop(self):
        self._stop.set()
        self.listening = False
        self._close_capture()
        for th in self._threads:
            th.join(timeout=5)
        self._threads = []
        with self._duck_lock:
            self._duck_windows = []

    def pause(self):
        """Stop listening (audio is dropped in the callback; a half-heard utterance is discarded)."""
        if self.listening:
            self.listening = False
            self._reset_vad.set()

    def resume(self):
        """Start listening; bumps `gen`, so results of older utterances can be recognised as stale."""
        if not self.listening:
            self.gen += 1
            self._reset_vad.set()
            while True:  # utterances from before the pause are stale
                try:
                    self._utt_q.get_nowait()
                except queue.Empty:
                    break
            self.listening = True

    def poll(self) -> list[dict]:
        out = []
        while True:
            try:
                out.append(self.results.get_nowait())
            except queue.Empty:
                return out

    # ---------------------------------------------------------------- ducking (our own sound effects)
    def duck(self, duration_ms: float, now: float | None = None) -> tuple[float, float]:
        """Mute voice activity detection while one of our sound effects plays.

        Frames whose capture time falls in [now, now + duration_ms + duck_tail_ms] cannot start or
        extend an utterance and do not update the noise floor (EnergyVAD.feed(muted=True); an utterance
        already in progress is frozen, not discarded: see EnergyVAD). `now` defaults to the listener's
        clock (time.perf_counter, the same clock as the frame timestamps). Overlapping calls merge into
        one window (max of the end times, never shortened). Windows are absolute times capped at
        `max_duck_ms`, so they expire by themselves: they survive pause/resume/set_source/gen bumps
        (a beep played right before resume() stays muted) but can never mute a later round.
        Thread-safe, O(1)-ish, never blocks the audio thread for more than a list scan. Returns the
        (start, end) window this call covers.
        """
        now = self._clock() if now is None else float(now)
        dur = min(max(0.0, float(duration_ms)), self.max_duck_ms)
        start, end = now, now + (dur + self.duck_tail_ms) / 1000.0
        with self._duck_lock:
            self.duck_count += 1
            # frames up to ~2 s old may still be queued: keep their windows until then
            keep = [w for w in self._duck_windows if w[1] >= now - 2.0]
            merged = []
            for s, e in keep:
                if s <= end and start <= e:  # overlap: merge
                    start, end = min(s, start), max(e, end)
                else:
                    merged.append((s, e))
            merged.append((start, end))
            self._duck_windows = merged
        return start, end

    def is_ducked(self, t: float | None = None) -> bool:
        """True if capture time `t` (default: now) lies inside a duck window."""
        t = self._clock() if t is None else t
        with self._duck_lock:
            return any(s <= t <= e for s, e in self._duck_windows)

    @property
    def ducked_frames(self) -> int:
        """Audio frames muted by duck() so far (cumulative)."""
        return self.vad.ducked_frames

    @property
    def ducked_ms(self) -> float:
        return self.vad.ducked_frames * self.vad.frame_ms

    @property
    def level(self) -> float:
        """Input rms for the UI meter; 0.0 while not listening or ducked (our own beep is not 'voice')."""
        if not self.listening or (self._duck_windows and self.is_ducked()):
            return 0.0
        return self.vad.level

    @property
    def in_speech(self) -> bool:
        """For the UI 'speaking' ring: False while ducked, even if an utterance is frozen inside the VAD."""
        if not (self.listening and self.vad.in_speech):
            return False
        return not (self._duck_windows and self.is_ducked())

    def _callback(self, indata, frames, time_info, status):  # PortAudio thread: keep it minimal
        if status:
            self.n_overflows += 1
        if self.listening:
            self._audio_q.put_nowait((time.perf_counter(), indata[:, 0].copy(), self.gen))

    def _segment_loop(self):
        buf = np.zeros(0, np.float32)
        while not self._stop.is_set():
            if self._reset_vad.is_set():
                self._reset_vad.clear()
                keep, self._reset_noise = not self._reset_noise, False
                self.vad.reset(keep_noise=keep)
                buf = np.zeros(0, np.float32)
            try:
                t, block, gen = self._audio_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if not self.listening or gen != self.gen:
                continue
            buf = self._process_block(buf, t, block, gen)

    def _process_block(self, buf: np.ndarray, t: float, block: np.ndarray, gen: int) -> np.ndarray:
        """Resample a captured block, cut it into 30 ms frames, feed the VAD (muted inside duck windows)
        and queue finished utterances. Returns the leftover samples. VAD thread only."""
        if self.mic_sr != SR:
            block = resample(block, self.mic_sr)
        buf = np.concatenate([buf, block]) if len(buf) else block
        n = len(buf) // FRAME
        with self._duck_lock:  # snapshot: duck() may replace the list from the game loop
            windows = self._duck_windows
        for i in range(n):
            # time of this frame's last sample (t = arrival of the block's last sample)
            t_f = t - (len(buf) - (i + 1) * FRAME) / SR
            muted = bool(windows) and any(s <= t_f <= e for s, e in windows)
            for utt in self.vad.feed(buf[i * FRAME:(i + 1) * FRAME], t_f, muted=muted):
                utt["gen"] = gen
                try:
                    self._utt_q.put_nowait(utt)
                except queue.Full:
                    self.n_dropped_utts += 1
        return buf[n * FRAME:]

    def _transcribe_loop(self):
        try:
            self.load()
        except Exception as e:
            self.state, self.error = "error", f"model load failed: {e}"
            print(f"WARNING: voice disabled ({self.error})")
            return
        self.state = "ready"
        if self.verbose:
            print(f"voice: whisper {self.model_size} ready (load {self.load_ms:.0f} ms, "
                  f"warm-up {self.warmup_ms:.0f} ms, {self.cpu_threads} threads, mic {self.mic_sr} Hz)")
        while not self._stop.is_set():
            try:
                utt = self._utt_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if utt["gen"] != self.gen:
                continue
            try:
                if self._model_threads != self.cpu_threads:
                    self.load()
                r = self.transcribe(utt["audio"])
            except Exception as e:  # keep listening; report the failure as an empty result
                r = dict(text="", stt_ms=0.0, audio_ms=1000.0 * len(utt["audio"]) / SR,
                         rejected_text="", no_speech_prob=None, avg_logprob=None, error=str(e))
            r.update(t_speech_start=utt["t_start"], t_speech_end=utt["t_end"],
                     t_done=time.perf_counter(), rms=utt["rms"], gen=utt["gen"], cut=utt["cut"],
                     speech_ms=utt["speech_ms"], ducked_ms=utt.get("ducked_ms", 0.0))
            self.results.put(r)
