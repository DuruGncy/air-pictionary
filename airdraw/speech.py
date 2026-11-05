"""Always-on local speech-to-text for the friend's spoken guesses (Day 5).

Pipeline (three threads, none of them the camera loop):

  sounddevice callback --(30 ms blocks)--> segmenter thread (EnergyVAD) --(utterances)-->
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

Result dicts on `results` (see VoiceListener.poll):
  text, t_speech_start, t_speech_end, t_done (time.perf_counter() seconds), stt_ms (model time),
  audio_ms (utterance length incl. pre-roll/hangover), rms (mean speech rms), gen (listening
  generation, bumped by every resume(): results from an older round can be ignored),
  no_speech_prob, avg_logprob, rejected_text (segments dropped as no-speech, see NO_SPEECH_MAX),
  cut (True when the 4 s max length forced the split).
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

SR = 16000
FRAME = 480  # 30 ms at 16 kHz
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DOWNLOAD_ROOT = ROOT / "models" / "whisper"
# Hallucination guards (measured Day 5 with SAPI audio): a steady 100 Hz hum made base.en, primed by
# the category prompt, output "The sun, the sun, ..." (no_speech_prob 0.945, 6.6 s of decoding).
# Real speech stayed <= 0.25. Segments above NO_SPEECH_MAX are dropped (Whisper's own default
# threshold, but here without its avg_logprob condition: the repeated prompt word is "confident").
# MAX_NEW_TOKENS caps a runaway repetition loop; a spoken guess (<= 4 s) is far shorter.
NO_SPEECH_MAX = 0.6
MAX_NEW_TOKENS = 32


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
        self._t_start = self._t_last_voiced = 0.0

    @property
    def start_thr(self):
        return max(self.start_ratio * self.noise, self.min_start_rms)

    @property
    def stop_thr(self):
        return max(self.stop_ratio * self.noise, self.min_stop_rms)

    def feed(self, frame: np.ndarray, t: float) -> list[dict]:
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

    def _emit(self, cut: bool) -> list[dict]:
        frames, voiced, rms_sum = self._frames, self._voiced, self._rms_sum
        t_start, t_end = self._t_start, self._t_last_voiced
        self._frames, self._voiced, self._rms_sum, self._silent = [], 0, 0.0, 0
        self.in_speech = False
        if voiced < self.min_voiced:
            return []
        return [dict(audio=np.concatenate(frames).astype(np.float32), t_start=t_start, t_end=t_end,
                     speech_ms=voiced * self.frame_ms, rms=rms_sum / voiced, cut=cut)]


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
    pause()/resume(): listen only while a round is playing; paused audio is dropped in the callback.
    poll() returns the finished results (non-blocking).
    transcribe_file()/transcribe() go through the same model synchronously (tests, benchmarks).
    """

    def __init__(self, model_size="tiny.en", categories=(), cpu_threads=2, device=None,
                 download_root=DEFAULT_DOWNLOAD_ROOT, beam_size=1, vad: EnergyVAD | None = None,
                 max_pending=4, verbose=True, no_speech_max=NO_SPEECH_MAX, max_new_tokens=MAX_NEW_TOKENS):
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
        self._threads: list[threading.Thread] = []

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
        """Open the mic and start the worker threads. Returns False (voice disabled) without a mic."""
        self._stop.clear()
        self.listening = listening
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
            self.mic_ok = True
        except Exception as e:  # no mic, no PortAudio, device busy...
            self.state, self.error, self.mic_ok = "error", f"no microphone: {e}", False
            self._stream = None
            print(f"WARNING: voice disabled ({self.error})")
            return False
        self.state = "loading"
        self._threads = [threading.Thread(target=self._segment_loop, name="vad", daemon=True),
                         threading.Thread(target=self._transcribe_loop, name="stt", daemon=True)]
        for th in self._threads:
            th.start()
        return True

    def stop(self):
        self._stop.set()
        self.listening = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        for th in self._threads:
            th.join(timeout=5)
        self._threads = []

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

    @property
    def level(self) -> float:
        return self.vad.level if self.listening else 0.0

    @property
    def in_speech(self) -> bool:
        return self.listening and self.vad.in_speech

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
                self.vad.reset()
                buf = np.zeros(0, np.float32)
            try:
                t, block, gen = self._audio_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if not self.listening or gen != self.gen:
                continue
            if self.mic_sr != SR:
                block = resample(block, self.mic_sr)
            buf = np.concatenate([buf, block]) if len(buf) else block
            n = len(buf) // FRAME
            for i in range(n):
                # time of this frame's last sample (t = arrival of the block's last sample)
                t_f = t - (len(buf) - (i + 1) * FRAME) / SR
                for utt in self.vad.feed(buf[i * FRAME:(i + 1) * FRAME], t_f):
                    utt["gen"] = gen
                    try:
                        self._utt_q.put_nowait(utt)
                    except queue.Full:
                        self.n_dropped_utts += 1
            buf = buf[n * FRAME:]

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
                     speech_ms=utt["speech_ms"])
            self.results.put(r)
