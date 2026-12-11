"""Voice as a sound source: is someone singing or speaking in the music right now?

`VoiceDetector` takes the mono blocks the `Analyzer` already has (`push`, on the capture thread: one append to a
bounded queue, nothing else), and on its own worker thread resamples them to 16 kHz, runs a small voice activity
model on 512-sample chunks (32 ms) and publishes three smoothed numbers:

    voice         0..1, the model's probability after attack / release smoothing
    voice_on      0 or 1, a gate with hysteresis (on at `on`, off again below `off`)
    voice_start   a meter pulse (1 falling to 0 over 120 ms) each time the gate opens after at least `start_gap`
                  seconds without a voice; `voice_start_n` counts those, like the drum onset counters

The model is Silero VAD (MIT licence) run with onnxruntime on the CPU, one thread. Both are optional: when the
`onnxruntime` package or the model file is missing the detector reports `unavailable` with a sentence that says what to
install, and every feature reads 0. It never raises into the show. Loading happens on the worker thread, the first time
audio arrives.

What it never does: block the capture or the render thread. `push` drops the oldest waiting block when the worker is
behind (`dropped` counts samples) and `features()` reads an immutable snapshot. Digital silence skips the model.

`listeners`: callables fn(chunk16k, voice_on) called on the worker thread with every 512-sample chunk (float32, 16 kHz)
and the gate after it. `stage.lyrics.LyricsListener.feed` subscribes here. A listener that raises is dropped from that
chunk only.

Tests inject `model_factory` (a function returning `model(chunk) -> probability`, with an optional `reset()`), and
`threaded=False`, which makes `push` analyse on the calling thread so results are deterministic.
"""
from __future__ import annotations

import collections
import importlib.util
import math
import os
import threading
import time

import numpy as np

RATE = 16000                 # what the model hears
CHUNK = 512                  # samples per model step at 16 kHz (32 ms)
CONTEXT = 64                 # samples of the previous chunk the model is given in front of each chunk
CHUNK_DT = CHUNK / RATE
PULSE_TIME = 0.12
VOICE_KEYS = ("voice", "voice_on", "voice_start", "voice_start_n")
ZERO = {"voice": 0.0, "voice_on": 0.0, "voice_start": 0.0, "voice_start_n": 0.0}
INSTALL_HINT = "Voice detection needs two small packages: pip install onnxruntime, then pip install --no-deps silero-vad"


def find_silero_model():
    """Path of the Silero VAD ONNX file from the installed `silero_vad` package (the package is not imported, so
    torch is never loaded), or None."""
    try:
        spec = importlib.util.find_spec("silero_vad")
    except (ImportError, ValueError):
        spec = None
    if spec is None or not spec.origin:
        return None
    path = os.path.join(os.path.dirname(spec.origin), "data", "silero_vad.onnx")
    return path if os.path.isfile(path) else None


class SileroOnnx:
    """Silero VAD through onnxruntime, CPU only, one thread. `model(chunk)` takes 512 float32 samples at 16 kHz and
    returns the probability of voice in them. The model keeps a recurrent state between calls; `reset()` clears it."""

    def __init__(self, path=None):
        import onnxruntime as ort                      # ImportError here means "not installed"
        path = path or find_silero_model()
        if not path:
            raise FileNotFoundError("the Silero VAD model file was not found")
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        self._sess = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
        self._sr = np.array(RATE, dtype=np.int64)
        self._x = np.zeros((1, CONTEXT + CHUNK), dtype=np.float32)
        self.reset()

    def reset(self):
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._x[:] = 0.0

    def __call__(self, chunk):
        x = self._x
        x[0, :CONTEXT] = x[0, CHUNK:]                 # the tail of the previous chunk
        x[0, CONTEXT:] = chunk
        out, self._state = self._sess.run(None, {"input": x, "state": self._state, "sr": self._sr})
        return float(out[0, 0])


def default_model_factory():
    return SileroOnnx()


class Resampler:
    """Streaming mono resampler to `rate_out`: a windowed-sinc low-pass (when going down) and linear interpolation,
    with the filter tail and the read position carried between blocks, so chunking does not change the result."""

    def __init__(self, rate_in, rate_out=RATE):
        self.rate_in, self.rate_out = float(rate_in), float(rate_out)
        self.step = self.rate_in / self.rate_out
        self.same = abs(self.step - 1.0) < 1e-9
        self.h = None
        if self.step > 1.0:
            n = 2 * int(math.ceil(8 * self.step)) + 1
            k = np.arange(n) - (n - 1) / 2.0
            h = np.sinc(0.9 * k / self.step) * np.hanning(n + 2)[1:-1]
            self.h = (h / h.sum()).astype(np.float64)
            self.tail = np.zeros(n - 1)
        self.pos = 0.0                                 # read position in the filtered stream, relative to this block
        self.last = 0.0                                # the filtered sample just before this block

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float64)
        if self.same or x.size == 0:
            return x.astype(np.float32)
        if self.h is not None:
            buf = np.concatenate((self.tail, x))
            y = np.convolve(buf, self.h, mode="valid")
            self.tail = buf[buf.size - (self.h.size - 1):]
        else:
            y = x
        n = y.size
        count = int(math.floor((n - 1 - self.pos) / self.step)) + 1 if self.pos <= n - 1 else 0
        p = self.pos + self.step * np.arange(max(count, 0))
        z = np.concatenate(((self.last,), y))
        out = np.interp(p + 1.0, np.arange(z.size), z)
        self.pos = self.pos + self.step * max(count, 0) - n
        self.last = float(y[-1])
        return out.astype(np.float32)


class VoiceSmoother:
    """Probability -> (voice, voice_on, started). Pure and deterministic; `step(p, dt)` once per model chunk.

    attack / release   time constants (seconds) of the smoothed value going up / down
    on / off           the gate opens when the smoothed value reaches `on` and closes below `off`
    hold               the gate stays open at least this long after it last saw `on` (bridges a breath)
    start_gap          `started` is True on the step the gate opens after at least this many seconds closed
                       (the very first voice counts: before it there was none)
    """

    def __init__(self, attack=0.06, release=0.30, on=0.5, off=0.35, hold=0.25, start_gap=2.0):
        self.attack, self.release = float(attack), float(release)
        self.on, self.off = float(on), float(min(off, on))
        self.hold, self.start_gap = float(hold), float(start_gap)
        self.reset()

    def reset(self):
        self.value, self.gate = 0.0, False
        self._closed_for, self._since_on = math.inf, math.inf

    def step(self, p, dt):
        p = float(p) if isinstance(p, (int, float, np.floating)) and math.isfinite(p) else 0.0
        p = min(max(p, 0.0), 1.0)
        dt = max(float(dt), 0.0)
        tau = self.attack if p > self.value else self.release
        self.value = p if tau <= 0.0 else self.value + (p - self.value) * (1.0 - math.exp(-dt / tau))
        started = False
        if self.value >= self.on:
            self._since_on = 0.0
        else:
            self._since_on += dt
        if not self.gate:
            if self.value >= self.on:
                self.gate = True
                started = self._closed_for >= self.start_gap
                self._closed_for = 0.0
            else:
                self._closed_for += dt
        elif self.value < self.off and self._since_on >= self.hold:
            self.gate = False
            self._closed_for = 0.0
        return self.value, self.gate, started


class _Snap:
    __slots__ = ("voice", "on", "starts", "start_wall", "wall")

    def __init__(self, voice, on, starts, start_wall, wall):
        self.voice, self.on, self.starts, self.start_wall, self.wall = voice, on, starts, start_wall, wall


class VoiceDetector:
    """See the module docstring.

    model_factory   () -> model; default loads Silero VAD with onnxruntime (CPU). Called on the worker thread.
    queue_blocks    how many pushed blocks may wait for the worker; the oldest is dropped beyond that
    stale_after     seconds without a model result after which the values fall to 0 (time constant 0.2 s)
    silence_rms     a 16 kHz chunk quieter than this skips the model and counts as no voice
    threaded        False: analyse inside `push` (tests)
    """

    def __init__(self, model_factory=None, queue_blocks=48, stale_after=0.5, silence_rms=1e-4, threaded=True,
                 now=time.monotonic, enabled=True, **smoothing):
        self._factory = model_factory or default_model_factory
        self._max = max(1, int(queue_blocks))
        self._q = collections.deque()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = None
        self._threaded = bool(threaded)
        self._now = now
        self.stale_after, self.silence_rms = float(stale_after), float(silence_rms)
        self.smoother = VoiceSmoother(**smoothing)
        self.enabled = bool(enabled)
        self.listeners = []
        self.dropped = 0                               # samples dropped because the worker was behind
        self.chunks = 0                                # model chunks analysed
        self.last_ms = 0.0                             # cost of the newest block on the worker
        self._state, self._detail = "off", "waiting for sound"
        self._model = None
        self._rs = None
        self._buf = np.zeros(0, dtype=np.float32)
        self._starts = 0
        self._start_wall = None
        self._snap = _Snap(0.0, False, 0, None, float(now()))

    # ---- capture thread ------------------------------------------------------------------------------------
    def push(self, mono, sample_rate):
        """One block of mono float samples in -1..1 (the caller must not change the array afterwards). Returns at
        once: the block waits for the worker, and the oldest waiting block is dropped when the worker is behind."""
        if not self.enabled or self._state == "unavailable":
            return
        q = self._q
        if len(q) >= self._max:
            try:
                self.dropped += q.popleft()[0].size
            except IndexError:
                pass
        q.append((mono, sample_rate))
        if not self._threaded:
            self.process_pending()
            return
        if self._thread is None:
            self._start()
        self._wake.set()

    def _start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="stage-voice", daemon=True)
        self._thread.start()

    # ---- worker thread -------------------------------------------------------------------------------------
    def _load(self):
        if self._model is not None or self._state == "unavailable":
            return self._model is not None
        self._state, self._detail = "loading", "loading the voice model"
        try:
            self._model = self._factory()
        except Exception as ex:   # noqa: BLE001  not installed, no model file, a broken install: the feature is off
            missing = isinstance(ex, (ImportError, FileNotFoundError))
            self._state = "unavailable"
            self._detail = INSTALL_HINT if missing else f"The voice model could not be loaded ({type(ex).__name__}: {str(ex)[:120]})"
            self._q.clear()
            return False
        self._state, self._detail = "ready", "listening for a voice"
        return True

    def _run(self):
        if not self._load():
            return
        while not self._stop.is_set():
            self._wake.wait(0.5)
            self._wake.clear()
            self.process_pending()
            if self._state == "unavailable":
                return

    def process_pending(self):
        """Analyse every waiting block (worker thread, or the caller when `threaded=False`)."""
        if self._model is None and not self._load():
            return
        q = self._q
        while q:
            try:
                mono, sr = q.popleft()
            except IndexError:
                return
            if not self.enabled:
                continue
            t0 = time.perf_counter()
            try:
                self._block(mono, sr)
            except Exception as ex:   # noqa: BLE001  a model error must never reach the show: the feature goes off
                self._state, self._detail = "unavailable", f"The voice model stopped ({type(ex).__name__}: {str(ex)[:120]})"
                q.clear()
                self.smoother.reset()
                self._publish(0.0, False)
                return
            self.last_ms = (time.perf_counter() - t0) * 1000.0

    def _block(self, mono, sr):
        rs = self._rs
        if rs is None or rs.rate_in != float(sr):
            rs = self._rs = Resampler(sr)
            self._buf = np.zeros(0, dtype=np.float32)
        x = rs(mono)
        buf = np.concatenate((self._buf, x)) if self._buf.size else x
        pos = 0
        while buf.size - pos >= CHUNK:
            chunk = buf[pos:pos + CHUNK]
            pos += CHUNK
            if float(np.sqrt(np.dot(chunk, chunk) / CHUNK)) < self.silence_rms:
                p = 0.0
            else:
                p = self._model(chunk)
            v, on, started = self.smoother.step(p, CHUNK_DT)
            self.chunks += 1
            if started:
                self._starts += 1
                self._start_wall = float(self._now())
            self._publish(v, on)
            for fn in list(self.listeners):
                try:
                    fn(chunk, on)
                except Exception:   # noqa: BLE001
                    pass
        self._buf = buf[pos:].copy()

    def _publish(self, v, on):
        self._snap = _Snap(float(v), bool(on), self._starts, self._start_wall, float(self._now()))

    # ---- any thread ----------------------------------------------------------------------------------------
    def features(self):
        """{voice, voice_on, voice_start, voice_start_n}: read-only, never waits."""
        s = self._snap
        if not self.enabled:
            return dict(ZERO, voice_start_n=float(s.starts))
        t = float(self._now())
        idle = max(0.0, t - s.wall)
        stale = idle > self.stale_after
        fade = math.exp(-(idle - self.stale_after) / 0.2) if stale else 1.0
        pulse = 0.0
        if s.start_wall is not None:
            pulse = max(0.0, 1.0 - max(0.0, t - s.start_wall) / PULSE_TIME)
        return {"voice": min(max(s.voice * fade, 0.0), 1.0), "voice_on": 1.0 if (s.on and not stale) else 0.0,
                "voice_start": pulse, "voice_start_n": float(s.starts)}

    def status(self):
        """{state: off | loading | ready | unavailable | disabled, detail: a sentence}."""
        if not self.enabled:
            return dict(state="disabled", detail="Voice detection is switched off in Setup")
        return dict(state=self._state, detail=self._detail)

    def set_enabled(self, on):
        self.enabled = bool(on)
        if not self.enabled:
            self._q.clear()
            self.smoother.reset()
            self._publish(0.0, False)

    def close(self):
        self._stop.set()
        self._wake.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=1.0)
        self._thread = None
