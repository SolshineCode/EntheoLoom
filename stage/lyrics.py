"""Lyrics (experimental, off by default): the words of the last few sung or spoken phrases, as text.

`LyricsListener.feed(chunk16k, voice_on)` is called by `stage.voice.VoiceDetector` on its worker thread with every
32 ms chunk of 16 kHz audio and the voice gate. While it is switched on it keeps audio only while a voice is heard
(plus a short lead-in), and when the phrase ends (the gate has been closed for `end_gap` seconds, or the phrase reached
`max_phrase` seconds) it hands the phrase to its own worker thread, which turns it into text with a local speech
model and keeps the last few lines. `packet()` is the live packet's `lyrics`: `{on, status, lines: [...]}`.

Privacy: the audio never leaves this computer. Nothing is written to disk, the phrase buffer is thrown away as soon
as it was transcribed (or the feature is switched off), and only the last `keep` lines of text are held in memory.

The speech model is optional. With the `faster-whisper` package installed the default transcriber loads its `tiny`
model on the CPU (int8) the first time a phrase is ready; the package fetches that model from the internet once,
on that first use, and only when lyrics were switched on. Without the package the status says what to install and
nothing else happens. Tests inject `transcriber` (a function: float32 16 kHz array -> text) and `threaded=False`.

What it never does: block the voice worker (a phrase that arrives while two are already waiting replaces the older
one), raise into the show, or run on the GPU.
"""
from __future__ import annotations

import collections
import threading

import numpy as np

RATE = 16000
INSTALL_HINT = "Lyrics need one more package: pip install faster-whisper (the first use downloads a small speech model)"
MAX_LINE = 200


def whisper_transcriber(model="tiny"):
    """A transcriber backed by faster-whisper on the CPU (int8). Raises ImportError when it is not installed."""
    from faster_whisper import WhisperModel
    wm = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=2)

    def run(audio):
        segments, _ = wm.transcribe(audio, beam_size=1, vad_filter=False, condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segments).strip()
    return run


def clean_line(text):
    """One line of text for the packet: a str, whitespace collapsed, control characters removed, cut to MAX_LINE."""
    if not isinstance(text, str):
        return ""
    t = " ".join("".join(ch if ch.isprintable() else " " for ch in text).split())
    return t[:MAX_LINE]


class LyricsListener:
    """See the module docstring.

    transcriber   fn(audio float32 at 16 kHz) -> str, or None for the default (faster-whisper, loaded lazily)
    keep          how many lines `packet()` shows (newest last)
    min_phrase    a phrase shorter than this (seconds of voice) is thrown away
    max_phrase    a phrase is cut and sent after this many seconds
    end_gap       seconds the voice gate must stay closed for the phrase to count as finished
    lead_in       seconds of audio from just before the gate opened that go with the phrase
    """

    def __init__(self, transcriber=None, enabled=False, keep=4, min_phrase=0.5, max_phrase=15.0, end_gap=0.6, lead_in=0.3,
                 threaded=True, transcriber_factory=None):
        self._transcribe = transcriber
        self._factory = transcriber_factory or whisper_transcriber
        self.enabled = bool(enabled)
        self.keep = max(1, int(keep))
        self.min_n, self.max_n = int(min_phrase * RATE), int(max_phrase * RATE)
        self.end_n, self.lead_n = int(end_gap * RATE), int(lead_in * RATE)
        self._threaded = bool(threaded)
        self._lines = collections.deque(maxlen=self.keep)
        self._lead = collections.deque()               # chunks from before the gate opened
        self._lead_len = 0
        self._parts, self._len, self._voiced, self._quiet = [], 0, 0, 0
        self._jobs = collections.deque(maxlen=2)       # finished phrases waiting for the worker (oldest replaced)
        self._wake, self._stop = threading.Event(), threading.Event()
        self._thread = None
        self._state = "off" if not enabled else "listening"
        self._detail = ""
        self.phrases = 0                               # phrases handed to the transcriber
        self.dropped = 0                               # phrases replaced before they were transcribed

    # ---- voice worker thread -------------------------------------------------------------------------------
    def feed(self, chunk, voice_on):
        if not self.enabled or self._state == "unavailable":
            return
        if voice_on:
            if not self._parts:
                self._parts, self._len = list(self._lead), self._lead_len
                self._lead.clear()
                self._lead_len = 0
            self._parts.append(chunk)
            self._len += chunk.size
            self._voiced += chunk.size
            self._quiet = 0
            if self._len >= self.max_n:
                self._finish()
        elif self._parts:
            self._parts.append(chunk)
            self._len += chunk.size
            self._quiet += chunk.size
            if self._quiet >= self.end_n:
                self._finish()
        else:
            self._lead.append(chunk)
            self._lead_len += chunk.size
            while self._lead and self._lead_len - self._lead[0].size >= self.lead_n:
                self._lead_len -= self._lead.popleft().size

    def _finish(self):
        parts, voiced = self._parts, self._voiced
        self._parts, self._len, self._voiced, self._quiet = [], 0, 0, 0
        if voiced < self.min_n:
            return
        if len(self._jobs) == self._jobs.maxlen:
            self.dropped += 1
        self._jobs.append(np.concatenate(parts).astype(np.float32, copy=False))
        if not self._threaded:
            self.process_pending()
            return
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="stage-lyrics", daemon=True)
            self._thread.start()
        self._wake.set()

    # ---- lyrics worker thread ------------------------------------------------------------------------------
    def _run(self):
        while not self._stop.is_set():
            self._wake.wait(0.5)
            self._wake.clear()
            self.process_pending()

    def process_pending(self):
        while self._jobs and self.enabled and self._state != "unavailable":
            try:
                audio = self._jobs.popleft()
            except IndexError:
                return
            try:
                if self._transcribe is None:
                    self._state, self._detail = "loading", "loading the speech model"
                    self._transcribe = self._factory()
                self._state, self._detail = "transcribing", ""
                self.phrases += 1
                line = clean_line(self._transcribe(audio))
            except ImportError:
                self._state, self._detail = "unavailable", INSTALL_HINT
                self._jobs.clear()
                return
            except Exception as ex:   # noqa: BLE001  one bad phrase (or a model that cannot load) never stops the show
                if self._transcribe is None:
                    self._state, self._detail = "unavailable", f"The speech model could not be loaded ({type(ex).__name__}: {str(ex)[:120]})"
                    self._jobs.clear()
                    return
                line = ""
            del audio
            if line and self.enabled:
                self._lines.append(line)
            self._state, self._detail = "listening", ""

    # ---- any thread ----------------------------------------------------------------------------------------
    def set_enabled(self, on):
        on = bool(on)
        if on == self.enabled:
            return
        self.enabled = on
        self._parts, self._len, self._voiced, self._quiet = [], 0, 0, 0
        self._lead.clear()
        self._lead_len = 0
        self._jobs.clear()
        if not on:
            self._lines.clear()
            self._state, self._detail = "off", ""
        elif self._state != "unavailable":
            self._state, self._detail = "listening", ""

    def lines(self):
        return list(self._lines)

    def packet(self):
        """{on, status, detail, lines}: `lines` holds the last few phrases, oldest first; empty while off."""
        return dict(on=self.enabled, status=self._state if self.enabled else "off", detail=self._detail if self.enabled else "",
                    lines=self.lines() if self.enabled else [])

    def close(self):
        self._stop.set()
        self._wake.set()
