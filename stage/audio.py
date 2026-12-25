"""Sound analysis for Stage: band energies, drum onsets, silence and a tempo suggestion, plus a thin loopback capture.

This module turns audio samples into a small dict of control signals that the rest of Stage can use to drive
parameters. `Analyzer` is pure numpy and never touches a device. `LoopbackSource` is a separate, thin class that
captures what the laptop is playing and feeds an Analyzer from its own thread. It is not a mixer or a recorder.
The tempo it reports is a suggestion only: the program's clock lives in stage.clock and follows the performer's
tap. It does not import from the old live_visuals.py or soundtags.py; the loopback idea is copied from
live_visuals.py (2026-12) in plain form.

Contract of `Analyzer.features()`:
  * It is read-only. Any number of readers (render loop, a browser meter poll, a second output) may call it at
    any rate and none of them consumes anything from the others.
  * Bands, `level`, `flux`, `silence`, `stale`, `tempo_confidence`, `beat_phase_est` are floats in 0..1.
    `tempo` is in BPM (0.0 while there is no estimate).
  * Onsets come as counters: `kick_n`, `snare_n`, `hat_n`, `onset_n` are floats holding whole numbers that never
    decrease. A consumer remembers the last value it saw and treats an increase as "an onset happened since I
    looked" (the difference is how many). `onset_count(name)` returns the same numbers as ints.
  * `kick`, `snare`, `hat`, `onset` are meter pulses: 1.0 at the onset, falling linearly to 0 over about 120 ms of
    wall time (`now()` of the Analyzer). They are for drawing, not for edge detection.
  * Wall time matters: time since the last `feed` is measured with the injectable `now` (default
    time.monotonic). After 150 ms without samples `stale` is 1.0 and every band, level, flux, pulse and the tempo
    confidence decays toward 0 (time constant about 200 ms); after 2 s without samples `silence` is 1.0.
  * While `silence` is 1.0 all band values are 0 (automatic gain would otherwise amplify hiss).
  * `voice` (0..1), `voice_on` (0 or 1), `voice_start` (a meter pulse) and `voice_start_n` (a counter like the onset
    counters) come from an attached `stage.voice.VoiceDetector` (`Analyzer(voice=...)` or `analyzer.voice = ...`).
    `feed` hands it each mono block with one queue append; the model runs on the detector's own thread. With no
    detector, or when its model is not installed, the four keys are 0.

Input rules for `feed`: mono 1-D, or 2-D with channels averaged. For 2-D the longer axis is time, so (n, ch) and
(ch, n) both work; if the axes are equal length the first axis is time. Integer dtypes are scaled to -1..1 by
their full range. Float input whose largest absolute value in a chunk exceeds 2.0 is assumed to hold int16
values and is scaled by 1/32768; anything else is clipped to -1..1. NaN and inf become 0.

Processing is hop-synchronous: the bands are computed every `hop` samples on the last `block` samples, and the
onset detector runs every 256 samples (at 48 kHz; 5.3 ms) on the last 1024, so for chunks within the per-feed cap
the result does not depend on how the input was chunked. A single `feed` processes at most about `max_feed`
seconds (default 0.1) of the newest audio: older backlog is dropped and counted in `Analyzer.dropped` (samples);
the beat goes on over what was left out (`Analyzer.skipped`).
Results are computed under one lock and published as an immutable snapshot, so `features()`, `spectrum()` and
`onset_count()` never wait for analysis.

Onset detector (2026-12-06 rework, measured against annotated recordings: see stage/tools/drumeval.py):
  1. Onset strength: every onset hop a 1024-point Hann FFT is taken, its magnitude normalised by a slow running
     peak of the input level (the same 10 s automatic gain idea as the bands) and log-compressed,
     L = log(1 + 100 * |X| / ref). Per band of 14 log-spaced bands from 30 Hz to 16 kHz the detector computes the
     half-wave rectified spectral flux against the frame two hops back after a 3-bin maximum filter (SuperFlux:
     vibrato and slow pitch glides do not count as onsets), the band's level above its own 0.4 s average, and the
     flux divided by its own recent mean and spread (an adaptive threshold per band: a dense distorted guitar or a
     busy mix raises the bar in its bands only), plus the overall frame level.
  2. Classes from spectral shape: the last frames of those 43 numbers (the current one and 1, 2 and 4 hops back)
     go into a small classifier (one hidden layer of 24 units, about 4.2k weights, trained with
     `python -m stage.tools.drumeval train` on the development half of the ground truth). It outputs one
     probability per class from the joint shape across bands, so a kick's click does not fire a snare and a
     sustained pad or guitar, which has no flux, fires nothing. The three outputs are independent sigmoids, not
     a choice of one: a clap landing on a kick (beats 2 and 4 in house and trance) fires both.
  3. Decision: a class fires when its probability crosses its threshold (`kick_threshold`, `snare_threshold`,
     `hat_threshold`), it has fallen below 0.6 of the threshold since it last fired, `min_gap` has passed, the
     input is above the noise floor, and its own bands show some flux (`ON_GATES`: anything from 30 Hz to 4.8 kHz
     for the kick, whose first 50 ms in a club mix are its pitch sweep and click rather than sub, 1.4-7 kHz for
     the snare, 4.8-16 kHz for the hat), so the classifier cannot invent a class from nothing.
  Latency: an onset is counted a median 6 to 18 ms (90th percentile 15 to 27 ms) after the annotated time,
  measured at the end of the 512-sample block in which the counter rose, so the 10.7 ms block is included.
  Cost: 0.4 to 0.9 ms per 512-sample feed depending on how busy the laptop is (the pre-rework detector measured
  0.5 to 0.7 ms in the same conditions); the band FFT and the onset FFT are shared when they fall on the same
  sample.

Tempo (an assist, never drives the clock): the onset probabilities (kick 1, snare 0.6, hat 0.3) are kept for the
last 8 s at about 94 frames per second; about once a second its autocorrelation is scored by a comb over 60 to 200 BPM with a
mild preference around 120 BPM, and the beat phase is the comb's best alignment. `tempo_confidence` combines how
periodic the onsets are with how stable the estimate has been over the last estimates. It does not detect octave
errors: above about 160 BPM the estimate tends to read half the tempo with full confidence.
"""
from __future__ import annotations

import base64
import threading
from collections import deque
import time

import numpy as np

COUNTER_KEYS = ["kick_n", "snare_n", "hat_n", "onset_n"]
TEMPO_KEYS = ["tempo", "tempo_confidence", "beat_phase_est"]
# voice (stage.voice.VoiceDetector, optional): all 0 when no detector is attached or its model is not installed
VOICE_KEYS = ["voice", "voice_on", "voice_start", "voice_start_n"]
FEATURE_KEYS = (["level", "low", "mid", "high"] + [f"band{i}" for i in range(8)]
                + ["kick", "snare", "hat", "onset", "flux", "silence", "stale"] + COUNTER_KEYS + TEMPO_KEYS + VOICE_KEYS)
ONSET_NAMES = ("kick", "snare", "hat", "onset")
DRUMS = ("kick", "snare", "hat")
BAND_KEYS = ["low", "mid", "high"] + [f"band{i}" for i in range(8)]

# broad bands (Hz) and the overall range of the eight log bands
BROAD = ((40.0, 150.0), (200.0, 2500.0), (2500.0, 16000.0))
LOG_LO, LOG_HI, N_LOG = 40.0, 16000.0, 8
EQ_LO_HZ, EQ_HI_HZ, EQ_BINS = 20.0, 20000.0, 64

# onset detector: band edges (Hz), frames of context the live classifier sees (0 = current, k = k hops back)
ON_EDGES = (30.0, 70.0, 120.0, 180.0, 270.0, 400.0, 600.0, 900.0, 1400.0, 2100.0, 3200.0, 4800.0, 7000.0,
            10000.0, 16000.0)
ON_GAMMA = 100.0
LIVE_CONTEXT = (0, 1, 2, 4)
# evidence gates: a class may fire only if the mean flux over its onset bands, in the current or the previous
# frame, reaches this value (onset band index range, minimum). They stop the classifier from extrapolating on
# frames with no energy change where the class lives (for example a "hat" on the first frame of a pure sub kick).
ON_GATES = ((0, 12, 0.02), (8, 13, 0.03), (11, 14, 0.04))
# the beat prior may lower the kick threshold only when the low end (30-600 Hz) itself shows an onset
PRIOR_LOW = (0, 7, 0.08)


def evidence(F):
    """(frames, 3) booleans: which classes have enough flux in their bands, from onset features (frames, width)
    with each row's previous frame taken into account."""
    F = np.atleast_2d(F)
    out = np.zeros((F.shape[0], 3), dtype=bool)
    for i, (a, b, g) in enumerate(ON_GATES):
        m = F[:, a:b].mean(axis=1)
        m = np.maximum(m, np.concatenate(((0.0,), m[:-1])))
        out[:, i] = m >= g
    return out


def _band_matrix(freqs, sample_rate=None):
    """(11, nbins) summing matrix: rows 0-2 low/mid/high, rows 3-10 the log bands.

    A band narrower than the bin spacing uses the nearest bin, but only if it lies below Nyquist; a band that
    starts at or above Nyquist stays an all-zero row (it reads 0 instead of duplicating the last bin).
    """
    nyq = float(sample_rate) / 2.0 if sample_rate else float(freqs[-1])
    edges = np.geomspace(LOG_LO, LOG_HI, N_LOG + 1)
    ranges = list(BROAD) + [(edges[i], edges[i + 1]) for i in range(N_LOG)]
    m = np.zeros((len(ranges), len(freqs)))
    for r, (lo, hi) in enumerate(ranges):
        if lo >= nyq:
            continue
        sel = (freqs >= lo) & (freqs < hi)
        if not sel.any():
            sel[int(np.argmin(np.abs(freqs - 0.5 * (lo + min(hi, nyq)))))] = True
        m[r, sel] = 1.0
    return m




def _eq_matrix(freqs, sample_rate=None):
    """(EQ_BINS, nbins) summing matrix: 64 log-spaced EQ bands from 20 Hz to 20 kHz."""
    nyq = float(sample_rate) / 2.0 if sample_rate else float(freqs[-1])
    edges = np.geomspace(EQ_LO_HZ, EQ_HI_HZ, EQ_BINS + 1)
    m = np.zeros((EQ_BINS, len(freqs)))
    for r in range(EQ_BINS):
        lo, hi = float(edges[r]), float(edges[r + 1])
        if lo >= nyq:
            continue
        sel = (freqs >= lo) & (freqs < hi)
        if not sel.any():
            sel[int(np.argmin(np.abs(freqs - 0.5 * (lo + min(hi, nyq)))))] = True
        m[r, sel] = 1.0
    return m

def decode_array(s, shape, dtype="<f2"):
    """A weight array from its base64 text (float16 by default), as float64."""
    return np.frombuffer(base64.b64decode("".join(s.split())), dtype=dtype).astype(np.float64).reshape(shape)


class OnsetFeatures:
    """Streaming onset-strength features: call `step(frame)` every `hop` samples with the newest `n` samples.

    Returns (feature vector of length `width`, frame RMS). The same code produces the training data
    (stage.tools.drumeval) and runs live, so the two cannot drift apart.
    """

    def __init__(self, sample_rate, gamma=ON_GAMMA, gain_window=10.0, gain_floor=0.005, noise_floor=0.002):
        sr = float(sample_rate)
        self.n = int(2 ** round(np.log2(max(128.0, sr * 1024.0 / 48000.0))))
        self.hop = max(1, int(round(sr * 256.0 / 48000.0)))
        self.dt = self.hop / sr
        self.win = np.hanning(self.n + 1)[:-1]
        self.scale = 2.0 / self.win.sum()
        freqs = np.fft.rfftfreq(self.n, 1.0 / sr)
        nyq = sr / 2.0
        lo_i, hi_i = [], []
        for lo, hi in zip(ON_EDGES[:-1], ON_EDGES[1:]):
            if lo >= nyq:
                lo_i.append(0)
                hi_i.append(0)                                    # above Nyquist: the band reads 0
                continue
            idx = np.nonzero((freqs >= lo) & (freqs < hi))[0]
            if idx.size == 0:
                j = int(np.argmin(np.abs(freqs - 0.5 * (lo + min(hi, nyq)))))
                idx = np.array([j])
            lo_i.append(int(idx[0]))
            hi_i.append(int(idx[-1]) + 1)
        self.lo_i, self.hi_i = np.array(lo_i), np.array(hi_i)
        cnt = self.hi_i - self.lo_i
        self.inv = np.where(cnt > 0, 1.0 / np.maximum(cnt, 1), 0.0)
        self.top = min(freqs.size, int(self.hi_i.max()) + 1)       # bins above the last band are never needed
        self.nb = len(lo_i)
        self.width = 3 * self.nb + 1
        self.gamma = float(gamma)
        self.gain_floor = float(gain_floor)
        self.ref = self.gain_floor
        self.decay = float(np.exp(-self.dt / max(gain_window, 1e-6)))
        self.a_e = 1.0 - np.exp(-self.dt / 0.4)
        self.a_f = 1.0 - np.exp(-self.dt / 1.0)
        self.Bt = np.zeros((self.top, self.nb))                    # band averaging matrix
        for i, (lo, hi) in enumerate(zip(lo_i, hi_i)):
            if hi > lo:
                self.Bt[lo:hi, i] = 1.0 / (hi - lo)
        self.Lp1 = self.Lp2 = None                                 # log spectra, padded with -inf at both ends
        self.st = np.empty((2, self.top))
        self.e_avg = None
        self.f_mean = np.zeros(self.nb)
        self.f_dev = np.zeros(self.nb)
        self.k = 0
        self.noise_floor = float(noise_floor)
        self.quiet = 0
        self.quiet_reset = max(1, int(round(0.25 / self.dt)))

    def step(self, frame, spec=None):
        """`spec` may be passed in when the caller already has rfft(frame * win) (it shares the band FFT)."""
        nb = self.nb
        rms = float(np.sqrt(np.dot(frame, frame) / frame.size))
        self.ref = max(rms, self.ref * self.decay, self.gain_floor)
        X = spec if spec is not None else np.fft.rfft(frame * self.win)
        Lp = np.empty(self.top + 2)
        Lp[0] = Lp[-1] = -np.inf
        L = Lp[1:-1]
        np.abs(X[:self.top], out=L)
        L *= self.gamma * self.scale / self.ref
        np.log1p(L, out=L)
        if self.Lp2 is None:
            self.Lp1 = self.Lp2 = Lp
        prev = self.Lp2
        pm = np.maximum(np.maximum(prev[:-2], prev[1:-1]), prev[2:])     # 3-bin maximum filter (SuperFlux)
        st = self.st
        np.subtract(L, pm, out=st[0])
        np.maximum(st[0], 0.0, out=st[0])
        st[1] = L
        flux, lb = st @ self.Bt
        if self.e_avg is None:
            self.e_avg = lb.copy()
        feat = np.empty(self.width)
        feat[:nb] = flux
        np.subtract(lb, self.e_avg, out=feat[nb:2 * nb])
        z = feat[2 * nb:3 * nb]
        np.subtract(flux, self.f_mean, out=z)
        z /= self.f_dev + 0.02
        np.clip(z, 0.0, 50.0, out=z)
        np.log1p(z, out=z)
        feat[-1] = max(np.log(max(rms, 1e-9) / self.ref), -12.0)
        # running averages; while they are young they are plain means (no start-up transient). Below the noise
        # floor they are frozen, and after 0.25 s of that they start afresh with the next sound.
        if rms < self.noise_floor:
            self.quiet += 1
            if self.quiet >= self.quiet_reset:
                self.k = 0
        else:
            self.quiet = 0
            self.k += 1
            a_e, a_f = max(self.a_e, 1.0 / self.k), max(self.a_f, 1.0 / self.k)
            self.e_avg += (lb - self.e_avg) * a_e
            self.f_dev += (np.abs(flux - self.f_mean) - self.f_dev) * a_f
            self.f_mean += (flux - self.f_mean) * a_f
        self.Lp2, self.Lp1 = self.Lp1, Lp
        return feat, rms


class OnsetNet:
    """The trained classifier: standardise, one hidden ReLU layer, one sigmoid output per drum class."""

    def __init__(self, model):
        self.context = tuple(model["context"])
        self.mu = np.asarray(model["mu"], dtype=np.float64)
        self.sd = np.asarray(model["sd"], dtype=np.float64)
        d = self.mu.size
        h = int(model["hidden"])
        k = int(model["outputs"])
        self.W1 = decode_array(model["W1"], (d, h))
        self.b1 = decode_array(model["b1"], (h,))
        self.W2 = decode_array(model["W2"], (h, k))
        self.b2 = decode_array(model["b2"], (k,))
        # fold the standardisation into the first layer
        self.W1n = self.W1 / self.sd[:, None]
        self.b1n = self.b1 - (self.mu / self.sd) @ self.W1

    def __call__(self, x):
        h = np.maximum(x @ self.W1n + self.b1n, 0.0)
        z = np.clip(h @ self.W2 + self.b2, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))


class TempoEstimator:
    """Tempo and beat phase from an onset-strength stream (one value per `frame_dt` seconds)."""

    def __init__(self, frame_dt, window=8.0, every=1.0, lo=60.0, hi=200.0, delay=0.02):
        self.fdt = float(frame_dt)
        self.n = max(64, int(round(window / self.fdt)))
        self.buf = np.zeros(self.n)
        self.i = 0
        self.filled = 0
        self.every = max(1, int(round(every / self.fdt)))
        self.count = 0
        self.delay = float(delay)
        self.grid = np.arange(lo, hi + 1e-9, 0.5)
        self.lags = 60.0 / (self.grid * self.fdt)
        g = np.log2(self.grid / 120.0)
        self.prior = np.exp(-0.5 * (g / 0.9) ** 2)
        self.nfft = int(2 ** np.ceil(np.log2(2 * self.n)))
        self.norm = np.maximum(self.n - np.arange(self.n), self.n // 4) / self.n
        self.bpm = 0.0
        self.conf = 0.0
        self.last_beat = None
        self.history = []

    def push(self, v, t):
        self.buf[self.i] = v
        self.i = (self.i + 1) % self.n
        self.filled = min(self.n, self.filled + 1)
        self.count += 1
        if self.count >= self.every:
            self.count = 0
            if self.filled * self.fdt >= 4.0:
                self.estimate(t)

    @staticmethod
    def _interp(r, lags):
        i = np.clip(np.floor(lags).astype(int), 0, r.size - 2)
        fr = lags - i
        v = r[i] * (1 - fr) + r[i + 1] * fr
        return np.where(lags < r.size - 1, v, 0.0)

    def estimate(self, t):
        e = np.concatenate((self.buf[self.i:], self.buf[:self.i]))[self.n - self.filled:]
        ec = e - e.mean()
        if float(ec.std()) < 1e-4:
            self.conf *= 0.5
            return
        F = np.fft.rfft(ec, self.nfft)
        r = np.fft.irfft(F * np.conj(F), self.nfft)[:e.size]
        r = r / max(r[0], 1e-12) / self.norm[:e.size]
        comb = sum(self._interp(r, k * self.lags) for k in (1, 2, 3, 4)) / 4.0
        score = np.maximum(comb, 0.0) * self.prior
        j = int(np.argmax(score))
        bpm = float(self.grid[j])
        # parabolic refinement on the grid
        if 0 < j < score.size - 1:
            a, b, c = score[j - 1], score[j], score[j + 1]
            den = a - 2 * b + c
            if den < 0:
                bpm += 0.5 * 0.5 * (a - c) / den
        period = 60.0 / bpm
        P = period / self.fdt
        # phase: which offset of a beat comb fits the most recent onset strength
        offs = np.arange(0.0, P, 0.5)
        ks = np.arange(0, max(1, int(e.size / P)))
        pos = (e.size - 1) - offs[:, None] - ks[None, :] * P
        ok = pos >= 0
        pi = np.clip(pos, 0, e.size - 1)
        i0 = np.floor(pi).astype(int)
        i1 = np.minimum(i0 + 1, e.size - 1)
        fr = pi - i0
        val = (e[i0] * (1 - fr) + e[i1] * fr) * ok
        best = float(offs[int(np.argmax(val.sum(axis=1)))])
        self.last_beat = t - best * self.fdt - self.delay
        self.history = (self.history + [bpm])[-6:]
        stable = float(np.mean([abs(h - bpm) / bpm < 0.02 for h in self.history]))
        strength = float(np.clip((comb[j] - 0.05) / 0.35, 0.0, 1.0))
        self.bpm = bpm
        self.conf = strength * stable

    def phase(self, t):
        if not self.bpm or self.last_beat is None:
            return 0.0
        return float(((t - self.last_beat) * self.bpm / 60.0) % 1.0)


class _Snap:
    """Immutable result of one feed, swapped in atomically."""
    __slots__ = ("val", "level", "flux", "silent", "counts", "onset_wall", "mag", "fed_wall", "tempo", "tconf",
                 "phase", "eq_val", "eq_flux")

    def __init__(self, val, level, flux, silent, counts, onset_wall, mag, fed_wall, tempo=0.0, tconf=0.0, phase=0.0,
                 eq_val=None, eq_flux=None):
        self.val, self.level, self.flux, self.silent = val, level, flux, silent
        self.counts, self.onset_wall, self.mag, self.fed_wall = counts, onset_wall, mag, fed_wall
        self.tempo, self.tconf, self.phase = tempo, tconf, phase
        self.eq_val = np.zeros(EQ_BINS) if eq_val is None else eq_val
        self.eq_flux = np.zeros(EQ_BINS) if eq_flux is None else eq_flux


class Analyzer:
    """Feed samples in, read features out.

    Defaults (all times in seconds):
      attack=0.015      band smoothing rises with this time constant (fast)
      release=0.30      and falls with this one (slower)
      gain_window=10.0  the per-band running peak decays with this time constant (automatic gain)
      gain_floor=0.005  the smallest peak the gain will divide by (about -46 dBFS), so silence stays near 0
      noise_floor=0.002 block RMS under this counts as silent (about -54 dBFS); no onset fires below it
      silence_time=2.0  how long the input must stay silent (or without samples) before `silence` is 1.0
      min_gap=0.06      minimum time between two onsets of the same kind
      kick_threshold, snare_threshold, hat_threshold   classifier probability at which each class fires
                        (lower is more sensitive; defaults chosen for the best F-measure on the development set)
      tempo=True        estimate a tempo suggestion (costs about 0.3 ms once a second)
      beat_prior=0.6    once the tempo estimate is confident (tempo_confidence >= beat_prior_conf, default 0.6) and
                        a kick fired within the last two beats, the kick threshold is multiplied by this within
                        +/- 35 ms of an expected beat, but only when the low end itself shows an onset (mean
                        30-600 Hz flux >= 0.08, PRIOR_LOW); 1.0 turns it off. It can only help a real kick over
                        the line, never create one, and it switches itself off in a breakdown.
      pulse_time=0.12   length of the meter pulses
      stale_after=0.15, stale_tau=0.2   values decay this way when samples stop arriving
      max_feed=0.1      most audio one `feed` call will analyse (newest part); the rest is dropped and counted
      now=time.monotonic   clock used for staleness and pulses (inject a fake one in tests)
    """

    def __init__(self, sample_rate=48000, block=1024, hop=512, attack=0.015, release=0.30,
                 gain_window=10.0, gain_floor=0.005, noise_floor=0.002, silence_time=2.0,
                 min_gap=0.06, kick_threshold=None, snare_threshold=None, hat_threshold=None, tempo=True,
                 beat_prior=0.6, beat_prior_conf=0.6,
                 pulse_time=0.12, stale_after=0.15, stale_tau=0.2, max_feed=0.1, now=time.monotonic, voice=None):
        self.sample_rate = int(sample_rate)
        self.voice = voice                               # a stage.voice.VoiceDetector, or None
        self.block = int(block)
        self.hop = max(1, min(int(hop), self.block))
        self.attack, self.release, self.gain_window = float(attack), float(release), float(gain_window)
        self.gain_floor, self.noise_floor = float(gain_floor), float(noise_floor)
        self.silence_time, self.min_gap = float(silence_time), float(min_gap)
        model = LIVE_ONSET_MODEL
        thr = dict(model.get("thresholds", {})) if model else {}
        for name, v in (("kick", kick_threshold), ("snare", snare_threshold), ("hat", hat_threshold)):
            if v is not None:
                thr[name] = float(v)
        self.thresholds = np.array([float(thr.get(n, 0.5)) for n in DRUMS])
        self.pulse_time, self.stale_after, self.stale_tau = float(pulse_time), float(stale_after), float(stale_tau)
        self._now = now

        self._lock = threading.Lock()
        dt = self.hop / self.sample_rate
        self._dt = dt
        self._a_att = 1.0 - np.exp(-dt / max(self.attack, 1e-6))
        self._a_rel = 1.0 - np.exp(-dt / max(self.release, 1e-6))
        self._decay = float(np.exp(-dt / max(self.gain_window, 1e-6)))
        self._win = np.hanning(self.block + 1)[:-1]
        self._scale = 2.0 / self._win.sum()
        freqs = np.fft.rfftfreq(self.block, 1.0 / self.sample_rate)
        self._m = _band_matrix(freqs, self.sample_rate)
        self._eq_m = _eq_matrix(freqs, self.sample_rate)
        # spectrum() meter: 64 log-spaced groups of bins
        # (lo, hi) bin ranges, always 64 of them: at low frequencies several bands share one bin
        top = len(freqs) - 1
        f = np.geomspace(max(1, np.searchsorted(freqs, LOG_LO)), top, 65)
        lo_i = np.clip(np.floor(f[:-1]).astype(int), 1, top)
        hi_i = np.clip(np.maximum(lo_i + 1, np.ceil(f[1:]).astype(int)), 2, top + 1)
        self._meter_ranges = list(zip(lo_i.tolist(), hi_i.tolist()))
        cap = int(np.ceil(max(max_feed, dt) * self.sample_rate / self.hop)) * self.hop
        self._max_pend = cap + self.hop - 1
        self._dropped, self._gone = 0, 0                 # samples never analysed; those of them the clock has yet to count

        # onset front end and classifier
        self._fe = OnsetFeatures(self.sample_rate, gain_window=self.gain_window, gain_floor=self.gain_floor,
                                 noise_floor=self.noise_floor)
        self._ohop = self._fe.hop
        self._share_fft = self.block == self._fe.n and np.array_equal(self._win, self._fe.win)
        self._odt = self._fe.dt
        self._net = OnsetNet(model) if model else None
        ctx = self._net.context if self._net else (0,)
        self._ctx_idx = np.array(ctx, dtype=int)
        self._ctx = np.zeros((int(max(ctx)) + 1, self._fe.width))
        self._ctx_n = 0
        self._armed = np.ones(3, dtype=bool)
        self._on_hops = 0
        self._tempo = TempoEstimator(2 * self._odt) if tempo else None
        self.beat_prior, self.beat_prior_conf = float(beat_prior), float(beat_prior_conf)
        self._tacc = 0.0
        self._prob = np.zeros(3)
        self._zero3 = np.zeros(3)
        self._rearm = 0.6 * self.thresholds
        self._gate_m = np.zeros((3, self._fe.width))
        for i, (a, b, _) in enumerate(ON_GATES):
            self._gate_m[i, a:b] = 1.0 / (b - a)
        self._gate_g = np.array([g for _, _, g in ON_GATES])
        self._ev_prev = np.zeros(3)

        self._ring = np.zeros(max(self.block, self._fe.n))
        self._to_band = self.hop
        self._to_on = self._ohop
        self._pend = np.zeros(0)
        self._peak = np.full(self._m.shape[0], self.gain_floor)
        self._val = np.zeros(self._m.shape[0])          # smoothed outputs
        self._prev = np.zeros(self._m.shape[0])         # previous instantaneous normalised values
        self._eq_peak = np.full(EQ_BINS, self.gain_floor)
        self._eq_val = np.zeros(EQ_BINS)
        self._eq_prev = np.zeros(EQ_BINS)
        self._eq_flux = np.zeros(EQ_BINS)
        self._level = 0.0
        self._flux = 0.0
        self._silent_for = 0.0
        self._mag = np.zeros(len(freqs))
        self._hops = 0
        self._last_fire = {n: -1e9 for n in DRUMS}
        self._count = {n: 0 for n in ONSET_NAMES}
        t0 = float(self._now())
        self._snap = _Snap(np.zeros(self._m.shape[0]), 0.0, 0.0, False, dict(self._count),
                           {n: None for n in ONSET_NAMES}, self._mag.copy(), t0)
        self._onset_wall = {n: None for n in ONSET_NAMES}

    # ---- input ------------------------------------------------------------
    @staticmethod
    def _to_mono(samples):
        a = np.asarray(samples)
        src_dtype = a.dtype
        if a.dtype.kind not in "fiub":
            a = a.astype(np.float64)
        scale = 1.0
        if a.dtype.kind == "i":
            scale = 1.0 / (float(np.iinfo(a.dtype).max) + 1.0)
        elif a.dtype.kind == "u":
            a = a.astype(np.float64) - (float(np.iinfo(a.dtype).max) + 1.0) / 2.0
            scale = 2.0 / (float(np.iinfo(src_dtype).max) + 1.0)
        a = a.astype(np.float64, copy=False)
        if a.ndim == 0:
            a = a.reshape(1)
        elif a.ndim >= 2 and a.size == 0:
            a = np.zeros(0)
        elif a.ndim >= 2:
            if a.shape[0] < a.shape[1]:
                a = a.T                                   # channels-first: the longer axis is time
            a = a.reshape(a.shape[0], -1).mean(axis=1) if a.shape[0] else np.zeros(0)
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
        if scale != 1.0:
            a = a * scale
        elif a.size and float(np.max(np.abs(a))) > 2.0:   # float input that holds int16 values
            a = a * (1.0 / 32768.0)
        return np.clip(a, -1.0, 1.0)

    @property
    def dropped(self):
        """Samples never analysed: a single feed carried more than the per-feed cap, or `skipped` told of them."""
        return self._dropped

    def skipped(self, n):
        """`n` samples were left out before the next feed (the analysis could not follow)."""
        with self._lock:
            self._skip(int(n))

    def _skip(self, n):
        """Sound that is left out is still time that went by. The beat is counted in analysed steps, and the tempo is fitted to the
        last seconds of them: without the missing steps the beat is off by what was left out until the tempo has settled again.
        They count as steps in which nothing was heard. (What the sound card itself lost cannot be told: the sound library
        reports THAT there was a break, see `discontinuities`, but not how long it was. There the beat has to settle again.)"""
        self._dropped += n
        self._gone += n
        while self._gone >= self._ohop:
            self._gone -= self._ohop
            self._on_hops += 1
            self._beat_step(0.0)

    def feed(self, samples):
        x = self._to_mono(samples)
        if x.size == 0:
            return
        t = float(self._now())
        v = self.voice
        if v is not None:
            try:
                v.push(x, self.sample_rate)              # one queue append: the voice model runs on its own thread
            except Exception:   # noqa: BLE001
                pass
        with self._lock:
            pend = np.concatenate((self._pend, x)) if self._pend.size else x
            if pend.size > self._max_pend:
                self._skip(pend.size - self._max_pend)
                pend = pend[pend.size - self._max_pend:]
            before = dict(self._count)
            pos, n, ring = 0, pend.size, self._ring
            while True:
                k = min(self._to_band, self._to_on)
                if pos + k > n:
                    break
                ring[:-k] = ring[k:]
                ring[-k:] = pend[pos:pos + k]
                pos += k
                self._to_band -= k
                self._to_on -= k
                spec = None
                if self._to_band == 0 and self._to_on == 0 and self._share_fft:
                    spec = np.fft.rfft(ring[-self.block:] * self._win)    # one FFT serves both steps
                if self._to_band == 0:
                    self._band_step(spec)
                    self._to_band = self.hop
                if self._to_on == 0:
                    self._onset_step(spec)
                    self._to_on = self._ohop
            self._pend = pend[pos:].copy()
            wall = dict(self._onset_wall)
            for name in ONSET_NAMES:
                if self._count[name] != before[name]:
                    wall[name] = t
            self._onset_wall = wall
            te = self._tempo
            tempo, tconf, phase = 0.0, 0.0, 0.0
            if te is not None and te.bpm:
                tempo, tconf, phase = te.bpm, te.conf, te.phase(self._on_hops * self._odt)
            self._snap = _Snap(self._val.copy(), self._level, self._flux,
                               self._silent_for >= self.silence_time, dict(self._count), wall,
                               self._mag.copy(), t, tempo, tconf, phase,
                               self._eq_val.copy(), self._eq_flux.copy())

    # ---- per-hop processing (lock held) -------------------------------------
    def _band_step(self, spec=None):
        ring = self._ring[-self.block:]
        self._hops += 1

        rms = float(np.sqrt(np.mean((ring - ring.mean()) ** 2)))
        mag = np.abs(spec if spec is not None else np.fft.rfft(ring * self._win)) * self._scale
        self._mag = mag
        e = np.sqrt(self._m @ (mag * mag))
        self._peak = np.maximum(e, self._peak * self._decay)
        inst = np.clip(e / np.maximum(self._peak, self.gain_floor), 0.0, 1.0)

        if rms < self.noise_floor:
            self._silent_for += self._dt
        else:
            self._silent_for = 0.0
        silent = self._silent_for >= self.silence_time
        if silent:
            inst = np.zeros_like(inst)                  # no automatic gain on hiss

        coef = np.where(inst > self._val, self._a_att, self._a_rel)
        self._val += (inst - self._val) * coef
        if silent:
            self._val[:] = 0.0
        lvl = float(np.clip((20.0 * np.log10(max(rms, 1e-9)) + 60.0) / 60.0, 0.0, 1.0))
        self._level += (lvl - self._level) * (self._a_att if lvl > self._level else self._a_rel)

        rise = np.maximum(inst - self._prev, 0.0)
        self._prev = inst
        fl = float(min(1.0, rise[3:].sum() / 2.0))
        self._flux += (fl - self._flux) * (self._a_att if fl > self._flux else self._a_rel)

        eq_e = np.sqrt(self._eq_m @ (mag * mag))
        self._eq_peak = np.maximum(eq_e, self._eq_peak * self._decay)
        eq_inst = np.zeros(EQ_BINS) if silent else np.clip(eq_e / np.maximum(self._eq_peak, self.gain_floor), 0.0, 1.0)
        eq_coef = np.where(eq_inst > self._eq_val, self._a_att, self._a_rel)
        self._eq_val += (eq_inst - self._eq_val) * eq_coef
        if silent:
            self._eq_val[:] = 0.0
            self._eq_flux[:] = 0.0
        else:
            self._eq_flux = np.clip((eq_inst - self._eq_prev) * 2.5, 0.0, 1.0)
        self._eq_prev = eq_inst

    def _onset_step(self, spec=None):
        feat, rms = self._fe.step(self._ring[-self._fe.n:], spec)
        self._on_hops += 1
        now = self._on_hops * self._odt
        ctx = self._ctx
        ctx[1:] = ctx[:-1]
        ctx[0] = feat
        self._ctx_n += 1
        ev = self._gate_m @ feat
        ok = np.maximum(ev, self._ev_prev) >= self._gate_g             # same rule as evidence(), incrementally
        self._ev_prev = ev
        audible = rms >= self.noise_floor and self._silent_for < self.silence_time
        if self._net is None or self._ctx_n < ctx.shape[0] or not audible or not ok.any():
            p = self._zero3
        else:
            p = self._net(ctx[self._ctx_idx].ravel()) * ok
        self._prob = p
        thr = self.thresholds
        if (self.beat_prior < 1.0 and self._tempo is not None and p[0] > 0.0
                and feat[PRIOR_LOW[0]:PRIOR_LOW[1]].mean() >= PRIOR_LOW[2]
                and now - self._last_fire["kick"] <= 2.2 * 60.0 / max(self._tempo.bpm, 1.0)):
            k = self.kick_threshold_at(now)
            if k < thr[0]:
                thr = thr.copy()
                thr[0] = k
        self._armed |= p < self._rearm
        fired = False
        for i, name in enumerate(DRUMS):
            if p[i] >= thr[i] and self._armed[i] and now - self._last_fire[name] >= self.min_gap:
                self._armed[i] = False
                self._last_fire[name] = now
                self._count[name] += 1
                fired = True
        if fired:
            self._count["onset"] += 1
        self._beat_step(float(p[0] + 0.6 * p[1] + 0.3 * p[2]))     # the beat is where the kicks are

    def _beat_step(self, v):
        if self._tempo is not None:
            if self._on_hops % 2:
                self._tacc = v
            else:
                self._tempo.push(max(self._tacc, v), self._on_hops * self._odt)

    def kick_threshold_at(self, t):
        """The kick threshold at analysis time t (seconds of audio analysed): lowered by `beat_prior` near an
        expected beat when the tempo estimate is confident, else the plain `kick_threshold`."""
        te, base = self._tempo, float(self.thresholds[0])
        if te is None or self.beat_prior >= 1.0 or not te.bpm or te.last_beat is None or te.conf < self.beat_prior_conf:
            return base
        period = 60.0 / te.bpm
        # detections come about 15 ms after the onset; beats are placed on onset times
        d = ((t - 0.015 - te.last_beat) / period + 0.5) % 1.0 - 0.5
        return base * self.beat_prior if abs(d) * period <= 0.035 else base

    # ---- output (never takes the analysis lock) -------------------------------
    def features(self):
        s = self._snap
        t = float(self._now())
        idle = max(0.0, t - s.fed_wall)
        stale = idle > self.stale_after
        fade = float(np.exp(-(idle - self.stale_after) / max(self.stale_tau, 1e-6))) if stale else 1.0
        silence = s.silent or idle >= self.silence_time
        out = {"level": s.level * fade, "low": s.val[0], "mid": s.val[1], "high": s.val[2]}
        for i in range(N_LOG):
            out[f"band{i}"] = s.val[3 + i]
        for k in BAND_KEYS:
            out[k] = 0.0 if silence else float(out[k]) * fade
        for n in ONSET_NAMES:
            w = s.onset_wall[n]
            pulse = 0.0 if w is None else max(0.0, 1.0 - max(0.0, t - w) / max(self.pulse_time, 1e-6))
            out[n] = pulse * fade
        out["flux"] = s.flux * fade
        out["silence"] = 1.0 if silence else 0.0
        out["stale"] = 1.0 if stale else 0.0
        out["tempo_confidence"] = 0.0 if silence else s.tconf * fade
        out["beat_phase_est"] = ((s.phase + idle * s.tempo / 60.0) % 1.0) if s.tempo else 0.0
        res = {k: float(min(1.0, max(0.0, out[k]))) if np.isfinite(out[k]) else 0.0
               for k in FEATURE_KEYS if k not in COUNTER_KEYS and k != "tempo" and k not in VOICE_KEYS}
        res["tempo"] = float(s.tempo) if np.isfinite(s.tempo) else 0.0
        for n in ONSET_NAMES:
            res[f"{n}_n"] = float(s.counts[n])
        v = self.voice
        try:
            vf = v.features() if v is not None else None
        except Exception:   # noqa: BLE001
            vf = None
        for k in VOICE_KEYS:
            x = vf.get(k, 0.0) if vf else 0.0
            res[k] = float(x) if isinstance(x, (int, float)) and np.isfinite(x) else 0.0
        if silence:                                       # no sound, no voice (the start counter keeps its number)
            res["voice"] = res["voice_on"] = 0.0
        return res

    def onset_count(self, name):
        """Monotonic number of onsets seen so far for 'kick', 'snare', 'hat' or 'onset' (any)."""
        if name not in self._count:
            raise KeyError(name)
        return int(self._snap.counts[name])


    def eq_bands(self):
        """(levels[64], flux[64]): 64 log-spaced normalised EQ bands (20 Hz..20 kHz) and their positive transient flux."""
        s = self._snap
        t = float(self._now())
        idle = max(0.0, t - s.fed_wall)
        stale = idle > self.stale_after
        fade = float(np.exp(-(idle - self.stale_after) / max(self.stale_tau, 1e-6))) if stale else 1.0
        silence = s.silent or idle >= self.silence_time
        if silence:
            z = [0.0] * EQ_BINS
            return z, z
        return (np.clip(s.eq_val * fade, 0.0, 1.0).tolist(),
                np.clip(s.eq_flux * fade, 0.0, 1.0).tolist())

    def isf_sound(self):
        """(waveform -1..1, magnitudes 0..1) of the newest block, for ISF shaders that draw the sound. The magnitudes are
        the root of the amplitude, so quiet partials show. Never waits: a block that is just being replaced may be torn."""
        s = self._snap
        idle = max(0.0, float(self._now()) - s.fed_wall)
        fade = 0.0 if s.silent else min(1.0, max(0.0, 1.0 - (idle - self.stale_after) / max(self.stale_tau, 1e-6)))
        return self._ring[-self.block:] * fade, np.clip(2.0 * np.sqrt(s.mag), 0.0, 1.0) * fade

    def spectrum(self):
        """Latest magnitude spectrum for a meter: 64 log-spaced values in 0..1 (dB scaled, -80..0 dBFS)."""
        mag = self._snap.mag
        grp = np.array([mag[a:b].max() for a, b in self._meter_ranges])
        db = 20.0 * np.log10(np.maximum(grp, 1e-9))
        return np.clip((db + 80.0) / 80.0, 0.0, 1.0).astype(np.float32)


# ---- device capture (thin, not unit tested against hardware) -----------------

_DISCONTINUITIES = [0]


def discontinuities():
    """How many times the sound library has reported "data discontinuity in recording" since the program started: the
    reader came too late and the device dropped a few milliseconds, or the stream restarted. (All captures together;
    stage.audio_input shows the number for the current input.)"""
    return _DISCONTINUITIES[0]


def _count_soundcard_warnings(sc):
    """Count the sound library's discontinuity warnings instead of printing them (one night: 11,149 of them).

    soundcard puts an `always` filter for its own warning class in front of every other filter WHEN IT IS IMPORTED,
    so an `ignore` set before the import never worked, and one set after it by a later import worked only from then
    on. This runs after the import: the `always` filter stays in front (every warning arrives) and the place
    warnings are shown from, `warnings.showwarning`, counts the discontinuities and passes everything else on. No
    warning state is touched per block and nothing here is specific to a thread."""
    import warnings
    cat = getattr(sc, "SoundcardRuntimeWarning", None)
    if not (isinstance(cat, type) and issubclass(cat, Warning)):
        return
    warnings.simplefilter("always", cat)                  # (a filter that is already there is moved, not added)
    prev = warnings.showwarning
    if getattr(prev, "_stage_counts", None) is cat:
        return

    def showwarning(message, category, filename, lineno, file=None, line=None):
        if isinstance(category, type) and issubclass(category, cat) and "discontinuity" in str(message):
            _DISCONTINUITIES[0] += 1
            return
        return prev(message, category, filename, lineno, file, line)
    showwarning._stage_counts = cat
    warnings.showwarning = showwarning


def _import_soundcard():
    import soundcard as sc
    _count_soundcard_warnings(sc)
    return sc


def list_devices(sc=None):
    """Names of the output devices that can be captured in loopback. Empty list if soundcard is unusable."""
    try:
        sc = sc or _import_soundcard()
        return [str(s.name) for s in sc.all_speakers()]
    except Exception:
        return []


def _default_capture(device, stop, feed, sample_rate, frames=512, sc=None, check_every=2.0, clock=time.monotonic):
    """Block until `stop` is set, calling feed(block) with each captured (n, ch) float32 block.

    With no explicit `device` the default output is re-checked every `check_every` seconds; if it changed (a
    projector was plugged in) this returns so that the caller restarts the capture on the new device.
    """
    sc = sc or _import_soundcard()
    if device:
        spk = next((s for s in sc.all_speakers() if str(device).lower() in str(s.name).lower()), None)
        if spk is None:
            raise RuntimeError(f"no output device matching {device!r}")
    else:
        spk = sc.default_speaker()
    name = str(spk.name)
    mic = sc.get_microphone(id=name, include_loopback=True)
    next_check = clock() + check_every
    with mic.recorder(samplerate=sample_rate, channels=2, blocksize=frames) as rec:
        while not stop.is_set():
            feed(rec.record(numframes=frames))
            if not device and clock() >= next_check:
                next_check = clock() + check_every
                try:
                    if str(sc.default_speaker().name) != name:
                        return
                except Exception:
                    return


class _Apart:
    """The analysis on a thread of its own, while a recording runs: blocks wait here, and all that wait go in together. When it
    cannot follow, the oldest beyond `lag` seconds are skipped, and the analyser is told how much it was, so that the beat goes on:
    the picture follows the newest sound, and the sound card is never kept waiting."""

    def __init__(self, analyzer, lag=0.06):
        self.analyzer, self.lag = analyzer, lag
        self.cond, self.blocks, self.waiting, self.feeding, self.closing = threading.Condition(), deque(), 0, False, False
        self.left_out = 0                                    # samples skipped since the last feed
        self.thread = self.error = None

    def busy(self):
        with self.cond:
            return bool(self.blocks) or self.feeding

    def put(self, block):
        with self.cond:
            ex, self.error = self.error, None
            if ex is not None:
                raise ex                                     # as when it ran on the capture thread: the source starts again
            self.blocks.append(block)
            self.waiting += len(block)
            while len(self.blocks) > 1 and self.waiting > self.lag * self.analyzer.sample_rate:
                n = len(self.blocks.popleft())
                self.waiting -= n
                self.left_out += n
            if self.thread is None:
                self.closing = False
                self.thread = threading.Thread(target=self._run, name="stage-analysis", daemon=True)
                self.thread.start()
            self.cond.notify()

    def _run(self):
        while True:
            with self.cond:
                if self.thread not in (None, threading.current_thread()):
                    return                                   # it hung, was given up and another one has taken over
                self.feeding = False
                while not self.blocks:
                    if self.closing:
                        return
                    self.cond.wait()
                todo, self.blocks, self.waiting, self.feeding = list(self.blocks), deque(), 0, True
                gone, self.left_out = self.left_out, 0
            try:
                if gone:
                    self.analyzer.skipped(gone)
                self.analyzer.feed(todo[0] if len(todo) == 1 else np.concatenate(todo))
            except Exception as ex:   # noqa: BLE001
                self.error = ex

    def close(self):
        """What waits is still analysed; then the thread ends."""
        with self.cond:
            th, self.closing = self.thread, True
            self.cond.notify()
        if th is not None and th is not threading.current_thread():
            th.join(timeout=2.0)
        self.thread = None


class LoopbackSource:
    """Captures what is playing on this computer (WASAPI loopback) and feeds an Analyzer.

    `capture` can be injected for tests: capture(device, stop_event, feed, sample_rate) blocks until stopped.
    Any failure is logged once and never raises into the caller. When the capture fails or returns while the
    source is still running (device unplugged, default output changed) it is restarted after a backoff of
    1 s, 2 s, 4 s, 8 s, then 10 s at most; a capture that ran for 10 s or more resets the backoff. While it is
    down the Analyzer goes stale and then silent on its own. `wait(stop_event, seconds)` can be injected.

    `taps`: a list of callables fn(block, t), each called on the capture thread with every captured block (the same
    array the Analyzer gets; do not modify it) and its capture time t from `tap_clock` (time.perf_counter, taken
    when the block arrived, before analysis). The recorder subscribes here, so one capture feeds both. A tap that
    raises is logged once and skipped for that block; it never stops the capture or the analysis. While a tap that has
    `no_wait` is there (a recording), the taps come first and the analysis runs beside the capture (_Apart): on the capture
    thread it took most of a block's time, a busy computer fell behind, the sound card's small buffer ran over and the
    recording had holes.
    """

    def __init__(self, analyzer, device=None, log=print, capture=None, wait=None, backoff=(1.0, 10.0), clock=time.monotonic,
                 tap_clock=time.perf_counter):
        self.analyzer, self.device, self.log = analyzer, device, log
        self.taps = []
        self._tap_clock = tap_clock
        self._tap_logged = False
        self._capture = capture or _default_capture
        self._wait = wait or (lambda stop, seconds: stop.wait(seconds))
        self._backoff0, self._backoff_cap = float(backoff[0]), float(backoff[1])
        self._clock = clock
        self._stop = threading.Event()
        self._thread = None
        self._logged = False
        self._apart = _Apart(analyzer)

    def _say(self, msg):
        if not self._logged:
            self._logged = True
            try:
                self.log(msg)
            except Exception:
                pass

    def _feed(self, block):
        """Capture thread: the Analyzer first sees the block, then every tap, with the block's arrival time. With a recording
        the taps come first and the Analyzer gets it on another thread."""
        t = self._tap_clock()
        if any(getattr(fn, "no_wait", False) for fn in list(self.taps)):
            self._tapped(block, t)
            self._apart.put(block)
            return
        if self._apart.busy():                               # the recording has just ended: in order behind what still waits
            self._apart.put(block)
        else:
            self.analyzer.feed(block)
        self._tapped(block, t)

    def _tapped(self, block, t):
        for fn in list(self.taps):
            try:
                fn(block, t)
            except Exception as ex:   # noqa: BLE001
                if not self._tap_logged:
                    self._tap_logged = True
                    try:
                        self.log(f"[audio] a capture tap failed ({type(ex).__name__}: {ex}); the capture goes on")
                    except Exception:
                        pass

    def _run(self):
        delay = self._backoff0
        while not self._stop.is_set():
            t0 = self._clock()
            try:
                self._capture(self.device, self._stop, self._feed, self.analyzer.sample_rate)
            except Exception as ex:   # noqa: BLE001
                self._say(f"[audio] loopback unavailable ({ex}); retrying with backoff")
            if self._stop.is_set():
                return
            if self._clock() - t0 >= 10.0:
                delay = self._backoff0
            if self._wait(self._stop, delay):
                return
            delay = min(delay * 2.0, self._backoff_cap)

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="stage-loopback", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=2.0)
        self._thread = None
        self._apart.close()


# ---- trained onset classifier ---------------------------------------------------
# The trained weights are DATA under their own licence (CC BY-NC-SA 4.0, see stage/models/README.md): they are not
# part of the AGPL code and are loaded if the file is present. Without it kick / snare / hat detection is off and
# everything else (bands, level, tempo from the beat clock) works as usual.
def _load_onset_model(name):
    import json as _json
    import pathlib as _pathlib
    p = _pathlib.Path(__file__).resolve().parent / "models" / (name + ".json")
    try:
        return _json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


LIVE_ONSET_MODEL = _load_onset_model("drum_onsets_live")
