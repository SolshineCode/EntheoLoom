"""Soundcheck: measure and tune Stage's sound detection (kick / snare / hat) on real music.

COPYRIGHT RULE, READ FIRST. The music this tool listens to is streamed, copyrighted material. Captured audio is
NEVER written to disk, not even temporarily: no wav / npy / raw / temp files, no cache, no debug dump. The harness
holds a rolling buffer of the audio in memory only, for the length of one run, and drops it when the run ends. The
only things stored are derived numbers: onset times, band envelopes at a low rate (30 Hz), tempo estimates, beat
times and scores (one JSON file per track), and a small PNG timeline plot. This module deliberately imports no
audio-file, temp-file or serialisation-of-arrays facility (no wave, tempfile, soundfile, np.save), and the tests
check that the output files hold no sample data.

Commands (python -m stage.tools.soundcheck ...):
  devices                      list the output devices that can be captured in loopback
  listen --seconds 45 --label "track name" --out soundcheck/ [--sweep] [--device NAME]
                               capture, run the real stage.audio.Analyzer exactly as the program does, run the
                               offline reference analysis on the in-memory buffer, score the live detector against
                               it, write <label>.json and <label>.png and print a summary table
  report soundcheck/*.json     merge several tracks into one table: per parameter set the mean and worst F-measure

Reference analysis (offline, in memory, numpy only). Onsets: the live detector's onset front end
(stage.audio.OnsetFeatures: log-compressed spectral flux, band contrast and adaptive flux statistics in 14 bands
every 5.3 ms) feeds a separate trained classifier that sees 3 frames back and 5 frames ahead; its per-class
probabilities are peak-picked with hindsight and shifted by a per-class offset measured on annotated data, so it
has no latency. It is trained and scored against annotated recordings with stage.tools.drumeval (MDB Drums and
IDMT-SMT-Drums, see datasets/README.md), where it scores higher than the live detector; only with that check
passed is "live versus reference" on streamed music a meaningful comparison. Tempo: a 2048 / 256 STFT,
log-magnitude spectral flux per band (low 30-150, low-mid 150-400, mid 400-2500, high 2500-8000, air
8000-16000 Hz), an autocorrelation tempo estimate with a 60-200 BPM prior and an octave check by comb-filter
energy, and Ellis-style dynamic-programming beat tracking.

Live scoring: both timelines use the sample clock of the capture (samples received / sample rate), so they align by
construction. The live detector sees blocks of 512 frames, so its onset times are quantised to about 11 ms.

Known limits of the reference: it is a statistical model with the errors measured by drumeval (hats in dense
mixes are the weakest class), not ground truth.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import re
import sys
import threading
import time

import numpy as np

SCHEMA_VERSION = 1
CLASSES = ("kick", "snare", "hat")
BANDS = {"low": (30.0, 150.0), "lowmid": (150.0, 400.0), "mid": (400.0, 2500.0),
         "high": (2500.0, 8000.0), "air": (8000.0, 16000.0)}
BAND_NAMES = tuple(BANDS)
N_FFT, HOP = 2048, 256
GAMMA = 1000.0                 # log-magnitude compression: log1p(GAMMA * magnitude relative to full scale)
BPM_RANGE = (60.0, 200.0)
MAX_REF_SECONDS = 240.0
MAX_SETS = 24
OFF_PENALTY = 0.0
MEDIAN_RATIO = 1.8
MIN_RAW = {"low": 0.5, "lowmid": 0.6, "mid": 0.3, "high": 0.3, "air": 0.3}   # mean log-magnitude rise per bin
UP_RATIO = 0.7            # go up an octave when the comb energy at the faster pulse is this fraction
UP_LIMIT = 185.0          # but never above this tempo (above it the slower reading is kept)
REF_CONTEXT = (3, 2, 1, 0, -1, -2, -3, -5, -8, -12, -18)   # frames of context of the reference model (negative = ahead)
LIVE_BAND_KEYS = ["low", "mid", "high"] + [f"band{i}" for i in range(8)]
BAND_RATE = 30.0


# =====================================================================================================
# 1. Reference analysis
# =====================================================================================================

class RefResult:
    """Plain holder for the reference analysis: times are in seconds from the first sample."""

    def __init__(self):
        self.sample_rate = 0
        self.duration = 0.0
        self.tempo_bpm = None
        self.tempo_candidates = []
        self.beats = np.zeros(0)
        self.onsets = {c: np.zeros(0) for c in CLASSES}
        self.band_peaks = {b: np.zeros(0) for b in BAND_NAMES}
        self.fps = 0.0

    def all_onsets(self):
        parts = [self.onsets[c] for c in CLASSES]
        return np.sort(np.concatenate(parts)) if parts else np.zeros(0)


def to_mono(samples):
    """Mono float32 in -1..1 from a block: (n,) or (n, ch) / (ch, n); same rules as Analyzer for the common cases."""
    a = np.asarray(samples)
    if a.dtype.kind in "iu":
        a = a.astype(np.float32) / (float(np.iinfo(a.dtype).max) + 1.0)
    a = a.astype(np.float32, copy=False)
    if a.ndim >= 2:
        if a.shape[0] < a.shape[1]:
            a = a.T
        a = a.reshape(a.shape[0], -1).mean(axis=1)
    a = np.nan_to_num(a.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(a, -1.0, 1.0)


def _band_bins(sr):
    df = sr / N_FFT
    nyq_bin = N_FFT // 2 + 1
    out = {}
    for name, (lo, hi) in BANDS.items():
        a = int(math.ceil(lo / df))
        b = min(int(math.ceil(hi / df)), nyq_bin)
        out[name] = (a, b) if b > a and lo < sr / 2 else None
    return out


def band_flux(x, sr, gamma=GAMMA, lag=2):
    """Per band log-magnitude spectral flux and linear band energy on the 2048 / 256 STFT.

    Returns (flux, energy), each a dict band -> array of frames. Frame k is centred on sample k * HOP. The flux of
    a band is the mean over its bins of max(0, L[k] - max3(L[k - lag])), where L = log1p(gamma * |X| / full scale)
    and max3 is a 3-bin maximum filter along frequency (SuperFlux style, it ignores steady vibrato).
    """
    x = np.asarray(x, dtype=np.float32)
    peak = float(np.percentile(np.abs(x), 99.9)) if x.size else 0.0
    if peak > 1e-9:
        x = x / peak
    nfr = 1 + x.size // HOP
    win = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
    ref = float(win.sum()) / 2.0
    xp = np.pad(x, (N_FFT // 2, N_FFT // 2 + HOP), mode="constant")
    bins = _band_bins(sr)
    flux = {b: np.zeros(nfr, dtype=np.float32) for b in BAND_NAMES}
    energy = {b: np.zeros(nfr, dtype=np.float32) for b in BAND_NAMES}
    tail = None
    offs = np.arange(N_FFT)[None, :]
    chunk = 256
    for c0 in range(0, nfr, chunk):
        c1 = min(nfr, c0 + chunk)
        idx = np.arange(c0, c1)[:, None] * HOP + offs
        mag = np.abs(np.fft.rfft(xp[idx] * win, axis=1)).astype(np.float32) / ref
        L = np.log1p(gamma * mag).astype(np.float32)
        if tail is None:
            tail = np.repeat(L[:1], lag, axis=0)
        ext = np.vstack([tail, L])
        pm = ext.copy()
        pm[:, 1:] = np.maximum(pm[:, 1:], ext[:, :-1])
        pm[:, :-1] = np.maximum(pm[:, :-1], ext[:, 1:])
        D = np.maximum(ext[lag:] - pm[:-lag], 0.0)
        tail = ext[-lag:]
        for b, rng in bins.items():
            if rng is None:
                continue
            a, e = rng
            flux[b][c0:c1] = D[:, a:e].mean(axis=1)
            energy[b][c0:c1] = np.sqrt((mag[:, a:e] ** 2).sum(axis=1))
    return flux, energy


def _moving_median(s, win):
    win = int(win) | 1
    pad = win // 2
    sp = np.pad(s, (pad, pad), mode="edge")
    out = np.empty(s.size, dtype=np.float32)
    step = 4096
    for i in range(0, s.size, step):
        seg = sp[i:i + min(step, s.size - i) + win - 1]
        w = np.lib.stride_tricks.sliding_window_view(seg, win)
        out[i:i + w.shape[0]] = np.median(w, axis=1)
    return out


def pick_peaks(env, fps, min_gap=0.06, delta=0.12, med_window=1.0, floor=0.05, local=0.03, min_raw=0.0):
    """Adaptive-threshold peak picking on one band's onset strength.

    The envelope is divided by max(its 99th percentile, floor); a peak must be a local maximum within +/- `local`
    seconds, exceed the moving median (`med_window` seconds) by `delta`, and is dropped if a stronger peak lies
    within `min_gap` seconds. `min_raw` is an absolute floor on the un-normalised flux (white noise never passes
    it). Returns (frame indices, normalised heights, normalised envelope).
    """
    env = np.asarray(env, dtype=np.float32)
    if env.size < 3:
        return np.zeros(0, dtype=int), np.zeros(0), env
    s = env / max(float(np.percentile(env, 99)), floor)
    med = _moving_median(s, int(round(med_window * fps)))
    thr = np.maximum(med + delta, MEDIAN_RATIO * med)       # steady noise never rises far above its own median
    w = max(1, int(round(local * fps)))
    sp = np.pad(s, (w, w), mode="edge")
    mx = np.lib.stride_tricks.sliding_window_view(sp, 2 * w + 1).max(axis=1)
    cand = np.nonzero((s >= mx) & (s > thr) & (env >= min_raw) & (s > 0.0))[0]
    order = cand[np.argsort(-s[cand], kind="stable")]
    gap = max(1, int(round(min_gap * fps)))
    taken = np.zeros(s.size, dtype=bool)
    keep = []
    for k in order:
        lo, hi = max(0, k - gap + 1), min(s.size, k + gap)
        if not taken[lo:hi].any():
            taken[k] = True
            keep.append(int(k))
    keep = np.array(sorted(keep), dtype=int)
    return keep, s[keep], s


def _acf(x):
    n = x.size
    f = np.fft.rfft(x, 2 * n)
    r = np.fft.irfft(f * np.conj(f))[:n]
    r = r / np.maximum(n - np.arange(n), 1)
    return r / max(r[0], 1e-12)


def _interp(r, lags):
    lags = np.asarray(lags, dtype=float)
    ok = (lags >= 0) & (lags < r.size - 1)
    i = np.clip(np.floor(lags).astype(int), 0, r.size - 2)
    fr = lags - i
    v = r[i] * (1 - fr) + r[i + 1] * fr
    return np.where(ok, v, 0.0)


def _comb_energy(r, bpm, fps, harmonics=4):
    """Comb-filter energy of the autocorrelation at a tempo: hits at k periods minus half of the off-beat lags."""
    bpm = np.atleast_1d(np.asarray(bpm, dtype=float))
    period = 60.0 * fps / bpm
    on = sum(_interp(r, k * period) for k in range(1, harmonics + 1))
    off = sum(_interp(r, (k - 0.5) * period) for k in range(1, harmonics + 1))
    return np.maximum(on - OFF_PENALTY * off, 0.0)


def _prior(bpm):
    bpm = np.asarray(bpm, dtype=float)
    lo, hi = BPM_RANGE
    centre = math.sqrt(lo * hi)
    w = np.exp(-0.5 * (np.log2(bpm / centre) / 1.2) ** 2)
    out_of_range = np.where(bpm < lo, bpm / lo, np.where(bpm > hi, hi / bpm, 1.0)) ** 4
    return w * out_of_range


def estimate_tempo(env, fps):
    """Tempo (BPM) from the autocorrelation of an onset-strength envelope: (bpm, ranked candidates).

    Candidates are scored by comb-filter energy times a prior over 60-200 BPM. The winner is then compared with
    its double and half (same comb energy, mild prior) to resolve octave errors.
    """
    x = np.asarray(env, dtype=np.float64)
    if x.size < int(fps * 4) or float(np.std(x)) < 1e-9:
        return None, []
    r = _acf(x - x.mean())
    grid = np.arange(BPM_RANGE[0] * 0.9, BPM_RANGE[1] * 1.1, 0.05)
    score = _comb_energy(r, grid, fps) * _prior(grid)
    best = float(grid[int(np.argmax(score))])
    # octave check: compare the comb energy (autocorrelation at the pulse period) of b with that of 2b
    def pulse(b):
        fine = np.arange(b * 0.97, b * 1.03, 0.05)
        e = _comb_energy(r, fine, fps, harmonics=2)
        j = int(np.argmax(e))
        return float(fine[j]), float(e[j])

    b, e = pulse(best)
    while b < BPM_RANGE[0]:
        b, e = pulse(2 * b)
    while 2 * b <= min(BPM_RANGE[1], UP_LIMIT):
        b2, e2 = pulse(2 * b)
        if e2 >= UP_RATIO * e:
            b, e = b2, e2
        else:
            break
    return b, [round(b, 2), round(b / 2, 2) if b / 2 >= BPM_RANGE[0] else round(b * 2, 2)]


def track_beats(env, fps, bpm, tightness=100.0):
    """Ellis dynamic-programming beat tracking. Returns beat frame indices (array)."""
    env = np.asarray(env, dtype=np.float64)
    n = env.size
    if n < 4 or not bpm:
        return np.zeros(0, dtype=int)
    period = 60.0 * fps / float(bpm)
    s = env / max(float(env.std()), 1e-9)
    sd = max(period / 32.0, 0.5)
    k = np.arange(-int(4 * sd) - 1, int(4 * sd) + 2)
    local = np.convolve(s, np.exp(-0.5 * (k / sd) ** 2), mode="same")
    taus = np.arange(max(1, int(round(period / 2))), int(round(2 * period)) + 1)
    pen = -tightness * np.log(taus / period) ** 2
    best = local.copy()
    back = np.full(n, -1, dtype=int)
    for t in range(n):
        m = taus <= t
        if not m.any():
            continue
        tt = taus[m]
        cand = best[t - tt] + pen[m]
        j = int(np.argmax(cand))
        if cand[j] > 0:
            best[t] = local[t] + cand[j]
            back[t] = t - tt[j]
    lo = max(0, n - int(period))
    t = lo + int(np.argmax(best[lo:]))
    beats = []
    while t >= 0:
        beats.append(t)
        t = back[t]
    return np.array(beats[::-1], dtype=int)


def stack_frames(F, context):
    """Stack frames t - c for each c in `context` (negative c looks ahead); the edges repeat the first / last frame."""
    T = F.shape[0]
    return np.concatenate([F[np.clip(np.arange(T) - c, 0, T - 1)] for c in context], axis=1)


def onset_features(x, sr):
    """The live detector's onset front end (stage.audio.OnsetFeatures) run over a whole buffer.

    Returns (features (frames, width), frame end times in seconds). Frame k ends at sample (k + 1) * hop.
    """
    from stage.audio import OnsetFeatures
    fe = OnsetFeatures(sr)
    n, hop = fe.n, fe.hop
    ring = np.zeros(n)
    x = np.asarray(x, dtype=np.float64)
    feats = []
    for i in range(hop, x.size + 1, hop):
        ring[:-hop] = ring[hop:]
        ring[-hop:] = x[i - hop:i]
        feats.append(fe.step(ring)[0])
    if not feats:
        return np.zeros((0, fe.width)), np.zeros(0)
    return np.array(feats), np.arange(1, len(feats) + 1) * hop / float(sr)


def pick_class_peaks(p, times, thr, offset, min_gap=0.03, local=3):
    """Peaks of one class's probability: local maxima within +/- `local` frames at or above `thr`, the stronger
    of two peaks closer than `min_gap` seconds wins; times are the frame end times minus `offset`."""
    p = np.asarray(p, dtype=float)
    times = np.asarray(times, dtype=float)
    if p.size < 3:
        return np.zeros(0)
    mx = np.lib.stride_tricks.sliding_window_view(np.pad(p, local, mode="edge"), 2 * local + 1).max(axis=1)
    cand = np.nonzero((p >= mx) & (p >= thr))[0]
    keep = []
    for k in cand[np.argsort(-p[cand], kind="stable")]:
        if all(abs(times[k] - times[j]) >= min_gap for j in keep):
            keep.append(int(k))
    keep.sort()
    return times[keep] - offset


def reference_onsets(x, sr, model=None):
    """Kick / snare / hat onset times from the reference classifier (same features as the live detector, but it
    sees 3 frames back and 5 frames ahead, and peaks are picked with hindsight). Dict class -> array."""
    model = model if model is not None else REF_ONSET_MODEL
    out = {c: np.zeros(0) for c in CLASSES}
    if not model:
        return out
    from stage.audio import OnsetNet
    F, times = onset_features(x, sr)
    if F.shape[0] < 3:
        return out
    from stage.audio import evidence
    P = OnsetNet(model)(stack_frames(F, model["context"])) * evidence(F)
    for i, c in enumerate(CLASSES):
        out[c] = pick_class_peaks(P[:, i], times, model["thresholds"][c], model["offsets"][c])
    return out


def analyze_reference(x, sr, gamma=GAMMA):
    """Offline analysis of a mono float array: tempo, beat grid and kick / snare / hat onset times."""
    x = to_mono(x)
    res = RefResult()
    res.sample_rate = int(sr)
    res.duration = x.size / float(sr)
    res.fps = sr / float(HOP)
    if x.size > MAX_REF_SECONDS * sr:
        x = x[-int(MAX_REF_SECONDS * sr):]
    fps = res.fps
    if x.size < N_FFT * 2 or float(np.max(np.abs(x))) < 1e-5:
        return res
    # onsets: the trained reference classifier
    ons = reference_onsets(x, sr)
    for c in CLASSES:
        res.onsets[c] = np.array(_thin(sorted(ons[c].tolist()), 0.03))
    # tempo and beats from a weighted sum of the normalised band flux envelopes
    flux, energy = band_flux(x, sr, gamma)
    norm = {}
    for b in BAND_NAMES:
        k, h, s = pick_peaks(flux[b], fps, min_raw=MIN_RAW[b])
        norm[b] = s
        res.band_peaks[b] = k / fps
    w = {"low": 1.0, "lowmid": 0.5, "mid": 1.0, "high": 1.0, "air": 0.5}
    comb = sum(w[b] * norm[b] for b in BAND_NAMES)
    bpm, cands = estimate_tempo(comb, fps)
    res.tempo_candidates = cands
    if bpm:
        beat_frames = track_beats(comb, fps, bpm)
        bt = beat_frames / fps
        if bt.size >= 8:
            iv = np.diff(bt)
            ok = np.abs(iv / (60.0 / bpm) - 1.0) < 0.08
            if ok.mean() > 0.7:
                slope = np.polyfit(np.arange(bt.size), bt, 1)[0]
                refined = 60.0 / slope
                if abs(refined - bpm) / bpm < 0.03:
                    bpm = float(refined)
        res.tempo_bpm = float(bpm)
        res.beats = beat_frames / fps
    return res


def _thin(ts, gap):
    out = []
    for t in ts:
        if not out or t - out[-1] >= gap:
            out.append(t)
    return out


# =====================================================================================================
# 2. Scoring
# =====================================================================================================

def match_onsets(ref, live, tol=0.05, shift=0.0):
    """One-to-one matching of sorted time lists: nearest unused live onset within +/- tol of each reference.

    `shift` is subtracted from the live times first. Returns a list of (ref_index, live_index).
    """
    ref = np.sort(np.asarray(ref, dtype=float))
    live = np.sort(np.asarray(live, dtype=float)) - shift
    used = np.zeros(live.size, dtype=bool)
    pairs = []
    for i, r in enumerate(ref):
        if live.size == 0:
            break
        j = int(np.searchsorted(live, r))
        best, bd = None, tol + 1e-12
        for c in (j - 2, j - 1, j, j + 1):
            if 0 <= c < live.size and not used[c]:
                d = abs(live[c] - r)
                if d < bd:
                    best, bd = c, d
        if best is not None:
            used[best] = True
            pairs.append((i, best))
    return pairs


def quiet_regions(ref_all, duration, min_silence=1.0, margin=0.3):
    """Spans (start, end) with no reference onset of any class: gaps longer than `min_silence`, shrunk by margin."""
    pts = [0.0] + sorted(float(t) for t in ref_all) + [float(duration)]
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        if b - a >= min_silence:
            s, e = a + margin, b - margin
            if e - s > 0.5:
                out.append((s, e))
    return out


def _r(v, nd=4):
    if v is None:
        return None
    v = float(v)
    return round(v, nd) if math.isfinite(v) else None


def score_class(ref, live, tol=0.05, duration=None, quiet=None, window=(0.0, None), lag_range=(-0.1, 0.3)):
    """Precision, recall, F, latency statistics and false onsets per minute for one class.

    Only onsets inside `window` (start, end) count. Latency is live minus reference for matched pairs.
    `best_lag_s` / `f_at_best_lag` show what F would be if the live onsets were shifted by the best constant lag.
    """
    w0, w1 = window
    ref = np.sort(np.asarray(ref, dtype=float))
    live = np.sort(np.asarray(live, dtype=float))
    if w1 is None:
        w1 = duration if duration is not None else (max(ref.max(initial=0.0), live.max(initial=0.0)) + 1.0)
    ref = ref[(ref >= w0) & (ref <= w1)]
    live = live[(live >= w0) & (live <= w1)]
    pairs = match_onsets(ref, live, tol)
    tp = len(pairs)
    prec = tp / live.size if live.size else None
    rec = tp / ref.size if ref.size else None
    if ref.size == 0 and live.size == 0:
        f = None
    elif tp == 0:
        f = 0.0
    else:
        f = 2 * prec * rec / (prec + rec)
    lat = np.array([live[j] - ref[i] for i, j in pairs])
    out = {"n_ref": int(ref.size), "n_live": int(live.size), "tp": tp, "precision": _r(prec), "recall": _r(rec),
           "f": _r(f), "latency_median_s": _r(np.median(lat)) if lat.size else None,
           "latency_p90_s": _r(np.percentile(lat, 90)) if lat.size else None}
    # false onsets per minute in sections with no reference onsets at all
    fpm = None
    if quiet:
        span = sum(max(0.0, min(e, w1) - max(s, w0)) for s, e in quiet)
        if span >= 1.0:
            n = sum(int(((live >= max(s, w0)) & (live <= min(e, w1))).sum()) for s, e in quiet)
            fpm = n / span * 60.0
    out["false_per_min"] = _r(fpm, 2)
    out["quiet_seconds"] = _r(sum(max(0.0, min(e, w1) - max(s, w0)) for s, e in quiet), 2) if quiet else 0.0
    # best constant lag
    if ref.size and live.size:
        counts = [(len(match_onsets(ref, live, tol, shift=lag)), float(lag))
                  for lag in np.arange(lag_range[0], lag_range[1] + 1e-9, 0.01)]
        n = max(c for c, _ in counts)
        lag = float(np.median([l for c, l in counts if c == n]))      # middle of the best plateau
        if n > 0:
            p2, r2 = n / live.size, n / ref.size
            out["best_lag_s"] = _r(lag, 3)
            out["f_at_best_lag"] = _r(2 * p2 * r2 / (p2 + r2))
        else:
            out["best_lag_s"], out["f_at_best_lag"] = None, None
    else:
        out["best_lag_s"], out["f_at_best_lag"] = None, None
    return out


def mean_f(scores):
    """Mean F over the classes that have reference onsets (a class the detector missed entirely counts as 0)."""
    vals = [(s.get("f") or 0.0) for c, s in scores.items() if c in CLASSES and s.get("n_ref", 0) > 0]
    return float(np.mean(vals)) if vals else 0.0


def score_live(ref, live_onsets, duration, tol=0.05, warmup=1.0, tail=0.3):
    """Score live onset lists (dict class -> times) against a RefResult. Returns dict class -> score dict."""
    window = (warmup, max(warmup, duration - tail))
    quiet = quiet_regions(ref.all_onsets(), duration)
    out = {}
    for c in CLASSES:
        out[c] = score_class(ref.onsets[c], live_onsets.get(c, []), tol, duration, quiet, window)
    return out


def band_stats(series, silence=None):
    """Usage statistics of band values (0..1) sampled at BAND_RATE: how much range, clipped, stuck near zero."""
    out = {}
    keep = None
    if silence is not None and len(silence):
        keep = np.asarray(silence, dtype=float) < 0.5
    for name, vals in series.items():
        v = np.asarray(vals, dtype=float)
        if keep is not None and keep.size == v.size and keep.any():
            v = v[keep]
        if v.size == 0:
            continue
        p5, p50, p95 = np.percentile(v, [5, 50, 95])
        clipped, stuck = float((v >= 0.99).mean()), float((v <= 0.02).mean())
        flags = []
        if clipped > 0.15:
            flags.append("clipped")
        if stuck > 0.5:
            flags.append("stuck_low")
        if p95 - p5 < 0.25:
            flags.append("narrow")
        out[name] = {"p5": _r(p5, 3), "p50": _r(p50, 3), "p95": _r(p95, 3), "range_used": _r(p95 - p5, 3),
                     "frac_clipped": _r(clipped, 3), "frac_stuck_low": _r(stuck, 3), "flags": flags}
    return out


# =====================================================================================================
# 3. Parameter grid
# =====================================================================================================

SWEEPABLE = ("kick_threshold", "snare_threshold", "hat_threshold", "min_gap")


def default_grid():
    """At most MAX_SETS parameter sets: the defaults, one-at-a-time threshold changes, and a few joint changes."""
    one = [("kick_threshold", (0.3, 0.45, 0.6, 0.75)), ("snare_threshold", (0.3, 0.45, 0.6, 0.75)),
           ("hat_threshold", (0.3, 0.45, 0.6, 0.75)), ("min_gap", (0.04, 0.09))]
    grid = [("default", {})]
    for p, vals in one:
        for v in vals:
            grid.append((f"{p}={v:g}", {p: v}))
    grid += [
        ("all_sensitive", {"kick_threshold": 0.3, "snare_threshold": 0.3, "hat_threshold": 0.3}),
        ("all_strict", {"kick_threshold": 0.75, "snare_threshold": 0.75, "hat_threshold": 0.75}),
        ("sh_strict", {"snare_threshold": 0.75, "hat_threshold": 0.75}),
        ("sh_sensitive", {"snare_threshold": 0.3, "hat_threshold": 0.3}),
    ]
    return grid[:MAX_SETS]


# =====================================================================================================
# 4. Live capture
# =====================================================================================================

class LiveRecorder:
    """Capture tap: keeps the audio in an in-memory buffer and logs what the live detectors do.

    `tap(block, t)` is what LoopbackSource calls on the capture thread after the primary Analyzer has seen the
    block. Onset times use the sample clock (samples received / sample rate), `wall` the arrival time `t` relative
    to the first block. Extra (sweep) analyzers are fed from a worker thread so the capture is never slowed.
    """

    def __init__(self, primary, sample_rate, max_seconds, extras=None):
        from stage.audio import ONSET_NAMES
        self.names = ONSET_NAMES
        self.primary = primary
        self.sr = int(sample_rate)
        self.buf = np.zeros(int((max_seconds + 5) * self.sr), dtype=np.float32)
        self.n = 0
        self.t_first = None
        self.last = {k: primary.onset_count(k) for k in ONSET_NAMES}
        self.events = {k: [] for k in ONSET_NAMES}
        self.wall = {k: [] for k in ONSET_NAMES}
        self.band_t, self.bands = [], {k: [] for k in LIVE_BAND_KEYS + ["level", "silence"]}
        self._next_band = 0.0
        self.extras = list(extras or [])           # (name, params, Analyzer)
        self.extra_events = {n: {k: [] for k in CLASSES} for n, _, _ in self.extras}
        self.extra_last = {n: {k: 0 for k in CLASSES} for n, _, _ in self.extras}
        self.extra_cpu = {n: 0.0 for n, _, _ in self.extras}
        self.extra_n = 0
        self.max_backlog = 0
        self._q = queue.Queue()
        self._worker = None
        if self.extras:
            self._worker = threading.Thread(target=self._work, name="soundcheck-sweep", daemon=True)
            self._worker.start()
        self.sq = []

    @property
    def seconds(self):
        return self.n / float(self.sr)

    def tap(self, block, t):
        m = to_mono(block)
        if m.size == 0:
            return
        if self.t_first is None:
            self.t_first = t
        end = min(self.buf.size, self.n + m.size)
        take = end - self.n
        if take > 0:
            self.buf[self.n:end] = m[:take]
        self.n += m.size
        te = self.n / float(self.sr)
        for k in self.names:
            c = self.primary.onset_count(k)
            if c > self.last[k]:
                self.events[k].extend([te] * (c - self.last[k]))
                self.wall[k].extend([t - self.t_first] * (c - self.last[k]))
                self.last[k] = c
        while self._next_band <= te:
            f = self.primary.features()
            self.band_t.append(self._next_band)
            for k in self.bands:
                self.bands[k].append(float(f[k]))
            self._next_band += 1.0 / BAND_RATE
        if self._worker is not None:
            self._q.put((m.copy(), te))
            self.max_backlog = max(self.max_backlog, self._q.qsize())

    def _work(self):
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                return
            m, te = item
            for name, _, an in self.extras:
                c0 = time.thread_time()
                an.feed(m)
                self.extra_cpu[name] += time.thread_time() - c0
                for k in CLASSES:
                    c = an.onset_count(k)
                    if c > self.extra_last[name][k]:
                        self.extra_events[name][k].extend([te] * (c - self.extra_last[name][k]))
                        self.extra_last[name][k] = c
            self.extra_n += m.size
            self._q.task_done()

    def finish(self, timeout=120.0):
        """Wait for the sweep worker to drain its queue; returns True if it finished in time."""
        if self._worker is None:
            return True
        self._q.put(None)
        self._worker.join(timeout)
        return not self._worker.is_alive()

    def audio(self):
        return self.buf[:min(self.n, self.buf.size)]


def capture_stats(x, sr):
    """Level statistics of the captured audio (numbers only)."""
    if x.size == 0:
        return {"samples": 0, "rms": 0.0, "peak": 0.0, "audible_fraction": 0.0}
    blk = int(0.1 * sr)
    nb = x.size // blk
    rms_b = np.sqrt((x[:nb * blk].reshape(nb, blk) ** 2).mean(axis=1)) if nb else np.zeros(1)
    return {"samples": int(x.size), "rms": _r(np.sqrt((x.astype(np.float64) ** 2).mean()), 6),
            "peak": _r(np.abs(x).max(), 4), "audible_fraction": _r(float((rms_b > 0.002).mean()), 3)}


def is_silent(stats):
    return stats["samples"] == 0 or stats["audible_fraction"] < 0.05


SILENT_MESSAGE = ("soundcheck: the capture stayed silent. Nothing was heard on the loopback device. Start the "
                  "music on THIS computer's default output (or pick another with --device, see 'devices'), "
                  "turn the volume up, and run again.")


def run_listen(args, capture=None, say=print):
    """Do one capture and write the results. Returns the process exit code."""
    from stage.audio import Analyzer, LoopbackSource
    sr = int(args.sample_rate)
    primary = Analyzer(sample_rate=sr)
    grid = []
    if args.sweep:
        grid = list(getattr(args, 'grid', None) or default_grid())[:min(MAX_SETS, int(args.max_sets))]
        grid = [g for g in grid if g[0] != "default"]
    extras = [(name, params, Analyzer(sample_rate=sr, **params)) for name, params in grid]
    rec = LiveRecorder(primary, sr, args.seconds, extras)
    src = LoopbackSource(primary, device=args.device, capture=capture, log=lambda m: say(m),
                         wait=lambda stop, s: stop.wait(min(s, 0.2)))
    src.taps.append(rec.tap)
    target = int(args.seconds * sr)
    say(f"soundcheck: listening for {args.seconds:g} s to {args.label!r}"
        + (f" with {len(extras) + 1} parameter sets" if extras else ""))
    t0 = time.monotonic()
    src.start()
    last_n, last_change = 0, t0
    try:
        while rec.n < target:
            time.sleep(0.02)
            now = time.monotonic()
            if rec.n != last_n:
                last_n, last_change = rec.n, now
            if rec.n == 0 and now - t0 > args.start_timeout:
                break
            if rec.n > 0 and now - last_change > args.start_timeout:
                break
            if now - t0 > args.seconds + args.start_timeout + 30:
                break
    except KeyboardInterrupt:
        say("soundcheck: interrupted, scoring what was captured")
    src.stop()
    drained = rec.finish()
    x = rec.audio()
    stats = capture_stats(x, sr)
    if is_silent(stats):
        say(SILENT_MESSAGE)
        return 2
    if x.size < 4 * sr:
        say(f"soundcheck: only {x.size / sr:.1f} s of audio arrived; need at least 4 s")
        return 2
    dur = x.size / float(sr)
    say("soundcheck: analysing the buffer (in memory)...")
    ref = analyze_reference(x, sr)
    result = build_result(args, rec, ref, stats, dur, drained)
    del x
    os.makedirs(args.out, exist_ok=True)
    base = os.path.join(args.out, slug(args.label))
    with open(base + ".json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, separators=(",", ":"))
    try:
        write_plot(base + ".png", result)
    except Exception as ex:   # noqa: BLE001
        say(f"soundcheck: plot skipped ({type(ex).__name__}: {ex})")
    say(format_summary(result))
    say(f"soundcheck: wrote {base}.json and {base}.png (numbers only, no audio was stored)")
    return 0


def slug(label):
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", str(label)).strip("._")
    return s[:80] or "track"


def build_result(args, rec, ref, stats, dur, drained=True):
    live = {k: rec.events[k] for k in rec.names}
    scores = score_live(ref, live, dur)
    res = {"schema": SCHEMA_VERSION, "label": args.label, "seconds": _r(dur, 2), "sample_rate": rec.sr,
           "capture": dict(stats, dropped=int(rec.primary.dropped)),
           "reference": {"tempo_bpm": _r(ref.tempo_bpm, 2), "tempo_candidates": ref.tempo_candidates,
                         "beats": [_r(t, 3) for t in ref.beats],
                         "onsets": {c: [_r(t, 3) for t in ref.onsets[c]] for c in CLASSES}},
           "live": {"onsets": {k: [_r(t, 3) for t in live[k]] for k in live},
                    "onset_wall_s": {k: [_r(t, 3) for t in rec.wall[k]] for k in rec.wall},
                    "bands": {"rate_hz": BAND_RATE, "series": {k: [_r(v, 3) for v in rec.bands[k]]
                                                                 for k in rec.bands}}},
           "scores": scores, "mean_f": _r(mean_f(scores)),
           "band_stats": band_stats({k: rec.bands[k] for k in LIVE_BAND_KEYS}, rec.bands["silence"])}
    sets = [{"name": "default", "params": {}, "cpu_fraction": None, "scores": scores, "mean_f": _r(mean_f(scores))}]
    if rec.extras:
        for name, params, _ in rec.extras:
            sc = score_live(ref, rec.extra_events[name], dur)
            sets.append({"name": name, "params": params, "scores": sc, "mean_f": _r(mean_f(sc)),
                         "cpu_fraction": _r(rec.extra_cpu[name] / max(dur, 1e-9), 4)})
        res["sweep"] = {"sets": sets, "best": best_sets(sets), "keeps_up": bool(drained),
                        "max_backlog_blocks": rec.max_backlog,
                        "total_cpu_fraction": _r(sum(rec.extra_cpu.values()) / max(dur, 1e-9), 4)}
    return res


def best_sets(sets):
    """Best set per class and overall, with the gain over the defaults (set named 'default')."""
    base = next((s for s in sets if s["name"] == "default"), sets[0])
    out = {}
    for c in list(CLASSES) + ["overall"]:
        def val(s, c=c):
            return (s["mean_f"] if c == "overall" else (s["scores"][c].get("f") or 0.0)) or 0.0
        b = max(sets, key=val)
        out[c] = {"name": b["name"], "params": b["params"], "f": _r(val(b)), "default_f": _r(val(base)),
                  "gain": _r(val(b) - val(base))}
    return out


def _fmt(v, w=6, nd=2):
    return f"{'-':>{w}}" if v is None else f"{v:>{w}.{nd}f}"


def format_summary(res):
    lines = []
    ref = res["reference"]
    bpm = ref["tempo_bpm"]
    lines.append(f"track {res['label']!r}  {res['seconds']:.1f} s  reference tempo "
                 + (f"{bpm:.1f} BPM" if bpm else "unknown") + f"  mean F {res['mean_f']:.2f}")
    lines.append("class   n_ref n_live  prec   rec     F   lat_med lat_p90  false/min  F@best_lag(lag)")
    for c in CLASSES:
        s = res["scores"][c]
        lag = s.get("best_lag_s")
        lines.append(f"{c:<7}{s['n_ref']:>5}{s['n_live']:>7} {_fmt(s['precision'])} {_fmt(s['recall'])} "
                     f"{_fmt(s['f'])}  {_fmt(s['latency_median_s'], 7, 3)} {_fmt(s['latency_p90_s'], 7, 3)} "
                     f"{_fmt(s['false_per_min'], 9, 1)}  {_fmt(s.get('f_at_best_lag'))}"
                     + (f" ({lag:+.2f}s)" if lag is not None else ""))
    lines.append("band        p5   p50   p95  range clipped stuck  flags")
    for k in ("low", "mid", "high"):
        b = res["band_stats"].get(k)
        if b:
            lines.append(f"{k:<8}{b['p5']:>7.2f}{b['p50']:>6.2f}{b['p95']:>6.2f}{b['range_used']:>7.2f}"
                         f"{b['frac_clipped'] * 100:>7.0f}%{b['frac_stuck_low'] * 100:>5.0f}%  "
                         + ",".join(b["flags"]))
    sw = res.get("sweep")
    if sw:
        lines.append("")
        lines.append(f"sweep: {len(sw['sets'])} parameter sets, extra CPU about "
                     f"{sw['total_cpu_fraction'] * 100:.0f}% of one core in total"
                     + ("" if sw["keeps_up"] else "  (WORKER DID NOT KEEP UP)"))
        lines.append(f"{'set':<24}{'kickF':>7}{'snareF':>7}{'hatF':>7}{'mean':>7}{'cpu%':>6}")
        for s in sorted(sw["sets"], key=lambda s: -(s["mean_f"] or 0)):
            cpu = s["cpu_fraction"]
            lines.append(f"{s['name']:<24}" + "".join(_fmt(s['scores'][c].get('f'), 7) for c in CLASSES)
                         + _fmt(s["mean_f"], 7) + (_fmt(cpu * 100, 6, 1) if cpu is not None else f"{'':>6}"))
        for c, b in sw["best"].items():
            lines.append(f"best {c:<8}: {b['name']:<22} F {b['f']:.2f} (default {b['default_f']:.2f}, "
                         f"{b['gain']:+.2f})")
    return "\n".join(lines)


# =====================================================================================================
# 5. Plot (matplotlib if importable, else a plain Pillow drawing)
# =====================================================================================================

def write_plot(path, res):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:   # noqa: BLE001
        return _plot_pillow(path, res)
    dur = res["seconds"]
    fig, axes = plt.subplots(4, 1, figsize=(11, 7), sharex=True, dpi=80,
                             gridspec_kw={"height_ratios": [1, 1, 1, 1.6]})
    for ax, c in zip(axes[:3], CLASSES):
        r = res["reference"]["onsets"][c]
        lv = res["live"]["onsets"][c]
        ax.vlines(r, 0, 1, color="tab:blue", lw=1, label="reference")
        ax.vlines(lv, -1, 0, color="tab:red", lw=1, label="live")
        s = res["scores"][c]
        ax.set_ylabel(c)
        ax.set_yticks([])
        ax.set_title(f"{c}: F {s['f'] if s['f'] is not None else '-'}  prec {s['precision']}  rec {s['recall']}",
                     fontsize=8, loc="left")
        if c == "kick":
            ax.legend(loc="upper right", fontsize=7)
    b = res["live"]["bands"]
    t = np.arange(len(b["series"]["low"])) / b["rate_hz"]
    for k, col in (("low", "tab:red"), ("mid", "tab:green"), ("high", "tab:blue")):
        axes[3].plot(t, b["series"][k], color=col, lw=0.8, label=k)
    axes[3].set_ylim(0, 1.05)
    axes[3].set_ylabel("bands")
    axes[3].legend(loc="upper right", fontsize=7, ncol=3)
    axes[3].set_xlabel("seconds")
    axes[3].set_xlim(0, dur)
    bpm = res["reference"]["tempo_bpm"]
    fig.suptitle(f"{res['label']}  tempo {bpm if bpm else '?'} BPM", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def _plot_pillow(path, res):
    from PIL import Image, ImageDraw
    w, h = 960, 520
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    dur = max(res["seconds"], 1e-6)
    rows = list(CLASSES) + ["bands"]
    rh = h // len(rows)
    for i, name in enumerate(rows):
        y0 = i * rh
        d.line([(0, y0), (w, y0)], fill=(200, 200, 200))
        d.text((4, y0 + 2), name, fill="black")
        mid = y0 + rh // 2
        if name == "bands":
            b = res["live"]["bands"]
            for k, col in (("low", (200, 40, 40)), ("mid", (40, 160, 40)), ("high", (40, 40, 200))):
                v = b["series"][k]
                pts = [(j / len(v) * w, y0 + rh - 4 - v[j] * (rh - 8)) for j in range(len(v))]
                if len(pts) > 1:
                    d.line(pts, fill=col)
        else:
            for t in res["reference"]["onsets"][name]:
                x = t / dur * w
                d.line([(x, mid - rh // 2 + 4), (x, mid)], fill=(40, 40, 200))
            for t in res["live"]["onsets"][name]:
                x = t / dur * w
                d.line([(x, mid), (x, mid + rh // 2 - 4)], fill=(200, 40, 40))
    img.save(path, optimize=True)


# =====================================================================================================
# 6. Report across tracks
# =====================================================================================================

def load_results(paths):
    out = []
    for p in paths:
        try:
            with open(p, "r", encoding="utf-8") as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            continue
        if isinstance(d, dict) and d.get("schema") == SCHEMA_VERSION and "scores" in d:
            out.append(d)
    return out


def merge_report(results):
    """Per parameter set: mean and worst F per class and overall across tracks."""
    table = {}
    for res in results:
        sets = res.get("sweep", {}).get("sets") or [{"name": "default", "params": {}, "scores": res["scores"],
                                                     "mean_f": res["mean_f"]}]
        for s in sets:
            e = table.setdefault(s["name"], {"params": s["params"], "tracks": 0, "overall": [],
                                             **{c: [] for c in CLASSES}})
            e["tracks"] += 1
            e["overall"].append(s["mean_f"] or 0.0)
            for c in CLASSES:
                sc = s["scores"][c]
                if sc.get("n_ref", 0) > 0:
                    e[c].append(sc.get("f") or 0.0)
    rows = []
    for name, e in table.items():
        row = {"name": name, "params": e["params"], "tracks": e["tracks"]}
        for c in CLASSES + ("overall",):
            v = e[c]
            row[c] = {"mean": _r(np.mean(v)) if v else None, "worst": _r(min(v)) if v else None, "n": len(v)}
        rows.append(row)
    rows.sort(key=lambda r: -(r["overall"]["mean"] or 0.0))
    return rows


def format_report(rows, results):
    lines = [f"{len(results)} track(s): " + ", ".join(str(r["label"]) for r in results)]
    hdr = f"{'set':<24}{'tracks':>6}" + "".join(f"{c + ' mean/worst':>17}" for c in CLASSES) + f"{'overall mean/worst':>20}"
    lines.append(hdr)
    for r in rows:
        cells = "".join(f"{_fmt(r[c]['mean'], 8)}/{_fmt(r[c]['worst'], 7)} " for c in CLASSES)
        lines.append(f"{r['name']:<24}{r['tracks']:>6}{cells}  {_fmt(r['overall']['mean'], 7)}/"
                     f"{_fmt(r['overall']['worst'], 7)}")
    if rows:
        multi = [r for r in rows if r["tracks"] == max(x["tracks"] for x in rows)]
        best_worst = max(multi, key=lambda r: (r["overall"]["worst"] or 0.0, r["overall"]["mean"] or 0.0))
        best_mean = multi[0]
        base = next((r for r in rows if r["name"] == "default"), None)
        lines.append(f"best mean F: {best_mean['name']}  best worst-case F: {best_worst['name']} "
                     f"{json.dumps(best_worst['params'])}")
        if base:
            lines.append(f"default: mean {base['overall']['mean']}, worst {base['overall']['worst']}")
    return "\n".join(lines)


# =====================================================================================================
# 7. Command line
# =====================================================================================================

def build_parser():
    p = argparse.ArgumentParser(prog="python -m stage.tools.soundcheck",
                                description="Measure and tune Stage's sound detection. Never stores audio.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("devices", help="list output devices that can be captured in loopback")
    li = sub.add_parser("listen", help="capture, analyse and score one track")
    li.add_argument("--seconds", type=float, default=45.0)
    li.add_argument("--label", default="track")
    li.add_argument("--out", default="soundcheck")
    li.add_argument("--device", default=None, help="output device name (substring); default is the default output")
    li.add_argument("--sweep", action="store_true", help="also run the parameter grid (up to 24 sets) in parallel")
    li.add_argument("--max-sets", type=int, default=MAX_SETS)
    li.add_argument("--sample-rate", type=int, default=48000)
    li.add_argument("--start-timeout", type=float, default=6.0,
                    help="give up if no audio arrives (or it stops arriving) for this many seconds")
    rp = sub.add_parser("report", help="merge several tracks' JSON files into one table")
    rp.add_argument("files", nargs="+")
    rp.add_argument("--json", default=None, help="also write the merged table here")
    return p


def main(argv=None, capture=None, say=print):
    import glob
    args = build_parser().parse_args(argv)
    if args.cmd == "devices":
        from stage.audio import list_devices
        names = list_devices()
        say("\n".join(names) if names else "no loopback-capable output devices found (is 'soundcard' working?)")
        return 0
    if args.cmd == "listen":
        if args.seconds < 5 or args.seconds > 600:
            say("soundcheck: --seconds must be between 5 and 600")
            return 2
        return run_listen(args, capture=capture, say=say)
    if args.cmd == "report":
        paths = []
        for f in args.files:
            paths.extend(sorted(glob.glob(f)) or [f])
        results = load_results(paths)
        if not results:
            say("soundcheck: no usable soundcheck JSON files found")
            return 2
        rows = merge_report(results)
        say(format_report(rows, results))
        if args.json:
            with open(args.json, "w", encoding="utf-8") as fh:
                json.dump({"tracks": [r["label"] for r in results], "sets": rows}, fh, separators=(",", ":"))
        return 0
    return 2


# =====================================================================================================
# 8. Trained reference classifier
# =====================================================================================================
# The trained weights are DATA under their own licence (CC BY-NC-SA 4.0, see stage/models/README.md): they are not
# part of the AGPL code and are loaded if the file is present. Without it kick / snare / hat detection is off and
# everything else (bands, level, tempo from the beat clock) works as usual.
def _load_onset_model(name):
    import json as _json
    import pathlib as _pathlib
    p = _pathlib.Path(__file__).resolve().parent.parent / "models" / (name + ".json")
    try:
        return _json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


REF_ONSET_MODEL = _load_onset_model("drum_onsets_reference")


if __name__ == "__main__":
    sys.exit(main())

