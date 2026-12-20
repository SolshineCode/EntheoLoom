"""Motion tempo of a clip, read from the picture itself (library clips carry no audio).

    python -m loopkit.tempo CLIP_OR_FOLDER [...] [--write]       report (and with --write store) a clip's motion tempo

How: every frame pair gives a motion-energy number (mean absolute grey difference, for the whole picture and for each
cell of a 3 x 3 grid, so a beat that only moves part of the picture still counts). Each series has its slow trend
taken out; the whole-picture autocorrelation and the pooled cell autocorrelation are compared and the stronger one used. A loop clip is periodic in its own length, so its autocorrelation
is circular and the candidates are whole beat counts (lag = frames / beats); a source video is not, so the candidates
are lags on a fine grid. A candidate scores r(L) + r(2L) / 2 + r(3L) / 3 (a real beat repeats), weighted a little
toward the tempos people dance at. The winner is folded by powers of two into FOLD_LO..FOLD_HI (a pulse every other
beat reads as half time, a pulse every half beat as double time) and a loop's beat count is made a whole number.

What comes back (analyze): bpm (folded; None when nothing could be read), raw_bpm (before folding), octaves (powers
of two applied), confidence 0..1, loop_beats (circular clips: whole beats in the loop, else None), beats (loop length
in beats at `bpm`, may be fractional), phase_frames (frames where the motion peaks, one per beat) and
phase_offset_beats (where the first peak falls inside a beat, 0..1) and phase_strength (0..1: how sharp the peak is).

Honesty: the number is a reading of the picture, not a fact about it. Smooth motion with no beat-like events (a slow
unfolding, a drifting tunnel) gives a low confidence, and ingest then keeps the tempo it was given or its default
instead of acting on it. Octave errors (half or double the felt tempo) are the usual miss. Reads no file but the
clip it is given, never audio. The sidecar block (motion_block) is additive: older readers ignore it.
"""
import argparse
import math
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

METHOD = "autocorr-v1"
FOLD_LO, FOLD_HI = 80.0, 165.0       # the range the tempo is folded into (more than one octave wide)
MIN_BPM, MAX_BPM = 40.0, 240.0       # tempos the search considers before folding
PRIOR_BPM, PRIOR_OCT = 120.0, 1.2    # a gentle preference for tempos near 120 (width in octaves)
GRID = 3                             # the picture is split GRID x GRID for the per-region energies
MAX_PEAKS = 64
TRUST = 0.4                          # confidence at which ingest and the library believe the reading
MIN_FRAMES = 8


def motion_energy(gray, circular: bool = False) -> np.ndarray:
    """Per-frame motion energy: mean |frame[i+1] - frame[i]|. A loop wraps (the last frame goes to the first); a
    source video repeats its last value. `gray` is (n, h, w)."""
    g = np.asarray(gray, np.float32)
    n = len(g)
    if n == 0:
        return np.zeros(0)
    e = np.empty(n)
    d = np.abs(np.diff(g, axis=0)).reshape(n - 1, -1).mean(axis=1) if n > 1 else np.zeros(0)
    e[:n - 1] = d
    if n > 1:
        e[n - 1] = float(np.abs(g[0] - g[n - 1]).mean()) if circular else d[-1]
    else:
        e[0] = 0.0
    return e


def _region_energies(gray, circular):
    """Global energy first, then one series per grid cell: (series, n)."""
    g = np.asarray(gray, np.float32)
    n, h, w = g.shape
    nxt = np.concatenate([g[1:], g[:1] if circular else g[-1:]]) if n > 1 else g
    d = np.abs(nxt - g)
    if not circular and n > 1:
        d[-1] = d[-2]
    out = [d.reshape(n, -1).mean(axis=1)]
    ys, xs = np.linspace(0, h, GRID + 1).astype(int), np.linspace(0, w, GRID + 1).astype(int)
    for i in range(GRID):
        for j in range(GRID):
            cell = d[:, ys[i]:max(ys[i + 1], ys[i] + 1), xs[j]:max(xs[j + 1], xs[j] + 1)]
            out.append(cell.reshape(n, -1).mean(axis=1))
    return np.array(out)


def fold_bpm(bpm: float, lo: float = FOLD_LO, hi: float = FOLD_HI):
    """(bpm folded by powers of two into [lo, hi), octaves applied: +1 means doubled once, -1 halved once)."""
    if not (math.isfinite(bpm) and bpm > 0):
        raise ValueError(f"bpm must be positive, got {bpm!r}")
    if not (0 < lo and hi >= 2.0 * lo * 0.99):
        raise ValueError(f"the fold range must be at least one octave wide, got {lo}..{hi}")
    k = 0
    while bpm < lo:
        bpm, k = bpm * 2.0, k + 1
    while bpm >= hi:
        bpm, k = bpm / 2.0, k - 1
    return bpm, k


def _detrend(x, win, circular):
    """x minus its moving average over `win` frames (a high-pass that keeps the beat-rate part)."""
    n = len(x)
    win = max(3, min(win | 1, n if n % 2 else n - 1))
    pad = win // 2
    if circular:
        ext = np.concatenate([x[-pad:], x, x[:pad]]) if pad else x
    else:
        ext = np.concatenate([np.full(pad, x[:pad + 1].mean()), x, np.full(pad, x[-pad - 1:].mean())])
    sm = np.convolve(ext, np.ones(win) / win, mode="valid")[:n]
    return x - sm


def _acf(x, circular):
    n = len(x)
    if circular:
        f = np.fft.rfft(x)
        return np.fft.irfft(f * np.conj(f), n)
    f = np.fft.rfft(x, 2 * n)
    a = np.fft.irfft(f * np.conj(f), 2 * n)[:n]
    return a * (n / np.maximum(n - np.arange(n), 1))      # unbiased


def _at(r, lag, circular):
    """r at a fractional lag, linearly interpolated (wrapping for a loop); 0 outside a source's range."""
    n = len(r)
    i = np.floor(lag).astype(int)
    f = lag - i
    if circular:
        return r[i % n] * (1 - f) + r[(i + 1) % n] * f
    ok = (i >= 0) & (i + 1 < n)
    out = np.zeros_like(lag, dtype=float)
    out[ok] = r[i[ok]] * (1 - f[ok]) + r[i[ok] + 1] * f[ok]
    return out


def _prior(bpm):
    return np.exp(-0.5 * (np.log2(bpm / PRIOR_BPM) / PRIOR_OCT) ** 2)


def cadence_frames(e, fps: float = 24.0, circular: bool = False):
    """The period in frames (2..6, and under a quarter second) of a frame-cadence artifact in an energy series, or
    None. A clip made at a lower frame rate and resampled holds or jumps every few frames; that regular spike train
    repeats far faster than music and would otherwise alias into the tempo range."""
    x = np.asarray(e, float)
    n = len(x)
    if n < 24:
        return None
    x = x - x.mean()
    v = float((x * x).sum())
    if v <= 1e-12:
        return None
    a = _acf(x, circular) / v
    best, bp = 0.0, None
    for p in range(2, min(6, int(0.25 * fps)) + 1):
        if 2 * p < n and a[p] > best and a[p] >= 0.5 and a[2 * p] >= 0.35 and a[p] >= a[p - 1] and a[p] >= a[p + 1]:
            best, bp = float(a[p]), p
    return bp


def _none(reason):
    return dict(cadence_frames=None, bpm=None, raw_bpm=None, octaves=0, confidence=0.0, loop_beats=None, beats=None, phase_frames=[],
                phase_offset_beats=0.0, phase_strength=0.0, method=METHOD, note=reason)


def phase_for(det0, bpm: float, fps: float):
    """Where the motion peaks on a beat grid of `bpm`: (frames, offset of the first peak in beats 0..1, strength 0..1)
    from the circular mean phase of a (detrended, whole-picture) energy series."""
    n = len(det0)
    period = 60.0 * fps / bpm
    wgt = det0 - det0.min()
    z = (wgt * np.exp(-2j * math.pi * np.arange(n) / period)).sum()
    tot = float(wgt.sum())
    strength = float(abs(z) / tot) if tot > 0 else 0.0
    # where the motion peaks: the beat-folded energy profile's highest frame (its centre of mass would trail the onset of
    # a flash that decays). Energy i is the change from frame i to i+1, so the new picture shows on frame i + 1.
    bins = np.minimum((np.arange(n) % period).astype(int), max(int(math.ceil(period)) - 1, 0))
    prof = np.bincount(bins, weights=wgt, minlength=int(math.ceil(period)))
    cnt = np.bincount(bins, minlength=len(prof))
    prof = np.where(cnt > 0, prof / np.maximum(cnt, 1), 0.0)
    f0 = (float(np.argmax(prof)) + 1.0) % period
    peaks = [int(round(f0 + k * period)) for k in range(int(math.ceil(n / period)) + 1)]
    return [p for p in peaks if 0 <= p < n], float((f0 / period) % 1.0), float(np.clip(strength * 2.0, 0.0, 1.0))


def phase_of(gray, fps, bpm: float, circular: bool = False):
    """phase_for on a clip's own frames: (frames, offset in beats, strength)."""
    g = np.asarray(gray, np.float32)
    if len(g) < MIN_FRAMES:
        return [], 0.0, 0.0
    s = _region_energies(g, circular)[0]
    cad = cadence_frames(_detrend(s, int(round(2.0 * fps)), circular), fps, circular)
    if cad:
        s = np.convolve(np.concatenate([s[-cad:], s, s[:cad]]) if circular else
                        np.concatenate([np.full(cad, s[0]), s, np.full(cad, s[-1])]), np.ones(cad) / cad, "same")[cad:-cad]
    return phase_for(_detrend(s, int(round(2.0 * fps)), circular), bpm, fps)


def analyze(gray, fps, circular: bool = False, lo: float = FOLD_LO, hi: float = FOLD_HI) -> dict:
    """Read the motion tempo of `gray` ((n, h, w) frames at `fps`). See the module docstring for the result."""
    fps = float(fps)
    g = np.asarray(gray, np.float32)
    n = len(g)
    if g.ndim != 3 or n < MIN_FRAMES or not (math.isfinite(fps) and fps > 0):
        return _none("too few frames")
    series = _region_energies(g, circular)
    cad = cadence_frames(_detrend(series[0], int(round(2.0 * fps)), circular), fps, circular)
    if cad:                                              # a boxcar of the cadence's length removes it and its harmonics
        k = np.ones(cad) / cad
        series = np.array([np.convolve(np.concatenate([s[-cad:], s, s[:cad]]) if circular else
                                       np.concatenate([np.full(cad, s[0]), s, np.full(cad, s[-1])]), k, "same")[cad:-cad]
                           for s in series])
    win = int(round(2.0 * fps))
    det = np.array([_detrend(s, win, circular) for s in series])
    var = (det ** 2).sum(axis=1)
    if var[0] < 1e-9 and var.max() < 1e-9:
        return _none("no motion")
    a0 = _acf(det[0], circular)
    pool = sum(_acf(s, circular) for s in det[1:])
    if a0[0] <= 1e-12 and pool[0] <= 1e-12:
        return _none("no motion")
    # the whole-picture series, or the cells pooled (a beat that only moves part of the picture): whichever repeats more
    ra = a0 / a0[0] if a0[0] > 1e-12 else np.zeros(n)
    rp = pool / pool[0] if pool[0] > 1e-12 else np.zeros(n)
    r = np.maximum(ra, rp)
    r[0] = 1.0
    # candidate lags (frames per beat)
    lag_lo, lag_hi = 60.0 * fps / MAX_BPM, 60.0 * fps / MIN_BPM
    if circular:
        m_lo, m_hi = max(1, int(math.ceil(n / lag_hi))), int(math.floor(n / max(lag_lo, 1.0)))
        if m_hi < m_lo:
            return _none("loop too short")
        lags = n / np.arange(m_lo, m_hi + 1, dtype=float)
    else:
        lag_hi = min(lag_hi, n / 2.0)
        if lag_hi <= lag_lo + 0.5:
            return _none("clip too short for this tempo range")
        lags = np.arange(max(lag_lo, 1.5), lag_hi, 0.1)
    w = (1.0, 0.5, 1.0 / 3.0)
    num = np.zeros_like(lags)
    den = np.zeros_like(lags)
    for k, wk in enumerate(w, start=1):
        kl = lags * k
        use = kl < (n if circular else n - 1.0)
        v = _at(r, np.where(use, kl, 0.0), circular)
        num += np.where(use, wk * v, 0.0)
        den += np.where(use, wk, 0.0)
    raw = num / np.maximum(den, 1e-9)
    raw = np.where(den > 0, raw, -1.0)
    bpms = 60.0 * fps / lags
    score = raw * (0.7 + 0.3 * _prior(bpms))
    b = int(np.argmax(score))
    best_lag, s_raw = float(lags[b]), float(raw[b])
    if not circular and 0 < b < len(lags) - 1:           # parabolic refinement of the peak
        y0, y1, y2 = score[b - 1], score[b], score[b + 1]
        d = y0 - 2 * y1 + y2
        if d < 0:
            best_lag += float(np.clip(0.5 * (y0 - y2) / d, -1, 1)) * 0.1
    raw_bpm = 60.0 * fps / best_lag
    conf = float(np.clip((s_raw - 0.15) / 0.55, 0.0, 1.0))
    if b <= 1 or b >= len(lags) - 2:                     # a winner at the edge of the search is the search, not the clip
        conf *= 0.5
    folded, octs = fold_bpm(raw_bpm, lo, hi)
    loop_beats, beats = None, n / fps * folded / 60.0
    if circular:
        m = int(round(beats))
        if m >= 1 and abs(m - beats) <= 0.04 * beats + 1e-9:
            loop_beats, folded, beats = m, m * 60.0 * fps / n, float(m)
        elif octs < 0 and abs(beats * 2.0 - round(beats * 2.0)) < 1e-6:
            beats = float(beats)           # half a beat over: keep the half-beat count, no whole number
    peaks, offset, strength = phase_for(det[0], folded, fps)
    return dict(bpm=float(folded), raw_bpm=float(raw_bpm), octaves=int(octs), confidence=conf, loop_beats=loop_beats,
                beats=float(beats), phase_frames=peaks, phase_offset_beats=offset,
                phase_strength=strength, method=METHOD, note="", cadence_frames=cad)


def motion_block(est: dict, source: str = "estimated") -> dict:
    """The additive sidecar field `motion`: what was read from the picture (source "estimated") or what the user
    gave and the picture was measured against (source "supplied"). JSON-safe and bounded."""
    return dict(source=source, method=est.get("method", METHOD),
                bpm=None if est.get("bpm") is None else round(float(est["bpm"]), 4),
                raw_bpm=None if est.get("raw_bpm") is None else round(float(est["raw_bpm"]), 4),
                beats=None if est.get("beats") is None else round(float(est["beats"]), 4),
                confidence=round(float(est.get("confidence", 0.0)), 4),
                phase_offset_beats=round(float(est.get("phase_offset_beats", 0.0)), 4),
                phase_strength=round(float(est.get("phase_strength", 0.0)), 4),
                peak_frames=[int(p) for p in est.get("phase_frames", [])][:MAX_PEAKS])


ANALYSIS_WIDTH = 96


def to_gray(frames) -> np.ndarray:
    """(n, h, w, 3) RGB frames -> (n, h, w) float32 luma."""
    a = np.asarray(frames, np.float32)
    if a.ndim == 3:
        return a
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def gray_small(frames, step: int = 2, chunk: int = 256) -> np.ndarray:
    """(n, h, w, 3) RGB -> (n, h/step, w/step) float32 luma, in chunks (a long source's analysis array is big)."""
    a = np.asarray(frames)
    out = np.empty((len(a), (a.shape[1] + step - 1) // step, (a.shape[2] + step - 1) // step), np.float32)
    for i in range(0, len(a), chunk):
        out[i:i + chunk] = to_gray(a[i:i + chunk, ::step, ::step])
    return out


def read_gray(video, ffmpeg, width: int = ANALYSIS_WIDTH):
    """(gray frames, fps as float) of a video file, decoded small (the whole clip; library loops are short)."""
    from . import ingest_media as im
    info = im.probe(video, ffmpeg)
    frames = im.read_analysis(video, ffmpeg, info=info, width=width)
    return to_gray(frames), float(info.fps)


def analyze_clip(sidecar_path, ffmpeg=None) -> dict:
    """Motion reading of one library clip (its video is read, never audio), with the sidecar's own tempo beside it."""
    from . import encode as _enc
    from . import sidecar as _sc
    sp = Path(sidecar_path)
    data = _sc.load(sp)
    ff = ffmpeg or _enc.find_ffmpeg().path
    if not ff:
        raise RuntimeError("no working ffmpeg found")
    gray, fps = read_gray(sp.with_name(data["video"]), ff)
    est = analyze(gray, fps, circular=data["loop_closure"] != "none" and len(gray) > 1)
    est["stored_bpm"], est["stored_beats"], est["frames"] = data["bpm"], data["beats"], data["frames"]
    return est


def octave_error(est_bpm: float, true_bpm: float) -> str:
    """"exact" within 3 %, "octave" when it is 2x, 1/2x, 3/2x or 2/3x off (a half or double time reading), else "wrong"."""
    ratio = est_bpm / true_bpm
    if abs(ratio - 1.0) <= 0.03:
        return "exact"
    for f in (2.0, 0.5, 1.5, 2.0 / 3.0):
        if abs(ratio / f - 1.0) <= 0.03:
            return "octave"
    return "wrong"


def find_sidecars(paths):
    from . import library as _lib
    out = []
    for p in map(Path, paths):
        if p.is_file():
            out.append(p)
        elif p.is_dir():
            out.extend(sorted(p.glob("*.loop.json")) or sorted(p.glob("*/*.loop.json")) or sorted(p.glob("clips/*/*.loop.json")))
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m loopkit.tempo",
                                 description="Read the motion tempo of library clips from their pictures (no audio).")
    ap.add_argument("paths", nargs="+", help="a .loop.json, a clip folder, a library's clips folder or a library")
    ap.add_argument("--write", action="store_true",
                    help="store the reading in each sidecar's additive `motion` field (the clip's beats and tempo are never changed)")
    a = ap.parse_args(argv)
    try:
        files = find_sidecars(a.paths)
        if not files:
            print("error: no .loop.json found", file=sys.stderr)
            return 1
        from . import sidecar as _sc
        for f in files:
            est = analyze_clip(f)
            kind = "-" if est["bpm"] is None else octave_error(est["bpm"], est["stored_bpm"])
            bpm = "none" if est["bpm"] is None else f"{est['bpm']:.2f}"
            print(f"{f.name[:-10]:46s} stored {est['stored_bpm']:7.2f} bpm {est['stored_beats']:>3} beats | read {bpm:>7} "
                  f"(raw {est['raw_bpm'] or 0:.1f}) beats {est['loop_beats']} conf {est['confidence']:.2f} -> {kind}")
            if a.write and est["bpm"] is not None:
                d = _sc.load(f)
                d["motion"] = motion_block(est, "measured")
                _sc.save(f, d)
    except Exception as e:
        print(f"error: {' '.join(str(e).split())}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
