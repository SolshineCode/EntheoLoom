"""Objective numbers for a music-video take: does the picture react to the sound, when, how often and how smoothly.

`python -m stage.reactmetrics VIDEO.mp4 --audio SONG.wav --bpm 175 --downbeat 0.212 [--fx take.fx.npy --fxtypes take.fxtypes.json]`

It looks at the finished video file and at the SONG, and hears the song itself: kick, snare and hat onsets come from this
module's own band-split spectral-flux detector (numpy only), NOT from Stage's analyser and NOT from the beat grid, because
Stage's analyser hears psytrance kicks poorly and the grid says where kicks should be, not where they are.

Measures (all reported as JSON, per band where it applies):

  hit_rate      share of audio onsets of the band followed, within -30 ms .. +150 ms, by a visual response event
  latency_ms    median and p90 of (visual event peak - audio onset) over the hits; want 0 .. +40 (an effect should not trail)
  false_rate    share of visual events further than 80 ms from every audio onset of any band ("random" effects)
  events_per_beat  visual response events per beat (touchiness: more than about 2 reads as nervous)
  jitter        share of the picture's frame-to-frame energy that is high-frequency (frame-to-frame sign flips of its slope,
                0 = smooth swells, 1 = random flicker)
  energy        mean frame-difference per second (0..255), and its p95: how much the picture is thrashing about
  smooth        mean absolute second difference of the frame energy, relative to its mean (lower is smoother)

Visual events come from one of two traces: the video's frame-difference energy (what a viewer sees; cut frames masked) or,
with --fx, the effect parameters the renderer logged (what the engine did, with no footage in the way): per parameter the
rises of its deviation from its resting value."""
import argparse
import json
import subprocess
import sys

import numpy as np

HOP = 256
NFFT = 1024
BANDS = dict(kick=(35.0, 130.0), snare=(1500.0, 5000.0), hat=(7000.0, 16000.0))
BAND_NFFT = dict(kick=2048, snare=1024, hat=1024)
PEAK_K = 5.0                                               # how far over the local wobble an onset must stand: salient onsets only
MIN_GAP_S = dict(kick=0.09, snare=0.08, hat=0.05)
HIT_WINDOW_S = (-0.03, 0.15)
FALSE_S = 0.08
CUT_MASK_S = 0.12


# ---------------------------------------------------------------------------------------------- audio onsets
def _mono(x):
    x = np.asarray(x, np.float32)
    return x.mean(axis=1) if x.ndim == 2 else x


def band_flux(x, sr, lo, hi, nfft=NFFT):
    """(times, flux): positive change of the log magnitude in [lo, hi] Hz per hop. times are the window CENTRES."""
    x = _mono(x)
    pad = nfft // 2
    xp = np.concatenate((np.zeros(pad, np.float32), x, np.zeros(pad, np.float32)))
    n = max(0, (len(xp) - nfft) // HOP + 1)
    if n < 3:
        return np.zeros(0), np.zeros(0)
    win = np.hanning(nfft).astype(np.float32)
    idx = np.arange(nfft)[None, :] + HOP * np.arange(n)[:, None]
    mag = np.abs(np.fft.rfft(xp[idx] * win, axis=1))
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    sel = (f >= lo) & (f <= hi)
    lm = np.log1p(60.0 * mag[:, sel] / nfft * 2.0)
    d = np.maximum(0.0, np.diff(lm, axis=0, prepend=lm[:1]))
    flux = d.sum(axis=1) / max(1, int(sel.sum()))
    return np.arange(n) * HOP / sr, flux


def pick_peaks(t, v, min_gap_s, k=2.2, local_s=1.0):
    """Peaks of v above an adaptive threshold (local median + k * local MAD-ish) at least min_gap_s apart. Returns
    (times, strengths) where strength is the peak over the local threshold (>= 0)."""
    if len(v) < 5:
        return np.zeros(0), np.zeros(0)
    dt = float(t[1] - t[0])
    w = max(3, int(local_s / dt))
    pad = np.pad(v, (w, w), mode="edge")
    thr = np.empty(len(v))
    for i in range(0, len(v), max(1, w // 8)):                # coarse local statistics, then held
        seg = pad[i:i + 2 * w + 1]
        med = np.median(seg)
        mad = np.median(np.abs(seg - med)) + 1e-9
        thr[i:i + max(1, w // 8)] = med + k * 1.4826 * mad
    floor = 0.15 * float(np.percentile(v, 99.5))
    thr = np.maximum(thr, floor)
    cand = [i for i in range(1, len(v) - 1) if v[i] >= v[i - 1] and v[i] > v[i + 1] and v[i] > thr[i]]
    cand.sort(key=lambda i: -v[i])
    taken = []
    for i in cand:
        if all(abs(t[i] - t[j]) >= min_gap_s for j in taken):
            taken.append(i)
    taken.sort()
    return t[taken] if taken else np.zeros(0), np.array([v[i] / thr[i] for i in taken])


def detect_onsets(x, sr):
    """{band: {'t': times (s), 'strength': ...}} for kick, snare and hat."""
    out = {}
    for name, (lo, hi) in BANDS.items():
        t, f = band_flux(x, sr, lo, hi, BAND_NFFT[name])
        pt, ps = pick_peaks(t, f, MIN_GAP_S[name], k=PEAK_K)
        out[name] = dict(t=pt, strength=ps)
    return out


# ---------------------------------------------------------------------------------------------- visual events
def rise_events(sig, fps, min_gap_s=0.06, rel=0.25, mask=None):
    """Times (s) of the PEAKS of the rises in `sig` (a response trace): a local max that stands at least `rel` of the
    trace's p95 above the lowest point in the previous 0.25 s. `mask` (bool per frame, True = ignore) drops cut frames."""
    sig = np.asarray(sig, np.float64)
    if len(sig) < 5 or not np.isfinite(sig).all():
        return np.zeros(0)
    scale = float(np.percentile(sig, 99) - np.median(sig))
    if scale <= 1e-9:
        return np.zeros(0)
    w = max(2, int(0.25 * fps))
    ev = []
    for i in range(1, len(sig) - 1):
        if mask is not None and mask[i]:
            continue
        if sig[i] >= sig[i - 1] and sig[i] > sig[i + 1]:
            if sig[i] - sig[max(0, i - w):i].min() >= rel * scale:
                ev.append(i)
    keep = []
    for i in sorted(ev, key=lambda i: -sig[i]):
        if all(abs(i - j) / fps >= min_gap_s for j in keep):
            keep.append(i)
    return np.array(sorted(keep), np.float64) / fps


def frame_energy(rgb):
    """Per frame mean absolute grey difference to the previous frame (0..255)."""
    g = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    e = np.zeros(len(g), np.float32)
    e[1:] = np.abs(np.diff(g, axis=0)).mean(axis=(1, 2))
    return e


def cut_mask(e, fps, cut_k=4.0):
    """Frames that are scene cuts (energy a big multiple of the median), plus CUT_MASK_S after them."""
    med = float(np.median(e)) + 1e-6
    cuts = np.where(e > max(cut_k * med, 25.0))[0]
    m = np.zeros(len(e), bool)
    for c in cuts:
        m[c:c + int(CUT_MASK_S * fps) + 1] = True
    return m


# ---------------------------------------------------------------------------------------------- scoring
def match(events, onsets, window=HIT_WINDOW_S):
    """For each audio onset: the latency (event - onset, s) of the nearest event inside `window`, or None."""
    events = np.asarray(events)
    res = []
    for o in np.asarray(onsets):
        if len(events) == 0:
            res.append(None)
            continue
        d = events - o
        ok = np.where((d >= window[0]) & (d <= window[1]))[0]
        res.append(float(d[ok[np.argmin(np.abs(d[ok]))]]) if len(ok) else None)
    return res


def band_report(events, onsets):
    lat = match(events, onsets)
    hit = [x for x in lat if x is not None]
    ms = np.array(hit) * 1000.0 if hit else np.zeros(0)
    return dict(onsets=int(len(onsets)), hit_rate=round(len(hit) / max(1, len(onsets)), 3),
                latency_ms_median=round(float(np.median(ms)), 1) if len(ms) else None,
                latency_ms_p90=round(float(np.percentile(ms, 90)), 1) if len(ms) else None,
                on_time_share=round(float(np.mean((ms >= 0) & (ms <= 40))), 3) if len(ms) else 0.0)


def false_rate(events, all_onsets, tol=FALSE_S):
    events = np.asarray(events)
    if len(events) == 0:
        return 0.0
    allo = np.sort(np.concatenate([np.asarray(o) for o in all_onsets])) if len(all_onsets) else np.zeros(0)
    if len(allo) == 0:
        return 1.0
    i = np.clip(np.searchsorted(allo, events), 1, len(allo) - 1)
    near = np.minimum(np.abs(events - allo[i - 1]), np.abs(events - allo[i]))
    return round(float(np.mean(near > tol)), 3)


def jitter(e, mask=None):
    """Share of the energy trace's slope sign flips (0 = smooth, 1 = every frame flips), over the unmasked frames."""
    e = np.asarray(e, np.float64)
    d = np.diff(e)
    keep = np.ones(len(d), bool) if mask is None else ~(mask[1:] | mask[:-1])
    s = np.sign(d)
    flips = (s[1:] * s[:-1] < 0) & keep[1:] & keep[:-1]
    n = max(1, int((keep[1:] & keep[:-1]).sum()))
    return round(float(flips.sum()) / n, 3)


def smooth(e, mask=None):
    e = np.asarray(e, np.float64)
    dd = np.abs(np.diff(e, 2))
    if mask is not None:
        dd = dd[~(mask[2:] | mask[1:-1] | mask[:-2])]
    return round(float(dd.mean() / (e.mean() + 1e-9)), 3) if len(dd) else 0.0


def beat_lock(e, fps, bpm, downbeat=0.0, mask=None, harmonics=(1, 2)):
    """How tightly the picture's motion energy sits on the beat grid: the length of the energy-weighted mean phasor at the beat
    rate (and its double) over the unmasked frames, 0 (no relation) to 1 (all motion on one beat phase), against the same
    number at tempi 7 to 15 % off (what chance on this footage gives). {harmonic: dict(lock, chance, phase_s)}."""
    e = np.asarray(e, np.float64)
    t = np.arange(len(e)) / fps - downbeat
    keep = np.ones(len(e), bool) if mask is None else ~np.asarray(mask)
    w = e[keep] - np.median(e[keep])
    w = np.maximum(w, 0.0)
    tt = t[keep]
    out = {}
    for h in harmonics:
        def z(b):
            ph = 2.0 * np.pi * h * tt * b / 60.0
            return (w * np.exp(1j * ph)).sum() / max(w.sum(), 1e-9)
        lock = abs(z(bpm))
        chance = float(np.mean([abs(z(bpm * f)) for f in (0.85, 0.88, 0.91, 0.93, 1.07, 1.09, 1.12, 1.15)]))
        out[h] = dict(lock=round(float(lock), 3), chance=round(chance, 3),
                      phase_s=round(float((np.angle(z(bpm)) / (2 * np.pi)) % 1.0 * 60.0 / bpm / h), 3))
    return out


def kick_locked(e, fps, kick_t, mask=None):
    """Does the picture's motion energy `e` peak on the kicks? The energy above its own rolling median, averaged over all the
    kicks at lags -0.4 .. +0.4 s: {locked, z, peak_lag_ms, stat, n}. `z` is the best average within +-100 ms against the same
    best average at as many random times (see stage.avsync.response); locked = z >= 4 and the overall peak within +-100 ms.
    Cut frames (`mask`) are zeroed first. Used on a take with --reactive off to see what the footage alone does."""
    from . import avsync as av
    e = np.asarray(e, np.float64).copy()
    if mask is not None:
        e[np.asarray(mask)] = np.median(e)
    sig = av._detrend(e)
    fr = np.round(np.asarray(kick_t, np.float64) * fps).astype(int)
    fr = fr[(fr > 0) & (fr < len(sig))]
    W, tol = int(round(av.RESP_SPAN_S * fps)), int(round(av.RESP_TOL_S * fps))
    if fr.size < 3 or len(sig) < 4 * W + 2 or float(sig.max()) <= 0.0:
        return dict(locked=False, z=0.0, peak_lag_ms=None, stat=0.0, n=int(fr.size))
    lags = np.arange(-W, W + 1)
    inside = np.abs(lags) <= tol
    a = av._triggered(sig, fr, lags)
    stat = float(a[inside].max())
    peak = int(lags[np.argmax(a)])
    rng = np.random.default_rng(0)
    nul = np.array([av._triggered(sig, rng.integers(W, len(sig) - W, fr.size), lags)[inside].max() for _ in range(200)])
    z = (stat - float(nul.mean())) / (float(nul.std()) + 1e-9)
    return dict(locked=bool(z >= av.RESP_MIN_Z and abs(peak) <= tol), z=round(z, 2), peak_lag_ms=round(1000.0 * peak / fps, 1),
                stat=round(stat, 3), n=int(fr.size))


def analyse(rgb, fps, audio, sr, bpm, downbeat=0.0, fx=None, fxtypes=None):
    """The full report for decoded frames (N, H, W, 3), the song's samples and the grid."""
    ons = detect_onsets(audio, sr)
    dur = len(rgb) / fps
    ons = {k: dict(t=v["t"][v["t"] < dur - 0.2], strength=v["strength"][:int((v["t"] < dur - 0.2).sum())]) for k, v in ons.items()}
    e = frame_energy(rgb)
    mask = cut_mask(e, fps)
    beats = dur * bpm / 60.0
    ev = rise_events(e, fps, mask=mask)
    allo = [o["t"] for o in ons.values()]
    rep = dict(duration_s=round(dur, 2), beats=round(beats, 1), beat_lock=beat_lock(e, fps, bpm, downbeat, mask),
               kick_locked=kick_locked(e, fps, ons["kick"]["t"], mask),
               audio_onsets={k: int(len(v["t"])) for k, v in ons.items()},
               video=dict(events=int(len(ev)), events_per_beat=round(len(ev) / max(beats, 1e-9), 2),
                          false_rate=false_rate(ev, allo), jitter=jitter(e, mask), smooth=smooth(e, mask),
                          energy_mean=round(float(e[~mask].mean()), 2), energy_p95=round(float(np.percentile(e[~mask], 95)), 2),
                          bands={k: band_report(ev, v["t"]) for k, v in ons.items()}))
    if fx is not None and fxtypes is not None:
        fx = np.asarray(fx, np.float64)
        names = [f"{t}/{p}" for t, ps in fxtypes for p in ps]
        per = {}
        for j, nm in enumerate(names[:fx.shape[1]]):
            col = fx[:, j]
            if np.ptp(col) < 1e-6:
                continue
            dev = np.abs(col - np.median(col))
            fe = rise_events(dev, fps, rel=0.3)
            per[nm] = dict(events=int(len(fe)), per_beat=round(len(fe) / max(beats, 1e-9), 2),
                           false_rate=false_rate(fe, allo),
                           bands={k: band_report(fe, v["t"]) for k, v in ons.items()})
        rep["fx"] = per
    return rep


def main(argv=None):
    from . import recorder
    from .offline_audio import decode_audio
    ap = argparse.ArgumentParser(prog="python -m stage.reactmetrics", description=__doc__.split("\n")[0])
    ap.add_argument("video")
    ap.add_argument("--audio", required=True, help="the song file the take was made to (a path on this machine)")
    ap.add_argument("--bpm", type=float, required=True)
    ap.add_argument("--downbeat", type=float, default=0.0)
    ap.add_argument("--fx", help="the renderer's logged effect values (.fx.npy)")
    ap.add_argument("--fxtypes", help="its .fxtypes.json")
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--seconds", type=float, default=None, help="measure only the first N seconds")
    o = ap.parse_args(argv)
    from .reactcheck import decode_rgb
    ff = recorder.find_ffmpeg()
    rgb = decode_rgb(o.video, ff)
    x = decode_audio(o.audio, ff)
    fx = np.load(o.fx) if o.fx else None
    ft = json.load(open(o.fxtypes)) if o.fxtypes else None
    if o.seconds:
        rgb = rgb[:int(o.seconds * o.fps)]
    if fx is not None:
        fx = fx[:len(rgb)]
    rep = analyse(rgb, o.fps, x, 48000, o.bpm, o.downbeat, fx, ft)
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
