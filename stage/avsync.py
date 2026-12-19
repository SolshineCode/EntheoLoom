"""How much a recorded video reacts to its own soundtrack, and how well its cuts and pulses sit on the beat.

`python -m stage.avsync VIDEO.mp4 --bpm 158.15 --downbeat 0.39` decodes the file's picture and sound and prints two
measurements (JSON). They look only at the file, never at how it was made, so they work on any recording.

  onset     per video frame, the audio onset strength: log-magnitude spectral flux (1024-point Hann, hop 256, half-wave
            rectified, summed over bins), the largest value whose window ends between the previous frame and this one.
            A causal analyser (Stage's included) can only react to a window once all of it has been heard, so that is
            the sound a frame could have reacted to.
  change    per video frame, the mean absolute difference from the previous frame (grey, 160x90): cuts and pulses.
  reactivity  (reported for change, for the brightness step and for the rise of change, the attack; `reactivity`
            itself is the one for change) the Pearson correlation of onset and change at lag 0, against a shuffled baseline: the same change values
            in 1000 random orders (seeded). It passes when r is above the baseline's 99th percentile and at least
            MIN_R. A circular-shift baseline (shifts of at least one second, which keeps each series' own rhythm) is
            reported beside it; on music with a steady beat it is expected to sit above the shuffled one.
  sync      onsets on the beat grid: onset peaks within one frame of the frame a beat falls on (beats from --downbeat at
            --bpm). For each, the nearest visual event within SYNC_WINDOW frames: a peak of the rise of change (the
            frame where a cut or a pulse starts; a pulse's decay is change too, but not a start). The median of
            (visual frame - beat frame). It passes when at least half the grid onsets are matched and the median is within one frame.

What it is not: a judge of taste. A video full of random flicker can show visual change without reacting to the music;
the shuffled baseline is what tells the two apart."""
import argparse
import json
import subprocess
import sys

import numpy as np

N_FFT, HOP = 1024, 256
MIN_R = 0.15                      # reactivity must reach at least this correlation ...
SHUFFLES = 1000                   # ... and beat the 99th percentile of this many shuffles
SYNC_WINDOW = 3                   # frames searched either side of a beat for its visual event
SYNC_MAX = 1                      # |median offset| allowed, in frames
SYNC_MIN_MATCHED = 0.5            # share of grid onsets that must have a visual event
CHECK_SIZE = (160, 90)


def _mono(x):
    a = np.asarray(x, dtype=np.float64)
    return a.mean(axis=1) if a.ndim == 2 else a


def onset_envelope(audio, sr, fps, n_frames):
    """(n_frames,) onset strength per video frame (see the module text)."""
    x = _mono(audio)
    out = np.zeros(int(n_frames))
    if x.size < N_FFT or n_frames <= 0:
        return out
    peak = float(np.max(np.abs(x))) or 1.0
    x = x / peak
    win = np.hanning(N_FFT + 1)[:-1]
    n = 1 + (x.size - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    L = np.log1p(100.0 * np.abs(np.fft.rfft(x[idx] * win, axis=1)))
    flux = np.concatenate(([0.0], np.maximum(np.diff(L, axis=0), 0.0).sum(axis=1)))
    end = (HOP * np.arange(n) + N_FFT) / sr
    frame = np.ceil(end * fps - 1e-9).astype(int)               # the first frame by which the whole window was heard
    ok = (frame >= 0) & (frame < n_frames)
    np.maximum.at(out, frame[ok], flux[ok])
    return out


def visual_change(frames):
    """(n,) mean absolute difference of each frame from the one before (0 for the first)."""
    a = np.asarray(frames, dtype=np.float32)
    if a.ndim == 4:
        a = a.mean(axis=3)
    out = np.zeros(len(a))
    if len(a) > 1:
        out[1:] = np.abs(np.diff(a, axis=0)).reshape(len(a) - 1, -1).mean(axis=1)
    return out


def rise(series):
    """The half-wave rectified frame-to-frame increase (0 for the first frame): where a series jumps up."""
    s = np.asarray(series, dtype=np.float64)
    out = np.zeros(s.size)
    if s.size > 1:
        out[1:] = np.maximum(np.diff(s), 0.0)
    return out


def peaks(series, k=3.0, rel=0.1):
    """Frames where the series has a local maximum well above its typical level (median + k * MAD, and at least `rel`
    of its largest value)."""
    s = np.asarray(series, dtype=np.float64)
    if s.size < 3:
        return []
    med = float(np.median(s))
    mad = float(np.median(np.abs(s - med)))
    thr = max(med + k * max(mad, 1e-9), rel * float(s.max()))
    return [i for i in range(s.size) if s[i] > thr and (i == 0 or s[i] > s[i - 1]) and (i == s.size - 1 or s[i] >= s[i + 1])]


def _r(a, b):
    sa, sb = a.std(), b.std()
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb))


def reactivity(onset, change, seed=0, shuffles=SHUFFLES, fps=24):
    """{r, shuffled_mean, shuffled_p99, shifted_p99, passed}: onset against visual change at lag 0."""
    a, b = np.asarray(onset, dtype=np.float64), np.asarray(change, dtype=np.float64)
    n = min(a.size, b.size)
    if n < 4:
        return dict(r=0.0, shuffled_mean=0.0, shuffled_p99=0.0, shifted_p99=0.0, frames=int(n), passed=False)
    a, b = a[:n], b[:n]
    r0 = _r(a, b)
    rng = np.random.default_rng(seed)
    perm = np.array([_r(a, rng.permutation(b)) for _ in range(shuffles)])
    lo = max(1, int(round(fps)))
    shifts = rng.integers(lo, max(lo + 1, n - lo), size=min(shuffles, 200)) if n > 2 * lo else np.array([], int)
    shifted = np.array([_r(a, np.roll(b, int(s))) for s in shifts])
    p99 = float(np.quantile(perm, 0.99))
    return dict(r=round(r0, 4), shuffled_mean=round(float(perm.mean()), 4), shuffled_p99=round(p99, 4),
                shifted_p99=round(float(np.quantile(shifted, 0.99)), 4) if shifted.size else 0.0, frames=int(n),
                passed=bool(r0 > p99 and r0 >= MIN_R))


def beat_frames(n_frames, fps, bpm, downbeat):
    """The frame each beat of the grid falls on (the first frame at or after it), beats 0 on."""
    period = 60.0 / float(bpm)
    out, k = [], 0
    while True:
        f = int(np.ceil((downbeat + k * period) * fps - 1e-9))
        if f >= n_frames:
            return out
        out.append(f)
        k += 1


def sync(onset, change, fps, bpm, downbeat, window=SYNC_WINDOW):
    """{onsets, matched, median_frames, offsets, passed}: see the module text."""
    onset = np.asarray(onset, dtype=np.float64)
    n = onset.size
    grid = beat_frames(n, fps, bpm, downbeat)
    on = peaks(onset)
    gset = sorted({g for g in grid if any(abs(p - g) <= 1 for p in on)})
    ev = np.array(peaks(rise(change)), dtype=int)               # where the picture starts to move: a cut or an attack
    offs = []
    for g in gset:
        if ev.size:
            d = ev - g
            near = d[np.abs(d) <= window]
            if near.size:
                offs.append(int(near[np.argmin(np.abs(near))]))
    med = None if not offs else float(np.median(offs))
    if med is not None and med == int(med):
        med = int(med)
    ok = bool(gset) and len(offs) >= SYNC_MIN_MATCHED * len(gset) and med is not None and abs(med) <= SYNC_MAX
    return dict(onsets=len(gset), matched=len(offs), median_frames=med, offsets=offs, passed=ok)


def verdict(m):
    """"" when both measurements pass, else why not."""
    bad = []
    r = m.get("reactivity") or {}
    if not r.get("passed"):
        bad.append(f"reactivity r={r.get('r')} does not beat the shuffled baseline (p99 {r.get('shuffled_p99')}) "
                   f"or is under {MIN_R}")
    s = m.get("sync") or {}
    if not s.get("passed"):
        bad.append(f"sync median {s.get('median_frames')} frames ({s.get('matched')} of {s.get('onsets')} grid "
                   f"onsets matched; allowed {SYNC_MAX} frame)")
    return "; ".join(bad)


# ------------------------------------------------------------------------------------------------ files
def _probe_fps(path, ffmpeg):
    from .quality import probe_fps
    return probe_fps(path, ffmpeg)


def decode_gray(path, ffmpeg, size=CHECK_SIZE):
    w, h = size
    raw = subprocess.run([str(ffmpeg), "-v", "error", "-i", str(path), "-vf", f"scale={w}:{h},format=gray",
                          "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.uint8)
    return a[: a.size // (w * h) * (w * h)].reshape(-1, h, w)


def decode_audio(path, ffmpeg, sr=48000):
    raw = subprocess.run([str(ffmpeg), "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(sr),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def measure(path, ffmpeg, bpm, downbeat, fps=None, sr=48000, seed=0):
    """Both measurements for a video file with an audio track."""
    fps = float(fps or _probe_fps(path, ffmpeg) or 30.0)
    frames = decode_gray(path, ffmpeg)
    audio = decode_audio(path, ffmpeg, sr)
    env = onset_envelope(audio, sr, fps, len(frames))
    change = visual_change(frames)
    bright = frames.reshape(len(frames), -1).mean(axis=1)
    db = np.concatenate(([0.0], np.abs(np.diff(bright))))
    m = dict(file=str(path), fps=fps, frames=int(len(frames)), bpm=float(bpm), downbeat=float(downbeat),
             reactivity=reactivity(env, change, seed=seed, fps=fps),
             reactivity_brightness=reactivity(env, db, seed=seed, fps=fps),
             reactivity_attack=reactivity(env, rise(change), seed=seed, fps=fps),
             sync=sync(env, change, fps, bpm, downbeat))
    m["verdict"] = verdict(m)
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m stage.avsync", description=__doc__.split("\n\n")[0])
    ap.add_argument("video")
    ap.add_argument("--bpm", type=float, required=True)
    ap.add_argument("--downbeat", type=float, default=0.0, help="seconds into the file of beat 0 (default 0)")
    ap.add_argument("--fps", type=float, default=None)
    o = ap.parse_args(argv)
    from . import recorder as rec
    ffmpeg = rec.find_ffmpeg()
    if not ffmpeg:
        print("ffmpeg was not found on the PATH", file=sys.stderr)
        return 2
    m = measure(o.video, ffmpeg, o.bpm, o.downbeat, o.fps)
    m["sync"].pop("offsets", None)
    print(json.dumps(m, indent=1))
    return 0 if not m["verdict"] else 1


if __name__ == "__main__":
    sys.exit(main())
