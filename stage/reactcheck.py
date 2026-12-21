"""How visibly a finished video reacts to its kicks, and how cleanly each effect parameter follows its own band.

`python -m stage.reactcheck VIDEO.mp4 --bpm 142 --downbeat 0.428 [--cut-bars 2]` decodes the file's picture (160x90 colour)
and sound and prints JSON. It looks only at the file. Companion to stage.avsync (which asks whether the picture changes
with the sound at all): this asks whether a kick is SEEN.

For every kick the analyser hears (stage.offline_audio.analyse_file, the live input's own detector) a 100 ms window starts
on the frame the kick falls on. Against the frame just before it, the window's response is, per measure:

  pixel   the largest mean absolute difference of the grey picture (0..255)        (the one the visible fraction uses)
  luma    the largest change of the mean luminance
  chroma  the largest change of the mean colourfulness (max - min of R, G, B)
  edge    the largest change of the mean gradient magnitude (edges and detail)
  flow    the mean optical-flow magnitude over the window (OpenCV Farneback, pixels at 160x90; absent without OpenCV)

Off-beat windows (the same length, half a beat after a kick, further than 0.12 s from any kick, snare or hat onset) are the
baseline: what the picture does anyway. Windows within 0.2 s after a known cut are left out of both. Effect size is
Cohen's d, kick windows against off-beat windows. A kick is VISIBLE when its pixel response reaches VISIBLE_PIXEL (6 grey
levels of 255, a 2.4 % mean change of the whole picture within a tenth of a second); the fraction of off-beat windows that
reach it is reported beside it.

band_matrix() correlates effect-parameter traces with band traces: the parameter's own band against every other (cross-talk)."""
import argparse
import json
import subprocess
import sys

import numpy as np

WINDOW_S = 0.1
VISIBLE_PIXEL = 6.0
OFF_CLEAR_S = 0.12
CUT_MASK_S = 0.2
SIZE = (160, 90)
MEASURES = ("pixel", "luma", "chroma", "edge", "flow")


def decode_rgb(path, ffmpeg, size=SIZE):
    w, h = size
    raw = subprocess.run([str(ffmpeg), "-v", "error", "-i", str(path), "-vf", f"scale={w}:{h}:flags=area,format=rgb24",
                          "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.uint8)
    return a[: a.size // (w * h * 3) * (w * h * 3)].reshape(-1, h, w, 3)


def features(rgb):
    """Per-frame measures of an (N, H, W, 3) uint8 video."""
    f = rgb.astype(np.float32)
    gray = f @ np.array([0.299, 0.587, 0.114], np.float32)
    out = dict(gray=gray, luma=gray.mean(axis=(1, 2)), chroma=(f.max(axis=3) - f.min(axis=3)).mean(axis=(1, 2)),
               edge=np.abs(np.diff(gray, axis=2)).mean(axis=(1, 2)) + np.abs(np.diff(gray, axis=1)).mean(axis=(1, 2)))
    try:
        import cv2
        g8 = np.clip(gray, 0, 255).astype(np.uint8)
        flow = np.zeros(len(g8), np.float32)
        for i in range(1, len(g8)):
            fl = cv2.calcOpticalFlowFarneback(g8[i - 1], g8[i], None, 0.5, 2, 9, 2, 5, 1.1, 0)
            flow[i] = float(np.sqrt((fl ** 2).sum(axis=2)).mean())
        out["flow"] = flow
    except ImportError:
        out["flow"] = None
    return out


def _window(feat, first, n_frames):
    """The response of the window that starts on frame `first` (see the module text)."""
    ref = first - 1
    idx = np.arange(first, min(first + n_frames, len(feat["luma"])))
    if ref < 0 or idx.size == 0:
        return None
    g = feat["gray"]
    r = dict(pixel=float(max(np.abs(g[i] - g[ref]).mean() for i in idx)),
             luma=float(np.abs(feat["luma"][idx] - feat["luma"][ref]).max()),
             chroma=float(np.abs(feat["chroma"][idx] - feat["chroma"][ref]).max()),
             edge=float(np.abs(feat["edge"][idx] - feat["edge"][ref]).max()))
    r["flow"] = float(feat["flow"][idx].mean()) if feat["flow"] is not None else None
    return r


def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return 0.0
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 1e-12 else (0.0 if abs(a.mean() - b.mean()) < 1e-12 else float("inf"))


def response(rgb, kick_times, fps, others=(), cuts=(), other_onsets=None, period_s=None):
    """Per-beat visible response of a video (an (N,H,W,3) array) to kicks at `kick_times` (seconds).
    `others`/`other_onsets`: snare and hat onset times the off-beat windows keep away from. `cuts`: cut times."""
    feat = features(rgb)
    win = max(1, int(round(WINDOW_S * fps)))
    keep_away = list(kick_times) + list(others) + list(other_onsets or [])
    cuts = list(cuts)

    def masked(t):
        return any(c - 0.02 <= t <= c + CUT_MASK_S for c in cuts)
    kt = sorted(kick_times)
    if period_s is None:
        d = np.diff(kt)
        period_s = float(np.median(d)) if len(d) else 0.5
    kick_r, off_r = [], []
    for t in kt:
        if masked(t):
            continue
        w = _window(feat, int(np.ceil(t * fps - 1e-6)), win)
        if w:
            kick_r.append(w)
    for t in kt:
        u = t + period_s / 2.0
        if masked(u) or any(abs(u - k) < OFF_CLEAR_S for k in keep_away):
            continue
        w = _window(feat, int(np.ceil(u * fps - 1e-6)), win)
        if w:
            off_r.append(w)
    out = dict(kick_windows=len(kick_r), off_windows=len(off_r), effect_size={}, mean_kick={}, mean_off={})
    for m in MEASURES:
        a = [w[m] for w in kick_r if w[m] is not None]
        b = [w[m] for w in off_r if w[m] is not None]
        out["effect_size"][m] = cohens_d(a, b) if a and b else None
        out["mean_kick"][m] = float(np.mean(a)) if a else None
        out["mean_off"][m] = float(np.mean(b)) if b else None
    kp = np.array([w["pixel"] for w in kick_r]) if kick_r else np.zeros(0)
    op = np.array([w["pixel"] for w in off_r]) if off_r else np.zeros(0)
    out["visible_fraction"] = float((kp >= VISIBLE_PIXEL).mean()) if kp.size else 0.0
    out["off_visible_fraction"] = float((op >= VISIBLE_PIXEL).mean()) if op.size else 0.0
    out["visible_threshold_pixel"] = VISIBLE_PIXEL
    # a kick also stands out when it beats the picture's own busiest off-beat moments (the 90th percentile of its off-beat windows)
    out["above_off_p90_fraction"] = float((kp > np.percentile(op, 90)).mean()) if kp.size and op.size else 0.0
    return out


def band_matrix(params, bands, owner=None):
    """Pearson correlation of every parameter trace with every band trace. `owner` {param: its band}: the cross-talk
    of a parameter is the largest |correlation| with any band other than its own."""
    names = list(bands)
    corr = {}
    for p, s in params.items():
        s = np.asarray(s, float)
        corr[p] = {}
        for b in names:
            x = np.asarray(bands[b], float)
            n = min(len(s), len(x))
            if n < 3 or s[:n].std() < 1e-12 or x[:n].std() < 1e-12:
                corr[p][b] = 0.0
            else:
                corr[p][b] = float(np.corrcoef(s[:n], x[:n])[0, 1])
    out = dict(corr=corr)
    if owner:
        out["crosstalk"] = {p: max((abs(v) for b, v in corr[p].items() if b != owner[p]), default=0.0) for p in owner}
        out["own"] = {p: corr[p][owner[p]] for p in owner}
        out["worst_crosstalk"] = max(out["crosstalk"].values())
    return out


def analyse(path, ffmpeg, bpm, downbeat, cut_bars=None, fps=None):
    from . import avsync
    from . import offline_audio as oa
    fps = float(fps or avsync._probe_fps(path, ffmpeg) or 60.0)
    rgb = decode_rgb(path, ffmpeg)
    x = avsync.decode_audio(path, ffmpeg, oa.SR)
    ons = oa.analyse_file(x, oa.SR)["onsets"]
    detected = [t for t, n in ons if n == "kick"]
    P = 60.0 / bpm
    grid = [downbeat + k * P for k in range(int((len(rgb) / fps - downbeat) / P))]
    # the detector may take a heavy bass for something else; when it hears fewer than half the grid's beats, the beat
    # grid (the kick is on the beat) is the list of kicks
    kicks = detected if len(detected) >= 0.5 * len(grid) else grid
    others = []
    cuts = []
    if cut_bars:
        P = 60.0 / bpm * 4 * cut_bars
        cuts = [downbeat + k * P for k in range(int(len(rgb) / fps / P) + 2)]
    r = response(rgb, kicks, fps, others=others, cuts=cuts, period_s=60.0 / bpm)
    r.update(frames=len(rgb), kicks=len(kicks), kick_source="detector" if kicks is detected else "beat grid")
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m stage.reactcheck", description=__doc__.split("\n\n")[0])
    ap.add_argument("video")
    ap.add_argument("--bpm", type=float, required=True)
    ap.add_argument("--downbeat", type=float, required=True)
    ap.add_argument("--cut-bars", type=int, default=None)
    a = ap.parse_args(argv)
    from . import recorder
    print(json.dumps(analyse(a.video, recorder.find_ffmpeg(), a.bpm, a.downbeat, a.cut_bars), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
