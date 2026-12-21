"""How well the motion in a video lands on a beat grid: the before / after measure for tempo match.

    python -m stage.tempo_align VIDEO --bpm 80 --downbeat 0.4 [--subdivide 2] [--compare OTHER.mp4] [--json OUT]

It looks only at the picture of the file (grey, 160x90), never at how it was made and never at its sound. Every pair of
consecutive frames gives a motion energy (the mean absolute grey difference); the motion peaks are the local maxima of
that series well above its usual level (median + 3 MAD, and at least a tenth of the largest). A hard cut is not
motion in a clip, and a cut lands on a bar line by construction, so peaks more than CUT_RATIO times the median peak
(and over CUT_MIN grey levels) are cuts, and they and the frames around them are left out. A peak's time is the middle
of its frame pair.

For a grid of `subdivide` lines a beat (1 = the beats, 2 = beats and half beats, from the downbeat at the given bpm):

  median_abs_offset_ms  the median distance of a peak from its nearest grid line, in ms (0 = on the grid; a grid line
                        every G ms puts uniformly scattered peaks at about G / 4)
  mean_offset_ms        the circular mean offset (signed: positive = the motion peaks after the line)
  concentration         the circular phase concentration R of the peaks on the grid's period, 0 (uniform) to 1 (all at
                        one phase), whatever the phase. R says the motion is regular on the grid, the offsets say where
  alignment             mean cos of the offsets' phase, -1 to 1: 1 = every peak on a grid line, 0 = a quarter of the way
                        between lines or scattered, -1 = every peak midway. Unlike R it tells aligned from regular-but-late
  p_value               exp(-N R^2), the Rayleigh test that the peaks are not uniform on the grid's period (N >= 10)
  chance_concentration  the R that N uniformly scattered peaks give on average (0.886 / sqrt(N))

`compare(before, after)` puts two measurements side by side. repeated_rate is the share of consecutive frame pairs whose
mean absolute grey difference is under REPEAT_MAD (0.05 of 255): the picture did not move, a repeated frame.

What it is not: a judge of taste, and a clip whose motion has no beat-like peaks (smooth drifts) gives few peaks and low
concentration however it is played. It measures whether motion that is there lands on the grid."""
import argparse
import json
import math
import sys

import numpy as np

REPEAT_MAD = 0.05
CUT_RATIO, CUT_MIN = 6.0, 5.0
CUT_GUARD = 2                    # frames either side of a cut that are left out
MIN_GAP_S = 0.1                  # two peaks closer than this are one
CHECK_SIZE = (160, 90)


def pair_energy(gray):
    """(n-1,) mean absolute grey difference of each consecutive pair."""
    a = np.asarray(gray, np.float32)
    if a.ndim == 4:
        a = a.mean(axis=3)
    if len(a) < 2:
        return np.zeros(0)
    return np.abs(np.diff(a, axis=0)).reshape(len(a) - 1, -1).mean(axis=1)


def repeated_rate(gray):
    """Share of frame pairs that did not change (mean absolute grey difference under REPEAT_MAD)."""
    e = pair_energy(gray)
    return float((e < REPEAT_MAD).mean()) if len(e) else 0.0


def _local_peaks(e, k=3.0, rel=0.1):
    if len(e) < 3:
        return []
    med = float(np.median(e))
    mad = float(np.median(np.abs(e - med)))
    thr = max(med + k * max(mad, 1e-9), rel * float(e.max()))
    return [i for i in range(len(e)) if e[i] > thr and (i == 0 or e[i] > e[i - 1]) and (i == len(e) - 1 or e[i] >= e[i + 1])]


def find_peaks(gray, fps, known_cuts=()):
    """(peak times in s, cut times in s) of a clip's motion. `known_cuts` (seconds, for example the bar lines a cut
    schedule used) are always left out, with their guard frames, on top of the cuts found by size."""
    e = pair_energy(gray)
    first = _local_peaks(e, rel=0.0)
    if not first:
        return [], []
    typical = float(np.median(e[first]))
    cuts = [i for i in first if e[i] > CUT_RATIO * typical and e[i] > CUT_MIN]
    cuts += [int(round(t * fps)) - 1 for t in known_cuts if 0 <= int(round(t * fps)) - 1 < len(e)]
    keep = np.ones(len(e), bool)
    for c in cuts:
        keep[max(0, c - CUT_GUARD):c + CUT_GUARD + 1] = False
    ee = np.where(keep, e, 0.0)
    pk = [i for i in _local_peaks(ee) if keep[i]]
    times, last = [], -1e9
    for i in pk:
        t = (i + 0.5) / fps
        if t - last >= MIN_GAP_S:
            times.append(t)
            last = t
    return times, [(c + 1) / fps for c in cuts]


def motion_peaks(gray, fps, known_cuts=()):
    """Times (s) of the motion peaks, cuts left out."""
    return find_peaks(gray, fps, known_cuts)[0]


def measure_times(peaks, bpm, downbeat, subdivide=1, cuts=0):
    period = 60.0 / float(bpm) / int(subdivide)
    out = dict(bpm=float(bpm), downbeat=float(downbeat), subdivide=int(subdivide), grid_ms=period * 1000.0,
               peaks=len(peaks), cuts=int(cuts), median_abs_offset_ms=None, mean_offset_ms=None, concentration=None, alignment=None,
               p_value=None, chance_concentration=None)
    if not peaks:
        return out
    t = np.asarray(peaks, float) - float(downbeat)
    off = (t + period / 2.0) % period - period / 2.0
    z = np.exp(2j * math.pi * t / period).mean()
    n = len(t)
    out.update(median_abs_offset_ms=float(np.median(np.abs(off)) * 1000.0),
               mean_offset_ms=float(math.atan2(z.imag, z.real) / (2 * math.pi) * period * 1000.0),
               alignment=float(z.real),
               concentration=float(abs(z)), p_value=float(min(1.0, math.exp(-n * abs(z) ** 2))) if n >= 10 else None,
               chance_concentration=float(0.886 / math.sqrt(n)))
    return out


def measure_frames(gray, fps, bpm, downbeat, subdivide=1, known_cuts=()):
    """The measurement of frames (n, h, w) at `fps` against a beat grid."""
    times, cuts = find_peaks(gray, fps, known_cuts)
    r = measure_times(times, bpm, downbeat, subdivide, cuts=len(cuts))
    r["frames"], r["fps"], r["repeated_rate"] = len(gray), float(fps), repeated_rate(gray)
    return r


def compare(before, after):
    """{field: {before, after}} for the headline numbers, and `improved`: a smaller median offset and a larger
    alignment (both measured, neither None)."""
    out = {k: dict(before=before.get(k), after=after.get(k)) for k in
           ("peaks", "median_abs_offset_ms", "mean_offset_ms", "concentration", "alignment", "p_value", "chance_concentration",
            "repeated_rate")}
    b, a = before, after
    ok = all(x is not None for x in (b["median_abs_offset_ms"], a["median_abs_offset_ms"], b["alignment"], a["alignment"]))
    out["improved"] = bool(ok and a["median_abs_offset_ms"] < b["median_abs_offset_ms"] and a["alignment"] > b["alignment"])
    return out


def _decode(path, ffmpeg):
    from . import avsync
    fps = avsync._probe_fps(path, ffmpeg)
    return avsync.decode_gray(path, ffmpeg, CHECK_SIZE), float(fps)


def measure_file(path, ffmpeg, bpm, downbeat, subdivide=1, skip_s=0.0, cut_bars=0):
    gray, fps = _decode(path, ffmpeg)
    n0 = int(round(skip_s * fps))
    cuts = []
    if cut_bars:
        step, t = 4 * 60.0 / bpm * cut_bars, float(downbeat)
        while t < len(gray) / fps:
            cuts.append(t - n0 / fps)
            t += step
    return measure_frames(gray[n0:], fps, bpm, float(downbeat) - n0 / fps, subdivide, [c for c in cuts if c >= 0])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m stage.tempo_align",
                                 description="How well the motion in a video lands on a beat grid (circular phase "
                                             "concentration and the median offset in ms).")
    ap.add_argument("video")
    ap.add_argument("--bpm", type=float, required=True, help="tempo of the grid")
    ap.add_argument("--downbeat", type=float, default=0.0, metavar="SECONDS", help="where a beat falls in the video's time")
    ap.add_argument("--subdivide", type=int, default=1, help="grid lines a beat (2: beats and half beats)")
    ap.add_argument("--skip", type=float, default=0.0, metavar="SECONDS", help="leave out this much of the start")
    ap.add_argument("--cut-bars", type=int, default=0, metavar="N",
                    help="the video was cut every N bars from the downbeat (4 beats a bar): leave those moments out")
    ap.add_argument("--compare", metavar="AFTER", help="a second video, measured the same way, shown beside the first")
    ap.add_argument("--json", metavar="OUT", help="also write the numbers here")
    a = ap.parse_args(argv)
    from . import recorder as rec
    ff = rec.find_ffmpeg()
    if not ff:
        print("ffmpeg was not found on the PATH", file=sys.stderr)
        return 2
    try:
        res = dict(video=measure_file(a.video, ff, a.bpm, a.downbeat, a.subdivide, a.skip, a.cut_bars))
        if a.compare:
            res["compare"] = measure_file(a.compare, ff, a.bpm, a.downbeat, a.subdivide, a.skip, a.cut_bars)
            res["change"] = compare(res["video"], res["compare"])
    except (OSError, ValueError, RuntimeError) as ex:
        print(f"error: {ex}", file=sys.stderr)
        return 2
    text = json.dumps(res, indent=2)
    print(text)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
