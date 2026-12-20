"""Beat map: a clip's key points (from loopkit.vision) found on a tempo grid, and the tempo itself read from them.

Two jobs.

1. `derive_tempo`: the key points DETERMINE the clip's tempo. The clip is a whole number of beats long where it loops, so
   its tempo is `beats * 60 / duration` for some whole `beats`; every candidate count is scored by how tightly the key
   points sit on that grid (with the best phase offset), chance-corrected so a fine grid cannot win by fitting anything.
   The winner replaces the BPM entered at upload (loopkit.vision keeps the entered one as `bpm_entered`) when its confidence
   reaches CONFIDENCE_MIN and at least MIN_POINTS usable key points exist; otherwise the entered BPM stays and the reason is
   reported.
2. `build` / `compose`: each key point as {frame, t, beat_pos, snap_beat, residual_ms, ...} against that grid (beats at
   `offset_beats + k`), and `make_warp`: the smooth, bounded time remap that beat-warp playback (stage.tempomatch,
   `+beatwarp`) uses to put each key point exactly on its snapped beat. Pure functions, no I/O."""
import math
from typing import Optional

METHOD = "beatmap-v1"
MIN_STRENGTH = 0.4                  # weakest event that becomes a key point
SKIP_KINDS = ("calm", "loop-seam")  # a calm and the seam carry no moment to put on a beat
MAX_STRETCH = 0.25                  # the picture's speed stays within 1/(1+x) .. 1+x of the declared tempo
MIN_POINTS = 4                      # fewer usable key points cannot determine a tempo (3 fit some grid by chance far too often)
CONFIDENCE_MIN = 0.7                # a derived tempo replaces the entered one from this confidence
BPM_RANGE = (60.0, 240.0)           # candidate tempos
SIZE_PENALTY = 0.03                 # per doubling of the beat count: a finer grid fits anything, so it must win by more
TIE = 0.05                          # scores this close are a tie: the tempo nearest the entered one wins (octave choice)


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def key_events(events, strength_min=MIN_STRENGTH):
    """The events that can sit on a beat, one per instant (the stronger when two are within a frame's worth)."""
    ev = [e for e in events or [] if e.get("kind") not in SKIP_KINDS and _num(e.get("strength")) and e["strength"] >= strength_min
          and _num(e.get("t")) and _num(e.get("frame"))]
    ev.sort(key=lambda e: e["frame"])
    out = []
    for e in ev:
        if out and e["frame"] == out[-1]["frame"]:
            if e["strength"] > out[-1]["strength"]:
                out[-1] = e
            continue
        out.append(e)
    return out


def _circ(phis, weights):
    """(phase 0..1 of the weighted circular mean, resultant length 0..1) of fractional-beat positions."""
    tw = sum(weights) or 1.0
    c = sum(w * math.cos(2 * math.pi * p) for p, w in zip(phis, weights)) / tw
    s = sum(w * math.sin(2 * math.pi * p) for p, w in zip(phis, weights)) / tw
    return (math.atan2(s, c) / (2 * math.pi)) % 1.0, math.hypot(c, s)


def _fit(ev, duration, n_beats):
    """(score, offset_beats, median |residual| in beats) of the key points on the grid of `n_beats` over `duration`."""
    T = duration / float(n_beats)
    phis = [e["t"] / T for e in ev]
    w = [float(e["strength"]) for e in ev]
    off, R = _circ([p % 1.0 for p in phis], w)
    n = len(ev)
    null = 1.0 / math.sqrt(n)
    score = max(0.0, (R - null) / (1.0 - null))
    res = sorted(abs(((p - off) + 0.5) % 1.0 - 0.5) for p in phis)
    return score, off, res[len(res) // 2]


def derive_tempo(events, frames, fps, entered_beats=None, strength_min=MIN_STRENGTH) -> dict:
    """Read the clip's tempo from its key points. Returns {beats, bpm, offset_beats, confidence, points,
    median_abs_residual_ms, runner_up, entered: {beats, bpm, score}|None, usable: bool, reason}. `usable` is True when the
    derived tempo is trusted enough to replace the entered one (the caller still honours --keep-bpm)."""
    ev = key_events(events, strength_min)
    duration = frames / float(fps)
    out = dict(points=len(ev), usable=False, beats=None, bpm=None, offset_beats=0.0, confidence=0.0, median_abs_residual_ms=None,
               runner_up=None, entered=None, reason="")
    if len(ev) < MIN_POINTS:
        out["reason"] = f"only {len(ev)} usable key point{'s' * (len(ev) != 1)} (at least {MIN_POINTS} are needed to read a tempo)"
        return out
    lo, hi = int(math.ceil(duration * BPM_RANGE[0] / 60.0)), int(math.floor(duration * BPM_RANGE[1] / 60.0))
    counts = list(range(max(1, lo), max(lo, hi) + 1))
    if entered_beats and entered_beats not in counts:
        counts.append(int(entered_beats))
    nmin = min(counts)
    fits = {}
    for n in counts:
        sc, off, med = _fit(ev, duration, n)
        fits[n] = (sc - SIZE_PENALTY * math.log2(n / float(nmin)), sc, off, med)
    ent_bpm = None if not entered_beats else entered_beats * 60.0 / duration
    ranked = sorted(fits, key=lambda n: -fits[n][0])
    top = fits[ranked[0]][0]
    tied = [n for n in ranked if fits[n][0] >= top - TIE]
    best = min(tied, key=lambda n: abs(math.log2(n * 60.0 / duration / ent_bpm)) if ent_bpm else n)
    b = fits[best]
    def octave(n):                                       # the same grid at half or double the rate is not a rival
        r = n / float(best)
        return any(abs(r - o) < 0.06 * o for o in (0.25, 0.5, 2.0, 4.0))
    other = [n for n in ranked if abs(n - best) >= 2 and not octave(n)]      # a rival tempo, not the next count over
    s2 = fits[other[0]][0] if other else 0.0
    margin = max(0.0, min(1.0, (b[0] - s2) / 0.2))
    conf = round(max(0.0, min(1.0, b[0])) * (0.5 + 0.5 * margin), 3)
    out.update(beats=best, bpm=round(best * 60.0 / duration, 4), offset_beats=round(b[2], 4), confidence=conf,
               median_abs_residual_ms=round(b[3] * 60000.0 / (best * 60.0 / duration), 2),
               runner_up=None if not other else dict(beats=other[0], bpm=round(other[0] * 60.0 / duration, 4), score=round(s2, 3)))
    if entered_beats:
        e = fits[int(entered_beats)]
        out["entered"] = dict(beats=int(entered_beats), bpm=round(ent_bpm, 4), score=round(e[1], 3), offset_beats=round(e[2], 4),
                              median_abs_residual_ms=round(e[3] * 60000.0 / ent_bpm, 2))
    if conf < CONFIDENCE_MIN:
        out["reason"] = f"the key points do not fix a tempo clearly (confidence {conf:.2f}, needs {CONFIDENCE_MIN})"
    else:
        out["usable"] = True
        out["reason"] = "agrees with the entered tempo" if entered_beats == best else "the key points sit on this grid"
    return out


# ------------------------------------------------------------------------------------------------ the beat map

def _point(frame, fps, bpm, offset, bar, label, kind, strength, snap=None):
    t = frame / float(fps)
    pos = t * bpm / 60.0
    ms = 60000.0 / bpm
    k = round(pos - offset) if snap is None else round(float(snap) - offset)
    s = k + offset
    half = round((pos - offset) * 2.0) / 2.0 + offset
    b = round((pos - offset) / bar) * bar + offset
    return dict(frame=int(frame), t=round(t, 4), beat_pos=round(pos, 4), snap_beat=round(s, 4), residual_ms=round((pos - s) * ms, 2),
                label=str(label)[:60], kind=kind, strength=round(float(strength), 3), snap_half=round(half, 4), snap_bar=round(b, 4),
                residual_half_ms=round((pos - half) * ms, 2), residual_bar_ms=round((pos - b) * ms, 2))


def compose(points, bpm, beats, frames, fps, offset=0.0, source="edited", backend="", confirmed=False, bar=4,
            tempo=None) -> Optional[dict]:
    """A beat map from a list of points ({frame, snap_beat?, label?, kind?, strength?}) on the grid `offset + k` of `bpm`.
    A point's own snap_beat (a person moved it) wins over the nearest line. Points sharing a line keep the strongest."""
    if not (_num(bpm) and bpm > 0 and _num(fps) and fps > 0 and frames > 1):
        return None
    offset = float(offset) % 1.0
    best = {}
    for p in points or []:
        f = int(p["frame"])
        if not 0 <= f < frames:
            continue
        q = _point(f, fps, bpm, offset, bar, p.get("label", "key point"), p.get("kind", "peak"), p.get("strength", 0.6),
                   p.get("snap_beat") if _num(p.get("snap_beat")) else None)
        key = round(q["snap_beat"], 3)
        if key not in best or q["strength"] > best[key]["strength"]:
            best[key] = q
    pts = sorted(best.values(), key=lambda q: q["frame"])
    ms = 60000.0 / bpm
    res = sorted(abs(p["residual_ms"]) for p in pts)
    out = dict(method=METHOD, source=source, backend=backend, bpm=round(float(bpm), 6), beats=int(beats),
               offset_beats=round(offset, 4), confirmed=bool(confirmed), points=pts,
               median_abs_residual_ms=res[len(res) // 2] if res else None, max_abs_residual_ms=res[-1] if res else None,
               grid_ok=bool(res and res[len(res) // 2] <= ms * 0.15) if res else None)
    if tempo is not None:
        out["tempo"] = {k: tempo.get(k) for k in ("beats", "bpm", "confidence", "points", "usable", "reason")}
    return out


def build(events, bpm, beats, frames, fps, offset=0.0, source="vision", backend="", strength_min=MIN_STRENGTH, tempo=None):
    """The beat map of a clip from its vision events on the grid (bpm, beats, offset). None when it cannot be made."""
    pts = [dict(frame=e["frame"], label=e.get("label", ""), kind=e.get("kind", "peak"), strength=e["strength"])
           for e in key_events(events, strength_min)]
    return compose(pts, bpm, beats, frames, fps, offset, source, backend, tempo=tempo)


def resnap(bm, bpm, frames, fps, offset=None):
    """The same key frames on another tempo (live re-snap in the editor); offset defaults to the best phase for the new grid."""
    if offset is None:
        pts = bm["points"]
        phis = [(p["t"] * bpm / 60.0) % 1.0 for p in pts]
        offset = _circ(phis, [p["strength"] for p in pts])[0] if pts else 0.0
    beats = int(round(bpm * frames / fps / 60.0))
    return compose([dict(frame=p["frame"], label=p["label"], kind=p["kind"], strength=p["strength"]) for p in bm["points"]],
                   bpm, beats, frames, fps, offset, source=bm.get("source", "edited"), backend=bm.get("backend", ""))


# ------------------------------------------------------------------------------------------------ the warp

def knots(points, beats, frames, limit=MAX_STRETCH) -> list:
    """(x, s) pairs: x = beats played / loop beats (0..1), s = position in the clip (0..1). Starts (0, 0), ends (1, 1) so the
    loop keeps its length. Strong points go in first; one that would push the picture's speed past `limit` is left out."""
    ks = [(0.0, 0.0), (1.0, 1.0)]
    if not points or beats <= 0 or frames <= 1:
        return ks
    cand = []
    for p in sorted(points, key=lambda q: -q["strength"]):
        x, s = p["snap_beat"] / float(beats), p["frame"] / float(frames)
        if 0.0 < x < 1.0 and 0.0 < s < 1.0:
            cand.append((x, s))

    def ok(seq):
        for (x0, s0), (x1, s1) in zip(seq, seq[1:]):
            dx, ds = x1 - x0, s1 - s0
            if dx <= 1e-9 or ds <= 1e-9 or not (1.0 / (1.0 + limit) - 1e-9 <= ds / dx <= 1.0 + limit + 1e-9):
                return False
        return True
    for x, s in cand:
        if any(abs(x - kx) < 1e-9 for kx, _ in ks):
            continue
        trial = sorted(ks + [(x, s)])
        if ok(trial):
            ks = trial
    return ks


class Warp:
    """x (loop fraction in beats) -> s (clip fraction): monotone, smooth (Fritsch-Carlson), through every knot."""

    def __init__(self, ks, smooth=True):
        self.ks, self.smooth = list(ks), smooth
        n = len(self.ks)
        self.identity = n <= 2
        d = [(self.ks[i + 1][1] - self.ks[i][1]) / (self.ks[i + 1][0] - self.ks[i][0]) for i in range(n - 1)]
        m = [0.0] * n
        m[0], m[-1] = d[0], d[-1]
        for i in range(1, n - 1):
            m[i] = 0.0 if d[i - 1] * d[i] <= 0 else 2.0 * d[i - 1] * d[i] / (d[i - 1] + d[i])
        self.m = m

    def __call__(self, x):
        if self.identity:
            return min(max(x, 0.0), 1.0)
        x = min(max(x, 0.0), 1.0)
        ks = self.ks
        lo, hi = 0, len(ks) - 2
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if ks[mid][0] <= x:
                lo = mid
            else:
                hi = mid - 1
        (x0, s0), (x1, s1) = ks[lo], ks[lo + 1]
        h = x1 - x0
        t = (x - x0) / h
        if not self.smooth:
            return s0 + t * (s1 - s0)
        return ((2 * t**3 - 3 * t**2 + 1) * s0 + (t**3 - 2 * t**2 + t) * h * self.m[lo]
                + (-2 * t**3 + 3 * t**2) * s1 + (t**3 - t**2) * h * self.m[lo + 1])

    def inverse(self, s):
        lo, hi = 0.0, 1.0
        for _ in range(40):
            mid = (lo + hi) / 2
            if self(mid) < s:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    def max_stretch(self, samples=2000):
        """Largest speed change of the picture over the loop, as max(speed, 1/speed) - 1 (0 = untouched)."""
        worst, prev = 0.0, self(0.0)
        for i in range(1, samples + 1):
            cur = self(i / samples)
            sp = (cur - prev) * samples
            worst = max(worst, sp - 1.0, (1.0 / sp - 1.0) if sp > 1e-9 else float("inf"))
            prev = cur
        return worst


def make_warp(bm, frames, limit=MAX_STRETCH) -> Optional[Warp]:
    """The Warp of a beat map, or None when it has no point to move. If smoothing would take the speed past the limit the
    straight piecewise-linear version (within the limit by construction) is used."""
    if not isinstance(bm, dict) or not bm.get("points"):
        return None
    ks = knots(bm["points"], bm["beats"], frames, limit)
    if len(ks) <= 2:
        return None
    w = Warp(ks, True)
    return w if w.max_stretch() <= limit + 0.02 else Warp(ks, False)


def after_residuals(bm, frames, limit=MAX_STRETCH) -> list:
    """Per point: how far (ms) from its snapped beat the warped playback shows the key frame. 0 for kept points, the
    remaining distance for one the warp could not reach within the limit (and the original residual with no warp)."""
    w = make_warp(bm, frames, limit)
    ms = 60000.0 / bm["bpm"]
    if w is None:
        return [p["residual_ms"] for p in bm.get("points", [])]
    return [round((w.inverse(p["frame"] / float(frames)) * bm["beats"] - p["snap_beat"]) * ms, 2) for p in bm.get("points", [])]
