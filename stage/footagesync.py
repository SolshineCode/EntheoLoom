"""Footage on the beat: play each shot of an offline music video so the CLIP'S OWN key moments land on the music's beats that
matter (`demo-pilot --offline --audio SONG --footage-sync on`). Pure functions plus a small planner; live Stage never uses it.

Beat warp (stage.tempomatch, `+beatwarp`) puts a clip's key points on the beats of the clip's own loop. That is enough for one
clip looping alone, but in a cut video it is not: the loop's phase is whatever the cut makes it, "a beat" can be beat 2 as well as
the drop, and a clip without a beat map plays as if nothing had been asked. Here the whole song is known, so each shot is planned:

  moments   where in the clip something happens. A stored beat map or vision result (loopkit.vision) when there is one, else the
            motion of the frames (`motion_moments`: hard changes, motion peaks, flashes, and motion coming to rest), so every clip
            that moves has some. Nothing is written to the library.
  weights   how much each beat of the song matters: a drop (the loudness steps up and stays up) most, then a phrase start, a bar
            line, beat 3, the other beats; a beat with no kick counts less.
  plan      for one shot (its first and last beat) the in-point and the beat of every moment are chosen together (dynamic
            programming): strong moments on strong beats, the picture's speed close to its own (calm stretches may be hurried,
            nobody sees it), a moment that would have to be shown off the beat costs. The clip runs forward always.
  accent    between two such beats the speed is not flat: it kicks up on the beat and eases off after it, most where a moment
            lands, less on the bar lines and kicks between. This is the clip's own motion, not an effect on the picture.
  prefer    which clips a shot should be offered: those that fit it best; the best one for a drop is kept for the drop.

A plan is a function of the beat clock alone (`position(clip, beat)`), so the picture cannot drift from it."""
import bisect
import json
import math
from pathlib import Path

import numpy as np

MODES = ("off", "on")
STRENGTH_MIN = 0.4                       # weaker moments are neither aimed nor avoided
SKIP_KINDS = ("calm", "loop-seam")
PROMINENT, PROMINENT_S, PROMINENT_MIN = 25.0, 0.35, 0.55     # a moment that changes the whole picture by this much (grey levels, from
                                         # this long before to after) counts in full, one hardly visible a little over half
WEAK_TRUST = 0.55                        # a moment only the small local model claims, with nothing in the motion to back it
MOTION_TRUST = 0.7                       # a moment found by motion alone counts this much of one a vision model named
SPEED_MIN, SPEED_MAX = 0.55, 1.8         # the picture's mean speed between two moments, against the clip's own
CALM_SPEED_MAX, STILL_SPEED_MAX = 3.0, 4.0          # through a stretch with little motion, with next to none
CALM, STILL = 0.5, 0.3                   # of the clip's lively motion (75th percentile)
STALL_COST = 0.25                        # per beat in which the picture (nearly) stands still while the music plays on
SPEED_COST = 0.55                        # per bar, per squared octave of speed change
MISS_COST = 0.5                          # a strong moment shown off the plan costs this share of its strength
REPEAT = 0.6                             # a moment already used in this video counts this much
FIRST_BEATS = 2                          # a moment needs this long after a cut to be seen coming
W_PHRASE, W_BAR, W_HALF, W_BEAT = 1.0, 0.85, 0.45, 0.15
W_NO_KICK = 0.7
DROP_DB, DROP_SPAN_DB, W_DROP = 4.0, 5.0, 1.2       # a step of 4 dB is a drop; 9 dB is a full one
KICKS_IN, KICKS_BEFORE, KICKS_IN_SIZE = 7, 3, 0.6   # so is the drum coming in: this many of 8 beats have a kick, after this few of 8
SEAM_COST, SEAM_BAD = 0.5, 10.0          # of passing the clip's loop point when it jumps by this many grey levels more than the clip moves
JUMP = 0.5                               # how much a clip's score suffers when it would start on a picture like the one it replaces
CLIMAX_S, CLIMAX_MIN = 0.42, 3.0         # a peak, flash or reveal is moved to its brightest instant this near, if it stands out this much
MATCH = 0.4                              # how much a clip's score for a shot suffers when its liveliness does not suit the passage
LIVELY = 12.0                            # mean grey levels a frame of a very lively clip
STEP = 64                                # samples a beat of the finished time map
ACCENT = dict(moment=4.5, bar=1.5, kick=0.9)        # how far the speed kicks up on a beat (1 = twice, for an instant): a key moment
                                         # snaps into place on its beat and the picture floats on to the next, as an editor ramps speed
ACCENT_TAU = 0.3                         # of a beat (never under ACCENT_MIN_S): how fast it eases off
ACCENT_MIN_S = 0.11
FLASH_MIN = 12.0                         # grey levels


# ---------------------------------------------------------------------------------------------- moments
def _smooth(x, k):
    k = max(1, int(k) | 1)
    p = np.pad(np.asarray(x, np.float64), (k // 2, k // 2), mode="edge")
    return np.convolve(p, np.ones(k) / k, mode="valid")


def motion_energy(gray):
    """(n,) how much the picture changes INTO each frame (frame 0: from the last one, the loop's seam)."""
    g = np.asarray(gray, np.float32)
    if len(g) < 2:
        return np.zeros(len(g))
    d = np.abs(np.diff(g, axis=0)).reshape(len(g) - 1, -1).mean(axis=1)
    return np.concatenate(([float(np.abs(g[0] - g[-1]).mean())], d))


def motion_moments(gray, fps, most=5):
    """Moments read from the frames alone: [{frame, kind, strength, label}] in time order. Motion peaks and hard changes
    (loopkit.vision's candidates), a flash (the picture brightens and falls back) and an arrival (strong motion comes to rest)."""
    from loopkit import vision
    g = np.asarray(gray, np.float32)
    n = len(g)
    if g.ndim != 3 or n < 8:
        return []
    out = [dict(frame=int(c["frame"]), kind="transition" if c["hint"] == "transition" else "peak", strength=float(c["score"]),
                label="motion " + c["hint"])
           for c in vision.candidates(g, fps) if c["hint"] in ("transition", "peak")]
    s = _smooth(motion_energy(g)[1:], round(0.12 * fps))
    rng = float(s.max() - s.min())
    if rng > 0.3 * float(np.median(s)) and rng > 1e-6:
        w = max(2, int(round(0.25 * fps)))
        fall = np.array([s[max(0, i - w):i + 1].max() - s[i:i + w + 1].mean() for i in range(len(s))]) / rng
        i = int(np.argmax(fall))
        if fall[i] >= 0.5:                                  # it comes to rest: the moment is where the motion has gone
            low = s[i:i + w + 1].min()
            j = next((k for k in range(i, min(len(s), i + w + 1)) if s[k] <= low + 0.15 * rng), i)
            out.append(dict(frame=j + 1, kind="impact", strength=0.85 * float(min(1.0, fall[i])) + 0.1, label="comes to rest"))
    lum = _smooth(g.reshape(n, -1).mean(axis=1), 3)
    i = int(np.argmax(lum))
    if 0 < i < n - 1 and lum[i] - float(np.median(lum)) >= FLASH_MIN and lum[i] - max(lum[0], lum[-1]) >= FLASH_MIN / 2:
        out.append(dict(frame=i, kind="impact", strength=0.95, label="flash"))
    out.sort(key=lambda m: -m["strength"])
    gap, kept = max(3, int(round(0.5 * fps))), []            # a handful of clear moments, not every ripple of the motion
    for m in out:
        if all(abs(m["frame"] - k["frame"]) >= gap for k in kept):
            kept.append(dict(m, strength=round(m["strength"] * MOTION_TRUST, 3)))
    return sorted(kept[:most], key=lambda m: m["frame"])


def weigh_by_sight(moments, gray, fps):
    """The moments with their strength scaled by how much of the PICTURE changes there: a burst that fills the frame is a bigger
    event to a viewer than a small ring turning in the middle, whatever a model called it."""
    g = np.asarray(gray, np.float32)
    d = max(1, int(round(PROMINENT_S * fps)))
    out = []
    for m in moments:
        a, z = g[(m["frame"] - d) % len(g)], g[(m["frame"] + d) % len(g)]
        see = min(1.0, float(np.abs(z - a).mean()) / PROMINENT)
        out.append(dict(m, strength=round(m["strength"] * (PROMINENT_MIN + (1.0 - PROMINENT_MIN) * see), 3)))
    return out


def at_climax(moments, gray, fps):
    """The peaks, flashes and reveals moved to the instant the eye takes for them: where the brightest tenth of the picture is at its
    brightest nearby. A model names a burst by a frame up to a third of a second beside its climax, which is a whole beat at 175 BPM.
    A change with no such instant (a door opening) stays where it was named."""
    g = np.asarray(gray, np.float32)
    n, w = len(g), max(2, int(round(CLIMAX_S * fps)))
    flat = g.reshape(n, -1)
    k = max(1, flat.shape[1] // 10)
    top = np.partition(flat, flat.shape[1] - k, axis=1)[:, -k:].mean(axis=1)
    out = []
    for m in moments:
        f = m["frame"]
        if m["kind"] != "transition" and n > 2 * w:
            win = top[np.arange(f - w, f + w + 1) % n]           # clips loop
            i = int(np.argmax(win))
            if 0 < i < 2 * w and win[i] - max(win[0], win[-1]) >= CLIMAX_MIN:
                m = dict(m, frame=(f - w + i) % n)
        if all(abs(m["frame"] - o["frame"]) > 2 for o in out):
            out.append(m)
    return sorted(out, key=lambda m: m["frame"])


def weak_reading(sidecar):
    """Whether the clip's stored moments come from the small local vision model and nobody has corrected them. Its labels were right
    for 9 of 33 events when checked by eye (docs/vision_events.md), so the clip's own motion is asked first."""
    d = sidecar if isinstance(sidecar, dict) else {}
    bm = d.get("beatmap") if isinstance(d.get("beatmap"), dict) else {}
    return bm.get("source") != "edited" and not bm.get("confirmed") and (d.get("vision") or {}).get("backend") == "local"


def stored_moments(sidecar):
    """(moments, source) of a sidecar: its beat map's points (a person may have corrected them), else its vision events, else none."""
    def clean(rows):
        out = []
        for p in rows if isinstance(rows, list) else []:
            try:
                f, s = int(p["frame"]), float(p.get("strength", 0.6))
            except (TypeError, ValueError, KeyError):
                continue
            if p.get("kind") not in SKIP_KINDS and math.isfinite(s) and s >= STRENGTH_MIN and f >= 0:
                out.append(dict(frame=f, kind=str(p.get("kind", "peak")), strength=min(1.0, s), label=str(p.get("label", ""))))
        return sorted(out, key=lambda m: m["frame"])
    d = sidecar if isinstance(sidecar, dict) else {}
    bm, vi = d.get("beatmap"), d.get("vision")
    ev = clean(vi.get("events")) if isinstance(vi, dict) and vi.get("status") == "ok" else []
    pts = clean(bm.get("points")) if isinstance(bm, dict) else []
    if pts and (bm.get("source") == "edited" or bm.get("confirmed") or len(pts) >= len(ev)):
        return pts, "beatmap"
    return (ev, "vision") if ev else ([], "none")        # a beat map keeps one point a beat: the event list has them all


# ---------------------------------------------------------------------------------------------- the song
def beat_weights(samples, sr, bpm, downbeat, kicks=None, beats_per_bar=4, phrase_bars=4):
    """(weights, drops) for the beats 0, 1, 2 ... of the song: how much each matters (0..about 2.2), and the drops as
    {beat: size 0..1}. `kicks`: the lookahead's kick list (t from the downbeat, strength)."""
    x = np.asarray(samples, np.float32)
    x = x.mean(axis=1) if x.ndim == 2 else x
    per = 60.0 / float(bpm)
    n = max(0, int(math.floor((len(x) / float(sr) - downbeat) / per)))
    db = np.array([10.0 * math.log10(float(np.mean(x[int((downbeat + k * per) * sr):int((downbeat + (k + 1) * per) * sr)] ** 2)) + 1e-9)
                   for k in range(n)]) if n else np.zeros(0)
    kt = np.asarray(kicks["t"], np.float64) if kicks is not None else np.zeros(0)
    w = np.zeros(n)
    bpb = int(beats_per_bar)
    for k in range(n):
        base = W_PHRASE if k % (bpb * phrase_bars) == 0 else W_BAR if k % bpb == 0 else W_HALF if k % bpb == bpb // 2 else W_BEAT
        heard = kicks is None or (len(kt) and float(np.min(np.abs(kt - k * per))) <= 0.06)
        w[k] = base * (1.0 if heard else W_NO_KICK)
    drops = {}
    step = {}
    for k in range(bpb, n - bpb + 1, bpb):                   # a drop falls on a bar line: loud after, quieter for two bars before
        step[k] = float(db[k:k + bpb].mean() - np.max([db[max(0, k - bpb):k].mean(), db[max(0, k - 2 * bpb):max(1, k - bpb)].mean()]))
    for k, v in step.items():
        if v >= DROP_DB and v >= step.get(k - bpb, -99.0) and v >= step.get(k + bpb, -99.0):
            size = min(1.0, 0.3 + 0.7 * (v - DROP_DB) / DROP_SPAN_DB)
            if n - k >= 2 * bpb and float(db[k + bpb:k + 2 * bpb].mean()) < float(db[k:k + bpb].mean()) - DROP_DB:
                continue                                     # it does not stay: a hit, not a drop
            drops[k] = size
            w[k] = 1.0 + W_DROP * size
    if kicks is not None:
        on = np.array([len(kt) > 0 and float(np.min(np.abs(kt - k * per))) <= 0.06 for k in range(n)], bool)
        for k in range(2 * bpb, n - 2 * bpb + 1, bpb):       # the drum comes in after a passage without it: a drop to the ear too
            if on[k:k + 2 * bpb].sum() >= KICKS_IN and on[k - 2 * bpb:k].sum() <= KICKS_BEFORE and k not in drops:
                drops[k] = KICKS_IN_SIZE
                w[k] = 1.0 + W_DROP * KICKS_IN_SIZE
    return w, drops


def beat_levels(samples, sr, bpm, downbeat):
    """How loud each beat is, 0 (the quietest) to 1 (the loudest), by rank: which passages want a calm clip and which a lively one."""
    x = np.asarray(samples, np.float32)
    x = x.mean(axis=1) if x.ndim == 2 else x
    per = 60.0 / float(bpm)
    n = max(0, int(math.floor((len(x) / float(sr) - downbeat) / per)))
    p = np.array([float(np.mean(x[int((downbeat + k * per) * sr):int((downbeat + (k + 1) * per) * sr)] ** 2)) for k in range(n)])
    db = 10.0 * np.log10(_smooth(p, 5) + 1e-9) if n else p
    if n == 0 or float(db.max() - db.min()) < 3.0:
        return np.full(n, 0.5)                               # one level throughout: no passage asks for anything
    return np.argsort(np.argsort(db)) / max(n - 1, 1)


def beat_lock(energy, fps, bpm, downbeat, cuts=(), grids=400, seed=0):
    """Does a finished picture's motion peak on the beat? `energy`: the change of each consecutive frame pair (stage.tempo_align.pair_energy),
    `cuts`: seconds, left out. The locally normalised motion is read against the beat grid and against `grids` wrong ones (other tempos
    and phases). {aligned: over 0 = more motion on the beat than between, chance: the share of wrong grids that lock as well,
    passed}."""
    e = np.asarray(energy, np.float64).copy()
    if len(e) < 4 * fps:
        return dict(aligned=0.0, chance=1.0, passed=False)
    for c in cuts:
        i = int(round(c * fps))
        e[max(0, i - 3):i + 3] = np.nan
    le = np.log(e + 0.05)
    w = max(4, int(round(0.5 * fps)))
    known = np.isfinite(le)
    if not known.any():
        return dict(aligned=0.0, chance=1.0, passed=False)
    cs, cn = np.cumsum(np.r_[0.0, np.where(known, le, 0.0)]), np.cumsum(np.r_[0, known])
    a, z = np.maximum(np.arange(len(le)) - w, 0), np.minimum(np.arange(len(le)) + w + 1, len(le))
    r = np.where(known, le - (cs[z] - cs[a]) / np.maximum(cn[z] - cn[a], 1), 0.0)
    t, per = (np.arange(len(r)) + 0.5) / fps, 60.0 / float(bpm)

    def at(p, d):
        return complex((r * np.exp(2j * np.pi * (t - d) / p)).mean())
    v, g = at(per, downbeat), np.random.default_rng(seed)
    wrong = [abs(at(per * (g.uniform(0.8, 0.97) if g.random() < 0.5 else g.uniform(1.03, 1.25)), g.uniform(0, per))) for _ in range(grids)]
    ch = float(np.mean(np.array(wrong) >= abs(v)))
    return dict(aligned=round(v.real, 4), chance=round(ch, 4), passed=bool(v.real > 0 and ch <= 0.05))


# ---------------------------------------------------------------------------------------------- one shot
class Shot:
    """Beats b0..b1 of one clip: `position(beat)` is where in the clip (0..1) the picture is. `hits`: [(beat, moment)] planned."""

    def __init__(self, clip, b0, b1, frames, xs, fs, hits, score):
        self.clip, self.b0, self.b1, self.frames, self.hits, self.score = clip, float(b0), float(b1), int(frames), hits, float(score)
        self._x, self._f = np.asarray(xs, float), np.asarray(fs, float)
        self._v0 = (self._f[1] - self._f[0]) / (self._x[1] - self._x[0])
        self._v1 = (self._f[-1] - self._f[-2]) / (self._x[-1] - self._x[-2])

    def frame(self, beat):
        """The unrolled source frame (float) at a beat; outside the shot it runs on at the speed of its end."""
        b = float(beat)
        if b < self._x[0]:
            return float(self._f[0] + (b - self._x[0]) * self._v0)
        if b > self._x[-1]:
            return float(self._f[-1] + (b - self._x[-1]) * self._v1)
        return float(np.interp(b, self._x, self._f))

    def position(self, beat):
        return min(((self.frame(beat) + 1e-6) % self.frames) / self.frames, 1.0 - 1e-9)


def _speed_cost(df, dbeats, fpb, calm):
    """(cost, allowed) of showing df source frames in dbeats beats; fpb: source frames a beat at the clip's own speed."""
    if df <= 0 or dbeats <= 0:
        return 0.0, False
    r = df / (dbeats * fpb)
    if not SPEED_MIN - 1e-9 <= r <= (STILL_SPEED_MAX if calm < STILL else CALM_SPEED_MAX if calm < CALM else SPEED_MAX) + 1e-9:
        return 0.0, False
    seen = 0.0 if calm < STILL else min(1.0, max(0.25, calm))       # nobody sees the speed of a still picture
    return SPEED_COST * (dbeats / 4.0) * math.log2(r) ** 2 * seen + _stall(dbeats, r * calm), True


def _stall(dbeats, motion):
    return STALL_COST * dbeats * max(0.0, 1.0 - motion / CALM)


def _accented(knots, b0, b1, accents, tau, into=()):
    """(beats, frames) sampled STEP a beat: through every knot, the speed between them shaped by the accents ({beat: height}).
    A beat in `into` (a planned moment) is also run up to, at 0.6 of that height, so the picture arrives on it."""
    xs, fs = [], []
    lead = sorted(accents)
    for (x0, f0), (x1, f1) in zip(knots, knots[1:]):
        n = max(2, int(math.ceil((x1 - x0) * STEP)))
        x = np.linspace(x0, x1, n + 1)
        mid = (x[1:] + x[:-1]) / 2.0
        v = np.ones(n)
        for b in lead:
            if x0 - 4 * tau <= b < x1:
                v += np.where(mid >= b, accents[b] * np.exp(-np.maximum(mid - b, 0.0) / tau), 0.0)
            if b in into and x0 < b <= x1 + 4 * tau:
                v += np.where(mid < b, 0.6 * accents[b] * np.exp(-np.maximum(b - mid, 0.0) / tau), 0.0)
        c = np.concatenate(([0.0], np.cumsum(v)))
        f = f0 + (f1 - f0) * c / c[-1]
        xs += list(x if not xs else x[1:])
        fs += list(f if not fs else f[1:])
    return np.array(xs), np.array(fs)


def plan_shot(clip, moments, frames, fps, bpm, b0, b1, weights, drops=None, energy=None, used=(), kicks=(), accent=None,
              beats_per_bar=4):
    """The Shot of `clip` over beats b0..b1. `weights`: beat_weights; `energy`: motion_energy of the clip (calm stretches may be
    hurried); `used`: moments (frames) already shown in this video; `kicks`: beats that have a kick (for the small accents)."""
    accent = ACCENT if accent is None else accent
    fpb = float(fps) * 60.0 / float(bpm)
    b0, b1 = int(round(b0)), int(math.ceil(b1 - 1e-6))
    n = int(frames)
    e = np.asarray(energy if energy is not None and len(energy) == n else np.ones(n), float)
    seam = SEAM_COST * min(1.0, max(0.0, float(e[0]) - 1.5 * float(np.median(e))) / SEAM_BAD) if energy is not None else 0.0
    e = e / max(float(np.percentile(e, 75)), 1e-6)       # against its livelier frames: a clip may stand still most of the time
    ec = np.concatenate(([0.0], np.cumsum(e)))

    def mean_e(a, z):                                         # mean motion over unrolled frames a..z
        def upto(f):
            k, r = divmod(f, n)
            return k * ec[-1] + float(np.interp(r, np.arange(n + 1), ec))
        return (upto(z) - upto(a)) / max(z - a, 1e-6)
    ms = [m for m in moments if m["strength"] >= STRENGTH_MIN / 2 and 0 <= m["frame"] < n]
    span = (b1 - b0) * fpb * CALM_SPEED_MAX
    loops = int(math.ceil(span / n)) + 1
    first = loops * n                                         # the first aimed moment is taken from this loop: room to run in before it
    keys = sorted(((m["frame"] + l * n, m) for l in range(2 * loops + 2) for m in ms), key=lambda k: k[0])
    gain = [m["strength"] ** 2 * (REPEAT if m["frame"] in used else 1.0) for _, m in keys]
    miss = np.concatenate(([0.0], np.cumsum([MISS_COST * W_BAR * m["strength"] ** 2 for _, m in keys])))
    kf = [k[0] for k in keys]
    W = lambda b: float(weights[b]) if 0 <= b < len(weights) else 0.0     # noqa: E731
    beats = [b for b in range(b0 + FIRST_BEATS, b1) if W(b) > 0.0]

    def missed(a, z):                                         # moments shown strictly between a and z, off the plan, and loop points
        return seam * (math.floor(z / n) - math.floor(a / n)) + miss[max(bisect.bisect_left(kf, z - 0.5), 0)] - miss[min(bisect.bisect_right(kf, a + 0.5), len(kf))] if z > a else 0.0
    best = {}                                                 # (key, beat) -> (value, previous, in-point)
    for i, (f, m) in enumerate(keys):
        if f < first or f > first + n + span:
            continue
        for b in beats:
            v0, prev, start = None, None, None
            lead = (b - b0) * fpb
            for r in (1.0, 0.8, 1.25):                        # straight in from the cut, at (nearly) its own speed
                a = f - lead * r
                if f >= first + n or a < 0:
                    continue
                c, ok = _speed_cost(f - a, b - b0, fpb, mean_e(a, f))
                val = -c - missed(a, f)
                if ok and (v0 is None or val > v0):
                    v0, start = val, a
            for j in range(i - 1, -1, -1):
                g = keys[j][0]
                if f - g > (b - b0) * fpb * STILL_SPEED_MAX:
                    break
                for pb in beats:
                    if pb >= b or (j, pb) not in best:
                        continue
                    c, ok = _speed_cost(f - g, b - pb, fpb, mean_e(g, f))
                    if ok:
                        val = best[(j, pb)][0] - c - missed(g, f)
                        if v0 is None or val > v0:
                            v0, prev, start = val, (j, pb), None
            if v0 is not None:
                best[(i, b)] = (v0 + gain[i] * W(b), prev, start)
    end, top = None, 0.0
    for (i, b), (v, _, _) in best.items():                    # the tail runs out at the clip's own speed
        f = keys[i][0]
        z = f + (b1 - b) * fpb
        val = v - missed(f, z) - _stall(b1 - b, mean_e(f, z))
        if val > top:
            end, top = (i, b), val
    hits, knots = [], []
    if end is None:                                           # nothing to aim: the clip at its own speed, accents only
        knots = [(b0, 0.0), (b1, (b1 - b0) * fpb)]
    else:
        tail = (b1, keys[end[0]][0] + (b1 - end[1]) * fpb)
        k = end
        while k is not None:
            v, prev, start = best[k]
            hits.append((k[1], keys[k[0]][1]))
            knots.append((k[1], float(keys[k[0]][0])))
            if prev is None:
                knots.append((b0, float(start)))
            k = prev
        hits.reverse()
        knots.reverse()
        if tail[0] > knots[-1][0]:
            knots.append(tail)
    acc = {}
    for b in range(b0, b1):
        h = accent["bar"] if b % beats_per_bar == 0 else accent["kick"] if b in kicks else 0.0
        if h > 0:
            acc[b] = h * (1.0 if b in kicks or b % beats_per_bar == 0 and not kicks else 0.7)
    for b, m in hits:
        acc[b] = max(acc.get(b, 0.0), accent["moment"] * min(1.0, 0.4 + 0.6 * W(b)))
    acc = {b: h for b, h in acc.items() if h > 0}
    tau = max(ACCENT_TAU, ACCENT_MIN_S * bpm / 60.0)
    xs, fs = _accented(knots, b0, b1, acc, tau, {b for b, _ in hits})
    return Shot(clip, b0, b1, n, xs, fs, hits, top / max((b1 - b0) / 4.0, 1.0))


# ---------------------------------------------------------------------------------------------- the video
class FootageSync:
    """The shots of one video. `clip_of(slug)` gives {id, frames, fps, moments, source, energy}; a shot is planned when its clip is
    chosen (`add`), and `position(clip_id, beat)` answers the transport for every frame."""

    def __init__(self, clip_of, bpm, weights, drops=None, kicks=(), beats_per_bar=4, levels=None):
        self.levels = levels
        self._clip_of, self._clips, self.bpm = clip_of, {}, float(bpm)
        self.weights, self.drops, self.kicks, self.bpb = weights, dict(drops or {}), frozenset(kicks), int(beats_per_bar)
        self.shots, self.used = [], {}

    def clip(self, slug):
        if slug not in self._clips:
            self._clips[slug] = self._clip_of(slug)
        return self._clips[slug]

    def plan(self, slug, b0, b1):
        c = self.clip(slug)
        if c is None:
            return None
        return plan_shot(c["id"], c["moments"], c["frames"], c["fps"], self.bpm, b0, b1, self.weights, self.drops, c.get("energy"),
                         self.used.get(slug, ()), self.kicks, beats_per_bar=self.bpb)

    def add(self, slug, b0, b1):
        """Plan and keep the shot that shows `slug` over beats b0..b1. Returns it (None: the clip cannot be planned)."""
        s = self.plan(slug, b0, b1)
        if s is not None:
            s.slug = slug
            self.shots = [o for o in self.shots if o.b0 != s.b0] + [s]
            self.shots.sort(key=lambda o: o.b0)
            self.used.setdefault(slug, set()).update(m["frame"] for _, m in s.hits)
        return s

    def position(self, clip_id, beat):
        """0..1 in the clip, or None when no planned shot of that clip covers (or, before the first cut, precedes) the beat."""
        for k, s in enumerate(self.shots):
            if s.clip == clip_id and (beat >= s.b0 - 1e-6 or k == 0) and (beat < s.b1 - 1e-6 or k == len(self.shots) - 1):
                return s.position(beat)
        return None

    def drop_size(self, b0, b1):
        return max([s for b, s in self.drops.items() if b0 + FIRST_BEATS <= b < b1] or [0.0])

    def has_drop(self, b0, b1):
        return any(b0 + FIRST_BEATS <= b < b1 for b in self.drops)

    def _suits(self, slug, b0, b1):
        """1 when the clip is as lively as the passage is loud, down to 1 - MATCH when it is the opposite."""
        e = (self.clip(slug) or {}).get("energy")
        lv = None if self.levels is None else np.asarray(self.levels)[int(b0):int(math.ceil(b1))]
        if e is None or lv is None or len(lv) == 0:
            return 1.0
        return 1.0 - MATCH * abs(float(np.mean(lv)) - min(1.0, float(np.mean(e)) / LIVELY))

    def _alike(self, slug, shot, b0):
        """0..1: how much the shot's first picture looks like the last one of the shot before it (a cut between two views of the same
        thing reads as a glitch, not as a cut)."""
        before = next((s for s in reversed(self.shots) if s.b0 < b0), None)
        a = (self.clip(getattr(before, "slug", "")) or {}).get("gray") if before is not None else None
        z = (self.clip(slug) or {}).get("gray")
        if a is None or z is None:
            return 0.0
        p, q = (g[int(s.position(b0) * len(g))].astype(np.float64).ravel() for g, s in ((a, before), (z, shot)))
        p, q = p - p.mean(), q - q.mean()
        return float(np.clip((p @ q / (np.linalg.norm(p) * np.linalg.norm(q) + 1e-9) - 0.3) / 0.5, 0.0, 1.0))

    def for_drop(self, clips, b0, b1):
        """The clip whose moment ON the drop is the biggest."""
        def size(c):
            p = self.plan(c, b0, b1)
            return (max([m["strength"] for b, m in p.hits if b in self.drops] or [0.0]), p.score) if p is not None else (0.0, 0.0)
        return max(clips, key=size)

    def prefer(self, clips, b0, b1, keep_for=None):
        """`clips` in the order the shot should have them, those that fit it far worse than the best left out (at least one stays).
        `keep_for`: clips reserved for drops later on; they go only when nothing else is left."""
        keep_for = () if keep_for is None else (keep_for,) if isinstance(keep_for, str) else keep_for
        sc = {}
        for c in clips:
            p = self.plan(c, b0, b1)
            sc[c] = p.score * self._suits(c, b0, b1) * (1.0 - JUMP * self._alike(c, p, b0)) if p is not None and p.hits else 0.0
        order = sorted(clips, key=lambda c: -sc[c])
        rest = [c for c in order if c not in keep_for] or order
        cut = (0.9 if self.has_drop(b0, b1) else 0.4) * sc[rest[0]] if rest else 0.0
        return [c for c in rest if sc[c] >= cut and (sc[c] > 0.0 or sc[rest[0]] == 0.0)]

    def report(self):
        return [dict(clip=getattr(s, "slug", s.clip), source=(self.clip(s.slug) or {}).get("source"), beats=[s.b0, s.b1], score=round(s.score, 3),
                     hits=[dict(beat=b, frame=m["frame"], label=m["label"], strength=m["strength"], weight=round(float(self.weights[b]), 2))
                           for b, m in s.hits]) for s in self.shots]


def move_cuts_off_drops(bars, drops, beats_per_bar=4, cut_bars=4):
    """The cut bars, a cut that falls exactly on a drop moved half a cut earlier: the drop belongs to a moment of the footage,
    which has to be seen coming."""
    half = cut_bars // 2
    out = []
    for b in bars:
        out.append(b - half if half and b > 0 and b * beats_per_bar in drops and b - half > (out[-1] if out else 0) else b)
    return out


def clip_loader(library_root, ffmpeg, ids, size=(96, 54)):
    """`clip_of` for FootageSync over a library folder (read only: nothing is written)."""
    import subprocess

    def load(slug):
        folder = Path(library_root) / "clips" / slug
        try:
            with open(folder / f"{slug}.loop.json", encoding="utf-8-sig") as f:
                d = json.load(f)
            frames, fps = int(d["frames"]), d["fps"]
            fps = float(fps["num"]) / float(fps["den"]) if isinstance(fps, dict) else float(fps)
        except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError):
            return None
        if frames < 8 or fps <= 0 or slug not in ids:
            return None                                      # a still has no moments
        video = folder / str(d.get("video") or f"{slug}.mov")
        r = subprocess.run([str(ffmpeg), "-v", "error", "-i", str(video), "-vf", f"scale={size[0]}:{size[1]},format=gray", "-f",
                            "rawvideo", "-"], capture_output=True)
        g = np.frombuffer(r.stdout[:len(r.stdout) // (size[0] * size[1]) * size[0] * size[1]], np.uint8).reshape(-1, size[1], size[0])
        ms, src = stored_moments(d)
        if (not ms or weak_reading(d)) and len(g) == frames:
            own = motion_moments(g, fps)
            if own or not ms:
                ms, src = own, "motion"
            else:
                ms = [dict(m, strength=round(m["strength"] * WEAK_TRUST, 3)) for m in ms]
        if len(g) == frames:
            ms = weigh_by_sight(at_climax(ms, g, fps), g, fps)
        return dict(id=ids[slug], frames=frames, fps=fps, moments=ms, source=src, energy=motion_energy(g) if len(g) == frames else None,
                    gray=g if len(g) == frames else None)
    return load
