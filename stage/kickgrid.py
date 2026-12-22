"""Kick detection for four-on-the-floor music under a rolling bass: fit the beat grid to the audio, then decide per beat.

`lookahead.schedule` finds a kick by the low band RISING against its own recent level. Under a 16th-note rolling bass the
low band never settles, so the rise is small and most kicks are missed (or a bass note is taken for one). The kick of a
four-on-the-floor track is not ambiguous in TIME, though: it is on the beat. So this module

  fit       finds where the kick transients sit against the given grid (the nominal downbeat is rarely exact to the ms): a
            comb over +-FIT_RANGE_S of the combined transient (rise of the 30-100 Hz band and of the 1.4-5.6 kHz click),
  evidence  scores every grid beat 0..1: the stronger of the sub rise and the click rise at that beat, against the file's
            own 90th percentile (so a quiet track and a loud one score alike),
  decide    a beat has a kick when its evidence is at least PRESENT (a kick the base detector already found on the grid counts as
            evidence of its own strength: this module adds kicks and drops bass, it does not lose kicks that were heard); in a bar where three of four beats have one, the fourth
            is filled when it has at least FILL (a masked kick under the bass); a HALF-TIME pattern (every second beat strong,
            the others weak throughout) keeps only the strong beats and fills nothing,
  context   a kick this module ADDS (the base detector did not hear it) is weighted by how clearly a kick drum plays around it
            (median evidence over +-CTX_BEATS beats) and not added at all where none does, so a drumless intro stays quiet,
snap      kicks are placed exactly on the fitted grid (no detector jitter), strength from the evidence (or the base detector's own,
            if larger).

The base detector's kicks that sit ON the grid are replaced by these (a kick it heard counts as evidence, so none is lost, and
the time is snapped); the ones OFF the grid stay as they were (at their own, already reduced, strength): off-beat low hits are
bass in psytrance but a syncopated kick in other music, and nothing here can tell which.

Pure numpy; offline only (it reads the whole file)."""
import numpy as np

FIT_RANGE_S = 0.05
FIT_STEP_S = 0.002
PRESENT = 0.5                            # min(sub, click) evidence: a kick has a low thump AND a click; a bass note has the thump only
FILL = 0.25
ABS_RISE = 0.8                           # the least log rise (about 2.2x) that is a transient at all
RUN = 4                                  # this many beats in a row at least FILL: a steady four-on-the-floor passage
HALF_TIME_RATIO = 0.35
STEADY_RUN = 8                           # two bars of kicks on every beat: steady four-on-the-floor (every kick then weighs alike)
CTX_BEATS = 4                            # a kick drum is judged by the median evidence of this many beats either side
CTX_FULL = 0.5                           # median evidence from which an added kick has its full strength
CTX_MIN = 0.2                            # under this share of it nothing is added (a drumless intro)
BASE_TOL_S = 0.05                        # a base kick within this of a fitted beat is that beat's kick
WINDOW_S = 0.03                          # an evidence window either side of the fitted beat
REL_BACK = tuple(range(5, 30, 3))        # the "recent minimum": 20-110 ms back at a 4 ms hop


def _rises(env, dt):
    le = np.log(np.asarray(env, np.float64) + 1e-6)
    back = [max(1, int(round(k * 0.004 / dt))) for k in REL_BACK]
    floor = np.minimum.reduce([np.concatenate((np.full(b, le[0]), le[:-b])) for b in back])
    return np.maximum(0.0, le - floor)


def transients(t, env):
    """(sub rise, click rise) per analysis frame."""
    dt = float(t[1] - t[0])
    click = env["s3"] + env["s4"]
    return _rises(env["kick"], dt), _rises(click, dt)


def fit_phase(t, comb, bpm, downbeat):
    """Seconds to add to the nominal downbeat so the grid sits on the transients (the best of +-FIT_RANGE_S)."""
    per = 60.0 / bpm
    dt = float(t[1] - t[0])
    best, best_s = -1.0, 0.0
    for s in np.arange(-FIT_RANGE_S, FIT_RANGE_S + 1e-9, FIT_STEP_S):
        ts = np.arange(downbeat + s, t[-1], per)
        ts = ts[ts >= t[0]]
        i = np.clip(np.round((ts - t[0]) / dt).astype(int), 0, len(t) - 1)
        sc = float(comb[i].mean()) if len(i) else 0.0
        if sc > best:
            best, best_s = sc, float(s)
    return best_s


def beat_evidence(t, sub, click, beats):
    """((n,) sub, (n,) click): each beat's rise in the two bands within WINDOW_S, against the larger of the file's own 90th
    percentile of per-beat values and an absolute floor (a track with no kicks must not be scaled up to look like it has some),
    capped at 1.5."""
    dt = float(t[1] - t[0])
    w = max(1, int(round(WINDOW_S / dt)))
    raw = []
    for b in beats:
        i = int(round((b - t[0]) / dt))
        a, z = max(0, i - w), min(len(t), i + w + 1)
        raw.append((sub[a:z].max() if z > a else 0.0, click[a:z].max() if z > a else 0.0))
    raw = np.array(raw).reshape(-1, 2)
    if len(raw) == 0:
        return np.zeros(0), np.zeros(0)
    q = np.maximum(np.percentile(raw, 90, axis=0), ABS_RISE)
    n = np.minimum(raw / q, 1.5)
    return n[:, 0], n[:, 1]


def decide(ev, bpb=4):
    """(present bool per beat, half_time bool) from the evidence (see the module text)."""
    ev = np.asarray(ev, np.float64)
    n = len(ev)
    present = ev >= PRESENT
    half = False
    if n >= 8:
        a, b = ev[0::2].mean(), ev[1::2].mean()
        lo, hi = min(a, b), max(a, b)
        half = hi > 0 and lo / hi < HALF_TIME_RATIO
        if half:
            keep = 0 if a >= b else 1
            present = present & (np.arange(n) % 2 == keep)
    if not half:
        soft, run = ev >= FILL, 0
        runs = np.zeros(n, bool)
        for i in range(n + 1):
            if i < n and soft[i]:
                run += 1
                continue
            if run >= RUN:
                runs[i - run:i] = True
            run = 0
        present = present | runs
        for s in range(0, n, bpb):
            blk = slice(s, min(n, s + bpb))
            if present[blk].sum() == bpb - 1:
                fill = (ev[blk] >= FILL) & ~present[blk]
                present[blk] = present[blk] | fill
    return present, half


def steady_beats(present, half, run=STEADY_RUN):
    """Per beat: does it sit in a steady four-on-the-floor passage (at least `run` beats in a row with a kick)?"""
    present = np.asarray(present, bool)
    out, start = np.zeros(len(present), bool), None
    if half:
        return out
    for i in range(len(present) + 1):
        if i < len(present) and present[i]:
            start = i if start is None else start
        elif start is not None:
            out[start:i] = i - start >= run
            start = None
    return out


def refine(t, env, base, sr_unused, bpm, downbeat, end_s):
    """The kick dict for `lookahead.schedule` (t in seconds from the nominal downbeat): grid kicks from the fit, plus the base
    detector's off-grid kicks. `base` is that dict (t, strength, grid)."""
    per = 60.0 / bpm
    sub, click = transients(t, env)
    comb = sub / max(float(np.percentile(sub, 99)), 1e-6) + click / max(float(np.percentile(click, 99)), 1e-6)
    shift = fit_phase(t, comb, bpm, downbeat)
    n = int((end_s - downbeat) / per)
    beats = downbeat + shift + per * np.arange(max(n, 0))
    sub_n, click_n = beat_evidence(t, sub, click, beats)
    ev = np.minimum(sub_n, click_n)
    ev0 = ev.copy()                                              # the audio's own evidence, before the base detector's is merged
    bt = np.asarray(base["t"], np.float64)                      # a kick the base detector already found ON the grid stands
    bg = np.asarray(base["grid"], bool)
    bs = np.asarray(base["strength"], np.float64)
    keep = np.zeros(len(beats))
    for i, b in enumerate(beats - downbeat):
        near = bg & (np.abs(bt - b) <= BASE_TOL_S)
        if near.any():
            keep[i] = float(bs[near].max())
    ev = np.maximum(ev, np.where(keep > 0.0, np.maximum(PRESENT, keep), 0.0))
    present, half = decide(ev)
    share = float(present.mean()) if len(present) else 0.0
    ctx = np.array([np.median(ev0[max(0, i - CTX_BEATS):i + CTX_BEATS + 1]) for i in range(len(ev0))]) if len(ev0) else ev0
    f = np.clip(ctx / CTX_FULL, 0.0, 1.0)                        # is a kick drum playing around here at all? (a drumless intro: no)
    new = present & (keep <= 0.0) & (f < CTX_MIN)                # a kick this module would ADD where none plays around it: not added
    present = present & ~new
    k_t = shift + per * np.arange(len(present))[present]
    own = np.where(ev0 >= PRESENT, 0.35 + 0.65 * np.minimum(ev0, 1.2) / 1.2, 0.0)[present]   # strength from the audio's own evidence
    added = keep[present] <= 0.0
    k_s = np.where(added, np.maximum(own, 0.35) * f[present], np.maximum(own, keep[present]))   # an added kick is as strong as the
    k_s = np.clip(k_s, 0.0, 1.0)                                                                  # drum around it is clear
    out_t, out_s, out_g = list(k_t), list(k_s), [True] * len(k_t)
    out_f = list(steady_beats(present, half)[present])
    for tt, ss, gg in zip(base["t"], base["strength"], base["grid"]):   # the base detector's off-grid kicks stay, as they were
        if not gg:
            out_t.append(float(tt)), out_s.append(float(ss)), out_g.append(False), out_f.append(False)
    o = np.argsort(out_t)
    return dict(t=np.asarray(out_t)[o], strength=np.asarray(out_s, np.float64)[o], grid=np.asarray(out_g, bool)[o],
                steady=np.asarray(out_f, bool)[o],
                fit_shift_s=shift, share=share, half_time=half, evidence=ev)
