"""Whole-file onset schedule for the offline music-video render: kick, snare and hat hits with exact times.

An offline render can see the whole song, so it does not need Stage's live analyser (which is causal: it hears a hit one
analysis block late and, on compressed psytrance, misses about half the kicks and fires on pads in a drumless intro).
`schedule()` returns, per band, the hits' times in SECONDS FROM THE DOWNBEAT (so the engine's beat clock maps straight onto
them: tau = beat * 60 / bpm) and a strength 0..1.

What makes a hit (all of it is about being SELECTIVE: a few bold hits read as rhythm, a hit per note reads as nerves):

  novelty     the band's energy rising over the last 60 ms of itself, against the band's own recent level, so a loud hit
              in a quiet passage is as big as a loud hit in a loud one.
  breadth     a drum is broadband: for the snare the rise must show in several of the sub-bands between 180 Hz and 8 kHz at
              once; a pad or an arpeggio note rises in one or two and is dropped. (This keeps a drumless intro quiet.)
  weight      kicks and snares ON the beat grid keep their strength; off the grid they are weighted down (the grid is the
              song's pulse; a hit off it is a syncopation or bass movement). A snare on beats 2 and 4 is the backbeat and
              counts in full, on beats 1 and 3 it counts 0.7.
  refractory  at most one hit per band within a fraction of a beat (kick and snare 0.5 beat, hat 0.25 beat), the strongest wins,
              so rolling bass and 16th hats do not machine-gun.
  floor       a hit under the band's MIN_STRENGTH is not a hit.

Used by `stage.reactivity.Reactor.set_schedule`. Live Stage never calls this."""
import numpy as np

NFFT = 2048
HOP = 192
TIME_OFFSET = 0.375                      # of a window: where a rise is placed (calibrated on synthetic clicks, within ~5 ms)
KICK_BAND = (30.0, 100.0)
SUB_EDGES = (180.0, 350.0, 700.0, 1400.0, 2800.0, 5600.0, 8000.0)      # six sub-bands for the snare's breadth
HAT_BAND = (8000.0, 18000.0)
GRID_TOL_S = 0.045
KICK_GRID_CLEAR = 0.5                    # share of the detector's kicks on the grid from which they are trusted as they are
KICK_OFFGRID = 0.4
SNARE_OFFGRID = 0.35
SNARE_FRONTBEAT = 0.7                    # a snare on beats 1 and 3 against the backbeat on 2 and 4
MIN_STRENGTH = dict(kick=0.2, snare=0.35, hat=0.5)
REFRACTORY_BEATS = dict(kick=0.5, snare=0.5, hat=0.25)
LOCAL_S = 1.5
ABS_FLOOR = 3.0                          # a band's envelope must beat this times the file's peak sample (about -45 dBFS)
BREADTH_MIN = 0.5                        # share of the sub-bands that must rise together for a snare


def _envs(x, sr):
    """(times, {name: envelope}) of the kick band, the six snare sub-bands and the hat band."""
    x = np.asarray(x, np.float32)
    x = x.mean(axis=1) if x.ndim == 2 else x
    n = max(0, (len(x) - NFFT) // HOP + 1)
    if n < 8:
        return np.zeros(0), {}
    win = np.hanning(NFFT).astype(np.float32)
    f = np.fft.rfftfreq(NFFT, 1.0 / sr)
    bands = {"kick": KICK_BAND, "hat": HAT_BAND}
    for i in range(len(SUB_EDGES) - 1):
        bands[f"s{i}"] = (SUB_EDGES[i], SUB_EDGES[i + 1])
    sel = {k: (f >= lo) & (f < hi) for k, (lo, hi) in bands.items()}
    env = {k: np.empty(n, np.float32) for k in bands}
    for a in range(0, n, 1024):                                  # blocks of frames, bounded memory
        b = min(n, a + 1024)
        idx = np.arange(NFFT)[None, :] + HOP * np.arange(a, b)[:, None]
        p = np.abs(np.fft.rfft(x[idx] * win, axis=1)) ** 2
        for k, m in sel.items():
            env[k][a:b] = np.sqrt(p[:, m].sum(axis=1))
    t = (np.arange(n) * HOP + NFFT * TIME_OFFSET) / sr
    return t, env


def _novelty(env, dt):
    """Rise of the envelope over the mean of the previous 60 ms (a held tone does not rise again), and its local level."""
    w = max(2, int(0.06 / dt))
    base = np.convolve(env, np.ones(w) / w, mode="full")[:len(env)]
    base = np.concatenate(([env[0]], base[:-1]))
    nov = np.maximum(0.0, env - 1.15 * base)
    lw = max(8, int(LOCAL_S / dt))
    pad = np.pad(env, (lw, lw), mode="edge")
    level = np.empty(len(env))
    step = 16
    for i in range(0, len(env), step):
        level[i:i + step] = np.median(pad[i:i + 2 * lw + 1])
    return nov, level


def _pick(t, score, min_gap_s, min_score):
    cand = [i for i in range(1, len(score) - 1) if score[i] >= score[i - 1] and score[i] > score[i + 1] and score[i] >= min_score]
    cand.sort(key=lambda i: -score[i])
    taken = []
    for i in cand:
        if all(abs(t[i] - t[j]) >= min_gap_s for j in taken):
            taken.append(i)
    return sorted(taken)


def schedule(x, sr, bpm, downbeat, kick_grid="auto"):
    """{band: dict(t=seconds from the downbeat, strength=0..1 (already weighted), grid=bool)} for kick, snare, hat.
    `kick_grid`: "auto" (default, or True) refines the kick list with stage.kickgrid (kicks fitted to the beat grid, snapped, a
    masked kick in a steady bar filled) ONLY when the detector's own kicks are ambiguous, fewer than KICK_GRID_CLEAR of them
    on the grid (a rolling bass under four-on-the-floor); a track whose kicks the detector already finds on the beat is left
    exactly as it was. "on" always refines; "off" (or False) never does."""
    period = 60.0 / float(bpm)
    empty = dict(t=np.zeros(0), strength=np.zeros(0), grid=np.zeros(0, bool))
    t, env = _envs(x, sr)
    if len(t) == 0:
        return dict(kick=dict(empty), snare=dict(empty), hat=dict(empty))
    dt = float(t[1] - t[0])
    peak = float(np.abs(np.asarray(x)).max())
    floor_abs = ABS_FLOOR * peak
    nov, level = {}, {}
    for k, e in env.items():
        nov[k], level[k] = _novelty(e, dt)
    rel = {k: nov[k] / (level[k] + 1e-9) for k in env}                  # rise against the band's own level
    subs = [f"s{i}" for i in range(len(SUB_EDGES) - 1)]
    out = {}
    # kick: the low band
    kscore = np.where(env["kick"] > floor_abs, rel["kick"], 0.0)
    # snare: the 180 Hz - 4 kHz sub-bands summed; the BREADTH of the rise across all six must be enough
    sn_env = sum(env[s] for s in subs[:-1])
    sn_nov, sn_lvl = _novelty(sn_env, dt)
    sscore = np.where(sn_env > floor_abs, sn_nov / (sn_lvl + 1e-9), 0.0)
    rising = np.stack([(rel[s] > 0.35).astype(float) for s in subs])
    breadth = rising.mean(axis=0)
    breadth = np.maximum.reduce([np.roll(breadth, r) for r in (-1, 0, 1)])   # the sub-bands need not peak on the same window
    sscore = np.where(breadth >= BREADTH_MIN, sscore, 0.0)
    # hat: the top band, with the 5.6-8 kHz sub-band rising too
    top = np.maximum(rel[subs[-1]], np.roll(rel[subs[-1]], 1))
    hscore = np.where((env["hat"] > floor_abs) & (top > 0.3), rel["hat"], 0.0)
    for band, score, scale in (("kick", kscore, 0.9), ("snare", sscore, 0.9), ("hat", hscore, 1.2)):
        idx = _pick(t, score, REFRACTORY_BEATS[band] * period, 0.05)
        ts = t[idx]
        st = np.clip(score[idx] / scale, 0.0, 1.0)
        tau = ts - float(downbeat)
        beats = tau / period
        ph = np.abs((beats + 0.5) % 1.0 - 0.5) * period
        grid = ph <= GRID_TOL_S
        if band == "kick":
            st = np.where(grid, st, st * KICK_OFFGRID)
        elif band == "snare":
            beat_i = np.floor(beats + 0.5).astype(int)
            back = (beat_i % 2) == 1
            st = np.where(grid, st * np.where(back, 1.0, SNARE_FRONTBEAT), st * SNARE_OFFGRID)
        keep = st >= MIN_STRENGTH[band]
        out[band] = dict(t=tau[keep], strength=np.asarray(st[keep], np.float64), grid=grid[keep])
    mode = "auto" if kick_grid is True else "off" if kick_grid in (False, None) else str(kick_grid)
    kg = out["kick"]
    clear = len(kg["t"]) > 0 and float(np.mean(kg["grid"])) >= KICK_GRID_CLEAR
    if mode == "on" or (mode == "auto" and not clear):
        from . import kickgrid
        r = kickgrid.refine(t, env, out["kick"], sr, float(bpm), float(downbeat), len(np.asarray(x)) / float(sr))
        out["kick"] = dict(t=r["t"], strength=r["strength"], grid=r["grid"], steady=r["steady"])
    return out


def loudness(x, sr, downbeat, hop_s=0.5):
    """(times in seconds from the downbeat, level in dB against the file's 95th-percentile level) of the file's loudness, one
    value per `hop_s` (RMS of that stretch, centred on the time). The offline reactor uses it as an ABSOLUTE gate: Stage's live
    analyser auto-gains, so a drumless pad reads as loud as a drop; the file does not."""
    x = np.asarray(x, np.float32)
    x = x.mean(axis=1) if x.ndim == 2 else x
    h = max(1, int(hop_s * sr))
    n = len(x) // h
    if n < 2:
        return np.zeros(0), np.zeros(0)
    rms = np.sqrt((x[:n * h].reshape(n, h) ** 2).mean(axis=1))
    db = 20.0 * np.log10(rms + 1e-9)
    db = db - float(np.percentile(db, 95))
    t = (np.arange(n) + 0.5) * hop_s - float(downbeat)
    return t, db
