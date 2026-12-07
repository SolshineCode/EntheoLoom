"""Synthetic electronic-dance-music tracks with exact drum annotations (house / techno / trance proxy).

Everything here is synthesised from scratch (no samples, no recordings), so it is licence-clean. It is a
proxy, weaker evidence than annotated real music, built to reproduce the hard parts of club tracks:

  * 909-style kicks (pitch sweep, click, saturated) or 808-style kicks (long sine sub tail up to 1 s)
  * a clap (and sometimes a snare layer) on beats 2 and 4, landing ON a kick
  * open hats on the off-beats and quiet closed 16th hats
  * a rolling bass on the 16ths between kicks (or an off-beat bass), sidechained to the kick
  * detuned supersaw pads and a plucked lead, pumping with a sidechain
  * a breakdown with no drums at all (pads, lead, a formant "vocal"): nothing may fire there
  * a build-up with a snare roll (8ths, then 16ths, getting louder) over a noise riser
  * glue compression and a hard limiter to the loudness of current masters (about -7 dBFS RMS)
at 120 to 150 BPM, about 40 s per track. Annotation classes: kick, snare (claps, snares and roll hits), hat.

  plan(seed)   -> dict with bpm, onsets per class, quiet spans (breakdowns), sections
  render(seed) -> mono float32 at 48 kHz (deterministic for a seed)
"""
from __future__ import annotations

import numpy as np

SR = 48000
CLASSES = ("kick", "snare", "hat")


def _noise(rng, n):
    return rng.standard_normal(n)


def _band(x, lo, hi):
    sp = np.fft.rfft(x)
    f = np.fft.rfftfreq(x.size, 1.0 / SR)
    sp[(f < lo) | (f > hi)] = 0.0
    return np.fft.irfft(sp, x.size)


def _env(n, attack, decay):
    t = np.arange(n) / SR
    return np.minimum(t / max(attack, 1e-4), 1.0) * np.exp(-t / decay)


def _kit(rng):
    """One drum kit for a track: dict of one-shot arrays and their gains."""
    kit = {}
    n = int(1.2 * SR)
    t = np.arange(n) / SR
    if rng.random() < 0.6:                      # 909-style
        f1, f0 = rng.uniform(45, 58), rng.uniform(150, 320)
        f = f1 + (f0 - f1) * np.exp(-t / rng.uniform(0.015, 0.05))
        body = np.sin(2 * np.pi * np.cumsum(f) / SR) * _env(n, 0.0008, rng.uniform(0.15, 0.45))
        click = _band(_noise(rng, n), 1000, 8000) * _env(n, 0.0002, 0.004) * rng.uniform(0.05, 0.3)
        k = np.tanh(rng.uniform(1.0, 3.0) * (body + click))
    else:                                       # 808-style: long sub tail, little click
        f1 = rng.uniform(42, 60)
        f = f1 * (1 + 0.6 * np.exp(-t / 0.02))
        k = np.sin(2 * np.pi * np.cumsum(f) / SR) * _env(n, 0.001, rng.uniform(0.35, 0.9))
        k = np.tanh(rng.uniform(1.0, 2.0) * k)
    kit["kick"] = k / np.abs(k).max()
    m = int(0.5 * SR)
    burst = np.zeros(m)
    for j, dt in enumerate((0.0, 0.009, 0.019, 0.03)[: rng.integers(3, 5)]):
        i = int(dt * SR)
        burst[i:] += _env(m - i, 0.0005, 0.006) * (0.7 if j < 3 else 1.0)
    tail = _env(m, 0.001, rng.uniform(0.08, 0.2)) * 0.6
    clap = _band(_noise(rng, m), rng.uniform(600, 1200), rng.uniform(3000, 9000)) * np.maximum(burst, tail)
    if rng.random() < 0.4:                      # snare layer under the clap
        tt = np.arange(m) / SR
        clap += 0.5 * (np.sin(2 * np.pi * rng.uniform(170, 240) * tt) * _env(m, 0.001, 0.05)
                       + _band(_noise(rng, m), 2000, 12000) * _env(m, 0.0005, 0.08) * 0.5)
    kit["clap"] = clap / np.abs(clap).max()
    rl = int(0.3 * SR)
    roll = _band(_noise(rng, rl), 800, 10000) * _env(rl, 0.0005, rng.uniform(0.03, 0.07)) \
        + 0.4 * np.sin(2 * np.pi * 200 * np.arange(rl) / SR) * _env(rl, 0.0005, 0.04)
    kit["roll"] = roll / np.abs(roll).max()
    h = int(0.4 * SR)
    oh = _band(_noise(rng, h), rng.uniform(6000, 9000), 18000) * _env(h, 0.0005, rng.uniform(0.06, 0.2))
    kit["ohat"] = oh / np.abs(oh).max()
    ch = _band(_noise(rng, h), rng.uniform(7000, 10000), 18000) * _env(h, 0.0003, rng.uniform(0.01, 0.03))
    kit["chat"] = ch / np.abs(ch).max()
    kit["gain"] = {"kick": 1.0, "clap": rng.uniform(0.35, 0.7), "roll": rng.uniform(0.25, 0.5),
                   "ohat": rng.uniform(0.12, 0.3), "chat": rng.uniform(0.05, 0.12)}
    return kit


def plan(seed):
    rng = np.random.default_rng(10_000 + seed)
    bpm = float(rng.uniform(120, 150))
    beat = 60.0 / bpm
    bar = 4 * beat
    sections = [("intro", int(rng.choice([4, 6]))), ("breakdown", int(rng.choice([4, 6]))), ("build", 4),
                ("drop", int(rng.choice([6, 8])))]
    clap_in_intro = bool(rng.random() < 0.5)
    closed_hats = bool(rng.random() < 0.6)
    kick_in_build = bool(rng.random() < 0.5)
    ev = []                                     # (time, shot, velocity)
    on = {c: [] for c in CLASSES}
    quiet, spans = [], []
    t0 = 0.3
    for name, nbars in sections:
        start = t0
        for b in range(nbars):
            for q in range(4):
                tb = t0 + b * bar + q * beat
                if name in ("intro", "drop"):
                    ev.append((tb, "kick", 1.0))
                    on["kick"].append(tb)
                    ev.append((tb + beat / 2, "ohat", 1.0))
                    on["hat"].append(tb + beat / 2)
                    if q in (1, 3) and (name == "drop" or clap_in_intro):
                        ev.append((tb, "clap", 1.0))
                        on["snare"].append(tb)
                    if closed_hats and name == "drop":
                        for s in (1, 3):
                            ev.append((tb + s * beat / 4, "chat", 1.0))
                            on["hat"].append(tb + s * beat / 4)
                elif name == "build":
                    if kick_in_build and b < 2:
                        ev.append((tb, "kick", 0.9))
                        on["kick"].append(tb)
                    sub = 2 if b < 2 else 4
                    for s in range(sub):
                        tr = tb + s * beat / sub
                        vel = 0.4 + 0.6 * (b * 4 + q + s / sub) / 16.0
                        ev.append((tr, "roll", vel))
                        on["snare"].append(tr)
        end = t0 + nbars * bar
        spans.append((name, start, end))
        if name == "breakdown":
            quiet.append((start + 0.3, end - 0.1))     # the last kick's tail may still ring at the start
        t0 = end
    dur = t0 + 1.5
    return {"seed": seed, "bpm": bpm, "duration": dur, "events": ev, "sections": spans, "quiet": quiet,
            "onsets": {c: np.array(sorted(v)) for c, v in on.items()},
            "style": {"bass": rng.choice(["rolling", "offbeat"]), "lead": bool(rng.random() < 0.7),
                      "vocal": bool(rng.random() < 0.6), "pump": float(rng.uniform(0.5, 0.9))}}


def _supersaw(rng, freqs, n, voices=7, spread=0.25, top=9000.0):
    """Stationary detuned saw chord by spectral synthesis (one inverse FFT; no aliasing)."""
    spec = np.zeros(n // 2 + 1, dtype=complex)
    df = SR / n
    for f0 in freqs:
        for v in range(voices):
            fv = f0 * 2 ** (spread * (v - (voices - 1) / 2) / (voices - 1) / 12.0 * 2)
            k = np.arange(1, int(top / fv) + 1)
            bins = np.round(k * fv / df).astype(int)
            ok = bins < spec.size
            spec[bins[ok]] += (1.0 / k[ok]) * np.exp(1j * rng.uniform(0, 2 * np.pi, ok.sum()))
    y = np.fft.irfft(spec, n)
    return y / (np.sqrt(np.mean(y ** 2)) + 1e-12)


def _saw_note(f, n, rng):
    ph = (np.cumsum(np.full(n, f / SR)) + rng.random()) % 1.0
    return 2 * ph - 1


def _place(buf, i, y, g=1.0):
    if i < 0 or i >= buf.size:
        return
    m = min(y.size, buf.size - i)
    buf[i:i + m] += g * y[:m]


def render(seed):
    p = plan(seed)
    rng = np.random.default_rng(20_000 + seed)
    n = int(p["duration"] * SR)
    kit = _kit(rng)
    beat = 60.0 / p["bpm"]
    drums = np.zeros(n)
    for t, shot, vel in p["events"]:
        _place(drums, int(t * SR), kit[shot], kit["gain"][shot] * vel * rng.uniform(0.9, 1.0))
    kicks = [t for t, s, _ in p["events"] if s == "kick"]
    # sidechain gain from the kicks
    duck = np.ones(n)
    rel = rng.uniform(0.12, 0.25)
    for t in kicks:
        i = int(t * SR)
        m = min(int(beat * SR), n - i)
        if m > 0:
            g = 1 - p["style"]["pump"] * np.exp(-np.arange(m) / SR / rel) * np.minimum(np.arange(m) / (0.003 * SR), 1)
            duck[i:i + m] = np.minimum(duck[i:i + m], g)
    sec = {name: (a, b) for name, a, b in p["sections"]}
    root = rng.choice([41.2, 43.65, 46.25, 49.0, 51.9, 55.0])
    prog = [0, 8, 3, 10] if rng.random() < 0.5 else [0, 5, 7, 3]
    bar = 4 * beat
    # bass
    bass = np.zeros(n)
    for name in ("intro", "drop"):
        a, b = sec[name]
        nb = int(round((b - a) / beat))
        for q in range(nb):
            tb = a + q * beat
            ci = int((tb - 0.3) / bar) % 4
            f = root * 2 ** (prog[ci] / 12.0)
            steps = (1, 2, 3) if p["style"]["bass"] == "rolling" else (2,)
            for s in steps:
                ln = int(beat / 4 * SR * (0.9 if p["style"]["bass"] == "rolling" else 1.8))
                note = _saw_note(f * (2 if s == 2 and rng.random() < 0.3 else 1), ln, rng) * _env(ln, 0.002, 0.12)
                _place(bass, int((tb + s * beat / 4) * SR), note)
    a, b = sec["breakdown"]
    _place(bass, int(a * SR), _saw_note(root, int((b - a) * SR), rng) * 0.4)
    bass = _band(bass, 20, rng.uniform(250, 700))
    # pads: supersaw chord per bar over the whole track
    pad = np.zeros(n)
    t = 0.3
    while t < p["duration"]:
        ci = int((t - 0.3) / bar) % 4
        fr = [root * 4 * 2 ** ((prog[ci] + iv) / 12.0) for iv in (0, 3 if prog[ci] in (0, 5) else 4, 7, 12)]
        ln = int(bar * SR)
        seg = _supersaw(rng, fr, ln) * np.minimum(np.arange(ln) / (0.03 * SR), 1) * np.minimum((ln - np.arange(ln)) / (0.03 * SR), 1)
        _place(pad, int(t * SR), seg)
        t += bar
    # lead: plucked arpeggio in breakdown and drop
    lead = np.zeros(n)
    if p["style"]["lead"]:
        for name in ("breakdown", "drop"):
            a, b = sec[name]
            k = 0
            while a + k * beat / 2 < b:
                tl = a + k * beat / 2
                ci = int((tl - 0.3) / bar) % 4
                f = root * 16 * 2 ** ((prog[ci] + [0, 7, 12, 15, 19][k % 5]) / 12.0)
                ln = int(0.3 * SR)
                _place(lead, int(tl * SR), _saw_note(f, ln, rng) * _env(ln, 0.003, 0.15))
                k += 1
        lead = _band(lead, 200, rng.uniform(3000, 7000))
    # formant "vocal" in the breakdown
    voc = np.zeros(n)
    if p["style"]["vocal"]:
        a, b = sec["breakdown"]
        tt = np.arange(int((b - a) * SR)) / SR
        f0 = root * 8 * (1 + 0.01 * np.sin(2 * np.pi * 5.5 * tt))
        ph = np.cumsum(f0) / SR
        src = sum(np.sin(2 * np.pi * k * ph) / k for k in range(1, 30) if root * 8 * k < 8000)
        src = _band(src, 300, 3500)
        voc_env = np.minimum(tt / 0.2, 1) * np.minimum((tt[-1] - tt) / 0.3, 1)
        _place(voc, int(a * SR), src * voc_env)
    # riser in the build
    riser = np.zeros(n)
    a, b = sec["build"]
    ln = int((b - a) * SR)
    riser_seg = _band(_noise(rng, ln), 1500, 16000) * np.linspace(0, 1, ln) ** 2
    _place(riser, int(a * SR), riser_seg)

    def norm(y):
        return y / (np.sqrt(np.mean(y ** 2)) + 1e-12)

    lv = {"drums": 1.0, "bass": 10 ** (rng.uniform(-4, 1) / 20), "pad": 10 ** (rng.uniform(-10, -3) / 20),
          "lead": 10 ** (rng.uniform(-14, -6) / 20), "voc": 10 ** (rng.uniform(-14, -6) / 20),
          "riser": 10 ** (rng.uniform(-16, -8) / 20)}
    y = (lv["drums"] * norm(drums) + (lv["bass"] * norm(bass) + lv["pad"] * norm(pad) + lv["lead"] * norm(lead)) * duck
         + lv["voc"] * norm(voc) * duck + lv["riser"] * norm(riser))
    # glue compressor (5 ms RMS, 3:1 above the track RMS)
    blk = int(0.005 * SR)
    nb = n // blk
    env = np.sqrt(np.mean(y[:nb * blk].reshape(nb, blk) ** 2, axis=1) + 1e-12)
    ref = float(np.sqrt(np.mean(y ** 2)))
    over = np.maximum(20 * np.log10(env / ref), 0.0)
    g = np.repeat(10 ** (-over * (2 / 3) / 20), blk)
    g = np.concatenate([g, np.full(n - g.size, g[-1])])
    y = y * g
    # loud master: gain to -7 dBFS RMS (+/- 1.5 dB), brick-wall limiter with 2 ms look-ahead and 60 ms release
    y = y / (np.sqrt(np.mean(y ** 2)) + 1e-12) * 10 ** (rng.uniform(-8.5, -5.5) / 20)
    blk = int(0.002 * SR)
    nb = int(np.ceil(n / blk))
    a = np.abs(np.concatenate([y, np.zeros(nb * blk - n)])).reshape(nb, blk).max(axis=1)
    a = np.maximum(a, np.concatenate([a[1:], [0.0]]))           # look ahead one block
    ceil = 0.95
    need = np.minimum(1.0, ceil / np.maximum(a, 1e-9))
    gl = np.empty(nb)
    cur = 1.0
    rel = np.exp(-0.002 / 0.06)
    for i in range(nb):
        cur = min(need[i], 1.0 - (1.0 - cur) * rel)
        gl[i] = cur
    y = y * np.repeat(gl, blk)[:n]
    y = np.clip(y, -0.99, 0.99)
    return y.astype(np.float32)
