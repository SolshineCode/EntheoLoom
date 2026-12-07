"""Ground-truth evaluation of Stage's drum onset detection (kick / snare / hi-hat) and tempo estimate.

Not part of the normal test suite: it needs the datasets fetched by `python -m stage.tools.fetch_drum_datasets`
(see datasets/README.md). Audio is decoded with the system ffmpeg to 48 kHz mono float arrays in memory; nothing
derived from the audio except numbers is written.

  python -m stage.tools.drumeval eval [--impl PATH] [--ref-impl PATH] [--split dev|heldout|all] [--set mdb|idmt|...]
                                      [--json OUT] [--no-ref] [--limit N]
  python -m stage.tools.drumeval train [--write] [--only live|ref] [--hidden 24]   fit the onset models (dev split)
  python -m stage.tools.drumeval retune [--write]     re-pick the live thresholds by mean F over the test kinds

Test sets (each track is scored on its own):
  mdb_mix     MDB Drums full mixes (23 real multitrack recordings: rock, pop, jazz, funk, metal ...)
  idmt_synth  IDMT-SMT-Drums drum loops (real kits, sample kits, drum machines) mixed IN MEMORY under a synthesised
              backing (bass, supersaw pads, plucked lead, formant "vocal", distorted guitar or noise riser) with
              sidechain pumping, bus compression and a hard limiter, in the loudness range of current masters
  mdb_drums   MDB drum-only stems (an easy control)
  edm_synth   48 synthetic house / techno / trance tracks from stage.tools.edm_proxy (long 909 / 808 kicks, claps
              on kicks, rolling sidechained bass, supersaw pads, loud limiter, drum-free breakdowns where nothing
              may fire, snare-roll builds); every third seed is held out. Also reports onsets per minute fired
              inside the breakdowns.
Split: development = the MIREX 2017 training half of MDB and two thirds of the IDMT loops; held out = the MIREX
2017 test half of MDB and every third IDMT loop (by sorted name). The models are trained on development only.

Live scoring feeds each track to the real Analyzer in 512-sample blocks in real-time order, exactly as the
loopback capture does, and stamps each onset with the end of the block in which its counter rose. Matching is
one-to-one within +/- 50 ms. FP/min counts live onsets that match no annotation, per minute of audio. Latency is
live time minus annotated time for matched onsets (it includes the block quantisation of up to 10.7 ms).

Measured 2026-12-06 (F-measure kick / snare / hat; held-out splits; numbers in soundcheck/groundtruth/*.json):
                              original live     rework 1 live     rework 2 live     rework 2 reference
  MDB full mixes              0.41 0.42 0.44    0.57 0.53 0.64    0.65 0.55 0.66    0.73 0.54 0.70
  IDMT + backing              0.21 0.47 0.80    0.87 0.80 0.89    0.85 0.75 0.89    0.92 0.83 0.91
  EDM proxy (club tracks)     0.04 0.17 0.19    0.37 0.22 0.69    0.86 0.80 0.84    0.94 0.88 0.87
Rework 2 added the club proxy to training, widened the kick's evidence gate (a 909 kick's first 50 ms are its
pitch sweep and click, not sub), added the beat-phase prior and re-picked thresholds by mean F over the three
test kinds. Onsets fired per minute inside drum-free EDM breakdowns (held out): kick 8.1, snare 5.4, hat 3.6
(rework 1: 9.9, 40.5, 0.0; mostly abrupt pad chord changes on the bar line). Known weak spots: held-out MDB
hats (precision 0.54: rides and crashes, labelled cymbals in MDB, are called hats), kick false positives on
MDB (about 21 a minute, against 9 in rework 1: the price of the club-kick recall), snare recall in dense mixes
(about 0.5).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

from stage.tools.soundcheck import stack_frames as stack

SR = 48000
BLOCK = 512
CLASSES = ("kick", "snare", "hat")
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "datasets")
MDB_DEV = ("80sRock", "BebopJazz", "Britpop", "CoolJazz", "Disco", "FunkJazz", "FusionJazz", "Reggae", "Rock",
           "Rockabilly", "Shadows", "Zeppelin")          # MIREX 2017 training half ("Zepplin" in that file)
MDB_MAP = {"KD": "kick", "SD": "snare", "HH": "hat"}
IDMT_MAP = {"KD": "kick", "SD": "snare", "HH": "hat"}
WARMUP = 0.5        # seconds at the start of each track that are not scored (the adaptive statistics settle)
TOL = 0.05


# =====================================================================================================
# audio and annotations
# =====================================================================================================

def decode(path, sr=SR):
    """Decode any file ffmpeg reads to mono float32 at `sr` (in memory)."""
    ff = shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("ffmpeg not found on PATH")
    out = subprocess.run([ff, "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


class Track:
    def __init__(self, name, kind, split, path, onsets, tempo=None, backing_seed=None, edm_seed=None, quiet=()):
        self.name, self.kind, self.split, self.path = name, kind, split, path
        self.onsets = {c: np.sort(np.asarray(onsets.get(c, []), dtype=float)) for c in CLASSES}
        self.tempo = tempo
        self.backing_seed = backing_seed
        self.edm_seed = edm_seed
        self.quiet = list(quiet)          # spans with no drums at all (breakdowns): nothing may fire there

    def audio(self):
        if self.edm_seed is not None:
            from stage.tools import edm_proxy
            return edm_proxy.render(self.edm_seed)
        x = decode(self.path)
        if self.backing_seed is not None:
            x = mix_with_backing(x, self.onsets, self.backing_seed)
        return x


def _mdb_tracks(root):
    base = os.path.join(root, "mdb_drums")
    ann = os.path.join(base, "annotations", "class")
    out = []
    if not os.path.isdir(ann):
        return out
    for fn in sorted(os.listdir(ann)):
        m = re.match(r"MusicDelta_(.+)_class\.txt$", fn)
        if not m:
            continue
        name = m.group(1)
        on = {c: [] for c in CLASSES}
        with open(os.path.join(ann, fn), encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2 and parts[1] in MDB_MAP:
                    on[MDB_MAP[parts[1]]].append(float(parts[0]))
        tempo = None
        bf = os.path.join(base, "annotations", "beats", f"MusicDelta_{name}_MIX.beats")
        if os.path.exists(bf):
            bt = np.array([float(l.split()[0]) for l in open(bf, encoding="utf-8") if l.strip()])
            if bt.size >= 4:
                tempo = 60.0 / float(np.median(np.diff(bt)))
        split = "dev" if name in MDB_DEV else "heldout"
        mix = os.path.join(base, "audio", "full_mix", f"MusicDelta_{name}_MIX.wav")
        drum = os.path.join(base, "audio", "drum_only", f"MusicDelta_{name}_Drum.wav")
        out.append(Track(name, "mdb_mix", split, mix, on, tempo))
        out.append(Track(name, "mdb_drums", split, drum, on, tempo))
    return out


def _idmt_tracks(root):
    base = os.path.join(root, "idmt_smt_drums")
    ann = os.path.join(base, "annotation_xml")
    out = []
    if not os.path.isdir(ann):
        return out
    names = sorted(fn[:-4] for fn in os.listdir(ann) if fn.endswith("#MIX.xml"))
    for i, name in enumerate(names):
        on = {c: [] for c in CLASSES}
        tree = ET.parse(os.path.join(ann, name + ".xml"))
        for ev in tree.getroot().iter("event"):
            inst = (ev.findtext("instrument") or "").strip()
            if inst in IDMT_MAP:
                on[IDMT_MAP[inst]].append(float(ev.findtext("onsetSec")))
        path = os.path.join(base, "audio", name + ".wav")
        if not os.path.exists(path):
            continue
        split = "heldout" if i % 3 == 2 else "dev"
        seed = int(hashlib.sha1(name.encode()).hexdigest()[:8], 16)
        out.append(Track(name.replace("#MIX", ""), "idmt_synth", split, path, on, None, backing_seed=seed))
    return out


N_EDM = 48


def _edm_tracks():
    """Synthetic club tracks (stage.tools.edm_proxy); every third seed is held out."""
    from stage.tools import edm_proxy
    out = []
    for seed in range(N_EDM):
        p = edm_proxy.plan(seed)
        out.append(Track(f"edm{seed:02d}_{p['bpm']:.0f}bpm", "edm_synth", "heldout" if seed % 3 == 2 else "dev", None,
                         p["onsets"], tempo=p["bpm"], edm_seed=seed, quiet=p["quiet"]))
    return out


def load_tracks(root=ROOT, kinds=None, split="all"):
    tr = _mdb_tracks(root) + _idmt_tracks(root)
    if kinds is None or "edm_synth" in kinds:
        tr += _edm_tracks()
    if kinds:
        tr = [t for t in tr if t.kind in kinds]
    if split != "all":
        tr = [t for t in tr if t.split == split]
    return tr


# =====================================================================================================
# synthesised backing for drum-only loops (in memory only)
# =====================================================================================================

def _additive(f0, n, sr, harmonics, amp_fn, phase_rng, vib=0.0, vib_rate=5.0):
    t = np.arange(n) / sr
    y = np.zeros(n)
    ph_mod = vib * np.sin(2 * np.pi * vib_rate * t) / max(vib_rate, 1e-6) if vib else 0.0
    for k in range(1, harmonics + 1):
        f = f0 * k
        if f >= sr * 0.45:
            break
        a = amp_fn(k, f)
        if a < 1e-4:
            continue
        y += a * np.sin(2 * np.pi * f * t + k * 2 * np.pi * ph_mod + phase_rng.uniform(0, 2 * np.pi))
    return y


def _place(buf, i, y):
    if i >= buf.size:
        return
    m = min(y.size, buf.size - i)
    buf[i:i + m] += y[:m]


def _grid_from_onsets(onsets, dur):
    """A rough eighth-note grid from the drum onsets (the backing follows the drums)."""
    allt = np.sort(np.concatenate([onsets[c] for c in CLASSES])) if any(len(onsets[c]) for c in CLASSES) else np.zeros(0)
    if allt.size < 4:
        return np.arange(0.0, dur, 0.25), 0.25
    iv = np.diff(allt)
    iv = iv[(iv > 0.09) & (iv < 0.6)]
    step = float(np.median(iv)) if iv.size else 0.25
    while step < 0.18:
        step *= 2
    while step > 0.4:
        step /= 2
    return np.arange(allt[0] % step, dur, step), step


def mix_with_backing(drums, onsets, seed, sr=SR):
    """Drums + synthesised music, mastered loud. The backing is deterministic for a seed."""
    rng = np.random.default_rng(seed)
    n = drums.size
    dur = n / sr
    grid, step = _grid_from_onsets(onsets, dur)
    style = ("edm", "edm", "rock", "pop")[seed % 4]
    music = np.zeros(n)
    root = rng.choice([41.2, 43.65, 46.25, 49.0, 51.9, 55.0])
    prog = [0, 5, 3, 7, 0, 8, 5, 10]
    chord_len = step * 8
    # bass: on kicks and off-beats
    bass = np.zeros(n)
    for t in grid:
        near_kick = onsets["kick"].size and np.min(np.abs(onsets["kick"] - t)) < 0.03
        if not (near_kick or rng.random() < 0.45):
            continue
        ci = int(t / chord_len) % len(prog)
        f0 = root * 2 ** (prog[ci] / 12.0) * (2 if rng.random() < 0.2 else 1)
        ln = int(step * rng.uniform(0.6, 1.0) * sr)
        env = np.minimum(np.arange(ln) / (0.004 * sr), 1.0) * np.exp(-np.arange(ln) / sr / rng.uniform(0.15, 0.6))
        cut = rng.uniform(300, 1500)
        y = _additive(f0, ln, sr, 30, lambda k, f: (1.0 / k) * (1.0 if f < cut else (cut / f) ** 3), rng)
        _place(bass, int(t * sr), env * y)
    # pads: detuned saw chords, slow attack
    pad = np.zeros(n)
    t0 = 0.0
    while t0 < dur:
        ci = int(t0 / chord_len) % len(prog)
        ln = int(chord_len * sr)
        env = np.minimum(np.arange(ln) / (rng.uniform(0.05, 0.4) * sr), 1.0) * np.minimum((ln - np.arange(ln)) / (0.05 * sr), 1.0)
        y = np.zeros(ln)
        for iv in (12, 15 if rng.random() < 0.5 else 16, 19, 24):
            f = root * 2 ** ((prog[ci] + iv) / 12.0)
            for det in (-0.12, 0.0, 0.11):
                y += _additive(f * 2 ** (det / 12.0), ln, sr, 40, lambda k, ff: (1.0 / k) * (1.0 if ff < 5000 else 0.3), rng)
        _place(pad, int(t0 * sr), env * y / 6.0)
        t0 += chord_len
    # plucked lead / arpeggio on the grid (mid-band onsets that are not drums)
    lead = np.zeros(n)
    scale = [0, 3, 5, 7, 10, 12, 15]
    for t in grid:
        if rng.random() > 0.55:
            continue
        f = root * 8 * 2 ** (rng.choice(scale) / 12.0)
        ln = int(0.25 * sr)
        env = np.minimum(np.arange(ln) / (0.002 * sr), 1.0) * np.exp(-np.arange(ln) / sr / 0.09)
        _place(lead, int(t * sr), env * _additive(f, ln, sr, 12, lambda k, ff: 1.0 / k ** 1.3, rng))
    # formant "vocal": harmonic source with vibrato through vowel formants, in phrases
    voc = np.zeros(n)
    formants = [(730, 1090, 2440), (530, 1840, 2480), (270, 2290, 3010), (570, 840, 2410)]
    t0 = rng.uniform(0.0, 1.0)
    while t0 < dur:
        ln = int(rng.uniform(0.8, 2.5) * sr)
        f0 = root * 4 * 2 ** (rng.choice(scale) / 12.0)
        fm = formants[rng.integers(len(formants))]
        def amp(k, f, fm=fm):
            return sum(np.exp(-0.5 * ((f - c) / (60 + 0.08 * c)) ** 2) * g for c, g in zip(fm, (1.0, 0.6, 0.3))) + 0.02
        env = np.minimum(np.arange(ln) / (0.06 * sr), 1.0) * np.minimum((ln - np.arange(ln)) / (0.1 * sr), 1.0)
        y = _additive(f0, ln, sr, 40, amp, rng, vib=0.6, vib_rate=5.5)
        breath = rng.standard_normal(ln) * 0.03
        _place(voc, int(t0 * sr), env * (y + breath))
        t0 += ln / sr + rng.uniform(0.3, 1.5)
    # style extras
    extra = np.zeros(n)
    if style == "rock":
        t0 = 0.0
        while t0 < dur:                                       # distorted power chords, sustained
            ci = int(t0 / chord_len) % len(prog)
            ln = int(chord_len * sr)
            f = root * 2 * 2 ** (prog[ci] / 12.0)
            y = sum(_additive(f * r, ln, sr, 20, lambda k, ff: 1.0 / k, rng) for r in (1.0, 1.4983, 2.0))
            y = np.tanh(4.0 * y / (np.abs(y).max() + 1e-9))
            env = np.minimum(np.arange(ln) / (0.01 * sr), 1.0)
            _place(extra, int(t0 * sr), env * y)
            t0 += chord_len
        extra *= 0.5
    else:                                                     # noise riser over the last part
        a = int(n * rng.uniform(0.4, 0.7))
        ln = n - a
        noise = rng.standard_normal(ln)
        spec = np.fft.rfft(noise)
        fr = np.fft.rfftfreq(ln, 1 / sr)
        spec[fr < 2000] *= 0.1
        riser = np.fft.irfft(spec, ln) * np.linspace(0, 1, ln) ** 2
        _place(extra, a, riser * 0.3)
    # sidechain ducking from the kicks
    duck = np.ones(n)
    for t in onsets["kick"]:
        i = max(0, int(t * sr))
        m = min(int(0.3 * sr), n - i)
        if m > 0:
            duck[i:i + m] = np.minimum(duck[i:i + m], 1 - 0.7 * np.exp(-np.arange(m) / sr / 0.1))

    def norm(y):
        return y / (np.sqrt(np.mean(y ** 2)) + 1e-9)

    lv = {k: 10 ** (rng.uniform(lo, hi) / 20) for k, (lo, hi) in
          dict(bass=(-8, -2), pad=(-16, -8), lead=(-18, -10), voc=(-14, -6), extra=(-14, -6)).items()}
    music = (lv["bass"] * norm(bass) + lv["pad"] * norm(pad)) * duck + lv["lead"] * norm(lead) + \
        lv["voc"] * norm(voc) + lv["extra"] * norm(extra)
    d = norm(drums.astype(np.float64)) * 10 ** (rng.uniform(-3, 2) / 20)
    y = d + music
    # bus compressor (10 ms RMS envelope, 4:1 above -6 dB of the track RMS), then a hard-knee limiter
    blk = int(0.01 * sr)
    nb = n // blk
    env = np.sqrt(np.mean(y[:nb * blk].reshape(nb, blk) ** 2, axis=1) + 1e-12)
    ref = float(np.sqrt(np.mean(y ** 2)))
    over = np.maximum(20 * np.log10(env / ref) + 6.0, 0.0)
    g = 10 ** (-over * 0.75 / 20)
    g = np.repeat(g, blk)
    g = np.concatenate([g, np.full(n - g.size, g[-1] if g.size else 1.0)])
    y = y * g
    target_rms = 10 ** (rng.uniform(-11, -7) / 20)
    y = y / (np.sqrt(np.mean(y ** 2)) + 1e-12) * target_rms
    y = np.tanh(y / 0.9) * 0.9                              # brick-wall style saturation at about -1 dBFS
    return y.astype(np.float32)


# =====================================================================================================
# running a detector
# =====================================================================================================

def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_live(x, audio_mod, sr=SR, block=BLOCK, **kw):
    """Feed x to a fresh Analyzer in blocks of `block`; returns (onset times per class, per-feed cost in s, tempo log)."""
    an = audio_mod.Analyzer(sample_rate=sr, **kw)
    last = {c: 0 for c in CLASSES}
    out = {c: [] for c in CLASSES}
    cost = np.zeros((x.size + block - 1) // block)
    tempo_log = []
    for j, i in enumerate(range(0, x.size, block)):
        b = x[i:i + block]
        t0 = time.perf_counter()
        an.feed(b)
        cost[j] = time.perf_counter() - t0
        te = (i + b.size) / sr
        for c in CLASSES:
            k = an.onset_count(c)
            if k > last[c]:
                out[c].extend([te] * (k - last[c]))
                last[c] = k
        if j % 94 == 0:                                       # about twice a second
            f = an.features()
            if "tempo" in f:
                tempo_log.append((te, f["tempo"], f.get("tempo_confidence", 0.0)))
    return {c: np.array(v) for c, v in out.items()}, cost, tempo_log


def match(ref, est, tol=TOL):
    ref = np.sort(np.asarray(ref, float))
    est = np.sort(np.asarray(est, float))
    used = np.zeros(est.size, bool)
    pairs = []
    for i, r in enumerate(ref):
        j = int(np.searchsorted(est, r))
        best, bd = None, tol + 1e-12
        for c in (j - 2, j - 1, j, j + 1):
            if 0 <= c < est.size and not used[c] and abs(est[c] - r) < bd:
                best, bd = c, abs(est[c] - r)
        if best is not None:
            used[best] = True
            pairs.append((i, best))
    return pairs


def score_track(track, est, dur):
    out = {}
    for c in CLASSES:
        r = track.onsets[c]
        e = np.asarray(est.get(c, []), float)
        r = r[(r >= WARMUP) & (r <= dur)]
        e = e[(e >= WARMUP) & (e <= dur)]
        pairs = match(r, e)
        lat = [e[j] - r[i] for i, j in pairs]
        qn = sum(int(((e >= a) & (e <= b)).sum()) for a, b in track.quiet)
        out[c] = {"n_ref": int(r.size), "n_est": int(e.size), "tp": len(pairs), "lat": lat,
                  "minutes": max(dur - WARMUP, 1e-9) / 60.0,
                  "quiet_n": qn, "quiet_minutes": sum(b - a for a, b in track.quiet) / 60.0}
    return out


def aggregate(scores):
    """Micro-averaged P / R / F, FP per minute and latency over a list of per-track score dicts."""
    out = {}
    for c in CLASSES:
        tp = sum(s[c]["tp"] for s in scores)
        nr = sum(s[c]["n_ref"] for s in scores)
        ne = sum(s[c]["n_est"] for s in scores)
        mins = sum(s[c]["minutes"] for s in scores)
        lat = np.array([v for s in scores for v in s[c]["lat"]])
        p = tp / ne if ne else 0.0
        r = tp / nr if nr else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        out[c] = {"P": round(p, 3), "R": round(r, 3), "F": round(f, 3), "n_ref": nr, "n_est": ne,
                  "fp_per_min": round((ne - tp) / mins, 1) if mins else None,
                  "lat_med_ms": round(float(np.median(lat)) * 1000, 1) if lat.size else None,
                  "lat_p90_ms": round(float(np.percentile(lat, 90)) * 1000, 1) if lat.size else None}
        qm = sum(s[c].get("quiet_minutes", 0.0) for s in scores)
        if qm > 0:
            out[c]["breakdown_fp_per_min"] = round(sum(s[c].get("quiet_n", 0) for s in scores) / qm, 2)
    out["mean_F"] = round(float(np.mean([out[c]["F"] for c in CLASSES if out[c]["n_ref"]] or [0.0])), 3)
    return out


def tempo_verdict(est, truth):
    """'ok' within 2 %, 'octave' within 2 % of half / double (or 2/3, 3/2), else 'wrong'."""
    if not est or not truth:
        return "none"
    if abs(est - truth) / truth <= 0.02:
        return "ok"
    for r in (2.0, 0.5, 1.5, 2 / 3.0, 3.0, 1 / 3.0):
        if abs(est - truth * r) / (truth * r) <= 0.02:
            return "octave"
    return "wrong"


# =====================================================================================================
# command: eval
# =====================================================================================================

def format_table(title, agg):
    lines = [title, f"  {'class':<6}{'P':>7}{'R':>7}{'F':>7}{'FP/min':>9}{'lat med':>9}{'lat p90':>9}{'n_ref':>7}{'n_est':>7}"]
    for c in CLASSES:
        a = agg[c]
        lm = "-" if a["lat_med_ms"] is None else f"{a['lat_med_ms']:.0f}ms"
        lp = "-" if a["lat_p90_ms"] is None else f"{a['lat_p90_ms']:.0f}ms"
        lines.append(f"  {c:<6}{a['P']:>7.2f}{a['R']:>7.2f}{a['F']:>7.2f}{a['fp_per_min']:>9.1f}{lm:>9}{lp:>9}"
                     f"{a['n_ref']:>7}{a['n_est']:>7}")
    if "breakdown_fp_per_min" in agg["kick"]:
        lines.append("  onsets per minute in drum-free breakdowns: " +
                     ", ".join(f"{c} {agg[c]['breakdown_fp_per_min']:.2f}" for c in CLASSES))
    lines.append(f"  mean F {agg['mean_F']:.3f}")
    return "\n".join(lines)


def _eval_one(args):
    """One track: live detector (and reference) scores. Runs in a worker process."""
    t, impl, ref_impl, no_ref = args
    audio_mod = load_module(impl, "audio_under_test") if impl else __import__("stage.audio", fromlist=["x"])
    ref_mod = None
    if not no_ref:
        ref_mod = load_module(ref_impl, "ref_under_test") if ref_impl else __import__("stage.tools.soundcheck", fromlist=["x"])
    x = t.audio()
    dur = x.size / SR
    est, cost, tlog = run_live(x, audio_mod)
    row = {"name": t.name, "kind": t.kind, "split": t.split, "dur": round(dur, 2), "tempo_true": t.tempo,
           "live": score_track(t, est, dur)}
    if tlog:
        final = [v for v in tlog if v[0] >= min(dur, 10.0)]
        row["tempo_live"] = [(round(a_, 2), round(b_, 2), round(c_, 3)) for a_, b_, c_ in tlog]
        row["tempo_live_final"] = round(tlog[-1][1], 2)
        row["tempo_live_conf"] = round(tlog[-1][2], 3)
        row["tempo_live_verdicts"] = [tempo_verdict(v[1], t.tempo) for v in final]
    if ref_mod is not None:
        r = ref_mod.analyze_reference(x, SR)
        row["ref"] = score_track(t, {c: r.onsets[c] for c in CLASSES}, dur)
        row["tempo_ref"] = None if r.tempo_bpm is None else round(float(r.tempo_bpm), 2)
    return row, cost


def cmd_eval(a):
    from concurrent.futures import ProcessPoolExecutor
    kinds = a.set.split(",") if a.set else ["mdb_mix", "idmt_synth", "edm_synth"]
    tracks = load_tracks(a.root, kinds, a.split)
    if a.limit:
        tracks = tracks[:a.limit]
    if not tracks:
        print("no tracks found: fetch the datasets first (python -m stage.tools.fetch_drum_datasets)")
        return 2
    rows = []
    costs = []
    jobs = [(t, a.impl, a.ref_impl, a.no_ref) for t in tracks]
    if a.workers > 1:
        ex = ProcessPoolExecutor(max_workers=a.workers)
        results = ex.map(_eval_one, jobs)
    else:
        ex, results = None, map(_eval_one, jobs)
    for t, (row, cost) in zip(tracks, results):
        costs.append(cost)
        rows.append(row)
        lv = aggregate([row["live"]])
        msg = f"{t.kind:<10} {t.split:<7} {t.name:<22} live F k/s/h {lv['kick']['F']:.2f} {lv['snare']['F']:.2f} {lv['hat']['F']:.2f}"
        if "ref" in row:
            rf = aggregate([row["ref"]])
            msg += f" | ref {rf['kick']['F']:.2f} {rf['snare']['F']:.2f} {rf['hat']['F']:.2f}"
        if t.tempo:
            msg += f" | tempo true {t.tempo:.1f} live {row.get('tempo_live_final')} ref {row.get('tempo_ref')}"
        print(msg, flush=True)
    if ex is not None:
        ex.shutdown()
    summary = {}
    for kind in kinds:
        for split in ("dev", "heldout"):
            sel = [r for r in rows if r["kind"] == kind and r["split"] == split]
            if not sel:
                continue
            key = f"{kind}/{split}"
            summary[key] = {"tracks": len(sel), "live": aggregate([r["live"] for r in sel])}
            print(format_table(f"\nLIVE {key} ({len(sel)} tracks)", summary[key]["live"]))
            if not a.no_ref:
                summary[key]["ref"] = aggregate([r["ref"] for r in sel])
                print(format_table(f"REFERENCE {key} ({len(sel)} tracks)", summary[key]["ref"]))
            tt = [r for r in sel if r["tempo_true"]]
            if tt and "tempo_live_final" in tt[0]:
                v = [tempo_verdict(r["tempo_live_final"], r["tempo_true"]) for r in tt]
                vr = [tempo_verdict(r.get("tempo_ref"), r["tempo_true"]) for r in tt]
                summary[key]["tempo_live"] = {k: v.count(k) for k in ("ok", "octave", "wrong", "none")}
                summary[key]["tempo_ref"] = {k: vr.count(k) for k in ("ok", "octave", "wrong", "none")}
                allv = [x_ for r in tt for x_ in r.get("tempo_live_verdicts", [])]
                summary[key]["tempo_live_over_time"] = {k: round(allv.count(k) / max(1, len(allv)), 3)
                                                        for k in ("ok", "octave", "wrong", "none")}
                print(f"  tempo (final estimate, {len(tt)} tracks): live {summary[key]['tempo_live']}  "
                      f"reference {summary[key]['tempo_ref']}  live over time (after 10 s) "
                      f"{summary[key]['tempo_live_over_time']}")
    c = np.concatenate(costs) * 1000
    summary["cost_ms"] = {"mean": round(float(c.mean()), 4), "p99": round(float(np.percentile(c, 99)), 3),
                          "max": round(float(c.max()), 3), "feeds": int(c.size)}
    if a.workers > 1:
        print("(tracks ran in parallel processes: the cost below is pessimistic; measure it with --workers 1)")
    print(f"\ncost per feed of {BLOCK} samples: mean {c.mean():.3f} ms, p99 {np.percentile(c, 99):.3f} ms, "
          f"max {c.max():.2f} ms over {c.size} feeds")
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        for r in rows:
            for side in ("live", "ref"):
                if side in r:
                    for cc in CLASSES:
                        r[side][cc]["lat"] = [round(v, 4) for v in r[side][cc]["lat"]]
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump({"impl": a.impl or "stage.audio", "ref_impl": a.ref_impl or "stage.tools.soundcheck",
                       "summary": summary, "tracks": rows}, fh, indent=1)
    return 0


# =====================================================================================================
# command: train (the onset models in stage.audio and stage.tools.soundcheck)
# =====================================================================================================

def features_for(x, audio_mod, sr=SR):
    """Run the live onset front end over x exactly as the Analyzer does; returns (features, frame end times, rms)."""
    fe = audio_mod.OnsetFeatures(sr)
    n, hop = fe.n, fe.hop
    ring = np.zeros(n)
    feats, times, rms = [], [], []
    for i in range(hop, x.size + 1, hop):
        ring[:-hop] = ring[hop:]
        ring[-hop:] = x[i - hop:i]
        f, r = fe.step(ring)
        feats.append(f)
        rms.append(r)
        times.append(i / sr)
    return np.array(feats, np.float32), np.array(times), np.array(rms)


def labels_for(times, onsets, lo, hi):
    """1 where an onset lies in [t - hi, t - lo] for frame end time t, -1 (ignored) just around that, else 0."""
    y = np.zeros(times.size, np.int8)
    for o in onsets:
        a = np.searchsorted(times, o + lo)
        b = np.searchsorted(times, o + hi, side="right")
        ia, ib = np.searchsorted(times, o - 0.015), np.searchsorted(times, o + hi + 0.04, side="right")
        seg = y[ia:ib]
        seg[seg == 0] = -1
        y[a:b] = 1
    return y


def fit_mlp(X, Y, M, hidden=16, epochs=30, lr=3e-3, l2=1e-4, seed=0, pos_weight=4.0, batch=4096):
    """Tiny MLP (one hidden ReLU layer, sigmoid outputs) with Adam. Y in {0,1}, M masks ignored entries."""
    rng = np.random.default_rng(seed)
    d, k = X.shape[1], Y.shape[1]
    W1 = rng.standard_normal((d, hidden)) * np.sqrt(2.0 / d)
    b1 = np.zeros(hidden)
    W2 = rng.standard_normal((hidden, k)) * np.sqrt(1.0 / hidden)
    b2 = np.full(k, -3.0)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    step = 0
    for ep in range(epochs):
        order = rng.permutation(X.shape[0])
        tot = 0.0
        for s in range(0, X.shape[0], batch):
            idx = order[s:s + batch]
            x, y, mk = X[idx], Y[idx], M[idx]
            h = np.maximum(x @ W1 + b1, 0.0)
            z = h @ W2 + b2
            p = 1.0 / (1.0 + np.exp(-z))
            w = mk * np.where(y > 0, pos_weight, 1.0)
            tot += float(-(w * (y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))).sum())
            gz = w * (p - y) / max(1.0, float(mk.sum()))
            gW2 = h.T @ gz + l2 * W2
            gb2 = gz.sum(0)
            gh = (gz @ W2.T) * (h > 0)
            gW1 = x.T @ gh + l2 * W1
            gb1 = gh.sum(0)
            step += 1
            for i_, (p_, g_) in enumerate(zip(params, (gW1, gb1, gW2, gb2))):
                m[i_] = 0.9 * m[i_] + 0.1 * g_
                v[i_] = 0.999 * v[i_] + 0.001 * g_ * g_
                p_ -= lr * (m[i_] / (1 - 0.9 ** step)) / (np.sqrt(v[i_] / (1 - 0.999 ** step)) + 1e-8)
        if ep % 5 == 4 or ep == epochs - 1:
            print(f"  epoch {ep + 1}: loss {tot / X.shape[0]:.4f}", flush=True)
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2}


def _b64(a):
    import base64
    t = base64.b64encode(np.asarray(a, dtype="<f2").tobytes()).decode()
    return [t[k:k + 100] for k in range(0, len(t), 100)]


def model_source(name, context, mu, sd, net, extra):
    """Python source of a model dict: weights as base64 float16, standardisation as plain lists."""
    lines = [f"{name} = {{", f"    'context': {tuple(context)!r},",
             f"    'hidden': {net['W1'].shape[1]}, 'outputs': {net['W2'].shape[1]},"]
    for k, v in extra.items():
        lines.append(f"    {k!r}: {v!r},")
    lines.append("    'mu': [" + ", ".join(f"{v:.5g}" for v in mu) + "],")
    lines.append("    'sd': [" + ", ".join(f"{v:.5g}" for v in sd) + "],")
    for k in ("W1", "b1", "W2", "b2"):
        parts = _b64(net[k])
        lines.append(f"    {k!r}: (" + "\n        ".join(f'"{q}"' for q in parts) + "),")
    lines.append("}")
    return "\n".join(lines)


def replace_block(path, marker, src):
    text = open(path, encoding="utf-8").read()
    a = f"# ---- BEGIN {marker} (generated by python -m stage.tools.drumeval train; do not edit by hand)\n"
    b = f"# ---- END {marker}\n"
    i, j = text.find(a), text.find(b)
    if i < 0 or j < 0:
        raise RuntimeError(f"markers for {marker} not found in {path}")
    text = text[:i + len(a)] + src + "\n" + text[j:]
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _hp(rng_or_x, f, n=None):
    x = rng_or_x.standard_normal(n) if n is not None else rng_or_x
    sp = np.fft.rfft(x)
    sp[np.fft.rfftfreq(x.size, 1 / SR) < f] = 0
    return np.fft.irfft(sp, x.size)


def _synth_shots(rng):
    """One random drum kit: kick (with or without click and pitch sweep), snare, hat (noise, 808-style metal or a
    plain high burst)."""
    tt = np.arange(int(0.5 * SR)) / SR
    f_end = rng.uniform(40, 70)
    f_start = rng.uniform(90, 200) if rng.random() < 0.7 else f_end
    kick = np.sin(2 * np.pi * np.cumsum(f_end + (f_start - f_end) * np.exp(-tt / rng.uniform(0.01, 0.05))) / SR)         * np.exp(-tt / rng.uniform(0.03, 0.3)) * np.minimum(tt / rng.uniform(0.0005, 0.005), 1)
    kick += rng.standard_normal(tt.size) * np.exp(-tt / 0.003) * rng.uniform(0.0, 0.2) * (rng.random() < 0.7)
    snare = _hp(rng, rng.uniform(300, 1500), tt.size) * np.exp(-tt / rng.uniform(0.04, 0.15)) * 0.3         + np.sin(2 * np.pi * rng.uniform(160, 260) * tt) * np.exp(-tt / 0.06) * rng.uniform(0.1, 0.5)
    kind = rng.integers(3)
    hd = rng.uniform(0.01, 0.08)
    if kind == 0:
        hat = _hp(rng, rng.uniform(5000, 9000), tt.size)
    elif kind == 1:                                             # 808-style: six inharmonic square waves
        fr = np.array([205.3, 304.4, 369.6, 522.7, 540.0, 800.0]) * rng.uniform(0.9, 1.1)
        hat = _hp(sum(np.sign(np.sin(2 * np.pi * f * tt)) for f in fr), 7000)
    else:                                                       # a plain high burst
        hat = np.sin(2 * np.pi * rng.uniform(6000, 11000) * tt)
    hat = hat / (np.abs(hat).max() + 1e-9) * np.exp(-tt / hd) * np.minimum(tt / 0.001, 1) * 0.4
    return {"kick": kick, "snare": snare, "hat": hat}


def _steady_background(rng, n, kind=None):
    """Sound with no drum onsets: noise, tones, tremolo, vibrato, pads, distorted chords, risers."""
    t = np.arange(n) / SR
    kind = kind if kind is not None else int(rng.integers(8))
    if kind == 0:
        y = rng.standard_normal(n)
    elif kind == 1:
        sp = np.fft.rfft(rng.standard_normal(n))
        f = np.fft.rfftfreq(n, 1 / SR)
        f[0] = f[1]
        y = np.fft.irfft(sp / np.sqrt(f), n)
    elif kind == 2:
        y = np.sin(2 * np.pi * rng.uniform(40, 10000) * t)
    elif kind == 3:
        y = (1 + rng.uniform(0.3, 0.9) * np.sin(2 * np.pi * rng.uniform(0.5, 6) * t)) * np.sin(2 * np.pi * rng.uniform(40, 3000) * t)
    elif kind == 4:
        y = np.sin(2 * np.pi * rng.uniform(150, 2000) * t + rng.uniform(1, 6) * np.sin(2 * np.pi * rng.uniform(3, 7) * t))
    elif kind == 5:
        root = rng.uniform(100, 300)
        y = sum(_additive(root * r * 2 ** (d / 12), n, SR, 25, lambda k, ff: 1.0 / k, rng)
                for r in (1, 1.26, 1.5, 2) for d in (-0.1, 0, 0.1))
    elif kind == 6:
        root = rng.uniform(70, 160)
        y = sum(np.sin(2 * np.pi * root * r * t) for r in (1, 1.5, 2))
        y = np.tanh(rng.uniform(2, 8) * y)
    else:
        y = _hp(rng, 1500, n) * np.linspace(0, 1, n) ** 2
    y = y / (np.sqrt(np.mean(y ** 2)) + 1e-12)
    return y * np.minimum(t / rng.uniform(0.005, 0.5), 1.0)


N_SYNTH_POS, N_SYNTH_NEG = 60, 48


def synth_training_tracks(n_tracks=N_SYNTH_POS, n_negative=N_SYNTH_NEG, seed=1234, only=None):
    """Synthetic material for training only: drum-machine patterns with varied kits (some over a steady background),
    and tracks with no drum onsets at all (noise, tones, pads, distorted chords) that must not fire anything.
    Each track has its own random stream; `only` = index builds just that one (others are None)."""
    out = []
    pats = [{"kick": [0, 4, 8, 12], "snare": [4, 12], "hat": [2, 6, 10, 14]},
            {"kick": [0, 6, 10], "snare": [4, 12], "hat": list(range(0, 16, 2))},
            {"kick": [0, 3, 8, 11], "snare": [4, 12], "hat": list(range(16))},
            {"kick": [0, 10], "snare": [8], "hat": [0, 2, 4, 6, 10, 12, 14]},
            {"kick": [0, 4, 8, 12], "snare": [], "hat": []},
            {"kick": [], "snare": [], "hat": [0, 4, 8, 12]},
            {"kick": [0, 4, 8, 12], "snare": [4, 12], "hat": list(range(0, 16, 2))},
            {"kick": [0, 8], "snare": [], "hat": []},
            {"kick": [], "snare": [4, 12], "hat": []},
            {"kick": [0, 6, 10], "snare": [4, 12], "hat": [0, 2, 6, 8, 10, 14]}]
    for k in range(n_tracks):
        if only is not None and only != k:
            out.append(None)
            continue
        rng = np.random.default_rng(seed * 1000 + k)
        bpm = rng.uniform(85, 175)
        dur = 16.0
        n = int(dur * SR)
        x = np.zeros(n)
        on = {c: [] for c in CLASSES}
        st = 60.0 / bpm / 4
        pat = pats[k % len(pats)]
        shots = _synth_shots(rng)
        bar = st * 16
        b = 0
        while 0.3 + b * bar < dur - 0.5:
            for c in CLASSES:
                for s_ in pat[c]:
                    t = 0.3 + b * bar + s_ * st
                    if t < dur - 0.5:
                        _place(x, int(t * SR), shots[c] * rng.uniform(0.6, 1.0))
                        on[c].append(t)
            b += 1
        x = x / np.abs(x).max() * 0.8
        if k % 3 == 2:
            bg = _steady_background(rng, n)
            x = x + bg * np.sqrt(np.mean(x ** 2)) * 10 ** (rng.uniform(-20, -6) / 20)
            x = x / max(1.0, np.abs(x).max())
        out.append((f"synth2_{k}", x.astype(np.float32), {c: np.array(v) for c, v in on.items()}))
    for k in range(n_negative):
        if only is not None and only != n_tracks + k:
            out.append(None)
            continue
        rng = np.random.default_rng(seed * 1000 + 500 + k)
        n = int(8.0 * SR)
        y = _steady_background(rng, n, kind=k % 8) * 10 ** (rng.uniform(-40, -10) / 20)
        if k % 5 == 4:
            y[: int(1.5 * SR)] = 0.0                                 # silence, then the sound starts
        out.append((f"synthneg_{k}", np.clip(y, -1, 1).astype(np.float32), {c: np.zeros(0) for c in CLASSES}))
    return out


def _fe_hash(audio_mod):
    import inspect
    src = inspect.getsource(audio_mod.OnsetFeatures) + repr(audio_mod.ON_EDGES) + repr(audio_mod.ON_GAMMA)
    return hashlib.sha1(src.encode()).hexdigest()[:10]


def _job_audio(mode, path, onsets, seed, synth_index):
    if mode == "plain":
        return decode(path)
    if mode == "backing":
        return mix_with_backing(decode(path), onsets, seed)
    if mode == "edm":
        from stage.tools import edm_proxy
        return edm_proxy.render(seed)
    return synth_training_tracks(only=synth_index)[synth_index][1]


def _job_worker(args):
    fn, mode, path, onsets, seed, synth_index = args
    import stage.audio as audio_mod
    F, times, rms = features_for(_job_audio(mode, path, onsets, seed, synth_index), audio_mod)
    np.savez(fn, F=F, times=times, rms=rms)
    return fn, F.shape[0]


def gather(tracks, audio_mod, root=ROOT, extra_backings=1, workers=None):
    """Features and onset annotations of every given track (plus extra backing seeds and dry loops for IDMT, and
    synthetic drum-machine patterns). Features are cached in datasets/cache/ keyed by the front-end source and
    computed in parallel processes."""
    from concurrent.futures import ProcessPoolExecutor
    cache = os.path.join(root, "cache", "feat_" + _fe_hash(audio_mod))
    os.makedirs(cache, exist_ok=True)
    jobs = []      # (name, kind, split, mode, path, onsets, seed, synth_index)
    for t in tracks:
        if t.kind == "idmt_synth":
            jobs.append((t.kind + ":" + t.name, t.kind, t.split, "backing", t.path, t.onsets, t.backing_seed, 0))
            for j in range(extra_backings):
                jobs.append((t.kind + ":" + t.name + f":b{j}", "idmt_synth_extra", t.split, "backing", t.path,
                             t.onsets, t.backing_seed + 7919 * (j + 1), 0))
            jobs.append(("idmt_dry:" + t.name, "idmt_dry", t.split, "plain", t.path, t.onsets, 0, 0))
        elif t.kind == "edm_synth":
            jobs.append((t.kind + ":" + t.name, t.kind, t.split, "edm", None, t.onsets, t.edm_seed, 0))
        else:
            jobs.append((t.kind + ":" + t.name, t.kind, t.split, "plain", t.path, t.onsets, 0, 0))
    if tracks:
        for k in range(N_SYNTH_POS + N_SYNTH_NEG):
            name, _, on = synth_training_tracks(only=k)[k]
            jobs.append((name, "synth", "dev", "synth", None, on, 0, k))
    fns = [os.path.join(cache, re.sub(r"[^A-Za-z0-9_.-]+", "_", j[0]) + ".npz") for j in jobs]
    todo = [(fn, j[3], j[4], j[5], j[6], j[7]) for fn, j in zip(fns, jobs) if not os.path.exists(fn)]
    if todo:
        print(f"  computing features for {len(todo)} items", flush=True)
        with ProcessPoolExecutor(max_workers=workers or max(1, (os.cpu_count() or 2) - 2)) as ex:
            for fn, nfr in ex.map(_job_worker, todo):
                print(f"  features {os.path.basename(fn)}: {nfr} frames", flush=True)
    data = []
    for fn, j in zip(fns, jobs):
        z = np.load(fn)
        data.append({"name": j[0], "kind": j[1], "split": j[2], "F": z["F"], "times": z["times"], "rms": z["rms"],
                     "on": j[5]})
    return data


def build_xy(data, context, lo, hi, neg_keep=0.35, seed=0):
    rng = np.random.default_rng(seed)
    Xs, Ys, Ms = [], [], []
    for d in data:
        times, on = d["times"], d["on"]
        X = stack(d["F"], context)
        Y = np.stack([labels_for(times, on[c], lo, hi) for c in CLASSES], axis=1)
        M = (Y >= 0).astype(np.float32)
        Yb = (Y > 0).astype(np.float32)
        anyp = (Y != 0).any(axis=1)
        keep = anyp | (rng.random(times.size) < (1.0 if d["kind"] == "synth" else neg_keep))
        Xs.append(X[keep])
        Ys.append(Yb[keep])
        Ms.append(M[keep])
    return np.concatenate(Xs), np.concatenate(Ys), np.concatenate(Ms)


def predict(net, mu, sd, X):
    h = np.maximum(((X - mu) / sd) @ net["W1"] + net["b1"], 0.0)
    return 1.0 / (1.0 + np.exp(-np.clip(h @ net["W2"] + net["b2"], -30, 30)))


def quantise(net):
    """Round the weights through float16, as they are stored."""
    return {k: np.asarray(v, dtype="<f2").astype(np.float64) for k, v in net.items()}


def simulate_live(p, times, rms, thr, min_gap=0.06, noise_floor=0.002, block_dt=BLOCK / SR):
    """The Analyzer's decision rule on one class's probabilities; returns onset times stamped at block ends."""
    out = []
    armed, last = True, -1e9
    pl, rl, tl = p.tolist(), rms.tolist(), times.tolist()
    lo = 0.6 * thr
    for k in range(len(pl)):
        v = pl[k] if rl[k] >= noise_floor else 0.0
        if v < lo:
            armed = True
        if armed and v >= thr and tl[k] - last >= min_gap - 1e-9:
            armed = False
            last = tl[k]
            out.append(math.ceil(tl[k] / block_dt - 1e-6) * block_dt)
    return np.array(out)


def f_of(pairs_n, n_ref, n_est):
    p = pairs_n / n_est if n_est else 0.0
    r = pairs_n / n_ref if n_ref else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def choose(data, P, ci, est_fn, grid):
    """Best value of `grid` for class ci by micro F over the given items (each has its probabilities in P)."""
    best = (-1.0, None)
    for g in grid:
        tp = nr = ne = 0
        for d, pp in zip(data, P):
            est = est_fn(d, pp[:, ci], g)
            r = d["on"][CLASSES[ci]]
            dur = d["times"][-1]
            r = r[(r >= WARMUP) & (r <= dur)]
            est = est[(est >= WARMUP) & (est <= dur)]
            tp += len(match(r, est))
            nr += r.size
            ne += est.size
        f = f_of(tp, nr, ne)
        if f > best[0]:
            best = (f, g)
    return best


def choose_macro(data, P, ci, est_fn, grid, kinds):
    """Like choose(), but maximises the mean F over the test kinds, so the set with the most onsets (the club
    proxy) does not decide the threshold alone. Returns (mean F, value, F per kind)."""
    best = (-1.0, None, None)
    for g in grid:
        fs = {}
        for kind in kinds:
            tp = nr = ne = 0
            for d, pp in zip(data, P):
                if d["kind"] != kind:
                    continue
                est = est_fn(d, pp[:, ci], g)
                r = d["on"][CLASSES[ci]]
                dur = d["times"][-1]
                r = r[(r >= WARMUP) & (r <= dur)]
                est = est[(est >= WARMUP) & (est <= dur)]
                tp += len(match(r, est))
                nr += r.size
                ne += est.size
            if nr:
                fs[kind] = round(f_of(tp, nr, ne), 3)
        m = float(np.mean(list(fs.values()))) if fs else 0.0
        if m > best[0]:
            best = (m, g, fs)
    return best


def cmd_retune(a):
    """Re-pick the live thresholds of the trained model (weights unchanged) by mean F over the test kinds."""
    import stage.audio as audio_mod
    kinds = ["mdb_mix", "idmt_synth", "edm_synth"]
    tracks = load_tracks(a.root, kinds, "dev")
    data = [d for d in gather(tracks, audio_mod, a.root) if d["kind"] in kinds]
    model = audio_mod.LIVE_ONSET_MODEL
    net = audio_mod.OnsetNet(model)
    P = [net(stack(d["F"], net.context)) * audio_mod.evidence(d["F"]) for d in data]
    thr = {}
    for ci, c in enumerate(CLASSES):
        m, g, fs = choose_macro(data, P, ci, lambda d, p, g: simulate_live(p, d["times"], d["rms"], g),
                                np.arange(0.5, 0.951, 0.02), kinds)
        thr[c] = round(float(g), 2)
        print(f"  live {c}: threshold {g:.2f}, mean dev F {m:.3f} {fs}")
    h, k = int(model["hidden"]), int(model["outputs"])
    d_in = len(model["mu"])
    nets = {"W1": audio_mod.decode_array(model["W1"], (d_in, h)), "b1": audio_mod.decode_array(model["b1"], (h,)),
            "W2": audio_mod.decode_array(model["W2"], (h, k)), "b2": audio_mod.decode_array(model["b2"], (k,))}
    src = model_source("LIVE_ONSET_MODEL", model["context"], np.asarray(model["mu"]), np.asarray(model["sd"]), nets,
                       {"thresholds": thr})
    if a.write:
        replace_block(audio_mod.__file__, "LIVE_ONSET_MODEL", src)
        print("wrote the thresholds into stage/audio.py")
    return 0


def cmd_train(a):
    import stage.audio as audio_mod
    import stage.tools.soundcheck as sc
    tracks = load_tracks(a.root, ["mdb_mix", "mdb_drums", "idmt_synth", "edm_synth"], "dev")
    print(f"training on {len(tracks)} development tracks (+ extra backings, dry loops and synthetic patterns)")
    data = gather(tracks, audio_mod, a.root)
    sel = [d for d in data if d["kind"] in ("mdb_mix", "idmt_synth", "edm_synth")]   # thresholds are tuned on the test kinds
    out = {}
    if a.only in (None, "live"):
        # live model
        ctx = audio_mod.LIVE_CONTEXT
        X, Y, M = build_xy(data, ctx, a.lo, a.hi)
        mu, sd = X.mean(0), X.std(0) + 1e-3
        print(f"LIVE: {X.shape[0]} frames x {X.shape[1]} features, positives {Y.sum(0)}")
        net = quantise(fit_mlp(((X - mu) / sd).astype(np.float32), Y, M, hidden=a.hidden, epochs=a.epochs, pos_weight=a.pos_weight))
        del X, Y, M
        P = [predict(net, mu, sd, stack(d["F"], ctx)) * audio_mod.evidence(d["F"]) for d in sel]
        thr = {}
        for ci, c in enumerate(CLASSES):
            f, g = choose(sel, P, ci, lambda d, p, g: simulate_live(p, d["times"], d["rms"], g),
                          np.arange(0.1, 0.981, 0.04))
            thr[c] = round(float(g), 2)
            print(f"  live {c}: threshold {g:.2f}, dev F {f:.3f}")
        out["LIVE_ONSET_MODEL"] = model_source("LIVE_ONSET_MODEL", ctx, mu, sd, net, {"thresholds": thr})

    if a.only in (None, "ref"):
        # reference model (looks ahead, no latency constraint)
        rctx = sc.REF_CONTEXT
        X, Y, M = build_xy(data, rctx, -0.012, 0.012)
        rmu, rsd = X.mean(0), X.std(0) + 1e-3
        print(f"REF: {X.shape[0]} frames x {X.shape[1]} features, positives {Y.sum(0)}")
        rnet = quantise(fit_mlp(((X - rmu) / rsd).astype(np.float32), Y, M, hidden=a.ref_hidden, epochs=a.epochs, pos_weight=a.pos_weight))
        del X, Y, M
        P = [predict(rnet, rmu, rsd, stack(d["F"], rctx)) * audio_mod.evidence(d["F"]) for d in sel]
        rthr, roff = {}, {}
        for ci, c in enumerate(CLASSES):
            # offset: median lag of the picked peaks against the annotations
            lags = []
            for d, pp in zip(sel, P):
                est = sc.pick_class_peaks(pp[:, ci], d["times"], 0.5, 0.0)
                r = d["on"][c]
                lags += [est[j] - r[i] for i, j in match(r, est)]
            roff[c] = round(float(np.median(lags)) if lags else 0.0, 4)
            f, g = choose(sel, P, ci, lambda d, p, g, c=c: sc.pick_class_peaks(p, d["times"], g, roff[c]),
                          np.arange(0.1, 0.981, 0.04))
            rthr[c] = round(float(g), 2)
            print(f"  ref {c}: offset {roff[c] * 1000:.1f} ms, threshold {g:.2f}, dev F {f:.3f}")
        out["REF_ONSET_MODEL"] = model_source("REF_ONSET_MODEL", rctx, rmu, rsd, rnet,
                                              {"thresholds": rthr, "offsets": roff})

    if a.write:
        if "LIVE_ONSET_MODEL" in out:
            replace_block(audio_mod.__file__, "LIVE_ONSET_MODEL", out["LIVE_ONSET_MODEL"])
        if "REF_ONSET_MODEL" in out:
            replace_block(sc.__file__, "REF_ONSET_MODEL", out["REF_ONSET_MODEL"])
        print("wrote the models into stage/audio.py and stage/tools/soundcheck.py")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m stage.tools.drumeval")
    p.add_argument("--root", default=ROOT)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--impl", default=None, help="path of an audio.py to test (default: stage.audio)")
    e.add_argument("--ref-impl", default=None, help="path of a soundcheck.py whose reference to test")
    e.add_argument("--split", default="all", choices=("dev", "heldout", "all"))
    e.add_argument("--set", default=None, help="comma list of mdb_mix, idmt_synth, mdb_drums")
    e.add_argument("--json", default=None)
    e.add_argument("--no-ref", action="store_true")
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--workers", type=int, default=1, help="tracks in parallel (the cost figure is then pessimistic)")
    t = sub.add_parser("train")
    t.add_argument("--write", action="store_true")
    t.add_argument("--hidden", type=int, default=16)
    t.add_argument("--ref-hidden", type=int, default=24)
    t.add_argument("--pos-weight", type=float, default=1.5)
    t.add_argument("--only", choices=("live", "ref"), default=None)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--lo", type=float, default=0.0, help="label frames whose end is this long after the onset ...")
    t.add_argument("--hi", type=float, default=0.025, help="... up to this long after it")
    r = sub.add_parser("retune", help="re-pick the live thresholds by mean F over the test kinds")
    r.add_argument("--write", action="store_true")
    a = p.parse_args(argv)
    a.root = a.root
    if a.cmd == "eval":
        return cmd_eval(a)
    if a.cmd == "retune":
        return cmd_retune(a)
    return cmd_train(a)


if __name__ == "__main__":
    sys.exit(main())
