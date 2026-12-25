"""How well Play along hears an instrument (stage.playsound), on made-up notes: misses, false hits, delay, pitch, cost.

    python tools/play_sound_check.py [--seconds 40]

Nothing is recorded or played and no input is opened: the notes are worked out here. Four kinds (a pluck, a bell, a bass, a pad that swells in),
struck soft and hard, dry and with a room's echo, under a room's noise (a hiss that falls towards the treble, mains hum) at several distances
between the notes and the noise. The delay counts from the first sample of a note to the end of the 512-sample block in which it is found; a
real sound input and the picture come on top."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage.playsound import SoundFollower  # noqa: E402

SR, BLOCK = 48000, 512
KINDS = ("pluck", "bell", "bass", "pad")


def note(kind, midi, hard, rng):
    f = 440.0 * 2 ** ((midi - 69) / 12)
    s = dict(pluck=0.7, bell=1.2, bass=0.6, pad=0.6)[kind]
    t = np.arange(int(s * SR)) / SR
    parts, tau, rise = dict(pluck=((1, 2, 3, 4, 5, 6), 0.22, 0.002), bell=((1, 2.76, 5.4), 0.45, 0.001), bass=((1, 2, 3, 4), 0.25, 0.005),
                            pad=((1, 2, 3), 9.0, 0.06))[kind]
    x = sum(np.sin(2 * np.pi * f * k * t + rng.uniform(0, 6)) * np.exp(-t * (0.4 * i + 1) / tau) * (0.4 + 0.6 * hard) ** i / (i + 1)
            for i, k in enumerate(parts) if f * k < SR / 2.2)
    x = x * np.minimum(t / rise, 1.0) * np.minimum((t[-1] - t) / 0.05, 1.0)
    return x * (0.12 + 0.88 * hard) / max(np.abs(x).max(), 1e-9)


def noise(n, rng):
    s = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    x = np.fft.irfft(s / np.sqrt(np.maximum(f, 40.0)), n)
    x /= x.std()
    t = np.arange(n) / SR
    return x + 0.4 * np.sin(2 * np.pi * 50 * t) + 0.15 * np.sin(2 * np.pi * 150 * t)


def scene(kind, rate, snr_db, echo, seconds, seed=0, wobble=0.25):
    """(sound, [(when, note, how hard)]). snr_db: a middling note's loudest 50 ms against the noise."""
    rng = np.random.default_rng(seed)
    x, marks, t = np.zeros(int((seconds + 2) * SR)), [], 1.0
    lo, hi = dict(pluck=(50, 86), bell=(60, 90), bass=(31, 50), pad=(45, 76))[kind]
    ref = note(kind, (lo + hi) // 2, 0.5, rng)
    ref = np.sqrt(np.diff(np.cumsum(ref ** 2)[::240], n=1).reshape(-1)[:].max() / 240)
    while t < seconds:
        m, hard = int(rng.integers(lo, hi)), float(rng.uniform(0.15, 1.0))
        y, a = note(kind, m, hard, rng), int(t * SR)
        x[a:a + len(y)] += y[:len(x) - a]
        marks.append((t, m, hard))
        t += (1 + rng.uniform(-wobble, wobble)) / rate
    if echo:                                             # a living room: 0.4 s
        ir = rng.standard_normal(int(0.4 * SR)) * np.exp(-np.arange(int(0.4 * SR)) / (0.06 * SR)) * 0.02
        ir[0] = 1.0
        n = len(x) + len(ir)
        x = np.fft.irfft(np.fft.rfft(x, n) * np.fft.rfft(ir, n), n)[:len(x)]
    x = x / ref + noise(len(x), rng) * 10 ** (-snr_db / 20)
    return (x * 0.01).astype(np.float32), marks          # a quiet microphone: about -40 dBFS


def run(x, marks, tolerance=0.12, late=0.04):
    clock = [0.0]
    f = SoundFollower(SR, now=lambda: clock[0])
    found, notes = [], []
    for k in range(0, len(x) - BLOCK, BLOCK):
        clock[0] = (k + BLOCK) / SR
        f.feed(x[k:k + BLOCK])
        hits, now = f.take()
        found += [(clock[0], h) for _, h in hits]
        notes.append((clock[0], now["note"], now["held"]))
    free, delays, missed, soft = list(found), [], 0, 0
    for t, _, hard in marks:
        hit = next((h for h in free if -0.001 <= h[0] - t <= tolerance), None)
        if hit is None:
            missed += 1
            soft += hard < 0.35
        else:
            free.remove(hit)
            delays.append(hit[0] - t)
    right = n = 0
    times = np.array([a for a, _, _ in notes])
    for i, (t, m, _) in enumerate(marks):
        if i + 1 < len(marks) and marks[i + 1][0] - t < 0.12:
            continue
        got = notes[min(int(np.searchsorted(times, t + 0.11)), len(notes) - 1)][1]
        n += 1
        right += got is not None and abs(got - m) < 0.6
    return dict(notes=len(marks), missed=missed, missed_soft=soft, false=len(free), delays=delays, pitch=right / max(n, 1), cost=f.cost_s / f.heard_s)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seconds", type=float, default=40)
    s = ap.parse_args().seconds
    print("kind   hits/s  over noise  room   missed (soft)   false/min   delay ms median/95%   right note after 0.11 s")
    total = [0, 0, 0]
    t0 = time.perf_counter()
    costs = []
    for kind in KINDS:
        for rate, snr, echo in ((2, 40, False), (4, 25, False), (4, 25, True), (4, 15, True), (4, 8, True), (8, 25, True), (12, 25, True)):
            r = run(*scene(kind, rate, snr, echo, s, seed=rate * 100 + snr))
            d = np.array(r["delays"] or [np.nan]) * 1000
            print(f"{kind:6} {rate:5} {snr:8} dB   {'echo' if echo else 'dry ':5} {100 * r['missed'] / r['notes']:5.1f} % ({r['missed_soft']:3})"
                  f"  {60 * r['false'] / s:7.1f}     {np.median(d):6.0f} /{np.percentile(d, 95):4.0f}        {100 * r['pitch']:5.0f} %")
            total[0] += r["notes"]
            total[1] += r["missed"]
            total[2] += r["false"]
            costs.append(r["cost"])
    quiet = (noise(int(60 * SR), np.random.default_rng(9)) * 0.001).astype(np.float32)
    print(f"all: {total[0]} notes, {100 * total[1] / total[0]:.1f} % missed, {total[2]} false. A minute of the room alone: {run(quiet, [])['false']} false.")
    print(f"cost: {100 * float(np.median(costs)):.2f} % of one processor core on this computer ({time.perf_counter() - t0:.0f} s for everything)")


if __name__ == "__main__":
    main()
