"""Checks of a file: does a clip flash too much, has a recording holes in its sound? Decoded with ffmpeg and measured here: no network, no model, no account.

    flicker(path)     dict(state, words, swings, flashes, when, ...): the measure is stage.bake.flashes: how often a second a quarter of the picture gets clearly brighter or darker
    sound(path)       dict(state, words, holes: [dict(at: seconds, ms)], seconds)

A hole is a sudden stretch of nothing, 4 ms to half a second long, with sound right before and right after it: what a computer that could not keep up leaves behind. A longer silence is
taken for a pause in the music. Silence that fades is not a hole. A click without a gap is not found."""
import re
import subprocess
from pathlib import Path

import numpy as np

WIDE = 480                     # px: clips are measured this wide
RATE = 48000
STEP_S = 0.001                 # the sound is looked at in steps of a millisecond
NOTHING = 10 ** (-72 / 20)     # of full scale: this is silence
LOUD = 10 ** (-46 / 20)        # and this is sound
SHORT_S, LONG_S = 0.004, 0.5


class Stopped(Exception):
    pass


def ffmpeg():
    from .recorder import find_ffmpeg
    f = find_ffmpeg()
    if not f:
        raise ValueError("ffmpeg was not found: run `entheoloom doctor`")
    return str(f)


def _there(path):
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"there is no such file: {p.name}")
    return p


def _clock(s):
    return f"{int(s) // 60}:{s % 60:04.1f}"


def _probe(p, ff):
    """(width, height, frames a second, has transparency) of the first video stream, from what ffmpeg says about it."""
    said = subprocess.run([ff, "-hide_banner", "-i", str(p)], capture_output=True, text=True, encoding="utf-8", errors="replace").stderr
    line = next((s for s in said.splitlines() if re.search(r"Stream #.*Video:", s)), "")
    size, rate = re.search(r"[ ,](\d{2,5})x(\d{2,5})[ ,\[]", line + " "), re.search(r"([\d.]+) (?:fps|tbr)", line)
    if not size or not rate or float(rate[1]) <= 0:
        raise ValueError(f"{p.name} could not be read as a video")
    return int(size[1]), int(size[2]), float(rate[1]), bool(re.search(r"\b(argb|rgba|bgra|yuva\w*|ya8|gbrap\w*)\b", line))


def _pieces(cmd, n, stopped):
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        while True:
            if stopped():
                raise Stopped
            b = proc.stdout.read(n)
            if not b:
                break
            yield b
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def flicker(path, stopped=lambda: False, loops=True):
    """loops: the clip is played round and round, so its seam counts as well."""
    from .bake.flashes import MOST, Meter
    p, ff = _there(path), ffmpeg()
    w, h, fps, clear = _probe(p, ff)
    W = min(WIDE, w)
    H = max(2, round(h * W / w))
    k = 4 if clear else 3
    m, n = Meter(), 0
    for b in _pieces([ff, "-v", "error", "-i", str(p), "-map", "0:v:0", "-vf", f"scale={W}:{H}:flags=area", "-pix_fmt", "rgba" if clear else "rgb24", "-f", "rawvideo", "-"], W * H * k, stopped):
        if len(b) == W * H * k:
            m.add(np.frombuffer(b, np.uint8).reshape(H, W, k))
            n += 1
    if n < 2:
        raise ValueError(f"{p.name} could not be read as a video")
    r = m.result(fps, loops)
    worst = max(r["swings"], r["flashes"])
    if r["safe"]:
        words = f"{p.name}: at most {worst:.0f} large changes of light in a second. That keeps to the usual limit of three. It does not make it safe for everyone."
    else:
        # `when` belongs to the swings, which cannot see a strobe of exactly five a second (they compare pictures a fifth of a second apart); the flashes do, but say no time
        where = f"the second from {_clock(r['when'])} on" if r["swings"] > MOST else "its worst second"
        words = f"{p.name} flashes: {worst:.0f} large changes of light in {where}, more than three. Do not show it to people who may be sensitive to flashing light."
    return dict(r, state="good" if r["safe"] else "stop", words=words, seconds=round(n / fps, 2), fps=fps)


def sound(path, stopped=lambda: False):
    p, ff = _there(path), ffmpeg()
    n = int(RATE * STEP_S)
    peaks, left = [], b""
    for b in _pieces([ff, "-v", "error", "-i", str(p), "-map", "0:a:0", "-ac", "2", "-ar", str(RATE), "-f", "f32le", "-"], n * 8 * 1000, stopped):
        b = left + b
        whole = len(b) // (n * 8) * (n * 8)
        left = b[whole:]
        if whole:
            peaks.append(np.abs(np.frombuffer(b[:whole], "<f4").reshape(-1, n * 2)).max(1))
    if not peaks:
        raise ValueError(f"{p.name} has no sound, or could not be read")
    v = np.concatenate(peaks)
    seconds = len(v) * STEP_S
    if v.max() < LOUD:
        return dict(state="stop", words=f"{p.name} is silent from beginning to end. Was the right sound device recorded?", holes=[], seconds=round(seconds, 2))
    quiet = np.concatenate([[0], (v < NOTHING).astype(int), [0]])
    a, b = np.nonzero(np.diff(quiet) == 1)[0], np.nonzero(np.diff(quiet) == -1)[0]
    holes = []
    for i, j in zip(a, b):
        if SHORT_S <= (j - i) * STEP_S <= LONG_S and i > 0 and j < len(v) and v[max(0, i - 20):i].max() > LOUD and v[j:j + 20].max() > LOUD:
            holes.append(dict(at=round(i * STEP_S, 3), ms=int(j - i)))
    if not holes:
        return dict(state="good", words=f"{p.name}: no holes in {_clock(seconds)} of sound.", holes=[], seconds=round(seconds, 2))
    total = sum(h["ms"] for h in holes)
    return dict(state="stop", words=f"{p.name}: {len(holes)} hole{'s' if len(holes) != 1 else ''} in the sound, {total} milliseconds together, the first at {_clock(holes[0]['at'])}. The computer could not keep up: "
                "close other programs, or record at a smaller size.", holes=holes[:200], seconds=round(seconds, 2))
