"""Beat and frame arithmetic for loops, done in exact fractions.

A loop's frame count and beat count are what is authoritative. The tempo is derived from them (derived_bpm).
beats_to_frames is an authoring helper: it answers "how many frames is N beats at this tempo and rate" and
raises when the answer is not a whole number. Frame rates are rational: fps_fraction turns 30, 29.97, "30000/1001"
or {"num": 30000, "den": 1001} into one Fraction. This module only does maths. It reads no files and imports
nothing from the rest of the project.
"""
import math
from fractions import Fraction
from typing import Any

DEFAULT_BEATS = (1, 2, 4, 8, 16, 32, 64)
MAX_FPS = 1000
_NTSC = {23.976: (24000, 1001), 29.97: (30000, 1001), 47.952: (48000, 1001), 59.94: (60000, 1001),
         119.88: (120000, 1001)}


def _float(x: Any, what: str) -> float:
    if isinstance(x, bool) or x is None:
        raise ValueError(f"{what}: must be a finite number, got {x!r}")
    try:
        f = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"{what}: must be a finite number, got {x!r}") from None
    if not math.isfinite(f):
        raise ValueError(f"{what}: must be finite, got {x!r}")
    return f


def finite(x: Any, what: str, minimum: float = None, positive: bool = False) -> float:
    """x as a finite float, or ValueError. positive=True also requires > 0, `minimum` requires >= minimum."""
    f = _float(x, what)
    if positive and not f > 0:
        raise ValueError(f"{what}: must be positive, got {x!r}")
    if minimum is not None and f < minimum:
        raise ValueError(f"{what}: must not be below {minimum:g}, got {x!r}")
    return f


def _frac(x: Any, what: str = "value") -> Fraction:
    """A number as a Fraction, absorbing float noise such as 120.00000000000001."""
    if isinstance(x, Fraction):
        return x
    f = _float(x, what)
    r = Fraction(f).limit_denominator(10 ** 6)
    return r if abs(float(r) - f) <= 1e-9 * max(1.0, abs(f)) else Fraction(f)


def fps_fraction(x: Any) -> Fraction:
    """A frame rate as an exact Fraction. Accepts int, float, Fraction, "num/den", or {"num", "den"}.

    Floats near the NTSC rates (23.976, 29.97, 47.952, 59.94, 119.88) become n/1001. Other floats must be close to a
    simple fraction. Raises ValueError for anything non-positive, non-finite, over 1000, or unrecognisable.
    """
    if isinstance(x, dict):
        n, d = x.get("num"), x.get("den")
        if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (n, d)):
            raise ValueError(f"fps: num and den must be positive whole numbers, got {x!r}")
        r = Fraction(n, d)
    elif isinstance(x, str):
        s = x.strip()
        try:
            if "/" in s:
                a, c = s.split("/", 1)
                r = Fraction(int(a), int(c))
            else:
                r = fps_fraction(float(s))
        except (ValueError, ZeroDivisionError):
            raise ValueError(f"fps: cannot read {x!r} as a rate") from None
    elif isinstance(x, Fraction):
        r = x
    else:
        f = _float(x, "fps")
        for k, (n, d) in _NTSC.items():
            if abs(f - k) < 0.001:
                r = Fraction(n, d)
                break
        else:
            r = Fraction(f).limit_denominator(1001)
            if abs(float(r) - f) > 1e-8 * max(1.0, f):
                raise ValueError(f"fps: {x!r} is not a recognisable rate (use {{\"num\": n, \"den\": d}})")
    if not (0 < r <= MAX_FPS) or r.numerator > 10 ** 6 or r.denominator > 10 ** 6:
        raise ValueError(f"fps: {x!r} is outside the supported range")
    return r


def frames_per_beat(bpm: float, fps: Any) -> float:
    """Frames in one beat (may be fractional, e.g. 128 BPM at 30 fps)."""
    b = _frac(bpm, "bpm")
    if not b > 0:
        raise ValueError("bpm must be positive")
    return float(fps_fraction(fps) * 60 / b)


def beats_to_frames(beats: float, bpm: float, fps: Any) -> int:
    """Frame count of `beats` beats. Raises ValueError unless it is a whole number of frames."""
    n, b = _frac(beats, "beats"), _frac(bpm, "bpm")
    if not (n > 0 and b > 0):
        raise ValueError("beats and bpm must be positive")
    f = n * fps_fraction(fps) * 60 / b
    if f.denominator != 1:
        raise ValueError(f"{beats} beats at {bpm} BPM and {fps} fps is {float(f):.4f} frames, not a whole number")
    return int(f)


def derived_bpm(frames: int, beats: float, fps: Any) -> float:
    """The tempo implied by a loop of `frames` frames lasting `beats` beats at `fps`."""
    n = _frac(beats, "beats")
    fr = _frac(frames, "frames")
    if fr.denominator != 1:
        raise ValueError("frames must be a whole number")
    if not (n > 0 and fr > 0):
        raise ValueError("frames and beats must be positive")
    return float(n * 60 * fps_fraction(fps) / fr)


def nearest_beats(frames: float, bpm: float, fps: Any, allowed=DEFAULT_BEATS) -> int:
    """The allowed beat count whose length is closest to `frames`. Ties go to the smaller count."""
    if not allowed:
        raise ValueError("allowed is empty")
    fpb = frames_per_beat(bpm, fps)
    return min(sorted(allowed), key=lambda n: abs(n * fpb - frames))
