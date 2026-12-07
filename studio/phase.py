"""Loop phase maths for Loop Studio. Pure Python and numpy, no GL.

The model: a look is a picture as a function of loop phase p in [0, 1) and a seed, nothing else. Frame i of an
N-frame loop is phase i / N, so frame N is phase 1 and must equal frame 0. That holds when every periodic thing in
the look completes a whole number of cycles per loop:

- rates are authored in cycles per bar (4 beats) and turned into whole cycles per loop by loop_cycles, so the speed
  on screen is tied to the tempo, not to the loop length;
- noise moves by sampling a circle through one more noise dimension (circle, loop_noise), which returns to its start;
- random choices are pure functions of the seed (seed_offsets, seed_unit), never of a clock or a global generator.

Convergence is the bookkeeping for looks with feedback (trails, zoom tunnels): the loop is rendered again and again
from a black history until frame 0 stops changing between passes, then the last pass is recorded.

loop_noise is a CPU reference of the method used by the shader library (studio/glsl/lib.glsl, lnoise): gradient
noise in 4D with a quintic fade (Perlin 2002). It is not bit-identical to the shader; it exists so the looping
property can be tested without a GPU.
"""
import math
from fractions import Fraction
from typing import Optional, Sequence, Tuple

import numpy as np

TAU = 2.0 * math.pi
BEATS_PER_BAR = 4
SEED_SPAN = 64.0          # seed offsets lie in [0, SEED_SPAN): far enough apart that noise is uncorrelated
_M64 = (1 << 64) - 1


def frames_for(beats, bpm, fps) -> int:
    """Whole frames in `beats` beats at `bpm` and `fps`. ValueError when it is not a whole number."""
    f = Fraction(beats).limit_denominator(10 ** 6) * Fraction(fps).limit_denominator(10 ** 6) * 60 / \
        Fraction(bpm).limit_denominator(10 ** 6)
    if f <= 0:
        raise ValueError("beats, bpm and fps must be positive")
    if f.denominator != 1:
        raise ValueError(f"{beats} beats at {bpm} BPM and {fps} fps is {float(f):.4f} frames, not a whole number")
    return int(f)


def frame_phase(i: int, n: int) -> float:
    """Phase of frame i in an n-frame loop: i / n. Frame n is phase 1.0 (the same picture as frame 0)."""
    if n <= 0:
        raise ValueError(f"a loop needs at least one frame, got {n}")
    return i / n


def loop_cycles(rate_per_bar, beats) -> int:
    """Whole cycles per loop for a rate in cycles per bar. Rounds to the nearest whole number, but a non-zero rate is
    never rounded to zero (it moves at least one cycle in its own direction)."""
    r = float(rate_per_bar)
    if not math.isfinite(r):
        raise ValueError(f"rate must be finite, got {rate_per_bar!r}")
    if not (isinstance(beats, (int, float)) and beats > 0):
        raise ValueError(f"beats must be positive, got {beats!r}")
    c = r * beats / BEATS_PER_BAR
    n = int(math.floor(abs(c) + 0.5))
    if n == 0 and r != 0.0:
        n = 1
    return n if c >= 0 else -n


def angle(p: float, cycles: int) -> float:
    """Angle in radians after phase p of a motion making `cycles` whole turns per loop."""
    return TAU * p * cycles


def circle(p: float, cycles: int, radius: float) -> Tuple[float, float]:
    """The point on a circle of `radius` reached at phase p (the extra noise coordinates of a looping noise)."""
    a = angle(p, cycles)
    return radius * math.cos(a), radius * math.sin(a)


# ---------------------------------------------------------------- seeds

def _splitmix(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _M64
    return x ^ (x >> 31)


def _key_int(key: str) -> int:
    h = 1469598103934665603                           # FNV-1a 64
    for b in key.encode("utf-8"):
        h = ((h ^ b) * 1099511628211) & _M64
    return h


def seed_unit(seed: int, key: str = "") -> float:
    """A number in [0, 1) that depends only on the seed and a key (for example a parameter name)."""
    x = _splitmix((int(seed) & _M64) ^ _key_int(key))
    return (x >> 11) / float(1 << 53)


def seed_offsets(seed: int) -> Tuple[float, float, float, float]:
    """Four offsets in [0, SEED_SPAN) for the shader's u_seed: noise and hashes are sampled shifted by these."""
    return tuple(seed_unit(seed, f"offset{k}") * SEED_SPAN for k in range(4))


# ---------------------------------------------------------------- looping noise (CPU reference)

def _hash4(ix, iy, iz, iw) -> np.ndarray:
    """uint64 hash of integer lattice points (arrays)."""
    h = (ix.astype(np.uint64) * np.uint64(0x9E3779B1) ^ iy.astype(np.uint64) * np.uint64(0x85EBCA77)
         ^ iz.astype(np.uint64) * np.uint64(0xC2B2AE3D) ^ iw.astype(np.uint64) * np.uint64(0x27D4EB2F))
    h ^= h >> np.uint64(15)
    h *= np.uint64(0x2C1B3C6D)
    h ^= h >> np.uint64(12)
    h *= np.uint64(0x297A2D39)
    h ^= h >> np.uint64(15)
    return h


def _grad(h: np.ndarray) -> np.ndarray:
    """A pseudo-random unit vector in 4D per hash (four signed components from four bytes, normalised)."""
    comps = [((h >> np.uint64(8 * k)) & np.uint64(255)).astype(np.float64) / 127.5 - 1.0 for k in range(4)]
    g = np.stack(comps, -1)
    return g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-9)


def noise4(x, y, z, w) -> np.ndarray:
    """Gradient noise in 4D with a quintic fade, roughly in [-1, 1]."""
    p = np.stack(np.broadcast_arrays(*(np.asarray(v, np.float64) for v in (x, y, z, w))), -1)
    i0 = np.floor(p)
    f = p - i0
    u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0)
    i0 = i0.astype(np.int64)
    out = np.zeros(p.shape[:-1])
    for corner in range(16):
        o = np.array([(corner >> k) & 1 for k in range(4)])
        g = _grad(_hash4(*(i0[..., k] + o[k] for k in range(4))))
        d = (g * (f - o)).sum(-1)
        wgt = np.prod(np.where(o == 1, u, 1.0 - u), axis=-1)
        out += wgt * d
    return out * 1.6


def loop_noise(x, y, p: float, cycles: int, radius: float, offset: Optional[Sequence[float]] = None) -> np.ndarray:
    """A 2D noise field at loop phase p that returns to itself at p = 1: noise4(x, y, circle(p)), seed-shifted."""
    ox, oy, oz, ow = offset if offset is not None else (0.0, 0.0, 0.0, 0.0)
    cz, cw = circle(p, cycles, radius)
    return noise4(np.asarray(x) + ox, np.asarray(y) + oy, cz + oz, cw + ow)


# ---------------------------------------------------------------- feedback warm-up

class Convergence:
    """Decides when feedback warm-up passes can stop. push(frame0) once per pass with that pass's frame 0 (any array,
    for example low-resolution luma in 0..255); it returns True when the loop may be recorded: frame 0 moved less than
    `threshold` (mean absolute difference) since the previous pass, or `max_passes` passes have run."""

    def __init__(self, threshold: float, max_passes: int):
        if not (threshold >= 0.0 and math.isfinite(threshold)):
            raise ValueError(f"threshold must be >= 0, got {threshold!r}")
        if not (isinstance(max_passes, int) and max_passes >= 2):
            raise ValueError(f"max_passes must be a whole number >= 2, got {max_passes!r}")
        self.threshold, self.max_passes = float(threshold), max_passes
        self.passes, self.converged, self.residual = 0, False, None
        self.history = []
        self._last = None

    def push(self, frame0) -> bool:
        a = np.asarray(frame0, np.float64)
        self.passes += 1
        if self._last is not None:
            self.residual = float(np.mean(np.abs(a - self._last)))
            self.history.append(self.residual)
            if self.residual < self.threshold:
                self.converged = True
        self._last = a
        return self.converged or self.passes >= self.max_passes
