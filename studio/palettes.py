"""Palette library: smooth cyclic colour gradients that every look can use.

A palette is a short ring of colour stops (at most 8, so the stops also fit the sidecar's `palette` field). The
gradient runs through every stop and back to the first, interpolated with a periodic Catmull-Rom spline in OKLab
(Ottosson 2020, a perceptual colour space) so blends between stops keep their brightness and do not go muddy, then
clipped to the displayable range. Shaders read it from a 1D lookup texture with repeat wrap (`pal(t)` in
studio/glsl/lib.glsl), so `pal(t + k)` equals `pal(t)` for every whole k and palette cycling closes a loop.
"""
from typing import Dict, List, Tuple

import numpy as np

Colour = Tuple[float, float, float]


def _hex(h: str) -> Colour:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def _ring(*hexes: str) -> List[Colour]:
    return [_hex(h) for h in hexes]


PALETTES: Dict[str, List[Colour]] = {
    "neon": _ring("#ff2a6d", "#ff9e2c", "#05d9e8", "#2b59ff", "#b026ff"),
    "sunset": _ring("#2b0b3f", "#c2185b", "#ff5e3a", "#ffb347", "#ffe29a", "#ff7a59"),
    "deep_sea": _ring("#001424", "#004f7c", "#00a6a6", "#7fffd4", "#1b6ca8"),
    "forest": _ring("#06210f", "#1f6b33", "#7cb342", "#d4e157", "#8d6e3f"),
    "gold": _ring("#000000", "#3a2200", "#b8860b", "#ffd700", "#fff4c8", "#c99a2e", "#4a2c00"),
    "ultraviolet": _ring("#0d0221", "#3d1a9e", "#8a2be2", "#e040fb", "#b388ff", "#4b1fd1"),
    "pastel": _ring("#ffc4d6", "#ffe5a8", "#c4f0c5", "#a8d8ff", "#d9c2ff"),
    "fire": _ring("#000000", "#5a0000", "#d32f2f", "#ff8f00", "#ffee58", "#ff6d00", "#6d0000"),
    "ice": _ring("#000c14", "#0d47a1", "#4fc3f7", "#e1f5fe", "#80deea", "#1565c0"),
    "rainbow": _ring("#ff2d2d", "#ffa01c", "#fff03a", "#3dff6e", "#2fd9ff", "#3d5cff", "#d43dff"),
    "acid": _ring("#39ff14", "#faff00", "#ff8a00", "#ff00e6", "#7a2cff", "#00f0ff"),
    "earth": _ring("#140b05", "#7a2e12", "#d9a441", "#f2e6c9", "#3b6e5a", "#5e2a10"),
    "aurora": _ring("#021a1a", "#00ff9c", "#00b3ff", "#8a00ff", "#ff3cac", "#0a5f5f"),
    "moonlight": _ring("#000000", "#3a4458", "#a9bfe0", "#ffffff", "#a9bfe0", "#3a4458"),
    "blood_orange": _ring("#120000", "#7f0010", "#ff2400", "#ff8c00", "#ffd1a1", "#a8002a"),
    "jungle": _ring("#00140a", "#00a86b", "#c6ff00", "#ff4fa3", "#ffd23f", "#007a5e"),
}


def names() -> List[str]:
    return sorted(PALETTES)


# ---------------------------------------------------------------- OKLab (Ottosson 2020)

def _to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])


def srgb_to_oklab(c: np.ndarray) -> np.ndarray:
    lms = _to_linear(np.asarray(c, np.float64)) @ _M1.T
    return np.cbrt(lms) @ _M2.T


def oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    lms = (np.asarray(lab, np.float64) @ np.linalg.inv(_M2).T) ** 3
    return _to_srgb(lms @ np.linalg.inv(_M1).T)


# ---------------------------------------------------------------- lookup tables

def lut(name: str, n: int = 256) -> np.ndarray:
    """(n, 3) float32 sRGB in 0..1: entry i is the colour at t = i / n. Entry 0 is the first stop."""
    stops = PALETTES[name]
    k = len(stops)
    lab = srgb_to_oklab(np.asarray(stops))
    t = np.arange(n) * k / n
    i = np.floor(t).astype(int)
    f = (t - i)[:, None]
    p0, p1, p2, p3 = (lab[(i + d) % k] for d in (-1, 0, 1, 2))
    # uniform Catmull-Rom: passes through p1 at f=0 and p2 at f=1, tangent (p2 - p0) / 2, periodic over the ring
    out = 0.5 * ((2 * p1) + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f ** 2
                 + (-p0 + 3 * p1 - 3 * p2 + p3) * f ** 3)
    return np.clip(oklab_to_srgb(out), 0.0, 1.0).astype(np.float32)


def lut_bytes(name: str, n: int = 256) -> bytes:
    """The lookup table as RGB8 bytes for an (n, 1) texture."""
    return np.round(lut(name, n) * 255.0).clip(0, 255).astype(np.uint8).tobytes()


def hex_colours(name: str) -> List[str]:
    """The palette's stops as '#rrggbb' strings (for the sidecar)."""
    return ["#%02x%02x%02x" % tuple(int(round(v * 255)) for v in c) for c in PALETTES[name]]
