"""Where a figure is, and where a thing is, in one measure: half widths of the projector's picture from its middle, x to the right, y up."""
import math
from typing import NamedTuple

import numpy as np


class At(NamedTuple):
    x: float = 0.0
    y: float = 0.0
    out: float = 0.0           # how far it stands out of the wall, in its own size; below 0 it is in the wall
    yaw: float = 0.0           # radians, turned away from the viewer; to the right is +
    pitch: float = 0.0         # nods, + up
    roll: float = 0.0          # leans, + to the right
    size: float = 1.0          # times its own size
    before: object = None      # the number (Thing.n) of the one thing it stands in front of; every other thing hides it
    shown: float = 1.0
    look: object = "viewer"
    pose: str = "hover"
    much: float = 0.0
    light: float = 0.6
    front: bool = False        # in front of everything


class Spot(NamedTuple):
    """What an act needs to know of its thing. Worked out once, when the act begins."""
    n: int
    id: int
    kind: str
    x: float                   # its middle
    y: float
    w: float                   # half its width and height
    h: float
    ex: float                  # a place on its outline from where one can look out, and the way out there
    ey: float
    nx: float
    ny: float
    tx: float                  # a place on it to sit or knock
    ty: float
    hides: bool


_FIELDS = tuple(i for i, f in enumerate(At._fields) if f in ("x", "y", "out", "yaw", "pitch", "roll", "size", "shown", "much", "light"))


def mix(a, b, k):
    """From a to b; what is no number is b's from the start."""
    out = list(b)
    for i in _FIELDS:
        out[i] = a[i] + (b[i] - a[i]) * k
    return At(*out)


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def ramp(u, a, b):
    """0 before a .. 1 after b, softly."""
    return ease((u - a) / max(b - a, 1e-6))


def hump(u, a, b, c, d):
    return ramp(u, a, b) * (1 - ramp(u, c, d))


def colour(h, white=0.1):
    """A hue 0..1 as light: 0 red, 1/3 green, 2/3 blue."""
    x = [min(max(abs((h + k) % 1.0 * 6 - 3) - 1, 0.0), 1.0) for k in (0.0, 2 / 3, 1 / 3)]
    return tuple(white + (1 - white) * v for v in x)


def _at(things, x, y):
    """things.at for many places at once."""
    W, H = things.output
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    ok = (i >= 0) & (i < W) & (j >= 0) & (j < H)
    i, j = np.where(ok, i, 0), np.where(ok, j, 0)
    return np.where(ok & (things.dist[j, i] < 0), things.label[j, i], 0).astype(int)      # 255: beside every surface


def spot(things, t, seed=0.0):
    """A Thing as a Spot. seed 0..1: which of the good places; there are 24 of them, each worked out once for a room."""
    k = int(seed * 24)
    got = things.spots.get((t.n, k))
    if got is None:
        got = things.spots[t.n, k] = _spot(things, t, (k + 0.5) / 24)
    return got


def _spot(things, t, seed):
    W, H = things.output
    half = W / 2.0
    X, Y = lambda px: px / half - 1.0, lambda py: (H / 2.0 - py) / half
    cx, cy = t.centre
    x0, y0, x1, y1 = t.box
    px, py, nx, ny = cx, cy, 0.0, 1.0
    if t.hides:                                                        # straight out from its middle: where does one come out, and is it free there?
        step = max(2.0, min(x1 - x0, y1 - y0) / 24.0)
        angle = math.tau * (np.arange(16) + 0.5 * seed) / 16
        dx, dy = np.cos(angle), -np.sin(angle)
        reach = np.arange(int(math.hypot(x1 - x0, y1 - y0) / step) + 2) * step
        on = _at(things, cx + dx[:, None] * reach, cy + dy[:, None] * reach) == t.n
        on[:, -1] = False
        r = reach[on.argmin(1)]
        qx, qy = cx + dx * r, cy + dy * r
        far = np.array([12.0, 30.0, 60.0, 90.0])
        n = _at(things, qx[:, None] + dx[:, None] * far, qy[:, None] + dy[:, None] * far)
        free = ((n == t.n) | (things.order[n] < t.order)).mean(1)
        free = free * (n != 255).all(1)
        inside = (0.04 * W < qx) & (qx < 0.96 * W) & (0.05 * H < qy) & (qy < 0.95 * H)
        good_ = free * inside * (0.6 - 0.4 * dy) - 0.4 * r / W          # rather up and to the sides than from below
        best = sorted(zip(good_.tolist(), qx.tolist(), qy.tolist(), dx.tolist(), (-dy).tolist()), reverse=True)
        good = [b for b in best if b[0] > best[0][0] - 0.15][:4]
        _, px, py, nx, ny = good[int(seed * len(good)) % len(good)]
    if t.top:
        tx, ty = t.top[int((0.2 + 0.6 * seed) * (len(t.top) - 1))]
    elif t.hides:
        tx, ty = t.tip if t.tip[1] < t.foot[1] else t.foot
    else:                                                              # a free place on the wall
        tx, ty = cx, cy
        for i in range(12):
            a, b = (seed + i * 0.618) % 1.0, (seed * 7.3 + i * 0.381) % 1.0
            qx, qy = x0 + (0.15 + 0.7 * a) * (x1 - x0), y0 + (0.15 + 0.6 * b) * (y1 - y0)
            if things.top(qx, qy) is t and (things.dist[min(int(qy), H - 1), min(int(qx), W - 1)] > 0.04 * W or not t.hides and len(things.items) == 0):
                tx, ty = qx, qy
                break
    return Spot(t.n, t.id, t.kind, X(cx), Y(cy), (x1 - x0) / W, (y1 - y0) / W, X(px), Y(py), nx, ny, X(tx), Y(ty), t.hides)
