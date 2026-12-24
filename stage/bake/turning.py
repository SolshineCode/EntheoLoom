"""A transition of blocks that turn in their places, for a clip with transparency: stone comes in one slow wave across the picture, rests while the scene behind it changes, and turns away in a second
wave. Many small blocks that fly over a picture make every point of it flicker; here every point changes once on the way in and once on the way out:

- a block shows its narrow side first, then turns its front to us, always within its own bounds: what it has covered stays covered until it leaves
- its side has nearly the light of the stone that will stand there, so turning is no change of light; there are no dark edges and no bright rims
- nothing follows the beat, and the stone itself stands still

`picture(stone, phase, seconds)` gives uint8 (h, w, 4), straight alpha, rows from the top. stone: the wall as it stands, uint8 (h, w, 3). Pure numpy."""
import functools
import math

import numpy as np

TAKES = 1.0                    # seconds one block takes to turn
REST = 1.5                     # seconds the wall stands whole
OWN = 0.4                      # seconds by which a block's own moment may differ from its neighbours'
ACROSS = 20                    # blocks across the picture
THICK = 0.22                   # a block's side, in its width
NEAR = 0.035                   # of linear light: so little may a turning block differ from the finished stone; a tenth would count as a change


def cell(size):
    return size[0] / ACROSS


def _ease(k):
    k = np.clip(k, 0.0, 1.0)
    return k * k * (3 - 2 * k)


def _grid(size):
    """For every pixel: which block, and where in it (-1..1 from its middle, both ways)."""
    w, h = size
    c = cell(size)
    y0 = (h / 2) % c - c                                                  # a joint at half height, so that both edges cut the blocks alike
    x, y = np.arange(w) + 0.5, np.arange(h) + 0.5
    i, j = np.floor(x / c).astype(int), np.floor((y - y0) / c).astype(int)
    return i, j, 2 * (x / c - i) - 1, 2 * ((y - y0) / c - j) - 1, c


@functools.lru_cache(maxsize=2)
def _light(data, shape):
    """(the stone's linear light, for every pixel the mean of its block)."""
    h, w, _ = shape
    i, j, _, _, _ = _grid((w, h))
    lit = (np.frombuffer(data, np.uint8).reshape(shape).astype(np.float32) / 255.0) ** 2.2
    a, b = np.unique(j, return_index=True)[1], np.unique(i, return_index=True)[1]
    n = np.add.reduceat(np.add.reduceat(lit, a, 0), b, 1)
    many = np.diff(np.append(a, h))[:, None, None] * np.diff(np.append(b, w))[None, :, None]
    return lit, (n / many)[j - j.min()][:, i - i.min()]


def _moments(size, way, heart):
    """(in, out) 0..1 for every block: when its turn comes in the first wave and in the second."""
    i, j, _, _, c = _grid(size)
    x, y = (np.arange(i.max() + 1) + 0.5) * c / size[0], ((np.arange(j.max() - j.min() + 1) + 0.5) * c - (c - (size[1] / 2) % c) % c) / size[1]
    X, Y = np.meshgrid(x, y)
    if way == "ring":                                                     # from the heart outwards; the heart goes last
        d = np.hypot((X - heart[0]) * size[0] / size[1], Y - heart[1])
        d = d / d.max()
        return d, 1.0 - d
    d = 0.78 * X + 0.22 * Y + 0.10 * np.sin(math.pi * Y)                  # a slanted front, a little bowed
    d = (d - d.min()) / (d.max() - d.min())
    return d, d


def picture(stone, phase, seconds, way="front", heart=(0.5, 0.5)):
    """way: "front" from the left across, or "ring" from `heart` (0..1 of the picture, y down) outwards, which leaves from the edge inwards."""
    h, w = stone.shape[:2]
    i, j, u, v, c = _grid((w, h))
    j = j - j.min()
    t, half = phase * seconds, seconds / 2
    first, last = _moments((w, h), way, heart)
    rng = np.random.default_rng(5)
    own, lies = rng.random(first.shape), rng.random(first.shape) < 0.5    # each block has a moment of its own; some turn about their upright middle, some about the level one
    wave = half - REST / 2 - TAKES - OWN - 0.04                           # how long the front is on its way
    come, go = _ease((t - 0.02 - wave * first - OWN * own) / TAKES), _ease((t - half - REST / 2 - 0.02 - wave * last - OWN * own) / TAKES)
    k = np.where(t < half, come, 1.0 - go)                                # 0 not there, 1 its front is turned to us
    rise, turn = np.clip(k / 0.25, 0, 1), np.clip((k - 0.25) / 0.75, 0, 1)
    angle = (1.0 - turn) * math.pi / 2
    front, side = np.cos(angle), THICK * np.sin(angle)
    wide = np.where(turn >= 1.0, 1.0, np.minimum(front + side, 1.0))      # half widths of what is covered; never more than its place
    tall = 0.90 * rise + 0.10 * _ease((turn - 0.80) / 0.20)               # the joints at its ends close last
    K = lambda a: a[j][:, i]      # noqa: E731                              per pixel
    px, L = 2.0 / c, K(lies)                                              # a pixel, in half blocks
    U, V = np.broadcast_to(u, (h, w)), np.broadcast_to(v[:, None], (h, w))
    across, along = np.where(L, V, U), np.where(L, U, V)                  # across the axis it turns about, and along it
    wide_, tall_, front_ = K(wide), K(tall), K(front)
    cover = np.where(wide_ >= 1.0, 1.0, np.clip((wide_ - np.abs(across)) / px + 0.5, 0, 1)) * np.where(tall_ >= 1.0, 1.0, np.clip((tall_ - np.abs(along)) / px + 0.5, 0, 1)) * (K(k) > 0)
    lit, mean = _light(stone.tobytes(), stone.shape)
    ahead = np.clip(across / np.maximum(front_, 1e-3), -1, 1)             # the front, foreshortened from the block's middle
    step = (ahead - across) * c / 2
    cols, rows = np.arange(w)[None, :], np.arange(h)[:, None]
    lit_at = lit[np.clip((rows + np.where(L, step, 0)).round().astype(int), 0, h - 1), np.clip((cols + np.where(L, 0, step)).round().astype(int), 0, w - 1)]
    mix = np.clip((front_ - np.abs(across)) / px + 0.5, 0, 1) * K(_ease((turn - 0.35) / 0.65))      # its pattern comes out of the mean as it turns to us
    c_ = np.clip(mean + (lit_at - mean) * mix[..., None], lit - NEAR, lit + NEAR)      # but never far from what will stand here: each point goes to its own light in one step
    rgb = (np.clip(c_, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)
    return np.dstack([rgb, (cover * 255 + 0.5).astype(np.uint8)])
