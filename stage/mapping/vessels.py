"""Fine branching lines inside a hand: they come out of the forearm, divide at the wrist and in the palm and run out into every fingertip. For the light body, whose light
flows along them. Grown once on the resting hand (tools/grow_vessels.py writes vessels.npz; again after every change of the hand's skin) and hung on the bones as the skin is, so they stay inside it in every pose. Our own growth, no anatomy atlas.

    tree() -> Tree      points (n, 3) cm on the resting hand, up (n,) the point each one grows from (-1: a root), bones (n, 4), much (n, 4) as for the skin,
                        along (n,) 0 at the elbow's side .. 1 at each fingertip, wide (n,) how thick, 1 the thickest"""
import functools
from pathlib import Path
from typing import NamedTuple

import numpy as np

FROM = -24.0                   # cm: how far down the forearm they begin
STEP = 0.32                    # cm: from one point to the next
REACH, NEAR = 2.6, 0.42        # cm: how far a point under the skin draws a branch, and from where on it is reached


class Tree(NamedTuple):
    points: object
    up: object
    bones: object
    much: object
    along: object
    wide: object


def _limb(b, w):
    """To which part each point belongs: 0 the hand and the arm, 1 to 5 the digits, the thumb first."""
    k = np.take_along_axis(b, w.argmax(1)[:, None], 1)[:, 0]
    return np.where(k < 2, 0, (k - 2) // 3 + 1)


def _nearest(a, b, k=1):
    """For each of a the k nearest of b: (their numbers, how far)."""
    who, far = [], []
    for i in range(0, len(a), 256):
        d = np.linalg.norm(a[i:i + 256, None] - b[None], axis=2)
        n = np.argpartition(d, k - 1, axis=1)[:, :k] if k > 1 else d.argmin(1)[:, None]
        who.append(n)
        far.append(np.take_along_axis(d, n, 1))
    return np.concatenate(who), np.concatenate(far)


def _curve(points, step=STEP):
    """A soft curve through the points (Catmull and Rom), with even steps."""
    p = np.asarray(points, float)
    q = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])
    out = []
    for i in range(1, len(q) - 2):
        t = np.linspace(0, 1, 24, endpoint=False)[:, None]
        a, b, c, d = q[i - 1:i + 3]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    out = np.concatenate([*out, p[-1:]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(out, axis=0), axis=1))])
    at = np.linspace(0, s[-1], max(int(round(s[-1] / step)), 1) + 1)
    return np.stack([np.interp(at, s, out[:, k]) for k in range(3)], 1)


@functools.lru_cache(maxsize=1)
def tree():
    with np.load(Path(__file__).with_name("vessels.npz"), allow_pickle=False) as d:
        return Tree(*(d[k] for k in Tree._fields))


def grow():
    """Takes a while."""
    from .hands import _chains, skin
    rows, _ = skin()
    s, n, b, w = rows[:, :3].astype(float), rows[:, 3:6].astype(float), rows[:, 8:12].astype(int), rows[:, 12:16].astype(float)
    near = s[:, 1] > FROM - 3
    s, n, b, w = s[near], n[near], b[near], w[near]
    limb = _limb(b, w)
    chains = _chains()
    points, up, part = [], [], []

    def add(p, root, limb_):
        """A curve that grows out of point `root`; the number of its last point."""
        for q in p:
            points.append(q)
            up.append(root)
            part.append(limb_)
            root = len(points) - 1
        return root

    # the great ones: three up the forearm, an arch in the palm, two to each digit
    ends = {}
    for name, x, z in (("thumb's side", -1.5, -0.35), ("middle", 0.1, 0.25), ("little one's side", 1.5, -0.35)):
        ends[name] = add(_curve([(x * 1.35, FROM, z), (x * 1.3, -15.0, z), (x * 1.0, -6.0, z * 0.6), (x * 0.75, -1.0, z * 0.5), (x * 0.95, 1.6, z)]), -1, 0)
    for i, (c, back, thick) in enumerate(chains):
        first = c[1] if i == 0 else c[0]
        axis = (c[3] - first) / np.linalg.norm(c[3] - first)
        side = np.cross(axis, back)
        side /= np.linalg.norm(side)
        root = ends["thumb's side"] if i < 2 else ends["middle"] if i < 4 else ends["little one's side"]
        p0 = np.array(points[root])
        for sign in (-1, 1):
            r = [0.50 * t * sign for t in thick]
            if i == 0:
                way = [p0, c[0] + (c[1] - c[0]) * 0.45 + side * r[0] * 0.6, c[1] + side * r[1], c[2] + side * r[2], c[3] - axis * 0.15 + side * r[3] * 0.35]
            else:
                way = [p0, 0.5 * (p0 + c[0]) + (0, 0, -0.1) + side * r[0] * 0.25, c[0] + side * r[0] * 0.8, c[1] + side * r[1], c[2] + side * r[2], c[3] - axis * 0.10 + side * r[3] * 0.35]
            add(_curve(way)[1:], root, i + 1)
    # the fine ones grow towards places under the skin that nobody has reached yet, each within its own part
    rng = np.random.default_rng(4)
    thick = np.where(limb == 0, 0.42, 0.20)
    aims, own = s - n * thick[:, None], limb
    keep, order = [], rng.permutation(len(aims))
    gap = np.where(own == 0, 0.72, 0.40)
    for i in order:                                                        # evenly spread
        if not keep or (np.linalg.norm(aims[keep] - aims[i], axis=1) > gap[i]).all():
            keep.append(i)
    aims, own = aims[keep], own[keep]
    for _ in range(26):
        P, L = np.array(points), np.array(part)
        d = np.linalg.norm(aims[:, None] - P[None], axis=2)
        d[(own[:, None] != L[None]) & ~((own[:, None] == 0) & (P[None, :, 1] < 8.0))] = np.inf
        who, far = d.argmin(1), d.min(1)
        left = far > NEAR
        aims, own, who, far = aims[left], own[left], who[left], far[left]
        pull = far < REACH
        if not pull.any():
            break
        for k in np.unique(who[pull]):
            mine = pull & (who == k)
            v = ((aims[mine] - P[k]) / far[mine][:, None]).sum(0)
            size = np.linalg.norm(v)
            if size < 1e-6:
                continue
            back = P[k] - P[up[k]] if up[k] >= 0 else np.array([0.0, STEP, 0.0])
            v = v / size + 0.45 * back / max(np.linalg.norm(back), 1e-9) + rng.normal(0, 0.10, 3)      # they go on as they went, and wander a little
            points.append(P[k] + STEP * v / np.linalg.norm(v))
            up.append(int(k))
            part.append(int(own[mine][0]))
    P, up, part = np.array(points), np.array(up), np.array(part)
    # nothing may come out: what is too near the skin, or beyond it, is drawn back in, and what still is outside falls away with all that grows on it
    who, _ = _nearest(P, s)
    who = who[:, 0]
    deep = ((s[who] - P) * n[who]).sum(1)
    P = P - n[who] * np.maximum(0.10 - deep, 0)[:, None]
    who = _nearest(P, s)[0][:, 0]
    good = ((s[who] - P) * n[who]).sum(1) > 0.05
    for i in range(len(P)):                                                # (a point always comes after the one it grows from)
        good[i] &= up[i] < 0 or good[up[i]]
    new = np.cumsum(good) - 1
    P, up = P[good], np.where(up[good] >= 0, new[np.maximum(up[good], 0)], -1)
    # hung on the bones like the skin round them
    who, far = _nearest(P, s, 10)
    k = 1 / (far + 0.15) ** 2
    all_ = np.zeros((len(P), 17))
    for j in range(who.shape[1]):
        for m in range(4):
            np.add.at(all_, (np.arange(len(P)), b[who[:, j], m]), k[:, j] * w[who[:, j], m])
    bones = np.argsort(-all_, axis=1)[:, :4]
    much = np.take_along_axis(all_, bones, 1)
    much /= much.sum(1, keepdims=True)
    # the way along, and how thick: as much goes in as comes out (Murray)
    long_ = np.zeros(len(P))
    for i in range(len(P)):
        if up[i] >= 0:
            long_[i] = long_[up[i]] + np.linalg.norm(P[i] - P[up[i]])
    flow, most = np.where(np.isin(np.arange(len(P)), up), 0.0, 1.0), long_.copy()
    for i in range(len(P) - 1, -1, -1):
        if up[i] >= 0:
            flow[up[i]] += flow[i]
            most[up[i]] = max(most[up[i]], most[i])
    whole = np.zeros(len(P))                                               # 1 at the end of the longest way that goes on from here; it only grows on the way out
    for i in range(len(P)):
        whole[i] = 0.0 if up[i] < 0 else whole[up[i]] + (1 - whole[up[i]]) * (long_[i] - long_[up[i]]) / max(most[i] - long_[up[i]], 1e-9)
    return Tree(P.astype(np.float32), up.astype(np.int32), bones.astype(np.int32), much.astype(np.float32), whole.astype(np.float32), ((flow / flow.max()) ** (1 / 3)).astype(np.float32))


@functools.lru_cache(maxsize=1)
def skin_along():
    """For every point of the skin how far along the way from the elbow to a fingertip it lies: 0..1, as the lines below it."""
    with np.load(Path(__file__).with_name("vessels.npz"), allow_pickle=False) as d:
        return d["skin"].astype(np.float32) / 255


def under_skin(t):
    from .hands import skin
    rows, _ = skin()
    who, far = _nearest(rows[:, :3], t.points[t.wide > 0.12], 6)
    k = 1 / (far + 0.2) ** 2
    return (k * t.along[t.wide > 0.12][who]).sum(1) / k.sum(1)


def posed(t, m):
    """(n, 3): where the points are on a hand with these bones, (17, 4, 4)."""
    p = np.concatenate([t.points, np.ones((len(t.points), 1), np.float32)], 1)
    return np.einsum("nk,nkij,nj->ni", t.much, m[t.bones], p)[:, :3]


def pieces(t):
    """For the graphics card, a row a piece of line, float32: from x y z, to x y z, their bones 4 + 4, how much of each 4 + 4, along 2, wide 2."""
    i = np.flatnonzero(t.up >= 0)
    j = t.up[i]
    return np.concatenate([t.points[j], t.points[i], t.bones[j], t.bones[i], t.much[j], t.much[i], t.along[j][:, None], t.along[i][:, None], t.wide[j][:, None], t.wide[i][:, None]], 1).astype(np.float32)
