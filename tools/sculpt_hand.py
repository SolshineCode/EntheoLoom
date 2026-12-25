"""Sculpts the hand that stage.mapping.hands moves, and writes it to stage/mapping/hand.npz. Own work, from numbers only: no scan, no model of anybody else's.

    python tools/sculpt_hand.py [--cell 0.22]

A right hand in cm, the wrist at the origin, y towards the fingers, z out of the back of the hand, the thumb at -x. The form is a smooth union of bones, joints, pads and
tendons as signed distances, turned into one closed skin (surface nets). Every point of the skin knows which bones carry it, and how far along the hand it lies: the rings are drawn
from that, closer together at the joints. Needed only when the form is to change; Stage reads the file."""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stage.mapping.hands import ARM_END, DIGITS, THUMB, THUMB_FLESH, lay_lines, lay_nails  # noqa: E402

V = lambda *a: np.array(a, float)


def cone(p, a, b, ra, rb):
    """A capsule whose thickness goes from ra to rb."""
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(p - a - t[..., None] * ab, axis=-1) - (ra + (rb - ra) * t)


def ball(p, c, r):
    r = np.broadcast_to(np.asarray(r, float), 3)
    q = (p - c) / r
    k = np.linalg.norm(q, axis=-1)
    return (k - 1) * r.min() * (0.5 + 0.5 * np.clip(k, 0, 1)) if np.ptp(r) else np.linalg.norm(p - c, axis=-1) - r[0]


def soft(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def turned(p, c, deg):
    a = np.radians(deg)
    q = p - c
    return np.stack([q[..., 0] * np.cos(a) - q[..., 1] * np.sin(a), q[..., 0] * np.sin(a) + q[..., 1] * np.cos(a), q[..., 2]], -1)


def curve(x, at, v):
    """Through the points (at, v) without corners and without swinging over (a cubic by Fritsch and Carlson's rule)."""
    at, v = np.asarray(at, float), np.asarray(v, float)
    h, d = np.diff(at), np.diff(v) / np.diff(at)
    m = np.concatenate([[d[0]], np.where(d[1:] * d[:-1] > 0, 2 * d[1:] * d[:-1] / np.where(d[1:] + d[:-1] == 0, 1, d[1:] + d[:-1]), 0), [d[-1]]])
    k = np.clip(np.searchsorted(at, x) - 1, 0, len(h) - 1)
    t = np.clip((x - at[k]) / h[k], 0, 1)
    return v[k] * (1 + 2 * t) * (1 - t) ** 2 + v[k + 1] * t * t * (3 - 2 * t) + h[k] * m[k] * t * (1 - t) ** 2 - h[k] * m[k + 1] * t * t * (1 - t)


def digit(p, start, ahead, back, at, thick, flesh):
    """One digit from one outline: how thick it is along its way, with a round end; a little fuller towards the palm between the joints."""
    q = p - start
    u = q @ ahead
    end = thick[-1]
    c = at[-1] - 1.04 * end                                            # the middle of the round end
    w = curve(np.clip(u, at[0], c), [*at[:-1], c], thick)
    down = curve(np.clip(u, at[0], c), [*at[:-1], c], flesh)
    side = np.cross(ahead, back)
    x, z = q @ side, q @ back + 0.5 * down
    over = np.maximum(u - c, 0) / 1.04 + np.minimum(u - at[0], 0)
    return np.sqrt(x * x + (z * w / (w + 0.5 * down)) ** 2 + over * over) - w


def finger(p, d):
    """Slim and even, hardly thicker at its joints, and tapering to a round end."""
    l1, l2, l3 = d["bones"]
    r0, r1, r2, r3 = d["thick"]
    far = l1 + l2 + l3
    return digit(p, d["root"], d["ahead"], V(0, 0, 1), (0, 0.5 * l1, l1, l1 + 0.5 * l2, l1 + l2, l1 + l2 + 0.55 * l3, far),
                 (0.98 * r0, 0.50 * (r0 + r1), 1.00 * r1, 0.50 * (r1 + r2) * 0.985, 0.99 * r2, 0.42 * r2 + 0.66 * r3, 1.10 * r3), (0.10, 0.16, 0.03, 0.11, 0.03, 0.08, 0.02))


def arm(p):
    y = p[..., 1]
    k = [ARM_END, -17, -9, -4, -1.0, 1.2, 3.5]
    a, b = curve(y, k, [4.1, 3.9, 3.1, 2.62, 2.55, 2.75, 3.1]), curve(y, k, [3.7, 3.5, 2.6, 1.95, 1.72, 1.55, 1.30])
    d = (np.sqrt((p[..., 0] / a) ** 2 + ((p[..., 2] + 0.05) / b) ** 2) - 1) * b
    d = -soft(-d, -0.62 * (y - 2.2), 1.6)                                # it ends inside the palm, without an edge
    return soft(d, ball(p, V(1.45, -1.8, 0.62), 0.80), 2.0)             # the end of the ulna, hardly to be seen


def palm(p):
    d = arm(p)
    for g, x0 in zip(DIGITS, (-1.35, -0.45, 0.45, 1.3)):               # the bones of the back of the hand, a shallow valley between each two
        head = g["root"]
        d = soft(d, cone(p, V(x0, 1.0, 0.05), head, 1.12, g["thick"][0] * 0.74), 0.9)
    d = soft(d, ball(p, V(0.35, 5.0, -0.55), (3.05, 4.3, 1.10)), 0.9)
    d = soft(d, ball(p, V(0.25, 8.15, -0.30), (2.40, 1.30, 0.66)), 0.9)   # the skin between the fingers
    q = turned(p, V(2.35, 3.4, -0.85), 6)
    d = soft(d, ball(q, V(0, 0, 0), (1.10, 3.2, 1.05)), 1.4)             # the pad below the little finger
    return d


def thumb(p):
    a, b, c, e = THUMB["root"], THUMB["knuckle"], THUMB["joint"], THUMB["tip"]
    r = THUMB["thick"]
    back = V(-0.70, 0.0, 0.72)
    d = cone(p, a, b, r[0], r[1] * 0.97)
    ahead = (e - b) / np.linalg.norm(e - b)                            # its two outer bones lie almost in one line
    up = back - (back @ ahead) * ahead
    l1, far = (c - b) @ ahead, np.linalg.norm(e - b) + THUMB_FLESH
    free = digit(p, b, ahead, up / np.linalg.norm(up), (0, 0.5 * l1, l1, l1 + 0.5 * (far - l1), far), (0.97 * r[1], 0.93 * r[2] + 0.06, 0.98 * r[2], 0.45 * r[2] + 0.62 * r[3], 1.08 * r[3]), (0.06, 0.12, 0.04, 0.14, 0.03))
    return soft(d, free, 0.35)


def pads(p):
    return ball(turned(p, V(-2.35, 3.5, -1.10), -30), V(0, 0, 0), (1.35, 2.75, 1.30))      # the thumb's


def hand(p):
    d = soft(palm(p), pads(p), 1.0)
    d = soft(d, thumb(p), 1.2)
    f = np.min([finger(p, g) for g in DIGITS], axis=0)
    y = p[..., 1] - np.interp(p[..., 0], (-2.55, -0.55, 1.30, 2.90), (8.60, 8.95, 8.40, 7.50))
    d = soft(d, f, 0.36 - 0.18 * smooth((y + 0.2) / 1.2))                   # soft at the knuckles; further out each finger is by itself, or the skin between two would tear when one is bent
    for g, x0 in zip(DIGITS, (-0.55, -0.15, 0.25, 0.65)):                 # tendons fan over the back; knuckles stand up
        head = g["root"]
        d = soft(d, cone(p, V(x0, 0.2, 0.98), V(head[0], head[1] - 0.2, head[2] + 0.86 * g["thick"][0] - 0.10), 0.16, 0.20), 0.60)
        d = soft(d, ball(p, head + V(0, 0.0, 0.04), g["thick"][0] * 0.55), 1.0)
    for g, h in zip(DIGITS, DIGITS[1:]):                               # a gap between two fingers, down to where the skin joins them
        mid = 0.5 * (g["root"] + g["ahead"] * 1.0 + h["root"] + h["ahead"] * 1.0)
        ahead = (g["ahead"] + h["ahead"]) / np.linalg.norm(g["ahead"] + h["ahead"])
        across = V(ahead[1], -ahead[0], 0)
        u, v = (p - mid) @ ahead, (p - mid) @ across
        d = -soft(-d, np.hypot(np.minimum(u - 0.16, 0), v) - 0.16 - 0.02 * np.clip(u, 0, 4), 0.35)
    a, b = THUMB["root"], THUMB["knuckle"]
    d = soft(d, cone(p, V(-1.9, -0.4, 0.55), b + V(-0.35, -0.1, 0.62), 0.16, 0.22), 0.34)
    return d


def nets(f, lo, cell):
    """Surface nets: one point in every cell the surface passes through, joined to a closed skin of quads."""
    n = np.array(f.shape)
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    neg = f < 0
    cut = np.zeros(n - 1, int)
    for c in corners:
        cut += neg[c[0]:n[0] - 1 + c[0], c[1]:n[1] - 1 + c[1], c[2]:n[2] - 1 + c[2]]
    cells = np.argwhere((cut > 0) & (cut < 8))
    total, count = np.zeros((len(cells), 3)), np.zeros(len(cells))
    for a in range(8):
        for b in range(a + 1, 8):
            if np.abs(corners[a] - corners[b]).sum() != 1:
                continue
            va, vb = f[tuple((cells + corners[a]).T)], f[tuple((cells + corners[b]).T)]
            m = (va < 0) != (vb < 0)
            t = np.where(m, va / np.where(m, va - vb, 1), 0)
            total += np.where(m[:, None], corners[a] + t[:, None] * (corners[b] - corners[a]), 0)
            count += m
    number = np.full(n - 1, -1)
    number[tuple(cells.T)] = np.arange(len(cells))
    faces = []
    for ax in range(3):
        u, v = (ax + 1) % 3, (ax + 2) % 3
        s = [slice(1, -1)] * 3
        s[ax] = slice(0, n[ax] - 1)
        e0 = neg[tuple(s)]
        s2 = list(s)
        s2[ax] = slice(1, n[ax])
        e1 = neg[tuple(s2)]
        at = np.argwhere(e0 != e1)
        flip = e0[tuple(at.T)]
        at[:, u] += 1
        at[:, v] += 1
        quad = []
        for du, dv in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
            q = at.copy()
            q[:, u] += du
            q[:, v] += dv
            quad.append(number[tuple(q.T)])
        q = np.stack(quad, 1)
        q[~flip] = q[~flip][:, ::-1]
        faces.append(q)
    q = np.concatenate(faces)
    q = q[(q >= 0).all(1)]
    return lo + (cells + total / count[:, None]) * cell, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


def ramp(x, wide):
    """0 to 1 over `wide` round x = 0, straight in its middle and soft at both ends: nowhere steeper than it must be, for that is where skin is stretched on one side and folds on the other."""
    e = 0.22
    t = np.clip(x / wide + 0.5, 0, 1)
    top = 1 / (1 - e)
    return np.where(t < e, 0.5 * top * t * t / e, np.where(t > 1 - e, 1 - 0.5 * top * (1 - t) ** 2 / e, top * (t - 0.5 * e)))


WEB, AT = 1.0, 0.5                                                    # how much the skin between two fingers stays with the hand; how far beyond the knuckle a finger's root bends
BENDS = (4.4, 3.3, 2.1)                                                # over how many cm a finger bends at its three joints


def weights(p, tri, soften=150):
    """(which bones, how much, the way along) of every point. Bones: 0 hand, 1 forearm, 2 3 4 thumb, 5.. three to a finger."""
    n = len(p)
    w = np.zeros((n, 17))
    near = np.stack([finger(p, g) for g in DIGITS] + [thumb(p)], 1)
    out = np.max([(p - g["root"]) @ g["ahead"] - 9 * (near[:, k] > near[:, :4].min(1) + 1e-6) for k, g in enumerate(DIGITS)], 0)      # how far beyond its own knuckle a point lies
    share = np.exp(-np.clip(near - near.min(1, keepdims=True), 0, 9) / np.interp(out, (0.6, 1.6), (0.30, 0.02))[:, None])      # further out a finger does not feel its neighbour through the air
    share /= share.sum(1, keepdims=True)
    way, free = np.zeros(n), np.ones(n)
    for k, g in enumerate(DIGITS):
        t = (p - g["root"]) @ g["ahead"]
        l1, l2, _ = g["bones"]
        much = min(l1 / 4.7, 1.0)                                      # a short finger bends over less
        others = np.min([near[:, q] for q in range(4) if q != k], 0)
        web = np.exp(-np.abs(others - near[:, k]) / 0.35) * np.interp(t, (0.9, 1.9), (1, 0))      # the skin between two fingers stays with the hand
        m = share[:, k] * ramp(t - AT, BENDS[0]) * (1 - WEB * web)
        mid, end = ramp(t - l1, BENDS[1] * much), ramp(t - l1 - l2, BENDS[2] * much)
        w[:, 5 + 3 * k], w[:, 6 + 3 * k], w[:, 7 + 3 * k] = m * (1 - mid), m * mid * (1 - end), m * mid * end
        way += m * (g["root"][1] + 0.7 + t)
        free -= m
    a, b, c = THUMB["root"], THUMB["knuckle"], THUMB["joint"]
    d1, d2 = (b - a) / np.linalg.norm(b - a), (c - b) / np.linalg.norm(c - b)
    t1, t2 = (p - a) @ d1, (p - b) @ d2
    l1, l2 = np.linalg.norm(b - a), np.linalg.norm(c - b)
    m = share[:, 4] * smooth((t1 + 0.6) / 3.6) * smooth((1.7 - near[:, 4]) / 1.6)
    mid, end = ramp(t2, 2.6), ramp(t2 - l2, 2.0)
    w[:, 2], w[:, 3], w[:, 4] = m * (1 - mid), m * mid * (1 - end), m * mid * end
    way += m * (a[1] + 0.7 + np.where(t2 > 0, l1 + t2, np.minimum(t1, l1)))
    free -= m
    y = p[:, 1]
    fore = 1 - smooth((y + 6.0) / 8.5)                                   # the wrist bends over a good length, or hand and forearm meet in a crease
    w[:, 1], w[:, 0] = free * fore, free * (1 - fore)
    way += free * y
    pairs = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])      # what lies side by side moves alike: weights flow a little over the skin, most between the fingers
    pairs = np.unique(np.sort(pairs, 1), axis=0)
    many = np.bincount(pairs.ravel(), minlength=n)[:, None]
    for _ in range(soften):
        near_ = np.stack([np.bincount(pairs[:, 0], w[pairs[:, 1], k], n) + np.bincount(pairs[:, 1], w[pairs[:, 0], k], n) for k in range(17)], 1)
        w = 0.5 * w + 0.5 * near_ / many
    order = np.argsort(-w, 1)[:, :4]
    best = np.take_along_axis(w, order, 1)
    best = np.clip(best - np.maximum(np.sort(w, 1)[:, -5:-4], 0), 0, None) + 1e-9      # the fifth one leaves without a step
    best /= best.sum(1, keepdims=True)
    q = np.floor(best * 255).astype(int)
    q[:, 0] += 255 - q.sum(1)                                          # they add up exactly
    return order.astype(np.uint8), q.astype(np.uint8), way


COARSE, FROM = 4.0, -7.0                                               # the forearm hardly bends: beyond FROM (cm) its cells are so many times as long


def along(v):
    """The way along the hand that belongs to the even grid's v: the same down to FROM, longer steps from there."""
    return np.where(v < FROM, FROM + (v - FROM) * COARSE, v)


def main():
    q = argparse.ArgumentParser()
    q.add_argument("--cell", type=float, default=0.194)
    q.add_argument("--out", default=str(ROOT / "stage" / "mapping" / "hand.npz"))
    a = q.parse_args()
    lo, hi = V(-9.5, FROM + (ARM_END + 0.01 - FROM) / COARSE, -5.0), V(6.0, 21.5, 4.8)
    n = np.ceil((hi - lo) / a.cell).astype(int)
    axes = [lo[k] + np.arange(n[k]) * a.cell for k in range(3)]
    f = np.empty(tuple(n))
    for i, x in enumerate(axes[0]):
        g = np.stack(np.meshgrid([x], along(axes[1]), axes[2], indexing="ij"), -1)[0]
        f[i] = hand(g)
    p, tri = nets(f, lo, a.cell)
    p[:, 1] = along(p[:, 1])
    pairs = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1), axis=0)      # the points move apart evenly on the surface: no splinters among the triangles
    many = np.bincount(pairs.ravel(), minlength=len(p))[:, None]
    for _ in range(6):
        for _ in range(3):
            mean = np.stack([np.bincount(pairs[:, 0], p[pairs[:, 1], k], len(p)) + np.bincount(pairs[:, 1], p[pairs[:, 0], k], len(p)) for k in range(3)], 1) / many
            inside = p[:, 1] > FROM + 1.0                            # (the long triangles of the arm stay as they are)
            p[inside] += 0.5 * (mean - p)[inside]
        g = np.stack([hand(p + V(*(0.05 * (np.arange(3) == k)))) - hand(p - V(*(0.05 * (np.arange(3) == k)))) for k in range(3)], 1) / 0.1
        p -= np.clip(hand(p), -0.15, 0.15)[:, None] * g / np.maximum((g * g).sum(1, keepdims=True), 0.05)
    for _ in range(12):                                                # and where one is turned over all the same, its surroundings are eased a little
        g = np.stack([hand(p + V(*(0.05 * (np.arange(3) == k)))) - hand(p - V(*(0.05 * (np.arange(3) == k)))) for k in range(3)], 1) if _ == 0 else g
        face = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
        way_ = np.einsum("ij,ij->i", face, g[tri].sum(1))
        over = way_ * np.sign(np.median(way_)) < 0.15 * np.linalg.norm(face, axis=1) * np.linalg.norm(g[tri].sum(1), axis=1)
        if not over.any():
            break
        soft_ = np.zeros(len(p))
        soft_[tri[over].ravel()] = 1
        soft_ = np.maximum(soft_, np.minimum(np.bincount(pairs[:, 0], soft_[pairs[:, 1]], len(p)) + np.bincount(pairs[:, 1], soft_[pairs[:, 0]], len(p)), 1))
        mean = np.stack([np.bincount(pairs[:, 0], p[pairs[:, 1], k], len(p)) + np.bincount(pairs[:, 1], p[pairs[:, 0], k], len(p)) for k in range(3)], 1) / many
        p += 0.7 * soft_[:, None] * (mean - p)
    short = pairs[np.linalg.norm(p[pairs[:, 0]] - p[pairs[:, 1]], axis=1) < 0.25 * a.cell]      # points that have come to lie on each other become one
    to = np.arange(len(p))
    for i, j in short:
        to[to == to[j]] = to[i]
    tri = to[tri]
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 2] != tri[:, 0])]
    kept, tri = np.unique(tri, return_inverse=True)
    p, tri = p[kept], tri.reshape(-1, 3)
    e = 0.05
    nrm = np.stack([hand(p + V(*(e * (np.arange(3) == k)))) - hand(p - V(*(e * (np.arange(3) == k)))) for k in range(3)], 1)
    size = np.linalg.norm(nrm, axis=1, keepdims=True)
    for _ in range(2):                                                 # onto the surface itself
        p = p - np.clip(hand(p), -0.1, 0.1)[:, None] * nrm / np.maximum(size, 1e-9)
    nrm /= np.maximum(size, 1e-9)
    t = p[tri]
    if np.einsum("ij,ij->i", np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), nrm[tri[:, 0]]).mean() < 0:
        tri = tri[:, ::-1]
    bones, w, way = weights(p, tri)
    np.savez_compressed(a.out, version=1, pos=p.astype(np.float16), nrm=np.rint(nrm * 127).astype(np.int8), way=way.astype(np.float16), bones=bones, weights=w,
                        lines=lay_lines(p, nrm, tri), nails=lay_nails(p).astype(np.float16),
                        tri=tri.astype(np.uint16 if len(p) < 65536 else np.uint32))
    print(len(p), "points,", len(tri), "triangles,", Path(a.out).stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
