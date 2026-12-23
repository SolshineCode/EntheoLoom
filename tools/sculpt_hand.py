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
from stage.mapping.hands import ARM_END, DIGITS, THUMB  # noqa: E402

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


def finger(p, d):
    at, back = d["root"], V(0, 0, 1)
    ahead, (l1, l2, l3), (r0, r1, r2, r3) = d["ahead"], d["bones"], d["thick"]
    a, b, c = at + ahead * l1, at + ahead * (l1 + l2), at + ahead * (l1 + l2 + l3 - r3)
    f = cone(p, at, a, r0 * 0.96, r1 * 0.94)
    f = soft(f, cone(p, a, b, r1 * 0.95, r2 * 0.95), 0.3)
    f = soft(f, cone(p, b, c, r2 * 0.95, r3), 0.3)
    f = soft(f, ball(p, a + back * 0.10, r1), 0.5)                     # the joints are the widest places of a slim finger
    f = soft(f, ball(p, b + back * 0.06, r2), 0.45)
    f = soft(f, cone(p, at + ahead * l1 * 0.35 - back * 0.22 * r0, at + ahead * l1 * 0.72 - back * 0.25 * r0, r0 * 0.72, r1 * 0.80), 0.35)      # flesh on the palm's side
    f = soft(f, ball(p, c - ahead * 0.45 * r3 - back * 0.16, r3 * 1.02), 0.3)                                                                   # the pad at the tip
    return f


def arm(p):
    y = p[..., 1]
    k = [ARM_END, -17, -9, -4, -1.0, 1.2, 3.5]
    a, b = np.interp(y, k, [4.1, 3.9, 3.1, 2.55, 2.45, 2.65, 3.0]), np.interp(y, k, [3.7, 3.5, 2.6, 1.95, 1.72, 1.55, 1.30])
    d = (np.sqrt((p[..., 0] / a) ** 2 + ((p[..., 2] + 0.05) / b) ** 2) - 1) * b
    d = np.maximum(d, y - 2.6)
    return soft(d, ball(p, V(1.75, -1.6, 0.75), 0.90), 1.1)             # the end of the ulna: the knob at the wrist


def palm(p):
    d = arm(p)
    for g, x0 in zip(DIGITS, (-1.35, -0.45, 0.45, 1.3)):               # the bones of the back of the hand, a shallow valley between each two
        head = g["root"]
        d = soft(d, cone(p, V(x0, 1.0, 0.05), head, 1.12, g["thick"][0] * 1.0), 0.75)
    d = soft(d, ball(p, V(0.35, 5.0, -0.55), (3.05, 4.3, 1.10)), 0.9)
    d = soft(d, ball(p, V(0.25, 9.1, -0.30), (2.75, 1.75, 0.72)), 0.7)   # the skin between the fingers
    q = turned(p, V(2.35, 3.4, -0.85), 6)
    d = soft(d, ball(q, V(0, 0, 0), (1.15, 3.1, 1.15)), 0.8)             # the pad below the little finger
    return d


def thumb(p):
    a, b, c, e = THUMB["root"], THUMB["knuckle"], THUMB["joint"], THUMB["tip"]
    r = THUMB["thick"]
    d = cone(p, a, b, r[0], r[1] * 0.93)
    d = soft(d, cone(p, b, c, r[1] * 0.90, r[2] * 0.90), 0.3)
    d = soft(d, cone(p, c, e, r[2] * 0.90, r[3]), 0.3)
    d = soft(d, ball(p, b + V(-0.12, 0, 0.12), r[1]), 0.4)
    d = soft(d, ball(p, c + V(-0.06, 0, 0.06), r[2]), 0.35)
    pad = c + (e - c) * 0.62
    d = soft(d, ball(p, pad + V(0.16, 0, -0.14), r[3] * 1.18), 0.35)
    return d


def pads(p):
    return ball(turned(p, V(-2.35, 3.5, -1.10), -30), V(0, 0, 0), (1.35, 2.75, 1.30))      # the thumb's


def hand(p):
    d = soft(palm(p), pads(p), 1.0)
    d = soft(d, thumb(p), 0.95)
    f = np.min([finger(p, g) for g in DIGITS], axis=0)
    d = soft(d, f, 0.55)
    for g, x0 in zip(DIGITS, (-0.55, -0.15, 0.25, 0.65)):                 # tendons fan over the back; knuckles stand up
        head = g["root"]
        d = soft(d, cone(p, V(x0, 0.2, 1.12), V(head[0], head[1] - 0.2, head[2] + 0.98 * g["thick"][0]), 0.17, 0.24), 0.34)
        d = soft(d, ball(p, head + V(0, 0.05, 0.42), g["thick"][0] * 0.74), 0.45)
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


def weights(p):
    """(which bones, how much, the way along) of every point. Bones: 0 hand, 1 forearm, 2 3 4 thumb, 5.. three to a finger."""
    n = len(p)
    w = np.zeros((n, 17))
    near = np.stack([finger(p, g) for g in DIGITS] + [thumb(p)], 1)
    share = np.exp(-np.clip(near - near.min(1, keepdims=True), 0, 9) / 0.16)
    share /= share.sum(1, keepdims=True)
    way, free = np.zeros(n), np.ones(n)
    for k, g in enumerate(DIGITS):
        t = (p - g["root"]) @ g["ahead"]
        l1, l2, _ = g["bones"]
        m = share[:, k] * smooth((t + 0.55) / 1.7)
        mid, end = smooth((t - l1 + 0.60) / 1.2), smooth((t - l1 - l2 + 0.50) / 1.0)
        w[:, 5 + 3 * k], w[:, 6 + 3 * k], w[:, 7 + 3 * k] = m * (1 - mid), m * mid * (1 - end), m * mid * end
        close = sum(0.55 * (1 + np.tanh((t - j) / 0.55)) for j in (0.0, l1, l1 + l2))      # rings gather at the joints
        way += m * (g["root"][1] + 0.7 + t + close)
        free -= m
    a, b, c = THUMB["root"], THUMB["knuckle"], THUMB["joint"]
    d1, d2 = (b - a) / np.linalg.norm(b - a), (c - b) / np.linalg.norm(c - b)
    t1, t2 = (p - a) @ d1, (p - b) @ d2
    l1, l2 = np.linalg.norm(b - a), np.linalg.norm(c - b)
    m = share[:, 4] * smooth((t1 + 0.4) / 3.0) * smooth((1.3 - near[:, 4]) / 1.2)
    mid, end = smooth((t2 + 0.65) / 1.3), smooth((t2 - l2 + 0.55) / 1.1)
    w[:, 2], w[:, 3], w[:, 4] = m * (1 - mid), m * mid * (1 - end), m * mid * end
    along = np.where(t2 > 0, l1 + t2, np.minimum(t1, l1))
    way += m * (a[1] + 0.7 + along + 0.5 * (1 + np.tanh((along - l1) / 0.6)) + 0.5 * (1 + np.tanh((along - l1 - l2) / 0.5)))
    free -= m
    fore = smooth((0.9 - p[:, 1]) / 2.8)
    w[:, 1], w[:, 0] = free * fore, free * (1 - fore)
    way += free * (p[:, 1] + 0.7 * np.tanh(p[:, 1] / 0.9) - 0.022 * p[:, 0] ** 2 * smooth((p[:, 1] + 6) / 6))
    way += 0.42 * p[:, 2]                                               # cut slantwise: they bow with the form
    order = np.argsort(-w, 1)[:, :4]
    best = np.take_along_axis(w, order, 1)
    best /= best.sum(1, keepdims=True)
    return order.astype(np.uint8), np.rint(best * 255).astype(np.uint8), way


def main():
    q = argparse.ArgumentParser()
    q.add_argument("--cell", type=float, default=0.26)
    q.add_argument("--out", default=str(ROOT / "stage" / "mapping" / "hand.npz"))
    a = q.parse_args()
    lo, hi = V(-9.5, ARM_END + 0.01, -5.0), V(6.0, 21.5, 4.8)
    n = np.ceil((hi - lo) / a.cell).astype(int)
    axes = [lo[k] + np.arange(n[k]) * a.cell for k in range(3)]
    f = np.empty(tuple(n))
    for i, x in enumerate(axes[0]):
        g = np.stack(np.meshgrid([x], axes[1], axes[2], indexing="ij"), -1)[0]
        f[i] = hand(g)
    p, tri = nets(f, lo, a.cell)
    e = 0.05
    nrm = np.stack([hand(p + V(*(e * (np.arange(3) == k)))) - hand(p - V(*(e * (np.arange(3) == k)))) for k in range(3)], 1)
    size = np.linalg.norm(nrm, axis=1, keepdims=True)
    for _ in range(2):                                                 # onto the surface itself
        p = p - np.clip(hand(p), -0.1, 0.1)[:, None] * nrm / np.maximum(size, 1e-9)
    nrm /= np.maximum(size, 1e-9)
    t = p[tri]
    if np.einsum("ij,ij->i", np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), nrm[tri[:, 0]]).mean() < 0:
        tri = tri[:, ::-1]
    bones, w, way = weights(p)
    np.savez_compressed(a.out, version=1, pos=p.astype(np.float16), nrm=np.rint(nrm * 127).astype(np.int8), way=way.astype(np.float16), bones=bones, weights=w,
                        tri=tri.astype(np.uint16 if len(p) < 65536 else np.uint32))
    print(len(p), "points,", len(tri), "triangles,", Path(a.out).stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
