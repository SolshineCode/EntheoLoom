"""Lines that follow the true form of what the projector lights, for neon that knows depth. Numbers only: worked out once a scan, in a thread of its own.

Everything comes in three scales: a few long luminous lines, many fine ones, and a dust of the finest.

    leaves    on every blade of a thing that the map has an outline of: lines that leave its base together, spread, and meet again at its tip, as the plant itself grows
    folds     on everything else that stands out: along the form (relief.flow), evenly spaced; none crosses from one thing to another
    rims      round every thing: from the map's outlines, else where the measurement steps
    heights   lines of equal height on things, as on a map
    threads   long lines on the wall that go behind the things that stand before it and come out again: they are whole, and hidden where something is nearer

`strokes(form, relief, things)` gives one table for the graphics card, a row a short piece of line. things: [[ring, ...], ...] outlines in projector px (nearfield.outline).

    x0 y0 x1 y1   projector px, y down        z0 z1   how far away it is there (1: the middle distance)
    s0 s1         the way along its line, in projector px        long   the whole line's length
    a0 a1         how much of it is seen, 0..1 (its ends taper, a thread is 0 behind a leaf)
    wide          half its width in projector px        kind   0 rim, 1 feather, 2 hair, 3 height, 4 thread, 5 great, 6 dust        own   0..1, another number for each line

`tone(form, relief, things)` says for every cell where it lies in its thing: 0 at a leaf's base .. 1 at its tip; -1 where nothing is known."""
import math
from typing import NamedTuple

import numpy as np

RIM, FEATHER, HAIR, HEIGHT, THREAD, GREAT, DUST = range(7)
COLUMNS = ("x0", "y0", "x1", "y1", "z0", "z1", "s0", "s1", "long", "a0", "a1", "wide", "kind", "own")
# on folds: the kind, px of a 1920 picture between lines, how long they are, half their width
FOLDS = ((GREAT, 74.0, 760.0, 1.7), (FEATHER, 15.0, 240.0, 1.0), (HAIR, 7.4, 110.0, 0.62))
STEM = 11.0                    # px, half: what is thinner than this is a stem and no blade
OUT = 0.004                    # what stands out less than this from the wall is the wall
BEFORE = 0.02                  # of the distance: a thread is hidden where something is this much nearer
MOST = 60000                   # pieces altogether


class Line(NamedTuple):
    at: object                 # (n, 2) px
    z: object                  # (n,)
    much: object               # (n,) 0..1
    wide: float
    kind: int


def _look(a, p, step):
    """a at places p (px), between its cells."""
    import cv2
    x, y = (p[:, 0] / step - 0.5).astype(np.float32), (p[:, 1] / step - 0.5).astype(np.float32)
    n = len(x)
    if n == 0:
        return np.zeros((0, *a.shape[2:]), np.float32)
    parts = [cv2.remap(a, x[i:i + 30000].reshape(1, -1), y[i:i + 30000].reshape(1, -1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0] for i in range(0, n, 30000)]
    return np.concatenate(parts)


def _soft(p, much, closed):
    r = min(int(3 * much), (len(p) - 1) // 2)
    if r < 1:
        return p
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / much) ** 2)
    w /= w.sum()
    q = np.concatenate([p[-r:], p, p[:r]]) if closed else np.concatenate([2 * p[0] - p[r:0:-1], p, 2 * p[-1] - p[-2:-r - 2:-1]])
    return np.stack([np.convolve(q[:, k], w, "valid") for k in range(p.shape[1])], 1)


def _even(p, step):
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    t = np.linspace(0, d[-1], max(int(d[-1] / step), 1) + 1)
    return np.stack([np.interp(t, d, p[:, k]) for k in range(p.shape[1])], 1)


def _runs(ok):
    e = np.diff(np.concatenate([[0], ok.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)))


def _taper(n, share):
    t = np.linspace(0, 1, n)
    return np.clip(np.minimum(t, 1 - t) / share, 0, 1) ** 0.7


def _borders(mask, step, least):
    """The outlines of a mask, in px, smooth."""
    import cv2
    got, _ = cv2.findContours(np.pad(mask.astype(np.uint8), 1), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in got:
        c = c[:, 0].astype(float) - 1
        if len(c) * step >= least:
            out.append(_even(_soft((c + 0.5) * step, 9 / step, True), 4.0))
    return out


def _filled(form, rings, scale):
    import cv2
    m = np.zeros((int(math.ceil(form.size[1] / scale)), int(math.ceil(form.size[0] / scale))), np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(q, float) / scale * 16).astype(np.int32) for q in rings if len(q) > 2], 1, cv2.LINE_8, 4)
    return m


class Blade(NamedTuple):
    middle: object             # (n, 2) px from the base to the tip
    side: object               # (n, 2) unit, across
    half: object               # (n,) px, half its width there
    mask: object               # half size
    stem: bool                 # a leaf: it hangs on something thin. Else it is only shaped like one, and steps back
    veins: object              # for a leaf as wide as long, with lobes: [(n, 2) px from its stem to its rim, ...]; else None


def _together(masks, unit):
    """Small things that touch each other are one: the lobes of a leaf that the map holds as several."""
    import cv2
    few = [i for i, m in enumerate(masks) if m.any() and m.mean() < 0.03]
    near = {i: cv2.dilate(masks[i], np.ones((max(int(9 * unit), 3),) * 2, np.uint8)) for i in few}
    group = {i: i for i in few}
    for a in few:
        for b in few:
            if a < b and group[a] != group[b] and (near[a] & masks[b]).any():
                old = group[b]
                group = {k: group[a] if v == old else v for k, v in group.items()}
    out = [m for i, m in enumerate(masks) if i not in group]
    for g in sorted(set(group.values())):
        m = np.maximum.reduce([masks[i] for i in few if group[i] == g])
        if sum(v == g for v in group.values()) > 1:
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((max(int(9 * unit), 3),) * 2, np.uint8))
        out.append(m)
    return out


def _veins(m, root, unit, apart=9.0):
    """From the stem to every place along the rim, inside the leaf all the way and round what is cut out of it: the way the leaf itself is veined. The longest first."""
    import cv2
    ys, xs = np.nonzero(m)
    y0, x0 = ys.min() - 2, xs.min() - 2
    k = max(int(max(np.ptp(xs), np.ptp(ys)) / 160), 1)                     # worked out on at most 160 cells or so
    a = np.zeros((ys.max() - y0 + 3, xs.max() - x0 + 3), np.uint8)
    a[ys - y0, xs - x0] = 1
    a = np.pad(a, ((0, -a.shape[0] % k), (0, -a.shape[1] % k))).reshape(-(-a.shape[0] // k), k, -(-a.shape[1] // k), k).mean((1, 3)) > 0.45
    a = np.pad(a, 1)
    inside = cv2.distanceTransform(a.astype(np.uint8), cv2.DIST_L2, 5)
    cost = 1.0 + 1.6 * np.exp(-inside / 1.6)                               # rather along the middle of a lobe than along its rim
    r = np.array([root[1] - y0, root[0] - x0]) / k + 1
    gy, gx = np.nonzero(a)
    n = np.argmin(np.hypot(gy + 0.5 - r[0], gx + 0.5 - r[1]))
    far = np.full(a.shape, np.inf)
    far[gy[n], gx[n]] = 0
    way = [(dy, dx, math.hypot(dy, dx)) for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1), (1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1))]
    big = np.pad(far, 2, constant_values=np.inf)
    C = np.where(a, cost, np.inf)
    for _ in range(4 * max(a.shape)):
        new = big[2:-2, 2:-2]
        best = np.minimum.reduce([new] + [big[2 + dy:big.shape[0] - 2 + dy, 2 + dx:big.shape[1] - 2 + dx] + d * C for dy, dx, d in way])
        if not (best < new - 1e-9).any():
            break
        big[2:-2, 2:-2] = best
    far = np.where(a, big[2:-2, 2:-2], np.inf)
    ring, _ = cv2.findContours(a.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    ring = max(ring, key=len)[:, 0]
    out = []
    for x, y in ring[::max(int(apart * unit / k), 1)]:
        if not np.isfinite(far[y, x]):
            continue
        path = [(x, y)]
        while far[y, x] > 0 and len(path) < 2000:                          # back down to the stem
            near = [(far[y + dy, x + dx] + d * cost[y, x], y + dy, x + dx) for dy, dx, d in way if 0 <= y + dy < a.shape[0] and 0 <= x + dx < a.shape[1]]
            _, y1, x1 = min(near)
            if far[y1, x1] >= far[y, x]:
                break
            y, x = y1, x1
            path.append((x, y))
        q = np.array(path[::-1], float) + 0.5
        if len(q) > 4:
            q = _soft(_even((q - 1) * k + (x0, y0), 1.0), 9 * unit, False)
            out.append((far[path[0][1], path[0][0]], q))
    return [q for _, q in sorted(out, key=lambda t: -t[0])]


def blades(form, things, unit, scale=2.0):
    """The leaves among the things: long flat shapes, each with its midline from where its stem comes in to its tip."""
    import cv2
    out = []
    masks = _together([_filled(form, t, scale) for t in things], unit / scale)
    k = int(2 * STEM * unit / scale) | 1
    for m in masks:
        wide = cv2.morphologyEx(np.pad(m, 1), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))[1:-1, 1:-1]
        n, lab, st, mid = cv2.connectedComponentsWithStats(wide)
        for i in range(1, n):
            x, y, w, h, area = st[i]
            if area * scale ** 2 < (34 * unit) ** 2 or area > 0.08 * m.size or x <= 1 or y <= 1 or x + w >= m.shape[1] - 1 or y + h >= m.shape[0] - 1:
                continue                                                   # a speck; no leaf; or it is cut off by the picture's edge
            b = cv2.dilate((lab == i).astype(np.uint8), np.ones((5, 5), np.uint8)) & m
            ys, xs = np.nonzero(b)
            p = np.stack([xs, ys], 1) + 0.5
            c = p.mean(0)
            ev, ax = np.linalg.eigh(np.cov((p - c).T))
            u, v = (p - c) @ ax[:, 1], (p - c) @ ax[:, 0]
            rest = m & (1 - cv2.dilate(b, np.ones((3, 3), np.uint8)))      # its stem: what leads away from it, no sliver along its rim
            nr, lr = cv2.connectedComponents(rest)
            away = cv2.distanceTransform(1 - b, cv2.DIST_L2, 5)
            for j in range(1, nr):
                if away[lr == j].max() < 3 * STEM * unit / scale:
                    rest[lr == j] = 0
            ry, rx = np.nonzero(rest & cv2.dilate(b, np.ones((31, 31), np.uint8)))
            ty, tx = np.nonzero(b & cv2.dilate(rest, np.ones((7, 7), np.uint8)))
            stem = len(tx) > 2 and np.hypot(np.ptp(tx), np.ptp(ty)) < 5 * STEM * unit / scale
            hull = cv2.convexHull(cv2.findNonZero(b))
            lobes = area / max(cv2.contourArea(hull), 1.0) < 0.86          # cut in deeply
            if stem:
                along = (np.array([tx.mean(), ty.mean()]) - c) @ ax[:, 1]
                lobes = lobes or abs(along) < 0.5 * min(u.max(), -u.min())      # or its stem comes in at the side of it
            if ev[1] < 1.9 * ev[0] or lobes and stem:                      # as wide as long
                if stem:
                    veins = _veins(b, np.array([tx.mean(), ty.mean()]) + 0.5, unit / scale)
                    tip = max(veins, key=lambda q: np.hypot(*(q[-1] - q[0])))[-1] if veins else c
                    out.append(Blade(np.array([[tx.mean(), ty.mean()], tip]) * scale, np.zeros((2, 2)), np.zeros(2), b, True, [q * scale for q in veins]))
                continue
            low = float((np.stack([rx, ry], 1) - c + 0.5).mean(0) @ ax[:, 1]) if len(rx) > 4 else -float((c - np.array([c[0], m.shape[0]])) @ ax[:, 1])
            if low > 0:
                u, ax = -u, np.stack([ax[:, 0], -ax[:, 1]], 1)
            at = np.arange(math.floor(u.min()), math.ceil(u.max()) + 1)
            cell = np.clip((u - at[0]).astype(int), 0, len(at) - 1)
            lo, hi = np.full(len(at), np.inf), np.full(len(at), -np.inf)
            np.minimum.at(lo, cell, v)
            np.maximum.at(hi, cell, v)
            ok = np.isfinite(lo)
            lo, hi = np.interp(at, at[ok], lo[ok]), np.interp(at, at[ok], hi[ok])
            much = max(len(at) / 16, 2)
            q = _soft(np.stack([0.5 * (lo + hi), 0.5 * (hi - lo)], 1), much, False)
            t = np.linspace(0, 1, len(at))
            q[:, 1] = np.maximum(q[:, 1], 0) * np.clip(np.minimum(t, 1 - t) / 0.10, 0, 1) ** 0.6      # they all meet at both ends
            out.append(Blade((c + at[:, None] * ax[:, 1] + q[:, :1] * ax[:, 0]) * scale, np.broadcast_to(ax[:, 0], (len(at), 2)), q[:, 1] * scale, b, stem, None))
    return out


def leaves(form, found, unit):
    out = []
    for b in found:
        if b.veins:
            ends = np.array([q[-1] for q in b.veins])
            tips, away = [0], np.hypot(*(ends - ends[0]).T)                # the great ones: the longest, then always the one whose end is farthest from theirs, so that every lobe has one
            while len(tips) < 9 and away.max() > 46 * unit:
                tips.append(int(away.argmax()))
                away = np.minimum(away, np.hypot(*(ends - ends[tips[-1]]).T))
            for i, q in enumerate(b.veins):
                great = i in tips
                p = _even(q, 3.0)
                n = len(p) if great else min(max(int(len(p) * (0.72 + 0.24 * abs(math.sin(2.4 * i + 0.7)))), 6), len(p))
                t = np.linspace(0, 1, n)
                kind = GREAT if great else DUST if i % 4 == 3 else HAIR
                out.append(Line(p[:n], None, np.clip(t / 0.05, 0, 1) * np.clip((1 - t) / 0.20, 0, 1), {GREAT: 1.5, HAIR: 0.62, DUST: 0.55}[kind] * unit, kind))
            continue
        part = 1.0 if b.stem else 0.45
        wide = 2 * float(b.half.max())
        for kind, count, half in ((GREAT, max(int(round(wide / (24 * unit))), 3), 1.5), (HAIR, max(int(wide / (4.6 * unit)), 6), 0.62), (DUST, max(int(wide / (12 * unit)), 3), 0.55)):
            for i in range(count):
                c = 1.72 * (i + 0.5) / count - 0.86                        # not on the rim: that has its own line
                if kind == GREAT:
                    c *= 0.94
                p = b.middle + c * b.half[:, None] * b.side
                p = _even(p, 3.0)
                n = len(p)
                reach = 1.0 if kind == GREAT else 0.62 + 0.38 * abs(math.sin(2.4 * i + 0.7))      # the fine ones end at different heights
                n = min(max(int(n * reach), 6), n)
                t = np.linspace(0, 1, n)
                out.append(Line(p[:n], None, part * np.clip(t / 0.05, 0, 1) * np.clip((1 - t) / 0.22, 0, 1), half * unit, kind))
    return out


def stems(form, things, found, unit, scale=2.0):
    """One bright line up every stem."""
    import cv2
    out = []
    for t in things:
        m = _filled(form, t, scale)
        for b in found:
            m &= 1 - cv2.dilate(b.mask, np.ones((3, 3), np.uint8))
        far = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        n, lab, st, _ = cv2.connectedComponentsWithStats(((far > 0) & (cv2.dilate(far, np.ones((15, 15), np.uint8)) < STEM * unit / scale)).astype(np.uint8))
        for i in range(1, n):
            x, y, w, h, area = st[i]
            if max(w, h) * scale < 60 * unit:
                continue
            part = lab[y:y + h, x:x + w] == i
            f = np.where(part, far[y:y + h, x:x + w], 0)
            across = w < h                                                  # row by row, or column by column: where the stem is the thickest
            f = f if across else f.T
            rows = np.flatnonzero(f.max(1) > 0)
            mid = (f[rows] ** 2 * np.arange(f.shape[1])).sum(1) / (f[rows] ** 2).sum(1)
            for a, b in _runs(np.abs(np.diff(mid, prepend=mid[0])) < 3.0):
                if (b - a) * scale > 60 * unit:
                    q = np.stack([mid[a:b], rows[a:b]], 1) if across else np.stack([rows[a:b], mid[a:b]], 1)
                    p = _even(_soft((q + (x + 0.5, y + 0.5)) * scale, 8, False), 4.0)
                    out.append(Line(p, None, _taper(len(p), 0.08), 1.6 * unit, GREAT))
    return out


def tone(form, relief, things, unit=None):
    import cv2
    rows, cols = relief.part.shape
    out = np.full((rows, cols), -1.0, np.float32)
    for b in blades(form, things or [], unit or form.size[0] / 1920.0):
        ys, xs = np.nonzero(cv2.resize(b.mask, (cols, rows), interpolation=cv2.INTER_NEAREST))
        p = (np.stack([xs, ys], 1) + 0.5) * form.step
        axis = b.middle[-1] - b.middle[0]
        out[ys, xs] = np.clip((p - b.middle[0]) @ axis / max(axis @ axis, 1e-9), 0, 1)
    return out


def outlines(form, things, found, unit):
    """The map's own outlines. Leaves shine most; where the picture ends there is no rim."""
    out, (W, H) = [], form.size
    for t in things:
        for ring in t:
            p = np.asarray(ring, float)
            if len(p) < 6 or np.hypot(*np.ptp(p, axis=0)) < 46 * unit:
                continue
            p = _even(np.concatenate([p, p[:1]]), 3.0)[:-1]
            p = _soft(p, 3.2 * unit, True)
            p = np.concatenate([p, p[:1]])
            x, y = np.clip((p / 2).astype(int), 0, (int(W) // 2 - 1, int(H) // 2 - 1)).T
            leaf = np.zeros(len(p))
            for b in found:
                if b.stem:
                    leaf = np.maximum(leaf, b.mask[np.minimum(y, b.mask.shape[0] - 1), np.minimum(x, b.mask.shape[1] - 1)])
            r = min(8, len(p) // 3)
            leaf = np.clip(np.convolve(np.pad(leaf, r, mode="wrap"), np.ones(2 * r + 1) / (2 * r + 1), "valid") * 2, 0, 1)
            inside = np.minimum.reduce([p[:, 0], p[:, 1], W - p[:, 0], H - p[:, 1]])
            much = (0.34 + 0.66 * leaf) * np.clip((inside - 5) / 12, 0, 1)
            out.append(Line(p, None, much, 1.9 * unit, RIM))
    return out


def rims(form, r, unit):
    out = []
    import cv2
    many = np.bincount(r.part.ravel())
    for i in np.flatnonzero(many * form.step ** 2 > (26 * unit) ** 2):
        if i == 0:
            continue
        ys, xs = np.nonzero(r.part == i)
        y0, x0 = ys.min(), xs.min()
        m = cv2.morphologyEx((r.part[y0:ys.max() + 1, x0:xs.max() + 1] == i).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        front = np.where(r.part[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] == i, r.edge[y0:y0 + m.shape[0], x0:x0 + m.shape[1]], 0)      # its own: what lies behind has no rim there
        front = np.clip(cv2.GaussianBlur(front, (0, 0), 1.2) * 1.8, 0, 1).astype(np.float32)
        for p in _borders(m, form.step, 60 * unit):
            p = np.concatenate([p, p[:1]])
            much = _look(front, p, form.step)
            p = p + np.array([x0, y0]) * form.step
            much = np.convolve(np.pad(much, 4, mode="wrap"), np.ones(9) / 9, "valid")
            much = np.clip((much - 0.25) / 0.35, 0, 1)
            for a, b in _runs(much > 0.02):
                if (b - a) * 4 > 40 * unit:
                    out.append(Line(p[a:b], None, much[a:b] * _taper(b - a, min(0.2, 6 / (b - a))), 2.4 * unit, RIM))
    return out


def folds(form, r, unit, off=None, seed=3):
    """Every line starts somewhere on a thing and runs both ways along the flow until the thing ends; then only those stay that keep their distance. off: cells to leave alone."""
    import cv2
    rng = np.random.default_rng(seed)
    f, step = r.flow, form.step
    strong = np.hypot(f[..., 0], f[..., 1])
    on = (r.height > OUT) & (strong > 0.12) & (np.abs(r.edge) < 0.75) & (r.part > 0)
    if off is not None:
        on &= ~off
    many = np.bincount(r.part.ravel())
    on &= (many * step ** 2 > (26 * unit) ** 2)[r.part]
    if not on.any():
        return []
    way = np.where(strong[..., None] > 0, f / np.maximum(strong, 1e-6)[..., None], 0)
    out, go = [], 3.0
    H, W = r.part.shape
    room = np.zeros((int(max(form.size[1], H * step)) // 2 + 2, int(max(form.size[0], W * step)) // 2 + 2), np.uint8)      # half size: where a line may not go any more. (The cells may reach a little past the picture)
    for kind, apart, long_, wide in FOLDS:
        if kind == FEATHER:
            room[:] = 0                                                    # the fine ones may run beside the great ones, not on them
            for l in out:
                cv2.polylines(room, [np.round(l.at / 2 * 8).astype(np.int32)], False, 1, max(int(5 * unit), 1), cv2.LINE_8, 3)
        apart, long_, wide = apart * unit, long_ * unit, wide * unit
        cell = max(int(0.8 * apart / step), 1)
        ys, xs = np.nonzero(on[cell // 2::cell, cell // 2::cell])
        ys, xs = ys * cell + cell // 2, xs * cell + cell // 2
        p0 = np.stack([xs, ys], 1) * step + step * rng.uniform(0.2, 0.8, (len(xs), 2))
        order = rng.permutation(len(p0))
        p0, own = p0[order], r.part[ys[order], xs[order]]
        n = int(0.5 * long_ / go)
        sides = []
        for sign in (1, -1):                                               # all of them at once
            p, alive, track = p0.copy(), np.ones(len(p0), bool), []
            last = sign * way[ys[order], xs[order]]
            for _ in range(n):
                d = _look(way.astype(np.float32), p + 0.5 * go * last, step)
                d = np.where((d * last).sum(1, keepdims=True) < 0, -d, d)
                k = np.linalg.norm(d, axis=1, keepdims=True)
                d = np.where(k > 0.3, d / np.maximum(k, 1e-6), last)
                q = p + go * d
                X, Y = (q[:, 0] / step).astype(int), (q[:, 1] / step).astype(int)
                fine = (X >= 0) & (Y >= 0) & (X < W) & (Y < H)
                X, Y = np.clip(X, 0, W - 1), np.clip(Y, 0, H - 1)
                alive &= fine & (r.part[Y, X] == own) & (r.height[Y, X] > 0.5 * OUT) & (np.abs(r.edge[Y, X]) < 0.75) & ((d * last).sum(1) > 0.7)
                p, last = np.where(alive[:, None], q, p), d
                track.append(np.where(alive[:, None], p, np.nan))
            sides.append(np.stack(track, 1))
        for i in range(len(p0)):
            a, b = (s[i][~np.isnan(s[i][:, 0])] for s in sides)
            p = np.concatenate([b[::-1], p0[i:i + 1], a])
            free = room[(p[:, 1] / 2).astype(int), (p[:, 0] / 2).astype(int)] == 0
            mid = len(b)
            if not free[mid]:
                continue
            lo, hi = next((x, y) for x, y in _runs(free) if x <= mid < y)
            p = p[lo:hi]
            if len(p) * go < (0.4 if kind == GREAT else 0.22) * long_:
                continue
            cv2.polylines(room, [np.round(p / 2 * 8).astype(np.int32)], False, 1, max(int(round(0.88 * apart)), 1), cv2.LINE_8, 3)
            p = _soft(p, 3, False)
            much = _taper(len(p), 0.5) * np.clip(_look(strong, p, step) * 2.6, 0, 1)
            out.append(Line(p, None, much, wide, kind))
    return out


def heights(form, r, unit, lines=9):
    import cv2
    m = r.height > OUT
    if not m.any():
        return []
    top = float(np.percentile(r.height[m], 97))
    soft = cv2.GaussianBlur(r.height, (0, 0), 1.5)
    inner = cv2.erode((np.asarray(form.data[..., 2]) > 0.5).astype(np.uint8), np.ones((9, 9), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    calm = (np.clip(1 - 3 * np.abs(r.edge), 0, 1) * inner).astype(np.float32)          # not at steps, there it is a rim; nor where the measurement ends
    out = []
    for h in top * np.linspace(0, 1, lines + 1)[1:] ** 1.6:                  # closer together near the wall, where the folds are
        for p in _borders(soft > h, form.step, 90 * unit):
            p = np.concatenate([p, p[:1]])
            much = _look(calm, p, form.step)
            for a, b in _runs(much > 0.1):
                if (b - a) * 4 > 46 * unit:
                    out.append(Line(p[a:b], None, much[a:b] * _taper(b - a, 0.25), 0.9 * unit, HEIGHT))
    return out


def threads(form, r, unit, walls=None, count=13, seed=5):
    """Over the wall as if nothing stood before it. `z` is the thread's own distance, on the wall, also where it is hidden."""
    import cv2
    W, H = form.size
    z = np.asarray(form.data[..., 0], np.float32)
    here = np.asarray(form.data[..., 2]) > 0.5
    bare = here & (r.height < OUT)
    if bare.mean() < 0.03:
        return []
    small = 8                                                              # the wall's own distance everywhere, also behind things: from what is seen of it round them
    zs = np.where(bare, z, 0)[: z.shape[0] // small * small, : z.shape[1] // small * small]
    b = bare[: zs.shape[0], : zs.shape[1]].astype(np.float32)
    pool = lambda a: a.reshape(a.shape[0] // small, small, -1, small).mean((1, 3)).astype(np.float32)
    num, den = pool(zs), pool(b)
    wall, sure = np.zeros_like(num), np.zeros_like(num)
    for s in (1.0, 3.0, 9.0, 27.0, 80.0):
        a, c = cv2.GaussianBlur(num, (0, 0), s), cv2.GaussianBlur(den, (0, 0), s)
        w = (1 - sure) * np.clip(c * 8, 0, 1)
        wall += w * a / np.maximum(c, 1e-6)
        sure += w
    wall = cv2.resize(wall / np.maximum(sure, 1e-6), (z.shape[1], z.shape[0]), interpolation=cv2.INTER_CUBIC)
    hidden = (here & (z < wall * (1 - BEFORE)) & (r.height > OUT)).astype(np.float32)
    seen = 1 - np.clip(cv2.GaussianBlur(hidden, (0, 0), 0.8) * 2 - 0.4, 0, 1)
    seen *= cv2.erode(here.astype(np.uint8), np.ones((3, 3), np.uint8))
    rng, out = np.random.default_rng(seed), []
    x = np.arange(0, W + 1, 5.0)
    for k in range(count):
        y = H * (k + 0.5) / count
        w = H / count
        a, b_, c = rng.uniform(0, 2 * math.pi, 3)
        p = np.stack([x, y + 0.62 * w * np.sin(2 * math.pi * x / W * 1.5 + a) + 0.25 * w * np.sin(2 * math.pi * x / W * 4 + b_) + 0.35 * w * np.sin(2 * math.pi * x / W * 0.7 + c)], 1)
        p = np.clip(p, 0, (W - 1, H - 1))
        out.append(Line(p, _look(wall, p, form.step), _look(seen.astype(np.float32), p, form.step), 1.5 * unit, THREAD))
    return out


def table(form, lines):
    """The rows for the graphics card (see above), float32."""
    z = np.asarray(form.data[..., 0], np.float32)
    rng, rows, total = np.random.default_rng(11), [], 0
    for l in lines:
        n = len(l.at)
        if n < 2:
            continue
        far = l.z if l.z is not None else _look(z, l.at, form.step)
        if l.kind == RIM and n > 12:                                       # an outline lies on the step itself: the distance of the thing, not now and then of what is behind it
            import cv2
            ring = np.hypot(*(l.at[0] - l.at[-1])) < 2
            q = np.pad(far, 24, mode="wrap" if ring and n > 24 else "edge").astype(np.float32)
            q = cv2.GaussianBlur(cv2.erode(q[None], np.ones((1, 9), np.uint8)), (25, 1), 5.0)[0]
            far = q[24:-24]
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(l.at, axis=0).T))])
        t = np.empty((n - 1, len(COLUMNS)), np.float32)
        t[:, 0:2], t[:, 2:4], t[:, 4], t[:, 5], t[:, 6], t[:, 7], t[:, 8] = l.at[:-1], l.at[1:], far[:-1], far[1:], s[:-1], s[1:], s[-1]
        t[:, 9], t[:, 10], t[:, 11], t[:, 12], t[:, 13] = l.much[:-1], l.much[1:], l.wide, l.kind, rng.random()
        rows.append(t[(t[:, 9] > 0.004) | (t[:, 10] > 0.004)])
        total += len(rows[-1])
        if total >= MOST:
            break
    return np.concatenate(rows)[:MOST] if rows else np.zeros((0, len(COLUMNS)), np.float32)


def strokes(form, r, things=None):
    unit = form.size[0] / 1920.0
    things = [t for t in (things or []) if t]
    found = blades(form, things, unit)
    off = None
    if found:
        import cv2
        off = cv2.resize(cv2.dilate(np.maximum.reduce([b.mask for b in found]), np.ones((5, 5), np.uint8)), r.part.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    round_ = outlines(form, things, found, unit) if things else rims(form, r, unit)
    return table(form, round_ + leaves(form, found, unit) + stems(form, things, found, unit) + threads(form, r, unit) + heights(form, r, unit, 5) + folds(form, r, unit, off))
