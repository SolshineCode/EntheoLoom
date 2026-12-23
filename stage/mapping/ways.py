"""What a look needs to know about the inside of a thing: the way light would take through it from its foot, and its leaves.

One picture for all things of a mapping, half the output's size, four numbers a pixel:
    way      output px from the thing's lowest point through the thing itself (up the stem, then out along the leaf), never through the air
    along    0 at a leaf's base, 1 at its tip            across   the distance from its middle line, in leaf lengths, signed
    leaf     0 a stem or another thin part; 1, 2, 3 ... the leaves, or a whole plain thing such as a cushion

Worked out in nearfield's worker, never in the render thread. All heavy steps are OpenCV's, which leave Python free for the show.
Without OpenCV there is no such picture and the things keep the film.
"""
import math

HALF, CELL = 2, 2              # output px per pixel of the picture; its pixels per cell of the way
PAD = 10                       # pixels kept round a thing
FEW = 160                      # pixels: smaller wide parts are no leaves
FAR_STEPS = 4000


def _way(mask, cv2, np):
    """Steps from the foot through the mask, in its pixels; parts that are not joined start at their own lowest point, as if light arrived there."""
    h, w = mask.shape
    out = np.zeros((h, w), np.float32)
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, label, stats, _ = cv2.connectedComponentsWithStats(joined)
    foot = {}
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        row = np.nonzero(label[y + bh - 1, x:x + bw] == i)[0]
        foot[i] = (x + int(row[len(row) // 2]), y + bh - 1)
    if not foot:
        return out
    root = max(foot.values(), key=lambda p: p[1])
    ball = [cv2.getStructuringElement(s, (3, 3)) for s in (cv2.MORPH_RECT, cv2.MORPH_CROSS)]
    for i, (fx, fy) in foot.items():
        x, y, bw, bh, area = stats[i]
        part = np.pad((label[y:y + bh, x:x + bw] == i).astype(np.uint8), 1)
        seen = np.zeros_like(part)
        seen[fy - y + 1, fx - x + 1] = 1
        steps, had = np.zeros(part.shape, np.float32), 1
        for k in range(FAR_STEPS):                                    # a wave through the part; its last pixel arrives last
            steps += part - seen
            seen = cv2.min(cv2.dilate(seen, ball[k & 1]), part)
            if k % 8 == 7:
                now = cv2.countNonZero(seen)
                if now == had:
                    break
                had = now
        steps = steps[1:-1, 1:-1] + math.hypot(fx - root[0], fy - root[1])
        on = label[y:y + bh, x:x + bw] == i
        out[y:y + bh, x:x + bw][on] = steps[on]
    return out


def _smooth(a, mask, sigma, cv2, np):
    """Blurred within the mask, and carried a little beyond its edge."""
    m = mask.astype(np.float32)
    top, low = cv2.GaussianBlur(a * m, (0, 0), sigma), cv2.GaussianBlur(m, (0, 0), sigma)
    return np.where(low > 1e-3, top / np.maximum(low, 1e-3), 0.0).astype(np.float32)


def _leaves(mask, way, first, cv2, np):
    """(along, across, leaf number) of each pixel of one thing."""
    h, w = mask.shape
    thick = float(cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5).max())
    r = int(min(max(round(0.3 * thick), 3), 11))
    wide = cv2.morphologyEx(np.pad(mask, r + 1), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))[r + 1:-r - 1, r + 1:-r - 1]
    n, label, stats, mid = cv2.connectedComponentsWithStats(wide)
    most = max(float((way * mask).max()), 1.0)
    along, across, leaf = way / most, np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    frames = {}

    def put(where, number):
        c, axis, lo, length = frames[number]
        dx, dy = xx[where] - c[0], yy[where] - c[1]
        along[where] = (dx * axis[0] + dy * axis[1] - lo) / length
        across[where] = (dy * axis[0] - dx * axis[1]) / length
        leaf[where] = number
    grow = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    for i in sorted(range(1, n), key=lambda i: -stats[i][4]):
        if stats[i][4] < FEW:
            continue
        ys, xs = np.nonzero(label == i)
        g = way[ys, xs]
        near = g <= np.percentile(g, 4)
        base = np.array([xs[near].mean(), ys[near].mean()])
        c = np.array(mid[i])
        p = np.stack([xs, ys], 1) - c
        size, axes = np.linalg.eigh(p.T @ p / len(p))
        axis = axes[:, 1]
        if size[1] < 2.2 * size[0] and np.hypot(*(c - base)) > 1:      # as wide as long: it grows away from its base
            axis = (c - base) / np.hypot(*(c - base))
        if axis @ (c - base) < 0:
            axis = -axis
        t = p @ axis
        lo, hi = np.percentile(t, 0.5), np.percentile(t, 99.5)
        length = max(hi - lo, 1.0)
        mine = (cv2.dilate((label == i).astype(np.uint8), grow) > 0) & (leaf == 0)
        first += 1
        frames[first] = (c, axis, lo, length)
        put(mine, first)
    n, label, stats, _ = cv2.connectedComponentsWithStats(((leaf == 0) & (mask > 0)).astype(np.uint8))
    for i in range(1, n):                                             # the thin tip of a leaf is the leaf's, not a stem's
        if stats[i][4] < 2 * FEW and frames:
            beside = leaf[cv2.dilate((label == i).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0]
            beside = beside[beside > 0]
            if len(beside) and len(set(beside.tolist())) == 1:
                put(label == i, int(beside[0]))
    return along, across, leaf, first


def build(output, parts):
    """The picture (rows from the bottom, as OpenGL has them) for nearfield.rings' parts, or None without things or OpenCV."""
    things = [rs for _, kind, rs in parts if kind == "thing"]
    if not things:
        return None
    import numpy as np
    try:
        import cv2
    except ImportError:
        return None
    h, w = math.ceil(output[1] / HALF), math.ceil(output[0] / HALF)
    out, taken, first = np.zeros((h, w, 4), np.float32), np.zeros((h, w), np.uint8), 0
    for rs in things:
        curves = [np.rint((np.asarray(r, float) / HALF - 0.5) * 256).astype(np.int32) for r in rs]
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, curves, 1, cv2.LINE_8, 8)
        ys, xs = np.nonzero(mask)
        if len(xs) < 12:
            continue
        x0, x1, y0, y1 = max(xs.min() - PAD, 0), min(xs.max() + PAD + 1, w), max(ys.min() - PAD, 0), min(ys.max() + PAD + 1, h)
        m = mask[y0:y1, x0:x1]
        mh, mw = m.shape
        coarse = (cv2.resize(m.astype(np.float32), (math.ceil(mw / CELL), math.ceil(mh / CELL)), interpolation=cv2.INTER_AREA) > 0.2).astype(np.uint8)
        steps = _way(coarse, cv2, np)
        steps = _smooth(steps, coarse, 1.6, cv2, np)
        way = cv2.resize(steps, (mw, mh), interpolation=cv2.INTER_LINEAR) * CELL * HALF * 1.03       # a wave of squares and crosses runs a little ahead
        along, across, leaf, first = _leaves(m, way, first, cv2, np)
        old, own = taken[y0:y1, x0:x1], m > 0
        rim = (cv2.dilate(m, np.ones((7, 7), np.uint8)) > 0) & ~own & (old == 0)                      # what linear filtering reaches past the edge
        near = [_smooth(a, own, 2.0, cv2, np) for a in (along, across)]
        part = out[y0:y1, x0:x1]
        part[own] = np.stack([way, along, across, leaf], -1)[own]
        big = cv2.dilate(leaf, np.ones((7, 7), np.uint8))
        part[rim] = np.stack([way, near[0], near[1], big], -1)[rim]
        old[own] = 1
    return out[::-1].copy()
