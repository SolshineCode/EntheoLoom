"""A surface cut to a free shape: closed curves with holes, for leaves, stems and whatever else four or eight corners cannot follow.

`cut` is an optional field of a surface: {"rings": [[[x, y], ...], ...], "off": false}. The points are projector pixels, y down. A place
lies inside when an odd number of rings go round it, so a ring inside another is a hole. It cuts what the surface would show anyway
(its corners, its outline, its grid stay as they are); without the field nothing of this is used and nothing is drawn differently.

    clean(raw, output)              a normalised copy; ValueError says what is wrong
    raster(cut, output, fb)         the coverage picture (h, w) uint8 of a window, rows from the bottom as OpenGL has them
    inside(cut, x, y)               for picking
    moved(cut, dx, dy)
    edit(cut, op, c)                move, add or remove a point, remove a ring: a new cut, or None when it cannot be done"""
import math

MAX_RINGS, MAX_POINTS = 48, 1500
FINE = 4                       # sub-steps per pixel of the coverage picture's edge


def clean(raw, output):
    if not isinstance(raw, dict) or not isinstance(raw.get("rings"), list):
        raise ValueError("'cut' must hold a list of 'rings'")
    if not 1 <= len(raw["rings"]) <= MAX_RINGS:
        raise ValueError(f"a cut-out has 1..{MAX_RINGS} rings")
    out, n = [], 0
    lo, hi = (-0.5 * output[0], -0.5 * output[1]), (1.5 * output[0], 1.5 * output[1])
    for ring in raw["rings"]:
        if not isinstance(ring, (list, tuple)) or len(ring) < 3:
            raise ValueError("a ring needs three points or more")
        n += len(ring)
        if n > MAX_POINTS:
            raise ValueError(f"a cut-out has at most {MAX_POINTS} points")
        pts = []
        for p in ring:
            if not isinstance(p, (list, tuple)) or len(p) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in p):
                raise ValueError("a ring's points are pairs of numbers")
            if not (lo[0] <= p[0] <= hi[0] and lo[1] <= p[1] <= hi[1]):
                raise ValueError("a ring reaches too far outside the picture")
            pts.append([round(float(p[0]), 2), round(float(p[1]), 2)])
        out.append(pts)
    off = raw.get("off", False)
    if not isinstance(off, bool):
        raise ValueError("'off' must be true or false")
    return dict(rings=out, off=off)


def active(surface):
    c = surface.get("cut")
    return bool(c and not c["off"])


def box(cut):
    pts = [p for r in cut["rings"] for p in r]
    return min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)


def inside(cut, x, y):
    odd = False
    for r in cut["rings"]:
        for k, (bx, by) in enumerate(r):
            ax, ay = r[k - 1]
            if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
                odd = not odd
    return odd


def moved(cut, dx, dy):
    return dict(cut, rings=[[[round(x + dx, 2), round(y + dy, 2)] for x, y in r] for r in cut["rings"]])


def raster(cut, output, fb):
    """Anti-aliased coverage by even-odd filling: exact along a line, FINE lines a pixel."""
    import numpy as np
    w, h = int(fb[0]), int(fb[1])
    k = np.array([w / output[0], h / output[1] * FINE])
    a = [np.asarray(r, float) * k for r in cut["rings"]]
    b = np.concatenate([np.roll(r, -1, axis=0) for r in a])
    a = np.concatenate(a)
    up = a[:, 1] > b[:, 1]
    a[up], b[up] = b[up].copy(), a[up].copy()
    # the middle of a line decides: an edge crosses the lines from ceil(y0 - 1/2) up to ceil(y1 - 1/2)
    r0, r1 = (np.clip(np.ceil(v[:, 1] - 0.5), 0, h * FINE).astype(int) for v in (a, b))
    n = r1 - r0
    out = np.zeros((h, w), np.uint8)
    if n.sum() == 0:
        return out
    e = np.repeat(np.arange(len(a)), n)
    row = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + r0[e]
    x = np.clip(a[e, 0] + (b[e, 0] - a[e, 0]) * (row + 0.5 - a[e, 1]) / (b[e, 1] - a[e, 1]), 0.0, w)
    o = np.lexsort((x, row))
    row, x = row[o] // FINE, x[o]
    sign = np.where(np.arange(len(x)) % 2 == 0, -1.0, 1.0)              # on each line the crossings come in pairs: from here, to there
    top, bottom = int(row.min()), int(row.max()) + 1
    full = np.floor(x).astype(int)
    size = (bottom - top) * (w + 1)
    at = (row - top) * (w + 1) + full
    part = np.bincount(at, sign * (x - full), size).reshape(-1, w + 1)
    whole = np.bincount(at, sign, size).reshape(-1, w + 1)
    c = part + np.cumsum(whole[:, ::-1], axis=1)[:, ::-1] - whole
    out[top:bottom] = np.rint(np.clip(c[:, :w] / FINE, 0, 1) * 255)
    return out[::-1]


OPS = ("move", "add", "del", "ring_del", "on")


def edit(cut, op, c):
    """One change by hand: ring `r`, point `i`. add puts a point in the middle of the side after i."""
    if op == "on":
        return dict(cut, off=not c["on"])
    r, rings = c["r"], [list(map(list, q)) for q in cut["rings"]]
    if r >= len(rings):
        return None
    if op == "ring_del":
        rings.pop(r)
        return dict(cut, rings=rings) if rings else None
    ring, i = rings[r], c["i"]
    if i >= len(ring):
        return None
    if op == "move":
        ring[i] = [round(float(c["x"]), 2), round(float(c["y"]), 2)]
    elif op == "add":
        if sum(map(len, rings)) >= MAX_POINTS:
            return None
        a, b = ring[i], ring[(i + 1) % len(ring)]
        ring.insert(i + 1, [round((a[0] + b[0]) / 2, 2), round((a[1] + b[1]) / 2, 2)])
    elif op == "del":
        if len(ring) <= 3:
            return None
        ring.pop(i)
    return dict(cut, rings=rings)


def signed(cover):
    """How far inside the edge each pixel lies (negative outside), in pixels, float32: exact to a small part of a pixel, so that an inset or a
    light along the edge is as smooth as the edge itself. From each pixel to the nearest edge pixel, and from there by how much of that one is
    covered. Without OpenCV everything counts as far in or far out: the shape is drawn, its edge gets no light of its own."""
    import numpy as np
    c = np.ascontiguousarray(cover).astype(np.float32) / 255.0
    try:
        import cv2
    except ImportError:
        return np.where(c > 0, 255.0, -255.0).astype(np.float32)
    outside = c <= 0.0
    beside = cv2.dilate(outside.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    edge = ((c > 0) & (c < 1)) | ((c >= 1.0) & beside)
    if not edge.any():
        return np.where(outside, -255.0, 255.0).astype(np.float32)
    _, lab = cv2.distanceTransformWithLabels((~edge).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(edge)                                          # the nearest edge pixel is known; its distance is measured exactly
    at = np.zeros((int(lab.max()) + 1, 3), np.float32)
    at[lab[edge]] = np.stack([xs, ys, c[edge] - 0.5], 1)
    near = at[lab]
    y, x = np.mgrid[0:c.shape[0], 0:c.shape[1]].astype(np.float32)
    d, part = np.hypot(x - near[..., 0], y - near[..., 1]), near[..., 2]
    s = np.where(edge, part, np.where(outside, -d + part, d + part)).astype(np.float32)
    return cv2.GaussianBlur(s, (0, 0), 0.9)                            # the steps between neighbouring edge pixels
