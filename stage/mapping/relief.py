"""What a measured form is like at every cell: how far it stands out from the wall, which way it faces, which way it runs, where one thing stands before another, and how thick things are.
For looks that are drawn along real things (neon with depth, illusions). Numbers only, no graphics: `relief(form)` in a thread of its own, once a scan.

    form    stage.mapping.forms.Form: rows from the top, a cell is `step` projector px; the lens at the origin, x right, y down, z forward; 1 is the middle distance
    walls   [(normal, a point), ...] of the room (stage.mapping.blocks.Geometry.walls), the normals into the room; without them the wall is the far background round each thing

All arrays are float32 on the form's own cells, finite everywhere, and 0 where nothing was measured (`here` below 0.5):

    height  how far the spot stands before the wall behind it, 0 on the wall
    normal  (.., 3) unit length, towards the lens (z below 0). Smoothed within a thing and never across its edge
    flow    (.., 2) the way the form runs in the picture, x right, y down: along a stem, a fold, a pot's side, the length of a leaf. Its length 0..1 says how clear that is.
            A form runs both ways: the sign is the same within a thing and means nothing else
    edge    at a step in depth: above 0 on the side that is in front, below 0 on the one that is hidden behind it, 1 at the step, gone after SOFT cells
    thick   about how deep a thing goes behind its visible face: as much as it is wide where it is round, little where it is flat; never more than its height
    part    int32: the number of the thing, 0 none; a thing ends at a step in depth"""
from typing import NamedTuple

import numpy as np

WIDE = 34                      # px of a 1920 picture: over how wide a place the flow of a large thing is looked for
BENT = 2.0                     # bent less than this (1 over the radius) is flat, or the scan's own noise
STEP = 0.022                   # of the distance: a larger step between two cells is an edge
SOFT = 5                       # cells: how far an edge is told
FLAT = 0.10                    # how thick a flat thing is, of its width


class Relief(NamedTuple):
    height: object
    normal: object
    flow: object
    edge: object
    thick: object
    part: object


def _shift(a, axis, by):
    """a, moved by one cell; what comes in from outside is the border itself."""
    out = np.roll(a, by, axis)
    at = [slice(None)] * a.ndim
    frm = list(at)
    at[axis], frm[axis] = (0, 0) if by > 0 else (-1, -1)
    out[tuple(at)] = a[tuple(frm)]
    return out


def _ties(z, m):
    """For the four neighbours (left, right, above, below): 1 where both cells belong to the same surface."""
    out = []
    for axis, by in ((1, 1), (1, -1), (0, 1), (0, -1)):
        o, mo = _shift(z, axis, by), _shift(m, axis, by)
        out.append(((np.abs(o - z) < STEP * np.minimum(z, o)) & m & mo).astype(np.float32))
    return out


_WAYS = ((1, 1), (1, -1), (0, 1), (0, -1))


def _spread(a, ties, times, much=0.2):
    """a, smoothed within its surface only."""
    deep = a.ndim == 3
    for _ in range(times):
        add = 0.0
        for (axis, by), t in zip(_WAYS, ties):
            t = t[..., None] if deep else t
            add = add + t * (_shift(a, axis, by) - a)
        a = a + much * add
    return a


def _wide(a, part, much):
    """a, smoothed widely within each thing; what is small for that has been smoothed enough."""
    import cv2
    out = a.astype(np.float32)
    many = np.bincount(part.ravel())
    for i in np.flatnonzero(many > (5 * much) ** 2):
        if i:
            m = part == i
            ys, xs = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
            at = np.s_[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
            m = m[at].astype(np.float32)
            soft = cv2.GaussianBlur(a[at].astype(np.float32) * m[..., None], (0, 0), much, borderType=cv2.BORDER_CONSTANT)
            out[at] = np.where(m[..., None] > 0, soft / np.maximum(cv2.GaussianBlur(m, (0, 0), much, borderType=cv2.BORDER_CONSTANT), 1e-3)[..., None], out[at])
    return out


def _slope(a, ties):
    """(d/dx, d/dy) of a, taken only from neighbours on the same surface."""
    out = []
    for i in (0, 2):
        (axis, back), (_, on) = _WAYS[i], _WAYS[i + 1]
        t0, t1 = ties[i], ties[i + 1]
        if a.ndim == 3:
            t0, t1 = t0[..., None], t1[..., None]
        out.append((t0 * (a - _shift(a, axis, back)) + t1 * (_shift(a, axis, on) - a)) / np.maximum(t0 + t1, 1.0))
    return out


def _parts(m, ties):
    """Numbers for what hangs together."""
    import cv2
    inner = m & (ties[0] + ties[1] + ties[2] + ties[3] > 3.5)              # a cell at an edge belongs to nobody at first
    _, lab = cv2.connectedComponents(inner.astype(np.uint8), connectivity=4)
    lab = lab.astype(np.int32)
    for _ in range(3):
        for (axis, by), t in zip(_WAYS, ties):
            o = _shift(lab, axis, by)
            lab = np.where((lab == 0) & m & (t > 0), o, lab)
    alone = m & (lab == 0)
    if alone.any():
        _, more = cv2.connectedComponents(alone.astype(np.uint8), connectivity=8)
        lab = np.where(alone, more + lab.max(), lab)
    return lab


def _behind(P, z, m, walls, step):
    """The height over the walls, or over the far background when there are none."""
    if walls:
        ray = P / np.maximum(np.linalg.norm(P, axis=-1, keepdims=True), 1e-9)
        best, high = np.full(z.shape, np.inf), np.zeros(z.shape)
        for n, p in walls:                                               # which wall is behind it: the first one its ray meets
            n, p = np.asarray(n, float), np.asarray(p, float)
            down = ray @ n
            t = np.where(down < -1e-6, float(p @ n) / np.where(down < -1e-6, down, -1.0), np.inf)
            t = np.where(t > 0, t, np.inf)
            near = t < best
            best, high = np.where(near, t, best), np.where(near, (P - p) @ n, high)
        return np.maximum(high, 0.0)
    import cv2
    k = 2 * max(int(0.09 * z.shape[1]), 8) + 1
    far = np.where(m, z, 0.0).astype(np.float32)
    far = cv2.dilate(far, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    far = cv2.GaussianBlur(far, (0, 0), k / 6)
    return np.maximum(far - z, 0.0)


def relief(form, walls=None):
    import cv2
    z, m = np.asarray(form.data[..., 0], np.float32), np.asarray(form.data[..., 2]) > 0.5
    rows, cols = z.shape
    x = ((np.arange(cols) + 0.5) * form.step - form.centre[0]) / form.focal
    y = ((np.arange(rows) + 0.5) * form.step - form.centre[1]) / form.focal
    ray = np.stack([*np.broadcast_arrays(x[None, :], y[:, None]), np.ones((rows, cols))], -1)
    ties = _ties(z, m)
    calm = _spread(z.astype(np.float64), ties, 12)                       # the scan's own noise, not the form
    P = ray * calm[..., None]
    # which way it faces
    dx, dy = _slope(P, ties)
    n = np.cross(dy, dx)
    long_ = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.where(long_ > 1e-12, n / np.maximum(long_, 1e-12), -ray / np.linalg.norm(ray, axis=-1, keepdims=True))
    n = np.where((n * ray).sum(-1, keepdims=True) > 0, -n, n)
    n = _spread(n, ties, 10)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    part = _parts(m, ties)
    high = _behind(P, calm, m, walls, form.step)
    # which way it runs: where the facing changes least; what is flat takes it from what is not, and from the length of the thing
    nx, ny = _slope(n, ties)
    size = calm * form.step / form.focal                                 # a cell, in the world
    J = np.stack([(nx * nx).sum(-1), (nx * ny).sum(-1), (ny * ny).sum(-1)], -1) / size[..., None] ** 2
    count = np.bincount(part.ravel())
    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float64)
    many = np.maximum(count, 1)
    mean = lambda a: np.bincount(part.ravel(), a.ravel(), len(count)) / many
    cx, cy = mean(xx), mean(yy)
    dx_, dy_ = xx - cx[part], yy - cy[part]
    cxx, cxy, cyy = mean(dx_ * dx_), mean(dx_ * dy_), mean(dy_ * dy_)
    turn = 0.5 * np.arctan2(2 * cxy, cxx - cyy)
    ax, ay = np.cos(turn), np.sin(turn)                                  # the long axis of each thing
    lean = np.sqrt((cxx - cyy) ** 2 + 4 * cxy ** 2) / np.maximum(cxx + cyy, 1e-9)
    J = _spread(J, ties, 40)
    much = J[..., 0] + J[..., 2]                                         # here, for how thick a thing is
    big = _wide(J, part, WIDE * form.size[0] / 1920 / form.step)
    all_ = big[..., 0] + big[..., 2]
    bent = all_ / (all_ + BENT ** 2)
    prior = np.stack([ay * ay, -ax * ay, ax * ax], -1)[part] * lean[part][..., None]
    J = big / np.maximum(all_, 1e-9)[..., None] * bent[..., None] + 0.6 * prior * (1 - bent)[..., None]
    a, b, c = J[..., 0], J[..., 1], J[..., 2]
    across = 0.5 * np.arctan2(2 * b, a - c)
    fx, fy = -np.sin(across), np.cos(across)
    clear = np.sqrt((a - c) ** 2 + 4 * b * b)
    sign = np.where(fx * ax[part] + fy * ay[part] < 0, -1.0, 1.0)
    clear = np.clip(clear, 0, 1)
    flow = np.stack([fx, fy], -1) * (sign * clear)[..., None]
    # steps in depth
    front, hidden = np.zeros((rows, cols), np.uint8), np.zeros((rows, cols), np.uint8)
    for (axis, by), t in zip(_WAYS, ties):
        o, mo = _shift(calm, axis, by), _shift(m, axis, by)
        jump = (t == 0) & m & mo & (np.abs(o - calm) > 0)
        front |= (jump & (calm < o)).astype(np.uint8)
        hidden |= (jump & (calm > o)).astype(np.uint8)
    told = lambda a: np.clip(1.0 - cv2.distanceTransform(1 - a, cv2.DIST_L2, 3) / SOFT, 0, 1) if a.any() else np.zeros((rows, cols))
    f_, h_ = told(front), told(hidden)
    edge = np.where(f_ >= h_, f_, -h_)
    # how thick: the largest circle round a spot that stays in the thing, and how round the thing is there
    inside = (part > 0) & (front == 0) & (hidden == 0)
    half = cv2.distanceTransform(np.pad(inside.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    wide = half.copy()
    for r in range(2, int(min(half.max(), 60)) + 1):                      # the largest circle within the thing that covers the spot: its sides are as wide as its middle
        near = cv2.distanceTransform((half < r).astype(np.uint8), cv2.DIST_L2, 5) < r
        wide = np.where(near & inside, np.maximum(wide, r), wide)
    round_ = np.clip(np.sqrt(_spread(much, ties, 60)) * wide * size, 0, 1)     # how much it is bent for its width: 1 a pot, near 0 a leaf
    thick = np.minimum(2.0 * wide * size * (FLAT + (1 - FLAT) * round_), high)
    put = lambda a: np.where(m if a.ndim == 2 else m[..., None], a, 0.0).astype(np.float32)
    return Relief(put(high), put(n), put(flow), put(edge), put(thick), np.where(m, part, 0))
