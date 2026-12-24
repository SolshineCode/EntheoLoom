"""How far every projector pixel is from the outlines of the mapping: what looks that flow round the real things are made of.

Works for any mapping: corner pins, polygons, curved grids, free cut-outs, faces of an object, a scanned room, and with no surface at all
the picture's own border. It is worked out on the processor at half size in a worker thread, so a show never waits for it: until a new
one is ready the last one is drawn.

    rings(sset)                    [(surface id, kind, [closed curves in projector px])]; kind: "thing" lies on others, "wall" does not
    build(output, all_rings)       Field: float32 (h, w, 2), distance in projector px to the things and to the walls' borders
    f = NearField(); f.want(sset); f.ready()          the render thread's side; ready() gives a new Field once, else None"""
import math
import pickle
import threading
from typing import NamedTuple

from . import cutout as K
from . import warp as W

HALF = 2                       # output pixels per field pixel
FAR = 4000.0                   # projector px: no such outline at all
RIM = 32                       # field pixels round the frame
STEPS = 12                     # points along one cell of a curved outline
KINDS = ("thing", "wall")


class Field(NamedTuple):
    near: object               # float32 (h, w, 2), rows from the bottom as OpenGL has them
    output: tuple
    key: bytes
    counts: tuple              # how many surfaces of each kind
    kinds: tuple               # ((surface id, "thing" | "wall"), ...)
    ways: object = None        # float32 (h, w, 4), the inside of the things: see stage.mapping.ways
    spots: tuple = ()          # ((surface id, ((u, v, half width, number 0..1), ...)), ...): see places


def _curved(s):
    """The outline of a curved surface, or None when it cannot be drawn."""
    cols, rows = s["warp"]["cols"], s["warp"]["rows"]
    ways = []
    for a, b, n in (((0, 0), (1, 0), cols), ((1, 0), (1, 1), rows), ((1, 1), (0, 1), cols), ((0, 1), (0, 0), rows)):
        m = max(2, n * STEPS)
        ways += [(a[0] + (b[0] - a[0]) * k / m, a[1] + (b[1] - a[1]) * k / m) for k in range(m)]
    try:
        H = W.to_px_matrix(s)
        out = []
        for x, y in W.at_points(s["warp"], ways):
            d = H[2][0] * x + H[2][1] * y + H[2][2]
            if d <= W.W_MIN:
                return None
            out.append((float((H[0][0] * x + H[0][1] * y + H[0][2]) / d), float((H[1][0] * x + H[1][1] * y + H[1][2]) / d)))
        return out
    except (ValueError, ZeroDivisionError):
        return None


def outline(sset, s):
    """The closed curves a surface is seen by: its cut-out's, else its curved border, else its polygon."""
    if K.active(s):
        return [list(map(tuple, r)) for r in s["cut"]["rings"]]
    if W.active(s):
        c = _curved(s)
        if c:
            return [c]
    p = sset.polygon(s)
    return [list(p)] if len(p) >= 3 else []


def _inside(rings, x, y):
    return K.inside(dict(rings=rings), x, y)


def _which(rings, pts):
    """cutout.inside for many points at once: a scanned outline has hundreds of corners, and a room dozens of shapes."""
    import numpy as np
    p = np.asarray(pts, float).reshape(-1, 2)
    odd = np.zeros(len(p), bool)
    for r in rings:
        b = np.asarray(r, float)[:, :2]
        a = np.roll(b, 1, 0)
        x, y = p[:, :1], p[:, 1:]
        over = (a[:, 1] > y) != (b[:, 1] > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            at = (b[:, 0] - a[:, 0]) * (y - a[:, 1]) / (b[:, 1] - a[:, 1]) + a[:, 0]
        odd ^= (np.count_nonzero(over & (x < at), axis=1) & 1).astype(bool)
    return odd


def _spots(rings, n=18):
    """Points spread evenly over a shape."""
    xs, ys = [p[0] for r in rings for p in r], [p[1] for r in rings for p in r]
    x0, y0, w, h = min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)
    all_ = [(x0 + (i + 0.5) / n * w, y0 + (j + 0.5) / n * h) for j in range(n) for i in range(n)]
    return [p for p, on in zip(all_, _which(rings, all_)) if on]


def rings(sset):
    """A surface is a thing when most of its area lies on surfaces drawn before it; everything else is a wall."""
    out, below = [], []
    for s in sset.enabled():
        r = outline(sset, s)
        if not r:
            continue
        role = s.get("role", "auto")                                  # said by a person or a scan, else worked out
        thing = role == "object"
        if role == "auto" and below:
            spots = _spots(r)
            on = sum(any(t) for t in zip(*(_which(b, spots) for b in below))) if spots else 0
            thing = bool(spots) and on >= 0.6 * len(spots)
        out.append((s["id"], "thing" if thing else "wall", r))
        below.append(r)
    return out


_SHAPE = ("id", "enabled", "shape", "corners", "mask", "cut", "warp", "order", "role")      # not which part of the picture it shows: another picture leaves the outlines as they are


def key_of(sset):
    """All that decides the outlines, as bytes: quick to make (the render thread does it), and enough to work from."""
    return pickle.dumps((tuple(sset.output), [{k: s[k] for k in _SHAPE if k in s} for s in sset.enabled()]), protocol=4)


def from_key(key):
    from .surfaces import SurfaceSet
    output, surfaces = pickle.loads(key)                               # our own bytes, made a moment ago in this process
    sset = SurfaceSet(output)
    sset.surfaces = [dict(s, opacity=1.0, source=dict(mode="full", rect=[0.0, 0.0, 1.0, 1.0])) for s in surfaces]             # the invisible ones are left out already
    return sset


def _distance(shape, curves, k):
    """Distance in output px to a set of closed curves, exact at each pixel near a curve and by a transform further off."""
    import numpy as np
    h, w = shape
    if not curves:
        return np.full((h, w), FAR, np.float32)
    try:
        import cv2
    except ImportError:
        cv2 = None
    if cv2 is not None:
        m = np.ones((h + 2 * RIM, w + 2 * RIM), np.uint8)                 # an outline on the frame's very edge, or just past it, counts
        for c in curves:
            cv2.polylines(m, [np.rint((np.asarray(c, float) / k - 0.5 + RIM) * 256).astype(np.int32)], True, 0, 1, cv2.LINE_8, 8)
        return cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[RIM:-RIM, RIM:-RIM].astype(np.float32) * k
    # without OpenCV: the distance to points along the curves, on a coarse grid; smooth enough for what is drawn from it
    pts = []
    for c in curves:
        c = np.asarray(c, float)
        d = np.roll(c, -1, 0) - c
        n = np.maximum(1, np.ceil(np.hypot(*d.T) / 8)).astype(int)
        pts += [c[i] + d[i] * (np.arange(n[i]) / n[i])[:, None] for i in range(len(c))]
    pts = np.concatenate(pts).astype(np.float32)
    gy, gx = np.mgrid[0:h + 4:4, 0:w + 4:4].astype(np.float32)
    best = np.full(gx.shape, FAR, np.float32)
    for part in np.array_split(pts, len(pts) // 64 + 1):
        best = np.minimum(best, np.sqrt(((gx[..., None] + 0.5) * k - part[:, 0]) ** 2 + ((gy[..., None] + 0.5) * k - part[:, 1]) ** 2).min(-1))
    y, x = np.arange(h) / 4, np.arange(w) / 4
    i, j = y.astype(int), x.astype(int)
    fy, fx = (y - i)[:, None].astype(np.float32), (x - j)[None].astype(np.float32)
    return (best[i][:, j] * (1 - fy) * (1 - fx) + best[i][:, j + 1] * (1 - fy) * fx + best[i + 1][:, j] * fy * (1 - fx) + best[i + 1][:, j + 1] * fy * fx)


def nowhere(sset):
    """No outline anywhere: until the first distances are ready."""
    import numpy as np
    return Field(np.full((2, 2, 2), FAR, np.float32), tuple(sset.output), b"", (1, 1), tuple((s["id"], "thing" if s.get("role") in ("cloth", "object") else "wall") for s in sset.enabled()))


def build(output, parts, key=b""):
    import numpy as np
    shape = (math.ceil(output[1] / HALF), math.ceil(output[0] / HALF))
    kinds = {k: [r for _, kind, rs in parts if kind == k for r in rs] for k in KINDS}
    if not any(kinds.values()):
        w, h = output
        kinds["wall"] = [[(0, 0), (w, 0), (w, h), (0, h)]]
    near = np.stack([_distance(shape, kinds[k], HALF) for k in KINDS], -1)
    return Field(near[::-1].copy(), tuple(output), key, tuple(sum(kind == k for _, kind, _ in parts) for k in KINDS),
                 tuple((i, kind) for i, kind, _ in parts))


EYE = 0.56                     # height of a spot by its width


def places(sset, parts, wide=170.0, most=12, small=22.0):
    """Where something as wide as an eye fits into each surface, whole and clear of what lies on it: ((id, ((u, v, half width, number), ...)), ...),
    the biggest first; a cloth gets a single great one. In the surface's own upright square (v up); half widths in parts of its height. `wide`: the largest width in output px."""
    import numpy as np
    try:
        import cv2
    except ImportError:
        return ()
    from . import surfaces as S
    curves = dict((i, r) for i, _, r in parts)
    todo, out = [s for s in sset.enabled() if s["id"] in curves], []
    for n, s in enumerate(todo):
        w, h = S.size(s["corners"])
        if w < 2 * small or h < small:
            continue
        k = max(2.0, h / 260.0, w * EYE / 420.0)                          # output px of a cell, upright
        gh, gw = max(4, int(h / k)), max(4, int(w * EYE / k))              # squeezed sideways, so that an eye is a circle here
        u, v = np.meshgrid((np.arange(gw) + 0.5) / gw, (np.arange(gh) + 0.5) / gh)
        st = np.stack([u.ravel(), v.ravel()], 1)
        if W.active(s):
            st = np.asarray(W.at_points(s["warp"], st), float)
        q = np.concatenate([st, np.ones((len(st), 1))], 1) @ np.array(W.to_px_matrix(s)).T
        x, y = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]

        def inside(id_):
            m = np.zeros((int(sset.output[1] / 2) + 2, int(sset.output[0] / 2) + 2), np.uint8)
            cv2.fillPoly(m, [np.rint((np.asarray(c, float) / 2 - 0.5) * 16).astype(np.int32) for c in curves[id_]], 1, cv2.LINE_8, 4)
            i, j = np.rint(x / 2 - 0.5).astype(int), np.rint(y / 2 - 0.5).astype(int)
            ok = (i >= 0) & (j >= 0) & (i < m.shape[1]) & (j < m.shape[0])
            got = np.zeros(len(x), bool)
            got[ok] = m[j[ok], i[ok]] > 0
            return got
        free = inside(s["id"])
        for other in todo[n + 1:]:
            free &= ~inside(other["id"])
        free = np.pad(free.reshape(gh, gw).astype(np.uint8), 1)
        rng, got, r = np.random.default_rng(7 * s["id"] + 1), [], 0.0
        great = s.get("role") == "cloth"
        cap = min(gh * 0.30, gw * 0.36) if great else wide * EYE / 2 / k
        for m in range(1 if great else most):
            d = cv2.distanceTransform(free, cv2.DIST_L2, 5)
            # not always as large as could be, and not always at the very middle: grown, not set out
            lim = max(cap * (1.0 if m == 0 else rng.uniform(0.40, 0.95)), min(cap, 1.05 * small * EYE / 2 / k))
            r = min(float(d.max()) * 0.94, lim)
            if r * k * 2 / EYE < small:
                break
            ys, xs = np.nonzero(d >= min(r / 0.94, d.max() - 1e-3))
            if m and got:                                                 # near the others rather than lost in a corner
                far = np.min([np.hypot(xs - g[0], ys - g[1]) - g[2] for g in got], axis=0)
                pick = int(np.argmin(np.abs(far - r * 1.12) + rng.uniform(0, 3, len(xs))))
            else:
                pick = int(np.argmin(np.hypot(xs - gw / 2, ys - gh / 2)))
            cx, cy = float(xs[pick]), float(ys[pick])
            got.append((cx, cy, r))
            cv2.circle(free, (int(cx), int(cy)), int(math.ceil(r * 1.05)), 0, -1)
        got.sort(key=lambda g: -g[2])
        if got:
            out.append((s["id"], tuple(((cx - 0.5) / gw, 1.0 - (cy - 0.5) / gh, r * k / EYE / h, float(rng.uniform(0, 1))) for cx, cy, r in got)))
    return tuple(out)


class NearField:
    """Asked every frame; works only when the mapping changed, one field at a time, always the newest wanted."""

    def __init__(self, threaded=True):
        self.threaded, self.lock = threaded, threading.Lock()
        self.asked, self._next, self._done, self._busy, self.error = None, None, None, False, ""
        self._last = None                                             # the worker's: the last field, when only the eyes change
        self.last = None                                             # what was asked for last, whatever became of it

    def want(self, sset, wide=0.0, most=12, inside=False):
        """`wide`: the largest eye in output px; 0: none are needed. `inside`: the things' insides are needed."""
        wide = round(wide / 4.0) * 4.0
        rev = (id(sset), sset.rev, sset.output, wide, most, inside)
        if rev == self.asked:
            return
        self.asked = rev
        key = (key_of(sset), wide, most, inside)
        with self.lock:
            if key == self.last:
                return                                                # only a colour or a name changed
            self.last = key
            self._next = key
            if self._busy:
                return
            self._busy = True
        if self.threaded:
            threading.Thread(target=self._work, name="nearfield", daemon=True).start()
        else:
            self._work()

    def _work(self):
        while True:
            with self.lock:
                key, self._next = self._next, None
                if key is None:
                    self._busy = False
                    return
            try:
                shape, wide, most, inside = key
                sset = from_key(shape)
                parts = rings(sset)
                same = self._last if self._last is not None and self._last.key == shape else None
                f = same if same is not None else build(sset.output, parts, shape)
                if inside and f.ways is None:
                    from . import ways as Y
                    f = f._replace(ways=Y.build(sset.output, parts))
                f = f._replace(spots=places(sset, parts, wide, most) if wide > 0 else ())
                self._last = f
            except Exception as ex:                                   # noqa: BLE001  a look must never take the show down
                self.error = f"{type(ex).__name__}: {ex}"[:200]
                continue
            with self.lock:
                self._done, self.error = f, ""

    def ready(self):
        with self.lock:
            f, self._done = self._done, None
            return f
