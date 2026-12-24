"""Neon contours: only the real outlines light up, as thin lines, in the dark.

Every mapped shape is a part with a pattern and a colour of its own: lines that repeat its outline inwards, dashes that run along them, fields of small hexagon
rosettes, rings across long parts so that they read as round, strands along others. Soft fronts sweep over the picture and switch parts to their next colour, on or off.
3D models (and stage.mapping.hands) stand before it: outline, creases and rings that follow the form, and they hide what is behind them.

    Field      worked out once for a mapping, beside the show (`Fields`): for every projector pixel the distance to its part's outline (exact, not by whole pixels), the way
               along that outline, counted both ways from its top so that patterns are mirrored, the place along and across the part, and the part's number.
    Sweeps     the clock's side: which colours are on, and the fronts under way. Nothing in it jumps.
    Neon       the drawing: `draw(...)` gives an RGBA texture for the whole output, light in rgb and in a how much of what lies behind it hides (premultiplied).

All lengths are the output's pixels, so a line has the same width wherever it runs. A form measured for organic things (stage.mapping.forms, layout version 1) may be handed
in: then rings round it, its rim and its folds are drawn, and nothing beside it."""
import math
import threading
import time
from typing import NamedTuple

import numpy as np

from . import looptime as _time
from .blocks import _FULL, _bound
from .facing import DEFAULT, pixels, record, swing
from .hands import CONTROLS as _HAND_CONTROLS, Hands

KIND, LOOK = 6, 17             # room_kind, and the surface shader's number
MOST = 128                     # parts
FRONTS = 4                     # fronts under way at once
REACH = 220                    # px beyond the frame that outlines still count
PATTERNS = ("own", "nested", "rosettes", "rings", "strands", "ornament")
NESTED, ROSETTES, RINGS, STRANDS, ORNAMENT = 1, 2, 3, 4, 5
FAR = 4000.0

CONTROLS = (
    ("room_dash",     0.0, 1.0, 0.6, "Dashes", "0 whole lines, 1 lines broken into short dashes that run along the shapes"),
    ("room_pattern",  0.0, 5.0, 0.0, "Pattern", "0 each shape its own, 1 nested lines, 2 rosettes, 3 rings across, 4 strands along, 5 one large ornament"),
    ("room_act",      0.0, 1.0, 0.7, "Build-up", "how much the picture is played like a piece of music: it opens from the middle over four bars, stands, and draws a breath before the next eight; 0 everything is lit all the time"),
    ("room_sweep",    0.0, 1.0, 0.5, "Sweeps", "how often a soft front runs out and switches shapes to their next colour; 0 never"),
    ("room_sweep_at", 0.0, 1.0, 0.5, "Sweep from", "0 each shape's own middle, 0.5 the point the eyes watch, 1 where the 3D shape is"),
    ("room_lift",     0.0, 1.0, 0.8, "Lift on dark things", "on cloth, leaves and objects the lines are thicker, whiter and less broken, and the bright walls step back a little: dark things throw back far less light"),
    ("room_true",     0.0, 1.0, 0.5, "Drawn or true form", "with a measured form: 0 the drawn outlines alone, 0.5 rings are added where a drawn thing is truly round, 1 the measured form alone"),
    ("room_front",   -1.0, 1.0, 0.0, "Front of the model", "turns a 3D model by hand until it looks at the viewer: 1 is half a turn"),
    ("room_across",   0.0, 1.0, 0.0, "Model turned", "0 a 3D model looks at the viewer's place, 1 along the wall"),
) + _HAND_CONTROLS


# ------------------------------------------------------------------ the shapes, worked out beside the show

class Field(NamedTuple):
    data: object               # float32 (h, w, 4): px to the outline, px along it (both ways from its top), px along the part, -1..1 across it; rows from the top
    ids: object                # uint8 (h, w): the part's number + 1, 0 none
    parts: object              # float32 (n, 8): middle x, y, pattern, a number 0..1 of its own; half its width in the middle, the widest distance inwards, 1 for a thing, area share
    output: tuple


def outline_points(rings):
    """(points about 1 px apart, the way along the outline, each ring's (start, end)), drawn-by-hand jitter of free shapes smoothed out."""
    pts, way, spans, at = [], [], [], 0
    for r in rings:
        p = np.asarray(r, float)
        d = np.roll(p, -1, 0) - p
        ln = np.hypot(*d.T)
        whole = float(ln.sum())
        if whole < 4:
            continue
        n = max(8, int(round(whole)))
        s = np.concatenate([[0], np.cumsum(ln)])
        t = np.arange(n) * whole / n
        loop = np.vstack([p, p[:1]])
        if len(p) <= 12:                                               # its corners are points too, or they would be cut off
            t = np.unique(np.concatenate([t[np.abs(t[:, None] - s[None]).min(1) > 0.3], s[:-1]]))
            n = len(t)
        q = np.stack([np.interp(t, s, loop[:, k]) for k in (0, 1)], 1)
        if len(p) > 12:                                                # a free shape, not a polygon with corners that are meant
            k = np.exp(-0.5 * (np.arange(-9, 10) / 3.5) ** 2)
            pad = np.take(q, np.arange(-9, n + 9), 0, mode="wrap")
            q = np.stack([np.convolve(pad[:, i], k / k.sum(), "valid") for i in (0, 1)], 1)
        mid = 0.5 * (q[:, 0].min() + q[:, 0].max())
        top = int(np.argmin(np.where(q[:, 1] <= q[:, 1].min() + 2.0, np.abs(q[:, 0] - mid), 1e9)))
        w = (t - t[top]) % whole
        pts.append(q)
        way.append(np.minimum(w, whole - w))
        spans.append((at, at + n))
        at += n
    if not pts:
        return np.zeros((0, 2)), np.zeros(0), []
    return np.concatenate(pts), np.concatenate(way), spans


def distances(x0, y0, mask, pts, way, spans):
    """(distance, way along) for the pixels of a box that are in `mask`, one after the other: the nearest point by a transform, then exact to the pieces of outline beside it."""
    import cv2
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    pad = REACH
    i = np.floor(pts - (x0, y0)).astype(np.int32) + pad
    ok = (i >= 0).all(1) & (i[:, 0] < w + 2 * pad) & (i[:, 1] < h + 2 * pad)
    if not ok.any():
        return np.full(len(ys), FAR, np.float32), np.zeros(len(ys), np.float32)
    m = np.ones((h + 2 * pad, w + 2 * pad), np.uint8)
    m[i[ok, 1], i[ok, 0]] = 0
    _, lab = cv2.distanceTransformWithLabels(m, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    of = np.zeros(int(lab[i[ok, 1], i[ok, 0]].max()) + 1, np.int32)
    of[lab[i[ok, 1], i[ok, 0]]] = np.nonzero(ok)[0]
    after, before = np.arange(1, len(pts) + 1, dtype=np.int32), np.arange(-1, len(pts) - 1, dtype=np.int32)
    for a, b in spans:
        after[b - 1], before[a] = a, b - 1
    X, Y, W = (np.asarray(v, np.float32) for v in (pts[:, 0] - x0, pts[:, 1] - y0, way))
    DX, DY, DW = X[after] - X, Y[after] - Y, W[after] - W
    L = 1.0 / np.maximum(DX * DX + DY * DY, 1e-9)
    out, along = np.empty(len(ys), np.float32), np.empty(len(ys), np.float32)
    for r in range(0, len(ys), 1 << 17):                                  # in pieces that fit the processor's cache; the show gets its turn between them
        y, x = ys[r:r + (1 << 17)], xs[r:r + (1 << 17)]
        k = of[lab[y + pad, x + pad]]
        y, x = y.astype(np.float32) + 0.5, x.astype(np.float32) + 0.5
        best = got = None
        for j in (before[k], k):
            dx, dy, qx, qy = DX[j], DY[j], x - X[j], y - Y[j]
            t = np.clip((qx * dx + qy * dy) * L[j], 0, 1)
            qx -= t * dx
            qy -= t * dy
            dd, at = qx * qx + qy * qy, W[j] + t * DW[j]
            if best is None:
                best, got = dd, at
            else:
                less = dd < best
                best, got = np.where(less, dd, best), np.where(less, at, got)
        out[r:r + (1 << 17)], along[r:r + (1 << 17)] = np.sqrt(best), got
        time.sleep(0.001)
    return out, along


def _axis(mask, x0, y0, centre):
    """The long axis of a part: (middle, direction, how many times longer than wide). Nearly round parts lie level, so that they stay mirrored."""
    ys, xs = np.nonzero(mask[::2, ::2])
    x, y = xs * 2.0 + x0 + 1, ys * 2.0 + y0 + 1
    if len(x) < 8:                                                     # a sliver may fall between the pixels that are looked at
        ys, xs = np.nonzero(mask)
        x, y = xs + x0 + 0.5, ys + y0 + 0.5
    mid = np.array([x.mean(), y.mean()])
    c = np.cov(np.stack([x, y])) if len(x) > 2 else np.eye(2)
    val, vec = np.linalg.eigh(np.nan_to_num(c))
    long_ = math.sqrt(max(val[1], 1e-6) / max(val[0], 1e-6))
    a = vec[:, 1] if long_ > 1.15 else np.array([1.0, 0.0])
    a = np.array([1.0, 0.0]) if abs(a[1]) < 0.12 else np.array([0.0, 1.0]) if abs(a[0]) < 0.12 else a
    out = a @ (mid - centre)                                           # it points outwards, so that what is mirrored gets mirrored lines
    return mid, a * (1 if out > 1e-6 or (abs(out) <= 1e-6 and a.sum() > 0) else -1), long_


def _across(mask, x0, y0, mid, a):
    """For every pixel of a part, one after the other: px along its axis, and -1..1 across it (its sides are the part's own, smoothed along the way)."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    x, y = xs.astype(np.float32) + (0.5 + x0 - mid[0]), ys.astype(np.float32) + (0.5 + y0 - mid[1])
    along, side = (x * a[0] + y * a[1]).astype(np.float32), (y * a[0] - x * a[1]).astype(np.float32)
    lo = math.floor(float(along.min()))
    bins = ((along - lo) * 0.25).astype(np.int32)
    n = int(bins.max()) + 1
    few = max(1, len(bins) // 60000)                                      # its sides are smooth: some of its pixels tell them
    order = np.argsort(bins[::few], kind="stable")
    b, s = bins[::few][order], side[::few][order]
    first = np.flatnonzero(np.r_[True, b[1:] != b[:-1]])
    hi_, lo_ = np.full(n, -1e9), np.full(n, 1e9)
    hi_[b[first]], lo_[b[first]] = np.maximum.reduceat(s, first), np.minimum.reduceat(s, first)
    has = hi_ > -1e8
    k = np.exp(-0.5 * (np.arange(-8, 9) / 3.0) ** 2)
    k /= k.sum()
    line = lambda v: np.convolve(np.pad(np.interp(np.arange(n), np.nonzero(has)[0], v[has]), 8, mode="edge"), k, "valid")
    c, half = line(0.5 * (hi_ + lo_)), np.maximum(line(0.5 * (hi_ - lo_)), 1.0)
    fine = (np.arange(4 * n + 1) / 4 - 0.5)                                # looked up, not worked out, for every pixel
    c4, h4 = np.interp(fine, np.arange(n), c).astype(np.float32), (1 / np.interp(fine, np.arange(n), half)).astype(np.float32)
    at = np.clip(along - lo, 0, 4 * n - 1e-3)
    i0 = at.astype(np.int32)
    f = at - i0
    across = (side - (c4[i0] + f * (c4[i0 + 1] - c4[i0]))) * (h4[i0] + f * (h4[i0 + 1] - h4[i0]))
    return along, np.clip(across, -1.2, 1.2), float(np.median(half[has]))


def _corner(pts, mask, x0, y0, deep):
    """The corner of a wall a shell can grow from: the one round which most of the wall lies free. None when there is none in the picture."""
    lo, hi = pts.min(0), pts.max(0)
    best = None
    h, w = mask.shape
    yy, xx = np.mgrid[0:h:6, 0:w:6]
    for at in ((lo[0], lo[1]), (hi[0], lo[1]), (lo[0], hi[1]), (hi[0], hi[1])):
        c = pts[np.argmin(((pts - at) ** 2).sum(1))] - (x0, y0)         # the point of the outline nearest to that corner of its box
        if not (-2 <= c[0] <= w + 2 and -2 <= c[1] <= h + 2):
            continue
        near = np.hypot(xx - c[0], yy - c[1]) < 2.0 * deep
        much = float(mask[::6, ::6][near].mean()) if near.any() else 0.0
        if best is None or much > best[0]:
            best = much, c + (x0, y0)
    return best[1] if best is not None and best[0] > 0.45 else None


def _number(k):
    return ((k * 0.61803399 + 0.137) % 1.0)


def _pairs(info, H, W):
    """Two parts that mirror each other get the same number and pattern: they light up as one."""
    alike = []
    for i in range(len(info)):
        for j in range(i + 1, len(info)):
            a, b = info[i], info[j]
            if min(a[7], b[7]) > 0 and max(a[7], b[7]) < 1.2 * min(a[7], b[7]) and abs(a[1] - b[1]) < 0.05 * H and max(a[5], b[5]) < 1.25 * min(a[5], b[5]) and abs(a[0] - b[0]) > 0.02 * W:
                alike.append((0.5 * (a[0] + b[0]), i, j))
    if not alike:
        return
    near = lambda m: [p for p in alike if abs(p[0] - m) < 0.025 * W]
    mid = max(alike, key=lambda p: sum(info[q[1]][7] for q in near(p[0])))[0]
    done = set()
    for _, i, j in sorted(near(mid), key=lambda p: abs(p[0] - mid)):
        if i not in done and j not in done:
            info[j, 2:4] = info[i, 2:4]
            done |= {i, j}


def build(output, parts, dark=()):
    """parts: as nearfield.rings gives them, from the back to the front: [(id, "thing" | "wall", rings)]. dark: the ids of cloths; things count as dark too."""
    from . import cutout as K
    W, H = int(output[0]), int(output[1])
    if not parts:
        parts = [(0, "wall", [[(0, 0), (W, 0), (W, H), (0, H)]])]
    parts = parts[:MOST]
    data, ids, info = np.zeros((H, W, 4), np.float32), np.zeros((H, W), np.uint8), np.zeros((len(parts), 8), np.float32)
    data[..., 0] = FAR
    shapes = [outline_points(r) for _, _, r in parts]
    boxes = [(p[0][:, 0].min(), p[0][:, 1].min(), p[0][:, 0].max(), p[0][:, 1].max()) if len(p[0]) else None for p in shapes]
    seen = [b for b in boxes if b is not None] or [(0, 0, W, H)]
    centre = np.array([0.5 * (max(min(b[0] for b in seen), 0) + min(max(b[2] for b in seen), W)), 0.5 * H])
    walls = things = 0
    ornaments = []
    for n, ((sid, kind, rings), (pts, way, spans), box) in enumerate(zip(parts, shapes, boxes)):
        if box is None:
            continue
        x0, y0, x1, y1 = max(int(box[0]) - 1, 0), max(int(box[1]) - 1, 0), min(int(box[2]) + 2, W), min(int(box[3]) + 2, H)
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        w, h = x1 - x0, y1 - y0
        mask = np.asarray(K.raster(dict(rings=[[(x - x0, y - y0) for x, y in r] for r in rings]), (w, h), (w, h)))[::-1] > 0
        if mask.sum() < 30:
            continue
        # what lies on it has an outline too: the lines go round it
        on = [k for k in range(n + 1, len(parts)) if boxes[k] is not None and boxes[k][0] < x1 and boxes[k][2] > x0 and boxes[k][1] < y1 and boxes[k][3] > y0]
        P, S, sp = [pts], [way], list(spans)
        for k in on:
            at = sum(len(q) for q in P)
            P.append(shapes[k][0])
            S.append(shapes[k][1])
            sp += [(a + at, b + at) for a, b in shapes[k][2]]
        d, s = distances(x0, y0, mask, np.concatenate(P), np.concatenate(S), sp)
        mid, axis, long_ = _axis(mask, x0, y0, centre)
        along, across, half = _across(mask, x0, y0, mid, axis)
        data[y0:y1, x0:x1][mask], ids[y0:y1, x0:x1][mask] = np.stack([d, s, along, across], -1), n + 1
        deep, share = float(d.max()), len(d) / (W * H)
        if kind == "wall":
            pattern = (ROSETTES, NESTED, STRANDS)[walls % 3]
            if share > 0.07 and deep > 85:                             # a large flat wall gets one composed ornament, in the middle of its largest free place, not a wallpaper
                pattern, free = ORNAMENT, d > 0.985 * deep
                ys, xs = np.nonzero(mask)
                mid = np.array([x0 + xs[free].mean() + 0.5, y0 + ys[free].mean() + 0.5])
                ornaments.append((deep, n, _corner(pts, mask, x0, y0, deep)))
            walls += 1
        else:
            pattern = RINGS if long_ > 1.9 else NESTED if deep < 42 else (ROSETTES, STRANDS, NESTED)[things % 3]
            things += 1
        info[n] = (mid[0], mid[1], pattern, _number(n), half, deep, 1.0 if sid in dark else 0.75 * (kind == "thing"), share)
    ornaments.sort(key=lambda o: -o[0])                                # the largest wall has the flower; the next ones a shell that grows from a corner, a star, a flower again
    for k, (deep, n, corner) in enumerate(ornaments):
        kind = (0, 1, 2)[k % 3]
        if kind == 1 and corner is not None:
            info[n, 0:2] = corner
        info[n, 2] = ORNAMENT + 0.1 * (kind if kind != 1 or corner is not None else 2)
    _pairs(info, H, W)
    return Field(data, ids, info, (W, H))


def round_pieces(z, here, wide=31):
    """uint8 (rows, cols): 255 where a measured form is truly not flat (a trunk, a rock), 0 on walls and in the corners between them. A plane's 1 / z is linear over the
    picture: what a plane fitted to the cells round a spot leaves over is roundness. wide: how many cells it is fitted to."""
    import cv2
    w = (np.asarray(here) > 0.5).astype(np.float64)
    q = w / np.maximum(np.asarray(z, np.float64), 1e-6)
    soft = lambda a: cv2.GaussianBlur(a, (0, 0), 4.0)
    q = soft(q) / np.maximum(soft(w), 1e-6)                            # bark, and the noise of the measurement
    y, x = np.mgrid[0:z.shape[0], 0:z.shape[1]] / 100.0
    q_ = np.where(w > 0, q, 0)

    def left(size):
        mean = lambda a: cv2.boxFilter(a, cv2.CV_64F, (size, size), normalize=False, borderType=cv2.BORDER_CONSTANT)
        n = np.maximum(mean(w), 1e-9)
        mx, my, mq = mean(w * x) / n, mean(w * y) / n, mean(q_) / n
        cov = lambda a, b, ma, mb: mean(w * a * b) / n - ma * mb
        xx, yy, xy, xq, yq, qq = cov(x, x, mx, mx), cov(y, y, my, my), cov(x, y, mx, my), cov(x, q_, mx, mq), cov(y, q_, my, mq), cov(q_, q_, mq, mq)
        det = np.maximum(xx * yy - xy * xy, 1e-12)
        a, b = (xq * yy - yq * xy) / det, (yq * xx - xq * xy) / det
        return np.sqrt(np.maximum(qq - a * xq - b * yq, 0)) / np.maximum(mq, 1e-9)
    # what is round leaves the more over the wider one looks; the noise of a measurement does not
    m = ((left(wide) > np.maximum(0.0014, 2.3 * left(wide // 2 | 1))) & (w > 0)).astype(np.uint8)
    k = lambda d: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, k(9)), cv2.MORPH_OPEN, k(int(1.35 * wide) | 1))      # the fold between two walls is a narrow band: it goes
    step = np.zeros(m.shape, np.uint8)                                   # a piece that stands by itself and is round in good part is round as a whole
    d = np.asarray(z, np.float32)
    step[:, 1:] |= np.abs(np.diff(d, axis=1)) > 0.025 * d[:, 1:]
    step[1:] |= np.abs(np.diff(d, axis=0)) > 0.025 * d[1:]
    n, piece = cv2.connectedComponents(((w > 0) & (step == 0)).astype(np.uint8), connectivity=4)
    size, much = np.bincount(piece.ravel(), minlength=n), np.bincount(piece.ravel(), m.ravel(), minlength=n)
    whole = (much > 0.3 * size) & (np.arange(n) > 0)
    m = np.maximum(m, cv2.morphologyEx(whole[piece].astype(np.uint8), cv2.MORPH_CLOSE, k(5)))
    return cv2.GaussianBlur(m * 255, (0, 0), 2.0)


class Fields:
    """Asked every frame, never waits: works out the newest mapping in a thread; until then the last one is drawn."""

    def __init__(self, threaded=True):
        self.threaded, self.lock = threaded, threading.Lock()
        self.asked, self.last, self._next, self._done, self.busy, self.error = None, None, None, None, False, ""

    def want(self, sset):
        rev = (id(sset), sset.rev, tuple(sset.output))
        if rev == self.asked:
            return
        self.asked = rev
        from .nearfield import key_of
        key = key_of(sset)
        with self.lock:
            if key == self.last:
                return
            self.last = self._next = key
            if self.busy:
                return
            self.busy = True
        if self.threaded:
            threading.Thread(target=self._work, name="neon-field", daemon=True).start()
        else:
            self._work()

    def _work(self):
        from .nearfield import from_key, rings
        while True:
            with self.lock:
                key, self._next = self._next, None
                if key is None:
                    self.busy = False
                    return
            try:
                sset = from_key(key)
                f, why = build(sset.output, rings(sset), {s["id"] for s in sset.enabled() if s.get("role") == "cloth"}), ""
            except Exception as ex:                                    # noqa: BLE001  without OpenCV, or a broken shape: the film stays
                f, why = None, f"{type(ex).__name__}: {ex}"[:200]
            with self.lock:
                self.error = why
                if f is not None:
                    self._done = f

    def ready(self):
        with self.lock:
            f, self._done = self._done, None
            return f


# ------------------------------------------------------------------ the clock's side

class Sweeps:
    """Fronts that run outwards and switch what they pass to the next state. A front takes about a second across the picture and a quarter of one at any spot."""
    CROSS, SOFT = 1.15, 0.26       # seconds across the picture's width; seconds at one spot

    def __init__(self):
        self.hands = Hands()
        self.states = 0                                                # in a loop: after so many every colour is back (stage.bake.looks)
        self.step, self.fronts, self._since, self._was, self.t, self.loud, self.bass = 0, [], 0.0, 0.0, 0.0, 0.0, 0.0
        self.bar, self.act = 0.0, (0.0, 2.0, 0.0, 0.0)

    def cast(self, sure=False):
        """Sends a front out now, if there is room for one. sure: the hands cast also where the choreography has none (on a drop)."""
        if len(self.fronts) < FRONTS and (sure or self._since > 0.25):
            self.fronts.append(-0.09 if self.hands.on else 0.0)            # it leaves when the hands are out in front
            self._since = 0.0
            self.hands.cast(sure)
            return True
        return False

    BUILD = (0.16, 0.22, 0.22, 0.28, 0.28, 0.34, 0.34, 0.40, 0.46, 0.46, 0.54, 0.54, 0.62, 0.62, 0.74, 0.74)      # how far from the middle it is lit, beat by beat, in picture widths

    def played(self, much, bar, calm):
        """(how much, how far it is lit, 0 from the middle or 1 shape by shape, the beat in small quick steps): eight bars are a phrase."""
        beat = bar * 4.0
        n = math.floor(beat)
        ease = min((beat - n) / (1.0 if calm else 0.32), 1.0)
        ease = ease * ease * (3 - 2 * ease)

        def far(k):
            k %= 32
            return self.BUILD[k] if k < 16 else 1.6 if k < 30 or calm else (0.60, 0.22)[k - 30]
        return min(max(much, 0.0), 1.0), far(n - 1) + (far(n) - far(n - 1)) * ease, float((n // 32) % 2), (n - 1 + ease) % 4096.0

    def frame(self, v, sig, dt, calm=False, loop=0.0, bar=None):
        """v: the controls by name; sig: the music's signals, 0..1; bar: where the music is (without one it counts by itself, 120 beats a minute).
        loop: seconds after which all is as it was; then fronts go out by `cast` alone."""
        self.bar = float(bar) if bar is not None else self.bar + 0.5 * dt
        self.act = self.played(v["room_act"], self.bar, calm)
        get = lambda k: min(max(float((sig or {}).get(k) or 0.0), 0.0), 1.0)
        much, often = v["room_music"], v["room_sweep"]
        if loop:
            speed = _time.rate(_time.Clock(0, loop), v["room_speed"], 0.25)      # the drawing counts quarters
            self.t = _time.Clock((self.t + dt * speed) % max(loop * abs(speed), 1e-9), loop * abs(speed))
        else:
            self.t = (self.t + dt * v["room_speed"]) % 4096.0
        for name, goal, up, down in (("loud", get("level"), 0.30, 0.8), ("bass", max(get("low"), 0.8 * get("kick")), 0.08, 0.35)):
            x = getattr(self, name)
            setattr(self, name, x + (goal * min(1.0, much * 2) - x) * (1 - math.exp(-dt / (1.2 if calm else up if goal > x else down))))
        self.hands.frame(v, dt, self.loud, self.bass, calm, loop, self.bar)
        self._since += dt
        hit, was, self._was = max(get("snare"), get("kick")), self._was, max(get("snare"), get("kick"))
        if often > 0.01 and not loop:
            least = (1.0 - often) ** 2 * 9.0 + (2.5 if calm else 0.85)
            if (hit > 0.5 >= was and much > 0.02 and self._since > least) or self._since > 2.0 * least + 1.0:
                self.cast()
        slow = 0.5 if calm else 1.0
        self.fronts = [a + dt * slow for a in self.fronts]
        while self.fronts and self.fronts[0] > 1.5 * self.CROSS + 2 * self.SOFT:      # past every corner: its state is everybody's
            self.fronts.pop(0)
            self.step = (self.step + 1) % 4096

    def uniforms(self):
        return dict(act=self.act, steps=self.step, fronts=[(a / self.CROSS) for a in self.fronts] + [-9.0] * (FRONTS - len(self.fronts)), soft=self.SOFT / self.CROSS, clock=self.t, states=self.states)


# ------------------------------------------------------------------ things in 3D

WALLS = 4
_VS = """#version 330
in vec3 pos; in vec3 nrm; in vec2 of;          // of: the way along the form (rings are drawn across it), its number
#ifdef SKIN
in vec4 bone; in vec4 much; in vec2 skin; uniform vec4 bones[34];      // hands.duals: for each bone its turn, and its way
#endif
uniform mat4 place, window; uniform vec4 near_; uniform mat3 look;      // to the world; to the window by way of one wall (stage.mapping.facing.Space); 0 the viewer .. 1 that wall; how the viewer sees directions
out vec3 n; out vec3 dir; out vec2 o_; out vec2 skin_; out float d;
void main(){
#ifdef SKIN
  vec4 t = vec4(0.0), e = vec4(0.0); for (int i = 0; i < 4; i++) { int k = int(bone[i] + 0.5); t += bones[2 * k] * much[i]; e += bones[2 * k + 1] * much[i]; }
  float l = length(t); t /= l; e /= l;                                  // by dual quaternions: a finger keeps its thickness where it bends
  vec4 p = place * vec4(pos + 2.0 * cross(t.xyz, cross(t.xyz, pos) + t.w * pos) + 2.0 * (t.w * e.xyz - e.w * t.xyz + cross(t.xyz, e.xyz)), 1.0); vec3 q = mat3(place) * (nrm + 2.0 * cross(t.xyz, cross(t.xyz, nrm) + t.w * nrm)); skin_ = skin;
#else
  skin_ = vec2(0.0);
  vec4 p = place * vec4(pos, 1.0); vec3 q = mat3(place) * nrm;
#endif
  p.w = 1.0; n = look * q; dir = p.xyz; o_ = of; d = dot(near_, p); gl_Position = window * p; }"""
_WALL = """
uniform vec4 wn[4]; uniform int walls, mine; uniform vec4 eyeL;       // the walls as planes; which one this drawing is for; the projector's lens: centre, focal length (window px), rows
void only(){ vec3 r = vec3((gl_FragCoord.x - eyeL.x) / eyeL.z, (eyeL.w - gl_FragCoord.y - eyeL.y) / eyeL.z, 1.0); float best = 1e9; int w = -1;
  for (int i = 0; i < walls; i++) { float s = dot(r, wn[i].xyz); if (s < -1e-6) { float t = wn[i].w / s; if (t > 0.0 && t < best) { best = t; w = i; } } }
  if (w != mine) discard; }"""
SOLID_FS = """#version 330
in vec3 n; in vec3 dir; in vec2 o_; in vec2 skin_; in float d; uniform float rings; uniform int kind; uniform float cuts[70]; uniform vec4 slices; uniform vec3 from; uniform vec3 eye_; uniform float unit; uniform mat3 look;      // rings: how many to a length of 1 in the form's own space
layout(location = 0) out vec4 a;               // the way along the form, how much of it one pixel covers, its number + 1, how far it is from the viewer (1: the middle of the walls)
layout(location = 1) out vec4 b;               // where it faces, towards us
""" + _WALL + """
uniform float root, veil, outK, bright, whose; uniform usampler2D ids; uniform sampler2D parts;      // how far real things stand before the wall, for a hand that is at the wall behind them, 0 none; output px a pixel
bool veiled(){                                  // a real thing stands before this spot of the hand
  if (veil <= 0.0 || d < 1.0 - veil) return false;
  int id = int(texelFetch(ids, clamp(ivec2(vec2(gl_FragCoord.x, eyeL.w - gl_FragCoord.y) * outK), ivec2(0), textureSize(ids, 0) - 1), 0).r);
  float k = id > 0 ? texelFetch(parts, ivec2(1, id - 1), 0).z : 0.0; return k > 0.6 && k < 0.9; }
void main(){ float edge_ = 0.0;                 // how close the lines lie is measured first: beside a pixel that is let go (the next wall's, at a corner) it cannot be told any more
  float t = kind == 2 ? dot(look * (dir - from), slices.xyz) * slices.w : kind == 1 ? skin_.x : o_.x * rings, g = max(length(vec2(dFdx(t), dFdy(t))), 1e-6);
  if (d > 1.0 || d < 0.02) discard; only(); if (o_.x < root || veiled()) discard;                 // what is still inside the wall is not seen
  if (kind == 1) { int r = int(floor(t / 32.0)) * 10; float x = t - 3.2 * float(r) - 16.0, per = cuts[r + 1] - cuts[r]; t = (x - cuts[r]) / per;      // which line it is, laid out unevenly
    for (int i = 0; i < 9; i++) if (x >= cuts[r + i]) { per = cuts[r + i + 1] - cuts[r + i]; t = float(i) + (x - cuts[r + i]) / per; }
    g /= per;
    float f = o_.y, h = max(length(vec2(dFdx(f), dFdy(f))), 1e-6); if (abs(f) < 0.13) { t = 0.5 * f; g = 0.5 * h; edge_ = 1.0; } }      // the rim of a nail
  vec3 m = normalize(n), to = look * (dir - eye_);
  if (kind == 1) { vec3 f = cross(dFdx(look * dir), dFdy(look * dir)); f /= max(length(f), 1e-12); if (dot(f, to) > 0.0) f = -f; m = normalize(mix(f, m, smoothstep(0.35, 0.80, dot(m, f)) + 1e-3)); }      // where skin is much bent its slope and the way it was laid to face part: there the slope itself is asked
  if (dot(m, to) > 0.0) m = kind == 1 ? normalize(m - to * dot(m, to) / dot(to, to) * 1.001) : -m;      // skin that seems to face a hair away from us is seen edge on; turned round it would take the light of the other side
  a = vec4(t, g, kind == 0 ? floor(o_.y + 0.5) + 1.0 : 1000.0 + 4.0 * whose + (kind == 1 ? clamp(max(skin_.y, 0.66 * edge_), 0.0, 1.0) : 1.0), length(dir - eye_) * unit); b = vec4(m, bright * smoothstep(root + 1.0, max(min(root + 11.0, -1.0), root + 3.0), o_.x)); gl_FragDepth = clamp(d, 0.0, 1.0); }"""
SHADE_FS = """#version 330
in float d; out vec2 o;                                              // the shadow; the things themselves are put beside it by SMALL_FS
""" + _WALL + """
void main(){ if (d > 0.995 || d < 0.02) discard; only(); o = vec2(1.0); }"""
SMALL_FS = """#version 330
uniform sampler2D solid; out vec2 o;
void main(){ vec2 k = vec2(textureSize(solid, 0)) / vec2(480.0, 270.0), p = gl_FragCoord.xy * k; float n = 0.0;
  for (int i = 0; i < 4; i++) n += step(0.5, texelFetch(solid, ivec2(p + k * (vec2(i % 2, i / 2) - 0.5) * 0.5), 0).z);
  o = vec2(0.0, n * 0.25); }"""
_BALL = np.array([[x, y, z, 0.0] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])      # the corners of a box round a ball


def solid_vertices(mesh):
    """float32 (n, 8): place, direction, way along the longest side, part. From a meshes.Mesh."""
    p = np.asarray(mesh.positions, np.float32).reshape(-1, 3)
    n = np.asarray(mesh.normals, np.float32).reshape(-1, 3)
    axis = 1 if np.ptp(p[:, 1]) > 0.55 * np.ptp(p, axis=0).max() else int(np.argmax(np.ptp(p, axis=0)))
    way = p @ np.array([[0.80, 0.18, 0.57], [0.0, 0.84, 0.54], [0.18, 0.55, 0.80]], np.float32)[axis]      # cut slantwise: seen from in front the rings bow with the form
    part = np.zeros(len(p), np.float32) if mesh.parts is None else np.repeat(np.asarray(mesh.parts, np.float32) % 200, 3)
    return np.concatenate([p, n, way[:, None], part[:, None]], 1)


class Models:
    """The one 3D model shown as neon: read in a thread, sent to the graphics card once."""

    def __init__(self, folder):
        self.folder, self.lock, self.name, self._got, self.busy, self.error = folder, threading.Lock(), None, None, False, ""
        self.facing = dict(DEFAULT)                                    # which way it looks: stage.mapping.facing

    def want(self, name):
        with self.lock:
            if name == self.name or self.busy:
                return
            self.name, self.busy = name, True
        threading.Thread(target=self._read, args=(name,), name="neon-model", daemon=True).start()

    def _read(self, name):
        from .. import meshes
        got, why = None, ""
        try:
            if name:
                path = meshes.path_of(self.folder, meshes.model_id(name))
                got = solid_vertices(meshes.load_glb(path, max_triangles=300000))
                self.facing = record(path, got[:, :3])
        except Exception as ex:                                        # noqa: BLE001  without it the rest is drawn, and `error` says why
            why = f"{type(ex).__name__}: {ex}"[:200]
        with self.lock:
            self._got, self.busy, self.error = (got,), False, why

    def ready(self):
        with self.lock:
            g, self._got = self._got, None
            return g


# ------------------------------------------------------------------ drawing

NEON_FS = """#version 330
out vec4 o;
uniform sampler2D field; uniform usampler2D ids; uniform sampler2D parts;
uniform sampler2D solid, facing_; uniform int solids;                 // things in 3D before the surfaces
uniform sampler2D round_;                                            // where the form is truly round
uniform sampler2D form; uniform vec4 formK, formL;                   // a measured form: 1 / (its px across, down), 1 when there is one, 0 the drawn shapes alone, 1 with its rings on what is round, 2 the form alone; its lens: centre, focal length
uniform vec4 view_;                                                  // output px per pixel, this picture's rows, the output's width and height
uniform vec4 line;                                                   // spacing, a line's width, dashes, pattern
uniform vec4 tone;                                                   // hue, range, strength
uniform vec4 beat;                                                   // clock, loud, bass, fine lines
uniform sampler2D shade; uniform vec4 palms; uniform vec2 thrown; uniform vec2 lift;      // the help for dark things; how bright the others stay beside them
uniform float murk, clears;                                           // how much of the room is dark; how far what lies below steps back round hands that are drawn alone
     // the hands' shadow; where the palms are (px, twice the same for one hand); light in them, 1 when fronts leave from them
uniform vec4 from_;                                                  // the chosen point (px), 0 each shape's own middle .. 1 that point, softness of a front
uniform vec4 holeC[2]; uniform vec3 holeU[2], holeV[2]; uniform int holeW[2]; uniform vec3 holeX[2];      // where the arms come out: the middle, how open; the way the arm goes and across it; the wall (-1 none); how long its sleeve is, how much of its strands runs on over the arm; how far it is from there to the wrist
uniform vec4 wn[4]; uniform int walls; uniform vec3 lens, eye_; uniform float unit;            // the walls as planes; the projector's lens, in the output's px; the viewer, and 1 / the distance to the middle of the walls
vec3 on_wall = vec3(0.0);                                            // the spot of the wall that is lit here
uniform vec4 act; uniform vec2 heart;                                // how it is played (Sweeps.played); where it opens from, px
uniform float held;                                                  // 0..1: the hands hold a gesture, which has to be known at a glance: an outline, more light, a colour of its own
uniform vec4 fronts; uniform int steps, states, only_, by_turns;     // by_turns: 0 every front brings all parts new colours; n: each part answers one front in n alone
                               // how far each front is, in picture widths; states passed for good

uniform vec4 warm_a, warm_b;                                         // a fingertip that touches, and the joint to which its warmth runs back (the room's lengths); how warm; how thick the finger is
uniform vec4 glow_a, glow_b; uniform mat3 views;                     // what a hand has touched and what now shines on it, from one end to the other (the room's lengths): how bright; a cm of the hand | how the viewer sees directions
uniform vec4 gift_a, gift_b, gift_c;                                 // the small light that runs along the thread before the touch: fingertip, how bright; knuckle, how far it still has to go (cm); wrist
uniform vec4 ember[2]; uniform float ember_cm;                       // a gesture lit from its own point or two (the room's lengths; how bright), a cm of the hand; 0: none. The hands are dark then, with a fine rim
uniform float own_light;                                             // how much light a hand that touches has of its own, 1: as little as in the dark
uniform float thread;                                               // 1: the skin of threads: its form comes from one soft light, a thin thread to a finger lies on it; 0: the other skins
uniform float kin, bare;                                             // the hue of hands that play, -1 none; 1: their arms have no sleeve of lines, they end in the dark
""" + _time.GLSL + """float hash(vec2 p){ vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
vec3 hue(float h){ vec3 c = 0.5 + 0.5 * cos(6.28318531 * (h + vec3(0.0, 0.33, 0.67))); float lo = min(c.r, min(c.g, c.b)), hi = max(c.r, max(c.g, c.b)); return (c - lo) / max(hi - lo, 1e-3); }
vec2 sum;                                                            // light of the lines at this pixel: their core, the glow round them
void put(float d, float w, float a){                                 // a line d px away
  float c = clamp(0.5 * w + 0.5 - d, 0.0, 1.0) * a;
  sum.x = max(sum.x, c); sum.y = max(sum.y, a * exp(-max(d - 0.5 * w, 0.0) / (1.1 * w + 1.0)));
}
float dark = 0.0;                                                    // how much this part is helped because it throws back little
float dash(float s, float d, float n, float own){                    // px to line number n when it is broken into dashes; s: px along it
  if (line.z < 0.02) return d;
  float P = line.x * (2.6 + 2.2 * hash(vec2(n, own * 91.0))), dir = mod(n, 2.0) < 0.5 ? 1.0 : -1.0;
  float go = rate(0.7 + 0.6 * hash(vec2(own * 37.0, n)), 1.0), x = s / P - dir * beat.x * go, nth = floor(x); if (loop_ > 0.0) nth = mod(nth, max(floor(go * loop_ + 0.5), 1.0));      // in a loop the dashes repeat by as many as pass
  float open = 0.62 * line.z * (1.0 - 0.55 * dark) * (0.55 + 0.45 * hash(vec2(nth, n)));
  float gap = (abs(fract(x) - 0.5) - 0.5 * (1.0 - open)) * P + 0.5 * line.y;
  return length(vec2(max(gap, 0.0), d));
}
float wave(float n){                                                 // light walks from line to line, a step a beat
  float x = fract((n - act.w) / 8.0); return mix(1.0, 0.30 + 0.95 * exp(-3.2 * x), act.x);
}
void nested(float d, float s, float own, float upto){                // the outline again and again, further in; every third line whole
  float n = floor(d / line.x + 0.5);
  if (n < 1.0 || n > upto) return;
  float a = abs(d - n * line.x);
  float whole = mod(n, 3.0);
  put(whole < 0.5 ? a : dash(s, a, n, own), line.y * (1.0 + 0.9 * dark) * (whole < 0.5 ? 1.0 : 0.85), (whole < 0.5 ? 0.85 : 0.72) * wave(n));
}
bool petals(float r, float a, float N, float off, float r0, float r1, float fat, float w, float s){      // a ring of them, each with a smaller one inside and a vein; whether this spot is in one
  float seg = 6.2831853 / N, x = abs(mod(a + off * seg + 0.5 * seg, seg) - 0.5 * seg), t = (r - r0) / (r1 - r0);
  if (t < -0.02 || t > 1.02) return false;
  float u = clamp(t, 0.0, 1.0), wide = fat * 0.5 * seg * sin(3.1415927 * pow(u, 0.72)), k = 0.86;
  put(abs(x - wide) * r * k, w, s); put(abs(x - wide * 0.62) * r * k, w * 0.7, s * 0.62 * smoothstep(0.06, 0.22, u) * smoothstep(0.94, 0.78, u)); put(abs(x - wide * 0.30) * r * k, w * 0.6, s * 0.45 * smoothstep(0.18, 0.34, u) * smoothstep(0.80, 0.62, u));
  return x < wide;
}
void shell(vec2 q, float R, float w, float own){                     // our own: a shell that opens from a corner
  float r = length(q), a = atan(q.x, -q.y);
  for (int i = 1; i < 5; i++) put(abs(r - 0.045 * R * float(i)), w * (i == 4 ? 1.1 : 0.7), 0.85 * wave(0.0));
  if (!petals(r, a, 24.0, 0.0, 0.20 * R, 0.60 * R, 0.94, w * 1.05, wave(2.0))) petals(r, a, 24.0, 0.5, 0.20 * R, 0.64 * R, 0.6, w * 0.7, 0.55 * wave(3.0));
  put(abs(r - 0.66 * R), w, 0.9 * wave(4.0));
  for (int i = 0; i < 3; i++) { float r0 = R * (0.665 + 0.10 * float(i)), e = 6.2831853 / 40.0, x = abs(mod(a + (i == 1 ? 0.5 : 0.0) * e + 0.5 * e, e) - 0.5 * e), t = (r - r0) / (0.10 * R);      // rows of scales
    if (t > 0.0 && t < 1.0) { float wide = 0.5 * e * sqrt(max(1.0 - t * t, 0.0)); put(abs(x - wide) * r * 0.8, w * 0.9, 0.85 * wave(5.0 + float(i))); if (i < 2) put(abs(x - 0.55 * wide) * r * 0.8, w * 0.6, 0.4 * wave(5.0 + float(i))); } }
  put(abs(r - 0.985 * R), w * 1.2, 0.95 * wave(8.0));
}
void star(vec2 q, float R, float w, float own){                      // our own: a star of long threads, and in its heart the next one, turned
  float r = length(q), a = atan(abs(q.x), -q.y), n = own < 0.5 ? 8.0 : 10.0, m = n * 0.5 - 1.0, e = 6.2831853 / n, turn = 0.0, Rk = 0.94 * R;
  put(abs(r - 0.98 * R), w * 1.2, 0.95 * wave(6.0)); put(abs(r - 0.945 * R), w * 0.6, 0.5 * wave(6.0));
  for (int k = 0; k < 3; k++) {                                       // a thread runs from every point to the one opposite but one; what is in the middle of them is the next star's circle
    float rho = Rk * cos(3.1415927 * m / n), x = mod(a + turn + 0.5 * e, e) - 0.5 * e, lines = wave(4.0 - 1.5 * float(k));
    if (r < Rk) for (int i = -3; i <= 3; i++) if (abs(float(i)) < m) { float d = abs(r * cos(x + float(i) * e) - rho); put(d, w * 0.95, 0.9 * lines); if (k == 0) put(abs(d - 0.030 * R), w * 0.6, 0.45 * lines); }
    float y = abs(mod(a + turn + (mod(m, 2.0) > 0.5 ? 0.5 * e : 0.0) + 0.5 * e, e) - 0.5 * e); put(abs(length(vec2(y * r, r - 0.965 * Rk)) - 0.030 * Rk), w * 0.8, lines);      // a bead at each point
    put(abs(r - rho * 0.98), w * 0.8, 0.8 * lines);
    Rk = rho * 0.96; turn += 0.5 * e;
  }
}
void ornament(vec2 q, float R, float w, float own){                  // our own: four rings round a flower, mirrored, drawn to the free place it stands in
  float r = length(q), a = atan(abs(q.x), -q.y), N = 6.0 + 2.0 * floor(3.0 * own), e = 6.2831853 / (4.0 * N);
  put(abs(r - 0.97 * R), w * 1.2, 0.95 * wave(9.0)); put(abs(r - 0.93 * R), w * 0.7, 0.6 * wave(9.0));
  if (!petals(r, a, N, 0.0, 0.57 * R, 0.90 * R, 0.96, w * 1.1, wave(7.0))) petals(r, a, N, 0.5, 0.57 * R, 0.92 * R, 0.90, w * 0.8, 0.6 * wave(8.0));
  put(abs(r - 0.56 * R), w * 1.1, 0.9 * wave(6.0));
  float x = abs(mod(a + 0.5 * e, e) - 0.5 * e); put(abs(length(vec2(x * r, r - 0.525 * R)) - 0.016 * R), w * 0.8, 0.9 * wave(5.0)); put(abs(r - 0.49 * R), w * 0.8, 0.7 * wave(5.0));
  if (!petals(r, a, 2.0 * N, 0.5, 0.27 * R, 0.48 * R, 0.96, w, 0.9 * wave(4.0))) petals(r, a, 2.0 * N, 0.0, 0.27 * R, 0.48 * R, 0.9, w * 0.8, 0.5 * wave(3.0));
  put(dash(a * r, abs(r - 0.25 * R), 3.0, own), w, 0.9 * wave(3.0)); put(abs(r - 0.225 * R), w * 0.8, 0.7 * wave(2.0));
  petals(r, a, N, 0.0, 0.05 * R, 0.215 * R, 1.0, w, wave(1.0)); put(abs(r - 0.035 * R), w * 1.2, wave(0.0));
}
float hexa(vec2 p, float r){                                         // px outside a hexagon with soft corners, below 0 inside
  p = abs(p); float k = 0.22 * r; r -= k;
  p -= 2.0 * min(dot(vec2(-0.8660254, 0.5), p), 0.0) * vec2(-0.8660254, 0.5);
  p -= vec2(clamp(p.x, -0.57735 * r, 0.57735 * r), r);
  return length(p) * sign(p.y) - k;
}
void rings(vec4 fm, vec2 px, float w, float a){                      // cut slantwise through space: round a trunk they bow as rings do, on flat ground they run level
  vec3 P = vec3((px - formL.xy) / formL.z, 1.0) * mix(fm.g, fm.r, 0.6);
  float t = dot(P, vec3(0.16, 0.80, -0.70)) * formL.z / (line.x * 1.6) - rate(0.15, 3.0) * beat.x, grad = max(length(vec2(dFdx(t), dFdy(t))) / view_.x, 1e-5), n = floor(t + 0.5);
  put(abs(t - n) / grad, w * (mod(n, 3.0) < 0.5 ? 1.0 : 0.8), a * smoothstep(2.0 * w, 4.0 * w, 1.0 / grad) * (mod(n, 3.0) < 0.5 ? 0.95 : 0.65));
}
//TOUCHES
vec2 seen_[2] = vec2[2](vec2(99.0), vec2(99.0)), q_; float open_ = 0.0;                             // this spot as an arm's opening sees it: 1 at its rim, x the way the arm goes
vec2 drawn_in(vec2 px){                                              // round an opening the pattern is drawn towards it
  vec3 r = vec3((px - lens.xy) / lens.z, 1.0); float best = 1e9; int w = -1; vec2 to = px;
  for (int i = 0; i < walls; i++) { float s = dot(r, wn[i].xyz); if (s < -1e-6) { float t = wn[i].w / s; if (t > 0.0 && t < best) { best = t; w = i; } } }
  on_wall = r * best;
  for (int k = 0; k < 2; k++) if (holeC[k].w > 0.0 && holeW[k] >= 0) {
    vec3 P = on_wall; bool here = holeW[k] == w;
    if (!here) {                                                       // beyond a corner it goes on as the viewer would see it on its own wall
      vec3 way = on_wall - eye_, n_ = wn[holeW[k]].xyz; float down = dot(n_, way), up = wn[holeW[k]].w - dot(n_, eye_);
      if (down * up <= 0.0 || abs(up) > 4.0 * abs(down)) continue; P = eye_ + way * up / down; }
    vec3 X = P - holeC[k].xyz; vec2 q = vec2(dot(X, holeU[k]) / dot(holeU[k], holeU[k]), dot(X, holeV[k]) / dot(holeV[k], holeV[k])); float l = length(q); seen_[k] = q;
      if (here && l < 4.0) { vec2 m = q * (1.0 + 0.42 * holeC[k].w * smoothstep(0.0, 0.10 * view_.z, min(min(px.x, view_.z - px.x), min(px.y, view_.w - px.y))) * exp(-0.8 * max(l - 1.0, 0.0)) * smoothstep(3.6, 1.6, l) / max(l, 0.3)); vec3 Y = holeC[k].xyz + holeU[k] * m.x + holeV[k] * m.y; to += lens.xy + lens.z * Y.xy / max(Y.z, 1e-3) - px; } }
  return to;
}
// an opening's sleeve: a leaf on the wall that narrows into the arm, `len` long in the opening's own measure
float leaf(vec2 q, float len){ float s = clamp(-q.x / len, 0.0, 1.0); return (1.0 + 0.13 * min(len, 4.0) * sin(3.14159 * pow(s, 0.85))) * sqrt(max(1.0 - s * s * s, 0.0)); }      // half as wide as it is there; a short one is slim, too
float hid_ = 1.0;                                                    // how much of what lies below it is still seen
vec2 sleeve(int k, float w, bool on_arm, float high){                // its light: strands that run on over the arm's root, each as far as it likes, so that no edge is seen where the arm begins
  q_ = seen_[k]; open_ = holeC[k].w; hid_ = 1.0; float len = holeX[k].x; if (open_ <= 0.0 || length(q_) > 10.0) return vec2(0.0);
  vec2 was = sum, got; sum = vec2(0.0);
  float s = -q_.x / len, l = length(q_), wide = leaf(q_, len), b = q_.y / max(wide, 0.05), num = 5.0, t = b * num, n = floor(t + 0.5);
  float gt = max(length(vec2(dFdx(t), dFdy(t))) / view_.x, 1e-5), gb = max(length(vec2(dFdx(b), dFdy(b))) / view_.x, 1e-5), gx = max(length(vec2(dFdx(q_.x), dFdy(q_.x))) / view_.x, 1e-5);
  float in_ = q_.x < 0.0 ? 0.62 * smoothstep(1.0, 0.35, abs(b)) * smoothstep(1.0, 0.30, s) : 0.0, a = 0.55 * smoothstep(0.95, 0.25, s);      // no rim: it is a shade that comes out of the wall, or one would look at it and not at the hand
  if (on_arm) { float far = 0.45 + 1.3 * hash(vec2(n + 9.0, 4.0)); a *= holeX[k].y * (1.0 - smoothstep(0.35 * far, far, high)); }
  if (s < 1.0 && abs(b) < 1.4 && (on_arm || q_.x < 0.0)) {
    if (!on_arm) a *= smoothstep(1.0, 0.45, abs(b));
    if (abs(n) < num - 0.5) { float e = abs(t - n) / gt; put(mod(abs(n), 2.0) < 0.5 || on_arm ? e : dash(-q_.x / gx, e, abs(n), 0.37), w * 0.9, a * 0.85 * smoothstep(1.6 * w, 3.2 * w, 1.0 / gt)); }
  }
  float deep = 0.62 * smoothstep(1.5, 0.2, l);                          // darkest where the arm comes from, and nowhere an edge
  got = sum * open_ * (1.0 - bare); hid_ = 1.0 - max(in_, deep) * open_; sum = was * hid_ * (1.0 - 0.30 * open_ * exp(-2.2 * max(l - 1.0, 0.0)));
  return got;
}
vec3 hand_hue(float st, float all_){ if (kin >= 0.0) return mix(hue(kin), vec3(1.0), 0.28); return mix(hue(tone.x + tone.y * (all_ + 0.10 * (hash(vec2(st + 7.0, 0.93 * 173.0)) - 0.35))), hue(tone.x + tone.y * (all_ + 0.72) + 0.10), held); }
vec3 skin_hue(float r){                                              // the colour of the hands' skin that far from a palm, for the light round them
  vec3 c = vec3(0.0);
  for (int i = 0; i <= 4; i++) { float k = i == 0 ? 1.0 : smoothstep(0.0, from_.w, fronts[i - 1] - r); if (k <= 0.0) break; float st = float((steps + i) % 4096); c = mix(c, hand_hue(st, hash(vec2(st, 3.0))), k); }
  return c;
}
void main(){
  vec2 px = vec2(gl_FragCoord.x, view_.y - gl_FragCoord.y) * view_.x, moved = vec2(0.0);      // moved: a touch makes the lines tremble
  if (holeC[0].w > 0.0 || holeC[1].w > 0.0 || ember_cm > 0.0) px = drawn_in(px);
  ivec2 at = ivec2(px); ivec2 last = textureSize(ids, 0) - 1; at = clamp(at, ivec2(0), last);
  int id = int(texelFetch(ids, at, 0).r);
  sum = vec2(0.0);
  vec4 g = vec4(0.0), sn = vec4(0.0);
  if (solids > 0) g = texelFetch(solid, ivec2(gl_FragCoord.xy), 0);
  bool body = g.z > 0.5;
  if (only_ > 0 && !body) id = 0;                                      // the hands, their arms' openings and the things in 3D alone, for a layer of their own (stage.bake.scene)
  if (alone > 0.5 && !body) {                                          // for the block wall: what stands before it, its shadow, a ball of light
    float sh = solids > 0 ? textureLod(shade, gl_FragCoord.xy / vec2(textureSize(solid, 0)), 1.0).r : 0.0, l = ball.w > 0.0 ? answer(px, -1, 1e4, line.x, false).y : 0.0;
    vec3 light = mix(hue(tone.x), vec3(1.0), 0.6) * l, its = hue(tone.x + tone.y * hash(vec2(float(steps % 4096), 3.0))); float hides = 0.6 * sh;
    if (clears > 0.0 && solids > 0) {                                  // what lies below steps back round the hands, as the pattern does on the neon wall, and a dark margin sets them apart
      vec2 u = gl_FragCoord.xy / vec2(textureSize(solid, 0)), e = 2.0 / vec2(textureSize(shade, 0)); float rim2 = 0.0, by = smoothstep(0.02, 0.55, 0.5 * (textureLod(shade, u, 3.0).g + textureLod(shade, u, 4.5).g));
      if (by > 0.0) for (int i = 0; i < 8; i++) { float a = float(i) * 0.785398 + 0.3; rim2 = max(rim2, textureLod(shade, u + vec2(cos(a), sin(a)) * e, 0.0).g); }
      float far_ = 1.0; for (int k = 0; k < 2; k++) if (holeC[k].w > 0.0) far_ = min(far_, mix(1.0, smoothstep(0.4, 3.6, length(seen_[k])), holeC[k].w));      // where an arm has dissolved it casts neither shade nor margin
      by = max(by, smoothstep(0.0, 0.16, textureLod(shade, u, 5.0).g)) * far_; rim2 *= far_; hides *= far_;
      // a soft light round them, as from a blurred copy, that swells with the beat
      light += skin_hue(min(length(px - palms.xy), length(px - palms.zw)) / view_.z) * 0.9 * (0.28 + 0.18 * beat.y + 0.40 * beat.z) * far_ * smoothstep(0.0, 0.75, 0.6 * textureLod(shade, u, 3.6).g + 0.4 * textureLod(shade, u, 4.8).g);
      hides = 1.0 - (1.0 - hides) * (1.0 - clears * by) * (1.0 - 0.9 * clears * smoothstep(0.15, 0.75, rim2)); }
    for (int k = 0; k < 2; k++) if (holeC[k].w > 0.0) { vec2 more = sleeve(k, line.y, false, 0.0); hides = max(hides, 1.0 - hid_); light = light * hid_ + (mix(its, vec3(1.0), 0.45) * more.x * 1.1 + its * more.y * 0.30); }      // the sleeve the arm comes out of
    vec3 c = 1.0 - exp(-1.7 * tone.z * light);
    o = vec4(c, max(hides, min(max(c.r, max(c.g, c.b)), 1.0))); return; }
  float own, w = line.y, on_form = 0.0, relief = 0.0; vec2 mid, out_ = vec2(0.0); float kind = 0.0, big = 1.0, rim_ = 0.0; bool sliced = false; float risen = 1.0, there_ = 1.0, below_ = 1.0; vec2 under_ = vec2(0.0); int whose = -1;      // there_: how much of the arm is there: the half towards the hand is whole, the other half dissolves slowly, skin and lines together; below_, under_: the sleeve behind it
  vec4 fm = vec4(0.0);
  if (!body && formK.z > 0.5) { fm = texture(form, px * formK.xy); on_form = smoothstep(0.45, 0.55, fm.b); if (formK.w < 1.5) { relief = formK.w > 0.5 ? on_form * texture(round_, px * formK.xy).r : 0.0; on_form = 0.0; } }
  if (body) {
    dark = murk * lift.x; w *= 1.0 + 0.5 * dark;                       // the darker the room, the more light it needs; but one measure for all of it: it is one form, whatever it lies on
    sliced = g.z > 999.0; if (sliced) { whose = int(floor((g.z - 1000.0) * 0.25)) - 1; g.z = 1000.0 + mod(g.z - 1000.0, 4.0); }
    own = g.z > 999.0 ? 0.93 : fract(g.z * 0.61803 + 0.31); mid = view_.zw * 0.5; kind = 9.0;
    sn = texelFetch(facing_, ivec2(gl_FragCoord.xy), 0);
    // rings across the form, of even width whichever way it is turned; where they would run together they fade
    if (sliced) {                                                      // one family of planes cuts the whole hand; a lamp stands above it; what it does not reach is black
      float t = g.x, n = floor(t), after = t - n, room = 1.0 / max(g.y, 1e-5), top = max(smoothstep(0.02, 0.80, dot(sn.xyz, vec3(0.0, 0.62, 0.78))), 0.95 * smoothstep(0.25, 0.80, dot(sn.xyz, vec3(0.0, -0.42, 0.91)))) * (g.z - 1000.0);      // and a softer one from in front and below: a raised palm looks there, and it is what one wants to see
      top = max(top, 0.62 * held * (g.z - 1000.0));
      if (thread > 0.5) {                                              // their form comes from a soft light (below); on it lies one thin thread to a finger
        float e = abs(t - floor(t + 0.5)) * room; put(e, 0.62 + 0.10 * w, 0.95 * smoothstep(0.50, 0.92, g.z - 1000.0) * smoothstep(3.0, 7.0, room)); sum.y = 0.0;
      } else {
      float a = smoothstep(1.7 * w, 4.0 * w, room) * smoothstep(0.0, 0.25, g.z - 1000.0), many = smoothstep(6.0 * w, 11.0 * w, room), wd = w * (0.40 + 0.45 * top) * mix(0.62, 1.12, smoothstep(0.15, 0.95, g.z - 1000.0));      // (a line that leads is a little thicker)
     
      put(min(after, 1.0 - after) * room, wd * 1.15, a * (0.10 + 1.05 * top));
      put(abs(after - 0.15) * room, wd * 0.75, many * top * 0.85); put(abs(after - 0.31) * room, wd * 0.55, smoothstep(11.0 * w, 20.0 * w, room) * top * 0.55);
      sum.y = max(sum.y * (0.35 + 0.65 * top), 0.34 * exp(-after * room / (5.0 * w)) * top * top + 0.05 * top * top * top); }
      { vec3 X = eye_ + normalize(on_wall - eye_) * g.w / unit; float near0 = holeC[0].w > 0.0 ? length(X - holeC[0].xyz) : 1e9, near1 = holeC[1].w > 0.0 ? length(X - holeC[1].xyz) : 1e9; int k = whose >= 0 ? whose : near0 < near1 ? 0 : 1;
        if (holeC[k].w > 0.0) {                // near the wall the arm is black, and the sleeve's strands run on over it
        if (whose >= 0) {                      // no end of an arm is ever seen
          there_ = mix(1.0, smoothstep(0.03, 0.50, length(X - holeC[k].xyz) / holeX[k].z), holeC[k].w * (1.0 - lying)); vec2 was = sum; under_ = sleeve(k, w, false, 0.0); below_ = hid_; sum = was; }
        float high = (dot(wn[holeW[k]].xyz, X) - wn[holeW[k]].w) / length(holeV[k]);
        if (length(X - holeC[k].xyz) < 5.0 * length(holeU[k])) { vec2 was = sum; vec2 more = sleeve(k, w, true, high); out_ = max(out_, more); risen = mix(smoothstep(0.05, 0.60, high), 1.0, max(lying, 0.75 * (1.0 - holeX[k].y))); sum = was * risen; } } }
    } else {
    float t = g.x - rate(0.15, 1.0) * beat.x, grad = g.y, n = floor(t + 0.5), after = t - floor(t);
    float ring = abs(t - n) / max(grad, 1e-5), room = 1.0 / max(grad, 1e-5);
    put(ring, w * 1.35, smoothstep(2.6 * w, 6.0 * w, room));                                                     // where the skin folds they would run together: they thin out
    put(abs(after - 0.17) / max(grad, 1e-5), 0.7 * w, smoothstep(5.0 * w, 9.0 * w, room) * 0.6);                 // each has a thin companion where there is room
    sum.y = max(sum.y, 0.62 * pow(1.0 - after, 3.0) * smoothstep(4.0 * w, 9.0 * w, room));      // light falls off to one side of a ring only: the form steps down from ring to ring
    float rim = pow(1.0 - clamp(sn.z, 0.0, 1.0), 2.0);
    sum.y = max(sum.y, 0.55 * rim);
    }
    if (!sliced || held > 0.01) {
    // outline and creases: what the pixels round this one are
    float edge = 0.0, fold = 0.0;
    for (int i = 0; i < 12; i++) {
      float a = float(i) * 0.5235988 + (i % 2 == 0 ? 0.0 : 0.26), r = i % 2 == 0 ? w * 1.35 + 0.5 : w * 0.7 + 0.4;
      ivec2 k = clamp(ivec2(floor(gl_FragCoord.xy + vec2(cos(a), sin(a)) * r)), ivec2(0), textureSize(solid, 0) - 1);      // the picture's edge is no outline: an arm goes on beyond it
      vec4 q = texelFetch(solid, k, 0);
      vec4 p = texelFetch(solid, 2 * ivec2(floor(gl_FragCoord.xy)) - k, 0);                  // a step in depth, not a slope: what lies opposite tells the slope, and no steep side turns white
      float steep = 0.0011 * sqrt(max(1.0 - sn.z * sn.z, 0.0)) / max(sn.z, 0.02), far = 0.0045 + max(min(steep, 0.004), p.z > 0.5 ? clamp(g.w - p.w, 0.0, 3.0 * steep) * 1.3 : 0.0);
      if (q.z < 0.5 || q.w > g.w + far) edge += 1.0;
      else if (abs(q.w - g.w) < far) { float c = dot(texelFetch(facing_, k, 0).xyz, sn.xyz); fold += smoothstep(0.86, 0.72, c); }
    }
    float e = smoothstep(0.3, 3.0, edge), f = smoothstep(1.6, 5.0, fold);
    float drawn = sliced ? held * risen * (1.0 - 0.72 * thread) : 1.0; f *= sliced ? 1.0 - thread : 1.0;      // (a fine outline, no crease: soft light shows them)
    sum.x = max(sum.x, drawn * max(1.15 * e, f * 0.85)); sum.y = max(sum.y, drawn * max(e, f * 0.8) * (sliced ? 1.0 - thread : 1.0));
    }
  } else if (on_form > 0.0) {
    own = 0.37; mid = view_.zw * 0.5; kind = 8.0;
    rings(fm, px, w, 1.0);
    vec2 cell = 1.0 / vec2(textureSize(form, 0)); float jump = 0.0, here = fm.b;
    for (int i = 0; i < 8; i++) { float a = float(i) * 0.785398; vec4 q = texture(form, px * formK.xy + vec2(cos(a), sin(a)) * cell * 1.3);
      here += q.b; jump = max(jump, max((q.r - fm.r) / fm.r - 0.025, 0.0) * q.b); }
    here /= 9.0;                                                       // its rim is as coarse as the measurement: smoothed over the cells beside it
    float rim = max(length(vec2(dFdx(here), dFdy(here))) / view_.x, 1e-4);
    put(here > 0.97 ? 9.0 : abs((here - 0.62) / rim), w * 1.15, 1.0);  rim_ = smoothstep(0.98, 0.90, here);
    float step_ = smoothstep(0.002, 0.02, jump); put(mix(6.0, 0.0, step_), w, step_ * 0.95);
    sum *= on_form;
  } else {
    if (formK.z > 0.5 && formK.w > 1.5) { o = vec4(0.0); return; }        // beside a form that stands alone nothing may be lit
    if (id == 0) for (int k = 0; k < 2; k++) { vec2 more = sleeve(k, w, false, 0.0); out_ = max(out_ * hid_, more); }
    if (id == 0) { if (max(out_.x, out_.y) < 0.004) { o = vec4(0.0); return; } own = 0.37; mid = view_.zw * 0.5; } else {
    vec4 p0 = texelFetch(parts, ivec2(0, id - 1), 0), p1 = texelFetch(parts, ivec2(1, id - 1), 0), fd = texelFetch(field, at, 0);
    if (touches > 0) { moved = sway(px, id, line.x, fd.x) * mix(1.0, smoothstep(1.5, 7.0, fd.x), fill_.z); if (dot(moved, moved) > 0.03) fd = near(px + moved, id, fd); }
    if ((fill_.z > 0.0 || view_.x < 0.75) && dot(moved, moved) <= 0.03) fd = near(px, id, fd);      // in the quiet of a story one sees every step at an edge; and drawn finer than it is laid out, a line could not tell how far it is to the next one
    own = p0.w; mid = p0.xy; big = p1.w; dark = p1.z * lift.x; w *= 1.0 + 0.9 * dark; kind = line.w > 0.5 ? line.w : p0.z;
    float d = fd.x, s = fd.y, S = line.x;
    put(abs(d - w - 0.5 - 0.9 * fill_.z), w * 1.15, 1.0); rim_ = smoothstep(3.0 * w, 1.5 * w, d);                            // the outline itself, whole and brightest
    if (kind > 4.5) {
      float sort_ = p0.z > 4.5 ? floor((p0.z - 5.0) * 10.0 + 0.5) : 0.0, R = (sort_ > 0.5 && sort_ < 1.5 ? 2.15 : sort_ > 1.5 ? 0.90 : 0.99) * p1.y; vec2 q = px - mid;      // round it, and in the corners, the outline again and again
      if (p1.y > 60.0 && length(q) < R) { if (sort_ < 0.5) ornament(q, R, w, own); else if (sort_ < 1.5) shell(q, R, w, own); else star(q, R, w, own); } else nested(d, s, own, 400.0);
    } else if (kind > 2.5) {
      nested(d, s, own, 1.0);
      // rings bow as they would round an arm; strands gather at the ends, as the sides do
      float half_ = max(p1.x, 8.0), b = clamp(fd.w, -1.0, 1.0), num = max(floor(half_ / (S * 1.15)), 2.0);
      float t = kind < 3.5 ? (fd.z + 0.75 * half_ * sqrt(max(1.0 - b * b, 0.0))) / (S * 1.55) - beat.x * rate(0.8, 4.0) : b * num;
      vec2 gr = vec2(dFdx(t), dFdy(t)); float grad = clamp(length(gr) / view_.x, 1e-4, 2.0), n = floor(t + 0.5), way = abs(t - n) / grad;
      float clear_ = smoothstep(1.45 * S, 1.75 * S, d) * smoothstep(2.0 * w, 3.6 * w, 1.0 / grad);
      if (kind < 3.5) put(way, w * (mod(n, 4.0) < 0.5 ? 1.2 : 0.85), clear_ * (mod(n, 4.0) < 0.5 ? 1.0 : 0.72) * wave(n));
      else put(mod(abs(n), 2.0) < 0.5 ? way : dash(abs(fd.z), way, abs(n), own), w * 0.9, clear_ * (mod(abs(n), 2.0) < 0.5 ? 0.85 : 0.7) * wave(abs(n)));
    } else if (kind > 1.5) {
      // rosettes on a honeycomb round the part's middle; between them, and round them, lines that repeat both the outline and the rosettes
      float P = S * 5.0; vec2 q = px + moved - mid, c = vec2(1.0, 1.7320508) * P;
      vec2 a = mod(q + 0.5 * c, c) - 0.5 * c, b = mod(q, c) - 0.5 * c, l = dot(a, a) < dot(b, b) ? a : b, spot = q - l;
      float n = hash(floor(abs(spot) / P * 4.0 + 0.5) + own * 50.0), R = P * (0.31 + 0.10 * n);
      ivec2 cp = ivec2(spot + mid); bool in_ = all(greaterThanEqual(cp, ivec2(0))) && all(lessThanEqual(cp, last)) && int(texelFetch(ids, cp, 0).r) == id
               && texelFetch(field, clamp(cp, ivec2(0), last), 0).x > R + 1.3 * S;
      if (in_) {
        w *= mix(1.0, 0.75 + 0.5 * wave(floor(length(spot) / P)), act.x); float glow_ = mix(1.0, wave(floor(length(spot) / P)), 0.8), h = hexa(l, R), h2 = hexa(l.yx, R * 0.62), h3 = hexa(l, R * 0.26), an = atan(abs(l.x), l.y) * R;
        put(abs(h), w * 1.05, 0.95 * glow_); put(dash(an, abs(h2), 1.0, fract(n * 7.0)), w * 0.9, 0.9 * glow_); put(abs(h3), w, glow_);
        if (h > 0.0) { float m = min(h, d), k = floor(m / (S * 0.95) + 0.5); if (k > 0.5) { float e = abs(m - k * S * 0.95); put(h < d ? dash(an * 1.4, e, k, n) : dash(s, e, k, own), w * 0.8, 0.62); } }
      } else nested(d, s, own, 40.0);
    } else nested(d, s, own, 400.0);
    if (relief > 0.0) { sum *= 1.0 - 0.6 * relief; rings(fm, px, w * 1.1, relief); put(abs(d - w - 0.5), w * 1.15, 1.0); }      // the drawn outline stays, the pattern steps back for the true form
    for (int k = 0; k < 2; k++) { vec2 more = sleeve(k, w, false, 0.0); out_ = max(out_ * hid_, more); } }
  }
  // the state this spot is in: the fronts that have passed it, one after the other
  float W = view_.z, r = length(px - mix(mid, from_.xy, from_.z)) / W, palm = min(length(px - palms.xy), length(px - palms.zw)) / W;
  if (thrown.y > 0.5) r = palm;
  float beside = 0.37; vec3 col_ = vec3(0.0);                          // the sleeve's colour, one on every wall and on the arm
  vec3 col = vec3(0.0); float lit = 1.0, fill = 0.0, ride = 0.0;
  for (int i = 0; i <= 4; i++) {
    float k = i == 0 ? 1.0 : smoothstep(0.0, from_.w, fronts[i - 1] - r);
    if (k <= 0.0) break;
    float st = float((steps + i) % (loop_ > 0.0 ? max(states, 1) : 4096));
    if (by_turns > 0) st = !body && mod(st, float(by_turns)) == floor(fract(own * 1.78) * float(by_turns)) ? 2.0 : 1.0;
    float all_ = hash(vec2(st, 3.0)), mine = hash(vec2(st + 7.0, own * 173.0));
    if (by_turns > 0) { all_ = 0.35; mine = st > 1.5 ? 0.9 : 0.35 + 0.3 * fract(own * 5.0); }      // its turn: the answering colour, plainly
    float h = tone.x + (body ? tone.y * (all_ + 0.72) + 0.10 : tone.y * (all_ + (mine > 0.70 ? 0.42 : 0.10 * (mine - 0.35))));      // one colour carries the picture, some parts answer it; what stands before them has another
    float off = by_turns > 0 || big > 0.12 ? 1.0 : hash(vec2(own * 61.0, st + 1.0)) < 0.16 ? 0.10 : 1.0;      // a large part never goes dark, nor does it fill
    float full = big > 0.12 ? 0.0 : step(hash(vec2(own * 29.0 + 2.0, st)), by_turns > 0 ? -1.0 : 0.12);
    col_ = mix(col_, hue(tone.x + tone.y * (all_ + (hash(vec2(st + 7.0, beside * 173.0)) > 0.70 ? 0.42 : 0.10 * (hash(vec2(st + 7.0, beside * 173.0)) - 0.35)))), k);
    vec3 now = hue(h + 0.10 * tone.y * rim_);
    if (sliced) now = hand_hue(st, all_);
    col = mix(col, now, k); lit = mix(lit, off, k); fill = mix(fill, full, k);
    if (i > 0) ride += k * (1.0 - k) * 4.0;
  }
  if (alone > 0.5) col_ = col;                                          // there is no wall whose colour the sleeve could take
  float loud = 0.72 + 0.40 * beat.y + 0.25 * beat.z;
  vec3 core = mix(col, vec3(1.0), (body ? 0.60 : 0.42) + (body ? 0.35 : 0.25) * dark) * (1.05 + 0.5 * min(ride, 1.0)), c = core * sum.x * loud * (1.0 + (body ? 2.4 : 0.8) * dark) + col * sum.y * (0.30 + 0.12 * beat.z + 0.10 * dark) * loud;
  if (sliced && thrown.y > 0.5) c *= 1.0 + 1.6 * thrown.x * exp(-palm / 0.11);      // the light in the palms falls on the fingers
  if (sliced) {                                                       // the hands are the brightest thing there is: a clear light from above on whatever looks up
    float up = smoothstep(0.15, 0.95, dot(sn.xyz, vec3(0.0, 0.92, 0.39))) * risen;
    c = c * (1.7 + 0.7 * up) + (0.75 * col + 0.25) * up * up * 0.12;      // (the skin's light does not ask whether a line runs there, or patches without lines would be holes)
    // and the skin itself glows in its colour, deep where it turns away, palm and back alike: the hands lead
    c = min(c, vec3(1.6)) + col * (0.04 + 0.20 * pow(clamp(dot(sn.xyz, vec3(-0.42, 0.18, 0.89)), 0.0, 1.0), 3.0) + 0.05 * up)      // from a little to the side, so that knuckles and tendons show
        * (0.80 + 0.30 * beat.y + 0.35 * beat.z) * risen * (thread > 0.5 ? 0.0 : 1.0);
    if (thread > 0.5) {                                                 // one soft light from above left, a tenth as bright as a lamp would make it, and a fine rim: one sees a hand, and not its bones
      float f_ = clamp(sn.z, 0.0, 1.0), lamp = 0.5 + 0.5 * dot(sn.xyz, normalize(vec3(-0.52, 0.62, 0.58))); vec3 pale = mix(col, vec3(1.0), 0.22);
      float lead = (kin >= 0.0 ? 1.0 : 4.1) * (0.80 + 0.30 * beat.y + 0.35 * beat.z);      // hands that are the picture are brighter than hands that touch something in it
      if (thrown.y > 0.5) lead *= 1.0 + 1.2 * thrown.x * exp(-palm / 0.11);
      bool plays = kin >= 0.0;                                         // a hand that touches is nearly dark by itself: what it touches is the lamp
      vec3 X = eye_ + normalize(on_wall - eye_) * g.w / unit;
      float gift = 0.0, gift_x = 0.0; if (gift_a.w > 0.002) { vec3 v = gift_b.xyz - gift_a.xyz, z = gift_c.xyz - gift_b.xyz; float cm = max(glow_b.w, 1e-6), l1 = length(v), l2 = length(z), u = clamp(dot(X - gift_a.xyz, v) / (l1 * l1), 0.0, 1.0), y = clamp(dot(X - gift_b.xyz, z) / (l2 * l2), 0.0, 1.0);
        float e1 = length(X - gift_a.xyz - u * v), e2 = length(X - gift_b.xyz - y * z), far = (e1 < e2 ? u * l1 : l1 + y * l2) / cm, x = far - gift_b.w;
        float near_ = min(e1, e2) / cm, front = exp(-x * x / (x > 0.0 ? 5.0 : 2.0)); gift_x = gift_a.w * (x > 0.0 ? exp(-x / 2.6) : front) * smoothstep(1.7, 0.9, near_) * sum.x; gift = gift_a.w * front * exp(-pow(near_ / (e1 < e2 ? 1.05 : 0.95), 4.0)) * (e1 < e2 ? 1.0 : 0.75); }      // a small soft drop
      c = (plays ? 0.17 : 0.62) * core * sum.x * min(lead, 1.6) + pale * ((plays ? 0.003 : 0.006) + (plays ? 0.034 : 0.098) * pow(lamp, 4.6) + (plays ? 0.21 : 0.26) * pow(1.0 - f_, 4.0) * (0.35 + 0.65 * lamp)) * risen * lead;
      if (plays) c *= own_light;
      c += (vec3(1.0, 0.70, 0.32) * 0.46 * gift + vec3(1.0, 0.82, 0.50) * 1.6 * gift_x) * risen;      // golden, as what then wakes in the leaf; and a breath of it lies on the skin beside the thread
      if (glow_a.w > 0.002) {
        vec3 v = glow_b.xyz - glow_a.xyz, q = glow_a.xyz + clamp(dot(X - glow_a.xyz, v) / max(dot(v, v), 1e-9), 0.0, 1.0) * v - X; float far = length(q) / glow_b.w;
        float at_ = clamp((dot(sn.xyz, views * (q / max(length(q), 1e-6))) + 0.42) / 1.42, 0.0, 1.0), much = glow_a.w * pow(at_, 1.5) / (1.0 + pow(far / 3.4, 2.2)) * smoothstep(17.0, 9.0, far);
        c += mix(vec3(1.0, 0.60, 0.24), vec3(1.0, 0.80, 0.52), smoothstep(4.0, 1.2, far)) * much * 1.15 * risen + core * sum.x * vec3(1.0, 0.72, 0.42) * much * 0.7; }
      if (warm_a.w > 0.002) { vec3 v = warm_b.xyz - warm_a.xyz; float u = dot(X - warm_a.xyz, v) / dot(v, v), e = length(X - warm_a.xyz - clamp(u, 0.0, 1.0) * v) / warm_b.w;
        float m = warm_a.w * smoothstep(1.9, 1.2, e) * smoothstep(1.0, 0.0, u); c = c * (1.0 - 0.35 * m) + vec3(1.0, 0.52, 0.20) * m * (0.05 + 0.16 * lamp * lamp + 0.34 * smoothstep(0.45, 0.0, u) + 0.22 * pow(1.0 - f_, 2.0)); }
      if (ember_cm > 0.0) {                                            // a gesture's own point is the lamp: gold falls on what looks at it and fades towards the wrist; all else is a rim in the dark
        float fine_ = pow(clamp(sum.x, 0.0, 1.0), 1.7) * risen; vec3 edge_ = mix(vec3(0.46, 0.24, 0.95), vec3(0.98, 0.30, 0.50), smoothstep(-0.55, 0.55, sn.y - 0.6 * sn.x));
        c = edge_ * (0.80 * pow(1.0 - f_, 3.5) + 0.014 + 0.036 * lamp * lamp * lamp) * risen + vec3(1.0, 0.70, 0.30) * 0.42 * fine_;
        for (int i = 0; i < 2; i++) if (ember[i].w > 0.0) {
          vec3 q = ember[i].xyz - X; float far = length(q) / ember_cm, at_ = clamp((dot(sn.xyz, views * (q / max(length(q), 1e-6))) + 0.22) / 1.22, 0.0, 1.0);
          float m = ember[i].w * (pow(at_, 1.4) / (1.0 + pow(far / 3.6, 2.0)) * smoothstep(15.0, 6.0, far) + 0.55 * exp(-pow(far / 1.25, 2.0)));      // (and the flesh right at it glows through)
          if (ember[1].w < 0.0) { float off_ = dot(X - ember[0].xyz, ember[1].xyz) / ember_cm;      // between two palms: it comes out along the seam, and hardly anywhere else
            m = ember[i].w * (0.25 * m / ember[i].w + (1.5 * exp(-pow(off_ / 0.55, 2.0)) + 0.30 * exp(-abs(off_) / 1.3)) / (1.0 + pow(far / 5.5, 3.0))); }
          c += mix(vec3(1.0, 0.46, 0.15), vec3(1.0, 0.76, 0.42), smoothstep(6.0, 1.0, far)) * m * (0.95 + 1.1 * fine_); } } } }
  if (!body && act.x > 0.0) {                                          // played: it opens from the middle, or shape by shape; one group of shapes answers each beat
    float r0 = act.z < 0.5 || big > 0.12 ? length(px - heart) / W : 0.08 + 0.80 * hash(vec2(own * 47.0, 5.0)), there = smoothstep(0.0, 0.09, act.y - r0), a_ = min(1.45 * act.x, 1.0);
    float turn = mod(act.w - floor(4.0 * hash(vec2(own * 71.0, 8.0))), 4.0), beat_ = exp(-1.1 * turn);
    float two = act.w / 8.0, mine_ = floor(4.0 * hash(vec2(own * 23.0, 11.0))), over = smoothstep(0.0, 0.12, fract(two));      // and while all of it is lit one group rests, another one every two bars
    float rest = mine_ == mod(floor(two), 4.0) ? over : mine_ == mod(floor(two) + 3.0, 4.0) ? 1.0 - over : 0.0;
    there *= 1.0 - 0.90 * rest * smoothstep(0.75, 1.3, act.y);
    lit *= mix(1.0, (0.012 + 0.988 * there) * (0.60 + 0.68 * beat_ + 0.30 * rim_), a_); fill *= mix(1.0, there, a_);
  }
  c = c * lit + (body ? vec3(0.0) : col * (0.022 * mix(1.0, 0.12, act.x) + 0.20 * fill));
  if (dark < 0.01 && !body) c *= lift.y;
  if (solids > 0 && !body) {                                            // round a model and the hands the pattern steps back, and their shadow lies on it
    float sh = 0.0, rim2 = 0.0; vec2 u = gl_FragCoord.xy / vec2(textureSize(solid, 0)), e = 2.2 / vec2(textureSize(shade, 0));
    for (int i = 0; i < 8; i++) { float a = float(i) * 0.785398 + 0.3; sh += textureLod(shade, u + vec2(cos(a), sin(a)) * e * (i % 2 == 0 ? 1.0 : 0.5), 0.0).r; rim2 = max(rim2, textureLod(shade, u + vec2(cos(a), sin(a)) * e * 0.9, 0.0).g); }
    float by = smoothstep(0.02, 0.55, 0.5 * (textureLod(shade, u, 3.0).g + textureLod(shade, u, 4.5).g));
    c *= (1.0 - 0.82 * sh * 0.125) * (1.0 - mix(0.72, 0.86, thrown.y) * by) * mix(1.0, 0.34 + 0.66 * smoothstep(0.10, 0.42, palm), thrown.y * act.x) * (1.0 - 0.96 * smoothstep(0.15, 0.75, rim2));      // and a dark margin sets them apart
  }
  c *= body ? sn.w : 1.0 - 0.66 * duck;                                // the hand that plays is the brightest, its arm ends in the dark; the other one and the wall step back
  if (body) out_ *= mix(1.0, 1.0 - smoothstep(0.10, 0.50, sn.w), lying);      // the strands end where the arm comes into the light
  if (max(out_.x, out_.y) > 0.0) c += (1.0 + 1.3 * lying) * (mix(col_, vec3(1.0), 0.45) * out_.x * 1.1 + col_ * out_.y * 0.30) * loud;      // an opening is drawn over what steps back round the hands
  if (thrown.y > 0.5) {                                                   // light gathers in the palms; a cast throws it: a ring of light runs ahead of the new colour, bright at first
    c += (0.4 * col + 0.35) * thrown.x * (body ? 0.30 : 1.0) * (0.55 * exp(-pow(palm / 0.030, 2.0)) + 0.16 * exp(-palm / 0.045));
    for (int i = 0; i < 4; i++) if (fronts[i] > 0.0 && fronts[i] < 0.6) { float k = (fronts[i] - palm) * W / (2.5 * w);
      c += (0.6 * col + 0.4) * exp(-k * k) * pow(1.0 - fronts[i] / 0.6, 1.5) * 0.85; }
  }
  if (fill_.z > 0.0 && !body && id > 0) c *= mix(1.0, smoothstep(0.0, 1.3, near(px, id, texelFetch(field, at, 0)).x), fill_.z);      // every shape ends softly: its edge is laid out coarser than it may be drawn
  if (touches > 0 || ball.w > 0.0 || told.x + fill_.z > 0.0) { vec3 l = answer(px, id, body ? 1e4 : fill_.z > 0.0 && id > 0 ? near(px, id, texelFetch(field, at, 0)).x : texelFetch(field, at, 0).x, line.x, body);
    c = c * max(1.0 + l.x, 0.0) + (body ? 0.0 : max(l.x, 0.0)) * (0.35 * col + 0.65) * (0.55 * sum.x + 0.10 * sum.y) + (0.45 * col + 0.55) * l.y * (1.0 + 0.8 * dark) + col * l.z * (1.0 + 1.2 * dark) + gold_ * (1.0 + dark); }      // lines that are bright already can only turn whiter
  c = 1.0 - exp(-c * 1.7 * tone.z);
  if (body) { vec3 s_ = 1.0 - exp(-1.7 * tone.z * (mix(col_, vec3(1.0), 0.45) * under_.x * 1.1 + col_ * under_.y * 0.30)); c = c * there_ + s_ * (1.0 - there_); }
  o = vec4(c, body ? (alone > 0.5 ? 1.0 - (1.0 - there_) * below_ : 1.0) : clamp(max(c.r, max(c.g, c.b)) * 1.4, 0.0, 1.0));
}
"""
from .touches import SWAY_GLSL as _SWAY                                 # noqa: E402
NEON_FS = NEON_FS.replace("//TOUCHES", "uniform float alone, lying;      // lying: hands that touch the wall are near it as a whole, and yet not dark; alone 1: only what stands in space is drawn, for the block wall" + _SWAY + """
vec4 near(vec2 p, int id, vec4 was){                                   // the field between its pixels, of this part only
  ivec2 last = textureSize(ids, 0) - 1, a = ivec2(floor(p - 0.5)); vec2 f = fract(p - 0.5); vec4 s = vec4(0.0); float n = 0.0;
  for (int i = 0; i < 4; i++) { ivec2 k = clamp(a + ivec2(i % 2, i / 2), ivec2(0), last); if (int(texelFetch(ids, k, 0).r) != id) continue;
    float w = (i % 2 == 0 ? 1.0 - f.x : f.x) * (i < 2 ? 1.0 - f.y : f.y); s += texelFetch(field, k, 0) * w; n += w; }
  return n > 0.02 ? s / n : vec4(0.0, was.yzw);
}
""", 1)


class Neon:
    """The drawing part, one for a window's context."""

    def __init__(self, ctx, models_dir=None):
        import moderngl
        self.ctx, self.mgl = ctx, moderngl
        self.show = ctx.program(vertex_shader=_FULL, fragment_shader=NEON_FS)
        skin = _VS.replace("#version 330\n", "#version 330\n#define SKIN\n", 1)
        self.solid, self.skin = ctx.program(vertex_shader=_VS, fragment_shader=SOLID_FS), ctx.program(vertex_shader=skin, fragment_shader=SOLID_FS)
        self.dark, self.small = ctx.program(vertex_shader=skin, fragment_shader=SHADE_FS), ctx.program(vertex_shader=_FULL, fragment_shader=SMALL_FS)
        self.small_vao, self._told = ctx.vertex_array(self.small, []), {}      # which room each program was told about last
        self.vao = ctx.vertex_array(self.show, [])
        self.fields = Fields()
        self.models = Models(models_dir) if models_dir else None
        self.field = self.mesh = self.hand = self.target = self.space = self.shade = self.rounds = self.stamp = None
        self._stamped = None
        self.drawn = self.dim = False
        self.murk = 0.0
        self._round = None                                             # (which form, where it is round), worked out in a thread
        self._form, self._asked_form = None, 0.0
        self._look, self._there = 0.0, False                           # when to look for the measured form again; whether it was there
        self._seen = {}                                                # what `_walls` worked out
        self._forms = None                                             # (the source of measured forms, their textures)

    def _drop(self, *names):
        for n in names:
            for o in getattr(self, n) or ():
                if hasattr(o, "release"):
                    o.release()
            setattr(self, n, None)

    def release(self):
        self._drop("field", "mesh", "hand", "target", "space", "shade", "rounds", "stamp")
        for o in (self.vao, self.show, self.solid, self.skin, self.dark, self.small_vao, self.small):
            o.release()

    def measured_form(self, room_file, sset):
        """(texture, its px across, down, its lens) of the form measured for organic things, or None. It lies beside the room's file."""
        path = room_file.with_name("form.npz") if room_file is not None else None
        now = time.monotonic()
        if now > self._look:                                             # asking for a file in every frame costs milliseconds on a busy machine
            self._look, self._there = now + 1.0, path is not None and path.exists()
        if not self._there:
            return None
        try:
            from . import forms as F
        except ImportError:                                            # this Stage cannot measure forms
            return None
        if self._forms is None:
            self._forms = (F.Source(), F.Forms(self.ctx))
        if self._form is None or now > self._asked_form:                 # (it looks at the file, too)
            self._asked_form, self._form = now + 1.0, self._forms[0].get(path, sset)
        form = self._form
        if form is None or not form.measured:
            self._form = None
            return None
        rows, cols = form.data.shape[:2]
        return self._forms[1].texture(form), cols * form.step, rows * form.step, (*form.centre, form.focal, 0.0), self._rounds(form)

    def _rounds(self, form):
        """The texture that says where a form is truly round; None until that is worked out."""
        if self._round is None or self._round[0] is not form:
            job = self._round = [form, None, None]                      # the form, the picture, its texture

            def work():
                try:
                    job[1] = round_pieces(form.data[..., 1], form.data[..., 2])
                except Exception:                                      # noqa: BLE001  without OpenCV nothing counts as round
                    job[1] = np.zeros(form.data.shape[:2], np.uint8)
            threading.Thread(target=work, name="neon-round", daemon=True).start()
        job = self._round
        if job[1] is not None and job[2] is None:
            self._drop("rounds")
            t = self.ctx.texture(job[1].shape[::-1], 1, job[1].tobytes(), alignment=1)
            t.repeat_x = t.repeat_y = False
            job[2], self.rounds = t, (t,)
        return job[2]

    def load(self, f):
        """Sends a Field to the graphics card."""
        ctx, (w, h) = self.ctx, f.output
        self._drop("field")
        a = ctx.texture((w, h), 4, f.data.tobytes(), dtype="f4")
        b = ctx.texture((w, h), 1, f.ids.tobytes(), dtype="u1", alignment=1)
        c = ctx.texture((2, len(f.parts)), 4, f.parts.astype("f4").tobytes(), dtype="f4")
        for t in (a, b, c):
            t.filter = (self.mgl.NEAREST, self.mgl.NEAREST)
            t.repeat_x = t.repeat_y = False
        self.field = (a, b, c, (w, h))
        self.drawn = len(f.parts) > 1 or f.parts[0][7] < 0.95          # shapes were drawn; one that fills the picture is only the picture
        self.dim = bool((f.parts[:, 6] > 0).any())
        area = np.maximum(f.parts[:, 7], 0.0)
        self.murk = float((np.clip(f.parts[:, 6], 0.0, 1.0) * area).sum() / max(area.sum(), 1e-6))      # how much of the room is dark

    def _hand(self):
        """The skin of the hands: sent once, bent by the graphics card."""
        if self.hand is None:
            from .hands import arcs, skin
            points, tri = skin()
            on, cuts = arcs()
            points = np.concatenate([points, on], 1)
            self.skin["cuts"].write(cuts.tobytes())
            vbo, ibo = self.ctx.buffer(points.tobytes()), self.ctx.buffer(tri.tobytes())
            one = lambda prog, spec, *names: self.ctx.vertex_array(prog, [(vbo, spec, *names)], index_buffer=ibo)
            self.hand = (one(self.skin, "3f 3f 2f 4f 4f 2f", "pos", "nrm", "of", "bone", "much", "skin"), one(self.dark, "3f 20x 4f 4f 8x", "pos", "bone", "much"), vbo, ibo)
        return self.hand

    @staticmethod
    def _put(prog, **values):
        """Tells a program what it has and does not know yet. (`k in prog` would go through all its names each time; and most values are the same as in the last frame.) Whatever is told
        this way must be told this way only."""
        if prog.extra is None:
            prog.extra = {k: prog[k] for k in prog}, {}
        has, told = prog.extra
        for k, v in values.items():
            u = has.get(k)
            if u is None:
                continue
            if isinstance(v, np.ndarray):
                raw = np.asarray(v, "f4").tobytes()
                if told.get(k) != raw:
                    told[k] = None
                    u.write(raw)
                    told[k] = raw
            elif k not in told or told[k] != v:
                told[k] = None
                u.value = v
                told[k] = tuple(v) if isinstance(v, list) else v

    def _through(self, vao, prog, space, size, reach, eye=None, **values):
        """Draws one thing by way of every wall it can be seen on. reach: (its middle, its radius) in the world."""
        key, rows, both = self._walls(space, size, None if eye is None else tuple(eye))
        if self._told.get(id(prog)) != key:
            self._told[id(prog)] = key
            self._put(prog, **both)
        self._put(prog, **values)
        middle, radius = np.append(reach[0], 1.0), reach[1]
        for i, near, size_, window, box in rows:
            if near @ middle - radius * size_ > 1.0:
                continue                                               # it is behind this wall altogether
            if len(rows) > 1:                                          # or beside it: a ball round it is not seen on what the projector lights of this wall
                q = window @ (_BALL * radius + middle).T
                if (q[3] > 1e-4).all():
                    x, y = q[0] / q[3], q[1] / q[3]
                    if x.max() < box[0] or x.min() > box[2] or y.max() < box[1] or y.min() > box[3]:
                        continue
            prog["mine"].value, prog["near_"].value = i, tuple(near)
            prog["window"].write(window.T.astype("f4").tobytes())
            vao.render(self.mgl.TRIANGLES)

    def _walls(self, space, size, eye):
        """(a key, [(wall, how near, its scale, the matrix to the window, which part of the window it takes), ...], what the programs need of the room): the same in every frame
        until the room, the viewer or the window changes."""
        key = (id(space), size, eye)
        got = self._seen.get(key)
        if got is None or got[0] is not space:
            from .blocks import on_walls
            g, scale, planes = space.g, size[0] / space.g.size[0], np.zeros((WALLS, 4), "f4")
            for i, (n, p, _, _) in enumerate(g.walls):
                planes[i] = (*n, float(np.dot(n, p)))
            both = dict(wn=planes, walls=len(g.walls), eyeL=(g.centre[0] * scale, g.centre[1] * scale, g.focal * scale, float(size[1])), eye_=tuple(space.eye if eye is None else eye), unit=1.0 / float(np.linalg.norm(space.g.middle - space.eye)),
                        look=np.stack([space.right, space.over, -space.ahead]).T)
            x, y = np.meshgrid(np.linspace(0, 1, 65), np.linspace(0, 1, 37))
            _, who = on_walls(g, np.stack([x.ravel() * g.size[0], y.ravel() * g.size[1]], 1))
            who, x, y, rows = who.reshape(x.shape), 2 * x - 1, 1 - 2 * y, []
            for i in range(len(g.walls)):
                m = who == i
                if m.any():
                    near = space.nearness(i, eye)
                    rows.append((i, near, float(np.linalg.norm(near[:3])), space.matrix(i, eye), (x[m].min() - 0.04, y[m].min() - 0.06, x[m].max() + 0.04, y[m].max() + 0.06)))
            if len(self._seen) > 16:
                self._seen.clear()
            got = self._seen[key] = (space, key, rows, both)
        return got[1:]

    def _solids(self, size, s):
        """The things in 3D, as what lies nearest at every pixel. Gives how many there are."""
        ctx, space = self.ctx, s["space"]
        if self.models:
            if s["model"]:                                             # a look without one leaves it where it is: the same painter may draw one with it in this very frame
                self.models.want(s["model"])
            got = self.models.ready()
            if got is not None:
                self._drop("mesh")
                if got[0] is not None and len(got[0]):
                    vbo = ctx.buffer(got[0].tobytes())
                    self.mesh = (ctx.vertex_array(self.solid, [(vbo, "3f 3f 2f", "pos", "nrm", "of")]), vbo)
        model = self.mesh is not None and bool(s["model"])
        if not model and not s["bodies"]:
            return 0
        if self.space is None or self.space[0].size != size:
            self._drop("space")
            tex = [ctx.texture(size, 4, dtype=k) for k in ("f4", "f2")]
            for t in tex:
                t.filter = (self.mgl.NEAREST, self.mgl.NEAREST)
                t.repeat_x = t.repeat_y = False
            deep = ctx.depth_renderbuffer(size)
            self.space = (*tex, deep, ctx.framebuffer(tex, deep))
        if self.shade is None:
            t = ctx.texture((480, 270), 2)
            t.filter = (self.mgl.LINEAR_MIPMAP_LINEAR, self.mgl.LINEAR)
            t.repeat_x = t.repeat_y = False
            self.shade = (t, ctx.framebuffer([t]))
        f = self.space[3]
        f.use()
        ctx.viewport = (0, 0, *size)
        f.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        ctx.enable(self.mgl.DEPTH_TEST)
        try:
            if model:
                at, wall, radius, clock, front, across = s["place"]
                rec = self.models.facing if self.models else DEFAULT
                placed = space.model(at, wall, radius, rec, swing(*clock, rec["swing"]), front, across)
                self._through(self.mesh[0], self.solid, space, size, (at, radius), place=placed.T, kind=0, rings=s["rings"][0], veil=0.0, bright=1.0, ids=1, parts=2, root=-1e6)
            from .hands import LONG, duals
            reach = [(m[:3, 3], 1.15 * LONG * math.sqrt(float(m[:3, 1] @ m[:3, 1]))) for _, m in s["bodies"]]
            posed = [dict(place=m.T, bones=duals(bones)) for bones, m in s["bodies"]]
            self.field[1].use(1)
            self.field[2].use(2)
            whose = self._whose(s["bodies"], s["holes"])
            for vao_args, own, r, veil, bright, root in zip(posed, whose, reach, s.get("veils") or (0.0,) * len(posed), s.get("bright") or (1.0,) * len(posed), s.get("roots") or (-1e6,) * len(posed)):
                self._through(self._hand()[0], self.skin, space, size, r, rings=s["rings"][1], kind=s["skin"], slices=s["slices"], veil=veil, bright=bright, root=root, whose=own, outK=self.field[3][0] / size[0], ids=1, parts=2, **{"from": tuple(r[0])}, **vao_args)
            ctx.disable(self.mgl.DEPTH_TEST)
            self.shade[1].use()
            ctx.viewport = (0, 0, *self.shade[0].size)
            self.shade[1].clear()
            small = self.shade[0].size
            self.space[0].use(3)                                       # the things themselves, small, from the picture that is there already
            self.small["solid"].value = 3
            self.shade[1].color_mask = False, True, True, True
            self.shade[1].use()
            self.small_vao.render(self.mgl.TRIANGLES, vertices=3)
            self.shade[1].color_mask = True, False, True, True                     # and the shadow the hands throw
            self.shade[1].use()
            for vao_args, r in zip(posed, reach):
                self._through(self._hand()[1], self.dark, space, small, r, eye=s["lamp"], **vao_args)
            self.shade[1].color_mask = True, True, True, True
            self.shade[0].build_mipmaps()
        finally:
            ctx.disable(self.mgl.DEPTH_TEST)
        return 1

    @staticmethod
    def _whose(bodies, holes):
        """For each hand the number (from 1) of the opening its arm comes out of; 0: none."""
        out = []
        for _, m in bodies:
            d, best = m[:3, 1] / math.sqrt(float(m[:3, 1] @ m[:3, 1])), (math.inf, 0)
            for k, (c, _, v, _) in enumerate(holes[:2]):
                x = c[:3] - m[:3, 3]
                off = x - (x @ d) * d
                best = min(best, (math.sqrt(float(off @ off) / float(v @ v)), k + 1))
            out.append(float(best[1]) if best[0] < 2.0 else 0.0)
        return out

    def known(self, sset):
        """Asks for the mapping's shapes; whether there are some on the graphics card by now."""
        self.fields.want(sset)
        f = self.fields.ready()
        if f is not None:
            self.load(f)
        return self.field is not None

    def stamped(self, shape, space):
        """The texture with a hand's own shape, 1 where it is: the drawn hand at the moment it pressed. Drawn once for each."""
        ctx = self.ctx
        if self.stamp is None:
            t = ctx.texture((480, 270), 1)
            t.filter = (self.mgl.LINEAR_MIPMAP_LINEAR, self.mgl.LINEAR)
            t.repeat_x = t.repeat_y = False
            self.stamp = (t, ctx.framebuffer([t]))
        if self._stamped is not shape:
            self._stamped, back = shape, _bound(ctx)
            ctx.disable(self.mgl.BLEND | self.mgl.DEPTH_TEST)
            self.stamp[1].use()
            ctx.viewport = (0, 0, *self.stamp[0].size)
            self.stamp[1].clear()
            if shape is not None:
                from .hands import LONG, duals
                b, m = shape
                self._through(self._hand()[1], self.dark, space, self.stamp[0].size, (m[:3, 3], 1.15 * LONG * float(np.linalg.norm(m[:3, 1]))), place=m.T, bones=duals(b))
            self.stamp[0].build_mipmaps()
            if back is not None:
                back.use()
        return self.stamp[0]

    def draw(self, sset, size, s, form=None):
        """The picture for a window of `size`; None until the shapes are worked out. s: what `settings` gives. form: what `measured_form` gives."""
        if not self.known(sset):
            return None
        ctx, back = self.ctx, _bound(self.ctx)
        ctx.disable(self.mgl.BLEND)
        try:
            n = self._solids(size, s)
            if self.target is None or self.target[0].size != size:
                self._drop("target")
                t = ctx.texture(size, 4)
                t.repeat_x = t.repeat_y = False
                self.target = (t, ctx.framebuffer([t]))
            out = self.field[3]
            for k, t in enumerate(self.field[:3]):
                t.use(k)
            if n:
                self.space[0].use(3)
                self.space[1].use(4)
                self.shade[0].use(6)
            if form is not None:
                form[0].use(5)
                (form[4] or form[0]).use(7)
            x, y = s["from"]
            holes, room = s["holes"], self._walls(s["space"], size, None)[2] if s["holes"] or s.get("ember_cm") else None
            self.show["holeC"].write(np.array([holes[k][0] if k < len(holes) else np.zeros(4) for k in (0, 1)], "f4").tobytes())
            if room:                                                   # where a lit spot of the wall is, in the room
                g = s["space"].g
                self.show["walls"].value, self.show["lens"].value = room["walls"], (g.centre[0], g.centre[1], g.focal)
                self.show["wn"].write(room["wn"].tobytes())
                self.show["eye_"].value, self.show["unit"].value = room["eye_"], room["unit"]
            if holes:
                self.show["holeU"].write(np.array([holes[k % len(holes)][1] for k in (0, 1)], "f4").tobytes())
                self.show["holeV"].write(np.array([holes[k % len(holes)][2] for k in (0, 1)], "f4").tobytes())
                self.show["holeW"].value = [holes[k][3] if k < len(holes) else -1 for k in (0, 1)]
                self.show["holeX"].write(sleeves_of(holes, s["bodies"], s["space"]).tobytes())
            heart = (0.25 * (s["palms"][0] + s["palms"][2]) * 2 * out[0], 0.25 * (s["palms"][1] + s["palms"][3]) * 2 * out[1]) if s["cast"][1] > 0.5 else (0.5 * out[0], 0.5 * out[1])
            values = dict(held=s["held"], act=s["act"], heart=heart, field=0, ids=1, parts=2, solid=3, facing_=4, shade=6, round_=7, palms=tuple(p * out[k % 2] for k, p in enumerate(s["palms"])), thrown=s["cast"], lift=(s["lift"], 1.0 - 0.3 * s["lift"] if self.dim else 1.0), form=5, solids=n, view_=(out[0] / size[0], float(size[1]), float(out[0]), float(out[1])),
                          formK=(1.0 / form[1], 1.0 / form[2], 1.0, s["true"] if self.drawn else 2.0) if form is not None else (1.0, 1.0, 0.0, 0.0), formL=form[3] if form is not None else (0.0, 0.0, 1.0, 0.0), line=s["line"], tone=s["tone"],
                          beat=s["beat"], from_=(x * out[0], y * out[1], s["one"], s["soft"]), fronts=tuple(s["fronts"]), steps=s["steps"], states=s["states"], loop_=s["loop"], only_=s.get("only", 0), by_turns=s.get("by_turns", 0))
            t = s.get("touches")
            if t:
                t = {k: v for k, v in t.items() if k != "stamp"}
                self.stamped(s["touches"].get("stamp"), s["space"]).use(12)
                t["stamp"] = 12
            values.update(ember=np.array(s.get("ember") or ((0.0,) * 4,) * 2, "f4"), ember_cm=s.get("ember_cm", 0.0), murk=self.murk, clears=s.get("clears", 0.0), alone=float(bool(s.get("alone"))), lying=s.get("lying", 0.0), kin=s.get("kin", -1.0), thread=float(s.get("skin") == 1), own_light=s.get("own_light", 1.0), bare=s.get("bare", 0.0), warm_a=s.get("warm_a", (0.0,) * 4), **{k: s.get(k, (0.0, 0.0, 0.0, float(k == "glow_b"))) for k in ("glow_a", "glow_b", "gift_a", "gift_b", "gift_c")}, views=np.stack([s["space"].right, s["space"].over, -s["space"].ahead]).T, warm_b=s.get("warm_b", (0.0, 0.0, 0.0, 1.0)), **(t or dict(touches=0, duck=0.0, ball=(0.0,) * 4)))
            self._put(self.show, **values)
            self.target[1].use()
            ctx.viewport = (0, 0, *size)
            self.vao.render(self.mgl.TRIANGLES, vertices=3)
        finally:
            if back is not None:
                back.use()
        return self.target[0]


def sleeves_of(holes, bodies, space):
    """float32 (2, 3), for each opening: how long its sleeve is, 4 where there is room for it and less where another arm comes out of the wall in its way; and how much of its strands runs on
    over the arm: all where one sees the arm go the way its sleeve does, none where it stands out of the wall and they would cross its own lines; and how far the wrist is from the opening: the hand itself never dissolves."""
    out = np.array([[4.0, 1.0, 1e3]] * 2, "f4")
    ease = lambda x: x * x * (3 - 2 * x)
    for k, (c, u, v, _) in enumerate(holes[:2]):
        for other in (o for j, o in enumerate(holes[:2]) if j != k):
            x = other[0][:3] - c[:3]
            on, beside = -float(x @ u) / float(u @ u), abs(float(x @ v)) / float(v @ v)
            r = math.sqrt(float(other[2] @ other[2]) / float(u @ u))
            if on > 0:
                room = max(on - 1.6 * r, 1.0)                          # up to the other one's rim
                near = ease(min(max((4.4 - beside) / 1.4, 0.0), 1.0)) * float(other[0][3])
                out[k, 0] = min(4.0, room) * near + 4.0 * (1 - near)
        for (_, m), own in zip(bodies, Neon._whose(bodies, holes)):
            if own == k + 1:
                out[k, 2] = max(float((m[:3, 3] - c[:3]) @ m[:3, 1]) / math.sqrt(float(m[:3, 1] @ m[:3, 1])), 1e-4)      # none while the wrist is still in the wall: a hand that comes out is whole
                a, b, c_ = pixels(space, np.array([c[:3], c[:3] + u, c[:3] + 0.35 * (m[:3, 3] - c[:3])]))
                a, b = (b - a) * space.g.size, (c_ - a) * space.g.size
                cos = float(a @ b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-9)
                out[k, 1] = ease(min(max((cos - 0.80) / 0.16, 0.0), 1.0))
    return out


def settings(v, sweeps, t, space, watch=(0.5, 0.5), model="", hands=None):
    """The numbers of one frame from the controls (room.State.values), the sweeps, the clock and the hands. space: facing.Space, the room and the viewer's place."""
    at, gap = v["room_sweep_at"], max(v["room_size"] * 0.25, 5.0)
    width, aspect = space.g.size[0], space.g.size[0] / space.g.size[1]
    model = model if int(round(v["room_shape"])) == 2 else ""
    thing, wall = space.wall_at(v["room_px"], v["room_py"])
    k = min(max(2 * at - 1, 0.0), 1.0)
    x, y = (a + (b - a) * k for a, b in zip((watch[0], 1.0 - watch[1]), space.pixel(thing)))
    big = min(v["room_big"], 0.20) if model and hands is not None and hands.on else v["room_big"]      # a shape between two hands leaves them their room
    radius = big * space.half(thing)
    stands = thing + (space.eye - thing) / max(float(np.linalg.norm(space.eye - thing)), 1e-6) * 0.95 * radius      # before the wall, its back touching it
    bodies, palms, cast, holes = (), (0.0,) * 4, (0.0, 0.0), ()
    if hands is not None and hands.on:                                 # beside the 3D shape, or the middle of the set
        middle = (v["room_px"], v["room_py"]) if model else (0.0, 0.0)
        hands.beside = 1.8 * big if model else 0.0
        bodies, p, holes = hands.ahead(space, middle)
        if len(p) == 2:                                                # a hand that is in the wall has no light and no shade of its own there: its palm goes over into the other one's
            out = [min(max((o.x[18] - 0.36) / 0.5, 0.0), 1.0) for o in hands.each]
            if max(out) > 0.99:
                p = [tuple(b + (a - b) * k * k * (3 - 2 * k) for a, b in zip(p[n], p[1 - n])) for n, k in enumerate(out)]
        palms, cast = (*p[0], *p[-1]) if p else (0.0,) * 4, (hands.charge(), 1.0 if p else 0.0)
    thick = min(max(gap * v["room_width"] * 0.36 * (1.0 + 0.25 * sweeps.bass), 1.0), 0.6 * gap)
    u = sweeps.uniforms()
    lamp = space.g.middle + space.over * 0.55 * space.half(thing) * 2 - space.ahead * 0.8 * float(np.linalg.norm(space.g.middle - space.eye))
    return dict(lift=v["room_lift"], true=min(float(math.floor(2 * v["room_true"] + 0.5)), 2.0), line=(gap, thick, v["room_dash"], float(round(v["room_pattern"]))), tone=(v["room_hue"], v["room_range"], v["room_strength"], 0.0),
                rings=(0.5 * width / (gap * 1.5) * v["room_big"], 9.5 / gap),      # rings of a model stand about as far apart as the lines; a hand has about five to a finger
                beat=(u["clock"] * 4.0, sweeps.loud, sweeps.bass, v["room_fine"]), one=min(2 * at, 1.0), soft=u["soft"], act=u["act"], fronts=u["fronts"], steps=u["steps"], states=u["states"], loop=4.0 * getattr(sweeps.t, "loop", 0.0),
                space=space, lamp=lamp, model=model, place=(stands, wall, radius, (t, v["room_turn"]), math.pi * v["room_front"], v["room_across"]),
                bodies=bodies, palms=palms, cast=cast, touches=None, alone=False, lying=0.0, holes=holes, held=max((o.told[2] for o in hands.each if o.told is not None), default=0.0) if bodies else 0.0, skin=(1, 0, 2)[int(round(v["room_hand_skin"]))], slices=(0.0, -0.80, 0.60, 15.0 / max(v["room_hand_big"] * space.half(thing), 1e-6)), **{"from": (x, y)})
