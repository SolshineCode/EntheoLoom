"""Hiding behind real things: what is drawn must stop exactly at a leaf's outline, or the trick is lost.

A projector lights a leaf as well as the wall behind it. So whatever is "behind" a leaf is not drawn on it at all, and a thin margin beside it stays dark, or light would spill
on its edge. The same holds for the borders of the mapped surfaces: beyond them nothing is drawn.

    build(things, choices)     Cover: for every pixel of the output how far it is from what hides, to a part of a pixel, and which thing that is
    Covers                     the same beside the show, asked every frame, never waited for
    Veil(ctx)                  the graphics card's side, for ANY drawing into the output. Put `GLSL` into a fragment shader and multiply by
                                   veil(front)      0 hidden .. 1 seen; front: the number of the one thing this figure stands BEFORE, 0 none: all things hide it
                                   veil_at()        (px to the nearest edge, + in the open; the number of that thing, 255 beside every surface)
                               and call `use(program, ..., output=, size=)` before drawing

What a surface does is its own choice, surface["fairy"]: auto (things hide, walls are flown over, a ceiling is left alone; a cloth that hangs on a wall hides), behind (it hides),
front (it hides nothing, they pass before it), off (nothing is ever drawn on it)."""
import threading
from typing import NamedTuple

CHOICES = ("auto", "behind", "front", "off")
MARGIN = 1.6                   # output px beside an edge that stay dark
NOWHERE = 255                  # the number for what lies beside every surface
GAP = 0.003                    # an opening smaller than this share of the largest one is no opening: slits between boards, holes that a scan left
NEAR = 7                       # px: nearer than this the distance is worked out exactly


class Cover(NamedTuple):
    dist: object               # float32 (h, w), rows from the top: px to the nearest edge of what hides; + open, - hidden
    label: object              # uint8 (h, w): the n of the thing (stage.mapping.things) that hides here, or of the nearest one; NOWHERE beside every surface; 0 none at all
    output: tuple
    things: object


def _points(rings):
    """Points one px apart along closed curves, corners included, nothing smoothed: (points, the first and last number of each ring)."""
    import numpy as np
    out, spans, at = [], [], 0
    for r in rings:
        p = np.asarray(r, float)
        d = np.roll(p, -1, 0) - p
        many = np.maximum(1, np.ceil(np.hypot(*d.T))).astype(int)
        q = np.concatenate([p[i] + d[i] * (np.arange(m) / m)[:, None] for i, m in enumerate(many)])
        out.append(q)
        spans.append((at, at + len(q)))
        at += len(q)
    return (np.concatenate(out), spans) if out else (np.zeros((0, 2)), [])


def _exact(dist, where, rings):
    """Sets the size of `dist` at the marked pixels to the true distance to the curves; the sign stays."""
    import numpy as np
    import cv2
    pts, spans = _points(rings)
    h, w = dist.shape
    pad = NEAR + 2
    i = np.floor(pts).astype(int) + pad
    ok = (i >= 0).all(1) & (i[:, 0] < w + 2 * pad) & (i[:, 1] < h + 2 * pad)
    if not ok.any() or not where.any():
        return
    m, which = np.ones((h + 2 * pad, w + 2 * pad), np.uint8), np.zeros((h + 2 * pad, w + 2 * pad), np.int32)
    m[i[ok, 1], i[ok, 0]] = 0
    which[i[ok, 1], i[ok, 0]] = np.nonzero(ok)[0]
    _, lab = cv2.distanceTransformWithLabels(m, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    of = np.zeros(int(lab.max()) + 1, np.int32)
    of[lab[m == 0]] = which[m == 0]
    ys, xs = np.nonzero(where)
    k = of[lab[ys + pad, xs + pad]]
    after, before = np.arange(len(pts)) + 1, np.arange(len(pts)) - 1
    for a, b in spans:
        after[b - 1], before[a] = a, b - 1
    q, best = np.stack([xs + 0.5, ys + 0.5], 1), np.full(len(xs), np.inf)
    for j in (before[before[k]], before[k], k, after[k]):
        a, d = pts[j], pts[after[j]] - pts[j]
        t = np.clip(((q - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
        best = np.minimum(best, np.hypot(*(q - a - d * t[:, None]).T))
    old = dist[ys, xs]                                                # an outline that is no edge here (one thing before another) does not count
    dist[ys, xs] = np.where(np.abs(best - np.abs(old)) < 1.6, np.copysign(best, np.where(old < 0, -1.0, 1.0)), old)


def _fill(rings, shape):
    """Which pixels have their middle inside the curves."""
    import numpy as np
    from . import cutout as K
    h, w = shape
    return np.asarray(K.raster(dict(rings=[[tuple(p) for p in r] for r in rings]), (w, h), (w, h)))[::-1] > 127


def build(things, choices=None):
    """things: stage.mapping.things.Things. choices: {surface id: one of CHOICES}. Needs OpenCV."""
    import numpy as np
    import cv2
    w, h = things.output
    say = lambda t: (choices or {}).get(t.id, "auto")
    on = np.zeros((h, w), np.uint8)
    hides = []                                                        # rings of what hides
    walls = [t for t in things.walls if say(t) == "front" or say(t) == "auto" and t.kind not in ("ceiling", "cloth")]
    cloths = [t for t in things.walls if say(t) == "auto" and t.kind == "cloth"]
    if not walls:
        walls, cloths = cloths or [t for t in things.walls if say(t) == "auto"], []
    ground = np.zeros((h, w), np.uint8)
    for t in walls:
        ground |= _fill(t.rings, (h, w))
    close = lambda m: cv2.morphologyEx(np.pad(m, 8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))[8:-8, 8:-8]
    seams = close(ground)                                             # two walls that meet in a corner, drawn with a gap of a few px
    covered = np.zeros((h, w), bool)
    for t in cloths + [t for t in things.walls if say(t) == "behind"]:
        m = _fill(t.rings, (h, w))
        if say(t) == "behind" or (m & (seams > 0)).sum() > 0.6 * m.sum():       # it hangs before a wall
            on[m] = t.n
            hides += t.rings
        else:
            ground |= m
            walls.append(t)
    seams = close(ground)
    inside = (things.label > 0) & (things.dist < 0) if things.items else covered
    off = [t.n for t in things.all if say(t) == "off"]
    for t in things.items:
        here = inside & (things.label == t.n)
        if say(t) in ("auto", "behind"):
            on[here] = t.n
            hides += t.rings
        else:
            on[here] = 0
            covered |= here
            hides += t.rings                                          # where it lies over one that hides, its outline is the edge
    seams = seams.astype(bool) | covered | (on > 0)
    for t in things.walls:
        if t.n in off:
            seams &= ~_fill(t.rings, (h, w)) | (on > 0)
    for t in things.items:
        if t.n in off:
            seams &= ~(inside & (things.label == t.n))
    on[~seams] = NOWHERE
    hidden = on > 0
    if not hidden.any():
        return Cover(np.full((h, w), 4000.0, np.float32), on, (w, h), things)
    out, lab = cv2.distanceTransformWithLabels((~hidden).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    of = np.zeros(int(lab.max()) + 1, np.uint8)
    of[lab[hidden]] = on[hidden]
    label = np.where(hidden, on, of[lab])
    _, part, stats, _ = cv2.connectedComponentsWithStats((~hidden).astype(np.uint8), connectivity=4)
    small = stats[:, 4] < GAP * max(int(stats[1:, 4].max()) if len(stats) > 1 else 0, 1)
    small[0] = False
    hidden = hidden | small[part]
    dist = np.where(hidden, 0.5 - cv2.distanceTransform(hidden.astype(np.uint8), cv2.DIST_L2, 5), out - 0.5).astype(np.float32)
    near = np.abs(dist) < NEAR
    if hides:
        _exact(dist, near & (label != NOWHERE), hides)
    edge = [t.rings for t in things.all if t in walls or t.n in off]
    _exact(dist, near & (label == NOWHERE), [r for rs in edge for r in rs])
    return Cover(dist, label, (w, h), things)


class Covers:
    """Works out the newest cover in a thread. `want` gives (the last one that is ready, what `also` made of it): (None, None) until then, and when the newest mapping cannot be worked out."""

    def __init__(self, threaded=True, also=None):
        """also: a function of the Cover, worked out with it (stage.mapping.fairies: the places to hide)."""
        self.threaded, self.also, self.lock = threaded, also, threading.Lock()
        self.ready, self.error = (None, None), ""
        self._asked, self._next, self._busy = None, None, False

    def want(self, things, choices):
        if things is None:
            return self.ready
        ask = (id(things), tuple(sorted(choices.items())))
        if ask == self._asked:
            return self.ready
        self._asked = ask
        with self.lock:
            self._next = (things, dict(choices))
            if self._busy:
                return self.ready
            self._busy = True
        if self.threaded:
            threading.Thread(target=self._work, name="hiding", daemon=True).start()
        else:
            self._work()
        return self.ready

    def _work(self):
        while True:
            with self.lock:
                job, self._next = self._next, None
                if job is None:
                    self._busy = False
                    return
            try:
                c = build(*job)
                self.ready, self.error = (c, self.also(c) if self.also else None), ""
            except Exception as ex:                                    # noqa: BLE001  without OpenCV, or a broken shape: nobody comes out
                self.ready, self.error = (None, None), f"{type(ex).__name__}: {ex}"[:200]


GLSL = """
uniform sampler2D veil_d; uniform usampler2D veil_n; uniform vec4 veil_k; uniform float veil_m;      // px to an edge; whose; (output px per window px, the window's rows, 1 / the output's size); px that stay dark
vec2 veil_at(){ vec2 q = vec2(gl_FragCoord.x, veil_k.y - gl_FragCoord.y) * veil_k.x; ivec2 s = textureSize(veil_n, 0);
  return vec2(texture(veil_d, q * veil_k.zw).r, float(texelFetch(veil_n, clamp(ivec2(q), ivec2(0), s - 1), 0).r)); }
float veil(float front){ vec2 v = veil_at(); if (front > 0.5 && abs(v.y - front) < 0.5) return 1.0; return clamp((v.x - veil_m) / max(veil_k.x, 0.75) + 0.5, 0.0, 1.0); }
"""


class Veil:
    """One for a window's context."""
    UNITS = (8, 9)

    def __init__(self, ctx):
        self.ctx, self.cover, self.tex, self._said = ctx, None, None, {}

    def load(self, cover):
        """Sends a Cover to the graphics card; the same one again costs nothing."""
        if cover is self.cover:
            return
        import moderngl
        w, h = cover.output
        if self.tex is not None and self.tex[0].size == (w, h):
            a, b = self.tex
            a.write(cover.dist.astype("f2").tobytes())
            b.write(cover.label.tobytes(), alignment=1)
        else:
            self.release()
            a = self.ctx.texture((w, h), 1, cover.dist.astype("f2").tobytes(), dtype="f2")
            b = self.ctx.texture((w, h), 1, cover.label.tobytes(), dtype="u1", alignment=1)
            a.filter, b.filter = (moderngl.LINEAR, moderngl.LINEAR), (moderngl.NEAREST, moderngl.NEAREST)
            for t in (a, b):
                t.repeat_x = t.repeat_y = False
            self.tex = (a, b)
        self.cover = cover

    def use(self, *programs, output, size, margin=MARGIN):
        """Ready for drawing with these programs into a window of `size`; False while there is no cover yet."""
        if self.tex is None:
            return False
        for t, u in zip(self.tex, self.UNITS):
            t.use(u)
        key = (output, size, margin)
        if self._said.get(programs) == key:
            return True
        self._said[programs] = key
        for p in programs:
            p["veil_d"].value, p["veil_n"].value = self.UNITS
            if "veil_m" in p:                                          # a shader that asks veil_at() alone has no use for it
                p["veil_m"].value = float(margin)
            p["veil_k"].value = (output[0] / size[0], float(size[1]), 1.0 / output[0], 1.0 / output[1])
        return True

    def release(self):
        for t in self.tex or ():
            t.release()
        self.tex = self.cover = None
