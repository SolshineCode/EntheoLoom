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
from typing import NamedTuple

import numpy as np

from .blocks import _FULL, _bound
from .hands import CONTROLS as _HAND_CONTROLS, Hands

KIND, LOOK = 6, 17             # room_kind, and the surface shader's number
MOST = 128                     # parts
FRONTS = 4                     # fronts under way at once
REACH = 220                    # px beyond the frame that outlines still count
PATTERNS = ("own", "nested", "rosettes", "rings", "strands")
NESTED, ROSETTES, RINGS, STRANDS = 1, 2, 3, 4
FAR = 4000.0

CONTROLS = (
    ("room_dash",     0.0, 1.0, 0.6, "Dashes", "0 whole lines, 1 lines broken into short dashes that run along the shapes"),
    ("room_pattern",  0.0, 4.0, 0.0, "Pattern", "0 each shape its own, 1 nested lines, 2 rosettes, 3 rings across, 4 strands along"),
    ("room_sweep",    0.0, 1.0, 0.5, "Sweeps", "how often a soft front runs out and switches shapes to their next colour; 0 never"),
    ("room_sweep_at", 0.0, 1.0, 0.5, "Sweep from", "0 each shape's own middle, 0.5 the point the eyes watch, 1 where the 3D shape is"),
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


def distances(x0, y0, w, h, pts, way, spans):
    """(distance, way along) for the pixels of a box: the nearest point by a transform, then exact to the pieces of outline beside it."""
    import cv2
    pad = REACH
    m = np.ones((h + 2 * pad, w + 2 * pad), np.uint8)
    i = np.floor(pts - (x0, y0)).astype(int) + pad
    ok = (i >= 0).all(1) & (i[:, 0] < m.shape[1]) & (i[:, 1] < m.shape[0])
    if not ok.any():
        return np.full((h, w), FAR, np.float32), np.zeros((h, w), np.float32)
    which = np.full(m.shape, -1, np.int32)
    which[i[ok, 1], i[ok, 0]] = np.nonzero(ok)[0]
    m[which >= 0] = 0
    _, lab = cv2.distanceTransformWithLabels(m, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    of = np.zeros(int(lab.max()) + 1, np.int32)
    of[lab[m == 0]] = which[m == 0]
    near = of[lab[pad:-pad, pad:-pad]]
    after, before = np.arange(len(pts)) + 1, np.arange(len(pts)) - 1
    for a, b in spans:
        after[b - 1], before[a] = a, b - 1
    P, W = pts.astype(np.float32), way.astype(np.float32)
    out, along = np.empty((h, w), np.float32), np.empty((h, w), np.float32)
    xs = (np.arange(w) + 0.5 + x0).astype(np.float32)
    for r in range(0, h, 64):
        k = near[r:r + 64]
        ys = (np.arange(r, r + len(k)) + 0.5 + y0).astype(np.float32)[:, None]
        best, got = np.full(k.shape, np.inf, np.float32), np.zeros(k.shape, np.float32)
        b = before[k]
        for j in (before[b], b, k, after[k]):
            e = after[j]
            a, d = P[j], P[e] - P[j]
            qx, qy = xs - a[..., 0], ys - a[..., 1]
            t = np.clip((qx * d[..., 0] + qy * d[..., 1]) / np.maximum((d * d).sum(-1), 1e-9), 0, 1)
            dd = (qx - t * d[..., 0]) ** 2 + (qy - t * d[..., 1]) ** 2
            less = dd < best
            best = np.where(less, dd, best)
            got = np.where(less, W[j] + t * (W[e] - W[j]), got)
        out[r:r + 64], along[r:r + 64] = np.sqrt(best), got
    return out, along


def _axis(mask, x0, y0, centre):
    """The long axis of a part: (middle, direction, how many times longer than wide). Nearly round parts lie level, so that they stay mirrored."""
    ys, xs = np.nonzero(mask[::2, ::2])
    x, y = xs * 2.0 + x0 + 1, ys * 2.0 + y0 + 1
    mid = np.array([x.mean(), y.mean()])
    c = np.cov(np.stack([x, y])) if len(x) > 2 else np.eye(2)
    val, vec = np.linalg.eigh(c)
    long_ = math.sqrt(max(val[1], 1e-6) / max(val[0], 1e-6))
    a = vec[:, 1] if long_ > 1.15 else np.array([1.0, 0.0])
    a = np.array([1.0, 0.0]) if abs(a[1]) < 0.12 else np.array([0.0, 1.0]) if abs(a[0]) < 0.12 else a
    out = a @ (mid - centre)                                           # it points outwards, so that what is mirrored gets mirrored lines
    return mid, a * (1 if out > 1e-6 or (abs(out) <= 1e-6 and a.sum() > 0) else -1), long_


def _across(mask, x0, y0, mid, a):
    """For every pixel of a part: px along its axis, and -1..1 across it (its sides are the part's own, smoothed along the way)."""
    h, w = mask.shape
    x, y = (np.arange(w) + 0.5 + x0 - mid[0]).astype(np.float32), (np.arange(h) + 0.5 + y0 - mid[1]).astype(np.float32)[:, None]
    along, side = x * a[0] + y * a[1], y * a[0] - x * a[1]
    lo = math.floor(float(along.min()))
    bins = ((along - lo) / 4).astype(int)
    n = int(bins.max()) + 1
    b, s = bins[mask], side[mask]
    hi_, lo_ = np.full(n, -1e9), np.full(n, 1e9)
    np.maximum.at(hi_, b, s)
    np.minimum.at(lo_, b, s)
    has = hi_ > -1e8
    k = np.exp(-0.5 * (np.arange(-8, 9) / 3.0) ** 2)
    k /= k.sum()
    line = lambda v: np.convolve(np.pad(np.interp(np.arange(n), np.nonzero(has)[0], v[has]), 8, mode="edge"), k, "valid")
    c, half = line(0.5 * (hi_ + lo_)), np.maximum(line(0.5 * (hi_ - lo_)), 1.0)
    at = (along - lo) / 4 - 0.5
    across = (side - np.interp(at, np.arange(n), c)) / np.interp(at, np.arange(n), half)
    return along, np.clip(across, -1.2, 1.2).astype(np.float32), float(np.median(half[has]))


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


def build(output, parts):
    """parts: as nearfield.rings gives them, from the back to the front: [(id, "thing" | "wall", rings)]."""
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
    for n, ((_, kind, rings), (pts, way, spans), box) in enumerate(zip(parts, shapes, boxes)):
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
        d, s = distances(x0, y0, w, h, np.concatenate(P), np.concatenate(S), sp)
        mid, axis, long_ = _axis(mask, x0, y0, centre)
        along, across, half = _across(mask, x0, y0, mid, axis)
        got = np.stack([d, s, along, across], -1)
        data[y0:y1, x0:x1][mask], ids[y0:y1, x0:x1][mask] = got[mask], n + 1
        deep, share = float(d[mask].max()), float(mask.sum()) / (W * H)
        if kind == "wall":
            pattern = (ROSETTES, NESTED, STRANDS)[walls % 3]
            walls += 1
        else:
            pattern = RINGS if long_ > 1.9 else NESTED if deep < 42 else (ROSETTES, STRANDS, NESTED)[things % 3]
            things += 1
        info[n] = (mid[0], mid[1], pattern, _number(n), half, deep, float(kind == "thing"), share)
    _pairs(info, H, W)
    return Field(data, ids, info, (W, H))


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
                f, why = build(sset.output, rings(sset)), ""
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
        self.step, self.fronts, self._since, self._was, self.t, self.loud, self.bass = 0, [], 0.0, 0.0, 0.0, 0.0, 0.0

    def cast(self):
        """Sends a front out now, if there is room for one."""
        if len(self.fronts) < FRONTS and self._since > 0.25:
            self.fronts.append(-0.09 if self.hands.on else 0.0)            # it leaves when the hands are out in front
            self._since = 0.0
            self.hands.cast()
            return True
        return False

    def frame(self, v, sig, dt, calm=False):
        """v: the controls by name; sig: the music's signals, 0..1."""
        get = lambda k: min(max(float((sig or {}).get(k) or 0.0), 0.0), 1.0)
        much, often = v["room_music"], v["room_sweep"]
        self.t = (self.t + dt * v["room_speed"]) % 4096.0
        for name, goal, up, down in (("loud", get("level"), 0.30, 0.8), ("bass", max(get("low"), 0.8 * get("kick")), 0.08, 0.35)):
            x = getattr(self, name)
            setattr(self, name, x + (goal * min(1.0, much * 2) - x) * (1 - math.exp(-dt / (1.2 if calm else up if goal > x else down))))
        self.hands.frame(v, dt, self.loud, self.bass, calm)
        self._since += dt
        hit, was, self._was = max(get("snare"), get("kick")), self._was, max(get("snare"), get("kick"))
        if often > 0.01:
            least = (1.0 - often) ** 2 * 9.0 + (2.5 if calm else 0.85)
            if (hit > 0.5 >= was and much > 0.02 and self._since > least) or self._since > 2.0 * least + 1.0:
                self.cast()
        slow = 0.5 if calm else 1.0
        self.fronts = [a + dt * slow for a in self.fronts]
        while self.fronts and self.fronts[0] > 1.5 * self.CROSS + 2 * self.SOFT:      # past every corner: its state is everybody's
            self.fronts.pop(0)
            self.step = (self.step + 1) % 4096

    def uniforms(self):
        return dict(steps=self.step, fronts=[(a / self.CROSS) for a in self.fronts] + [-9.0] * (FRONTS - len(self.fronts)), soft=self.SOFT / self.CROSS, clock=self.t)


# ------------------------------------------------------------------ things in 3D

SOLID_VS = """#version 330
in vec3 pos; in vec3 nrm; in vec2 of;          // of: the way along the form (rings are drawn across it), its number
uniform mat4 view, lens;
out vec3 n; out vec3 at; out vec2 o_;
void main(){ vec4 p = view * vec4(pos, 1.0); at = p.xyz; n = mat3(view) * nrm; o_ = of; gl_Position = lens * p; }"""
SOLID_FS = """#version 330
in vec3 n; in vec3 at; in vec2 o_; uniform float rings;      // rings: how many to a length of 1 in the form's own space
layout(location = 0) out vec4 a;               // the way along the form, how much of it one pixel covers, its number + 1, how far away it is
layout(location = 1) out vec4 b;               // where it faces, towards us
void main(){ vec3 m = normalize(n); if (dot(m, at) > 0.0) m = -m;
  float t = o_.x * rings; a = vec4(t, max(length(vec2(dFdx(t), dFdy(t))), 1e-6), floor(o_.y + 0.5) + 1.0, -at.z); b = vec4(m, 1.0); }"""


def solid_vertices(mesh):
    """float32 (n, 8): place, direction, way along the longest side, part. From a meshes.Mesh."""
    p = np.asarray(mesh.positions, np.float32).reshape(-1, 3)
    n = np.asarray(mesh.normals, np.float32).reshape(-1, 3)
    axis = 1 if np.ptp(p[:, 1]) > 0.55 * np.ptp(p, axis=0).max() else int(np.argmax(np.ptp(p, axis=0)))
    way = p @ np.array([[0.80, 0.18, 0.57], [0.0, 0.84, 0.54], [0.18, 0.55, 0.80]], np.float32)[axis]      # cut slantwise: seen from in front the rings bow with the form
    part = np.zeros(len(p), np.float32) if mesh.parts is None else np.repeat(np.asarray(mesh.parts, np.float32) % 200, 3)
    return np.concatenate([p, n, way[:, None], part[:, None]], 1)


def lens(aspect, wide=0.95, near=0.05, far=60.0):
    """A camera whose picture is `wide` / distance to either side. Rows, as numpy writes them."""
    return np.array([[1 / wide, 0, 0, 0], [0, aspect / wide, 0, 0], [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)], [0, 0, -1, 0]], np.float32)


def placed(x, y, size, turn, tip, away=3.2, wide=0.95):
    """The matrix of a model of radius 1: x, y -1..1 of the picture's half width, size: half its width."""
    c, s, ct, st = math.cos(turn), math.sin(turn), math.cos(tip), math.sin(tip)
    r = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]]) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = r * (size * away * wide)
    m[:3, 3] = (x * away * wide, y * away * wide, -away)
    return m


class Models:
    """The one 3D model shown as neon: read in a thread, sent to the graphics card once."""

    def __init__(self, folder):
        self.folder, self.lock, self.name, self._got, self.busy, self.error = folder, threading.Lock(), None, None, False, ""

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
            got = solid_vertices(meshes.load_glb(meshes.path_of(self.folder, meshes.model_id(name)), max_triangles=300000)) if name else None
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
uniform sampler2D form; uniform vec4 formK, formL;                   // a measured form: 1 / (its px across, down), 1 when there is one; its lens: centre, focal length
uniform vec4 view_;                                                  // output px per pixel, this picture's rows, the output's width and height
uniform vec4 line;                                                   // spacing, a line's width, dashes, pattern
uniform vec4 tone;                                                   // hue, range, strength
uniform vec4 beat;                                                   // clock, loud, bass, fine lines
uniform vec4 from_;                                                  // the chosen point (px), 0 each shape's own middle .. 1 that point, softness of a front
uniform vec4 fronts; uniform int steps;                              // how far each front is, in picture widths; states passed for good

float hash(vec2 p){ vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
vec3 hue(float h){ vec3 c = 0.5 + 0.5 * cos(6.28318531 * (h + vec3(0.0, 0.33, 0.67))); float lo = min(c.r, min(c.g, c.b)), hi = max(c.r, max(c.g, c.b)); return (c - lo) / max(hi - lo, 1e-3); }
vec2 sum;                                                            // light of the lines at this pixel: their core, the glow round them
void put(float d, float w, float a){                                 // a line d px away
  float c = clamp(0.5 * w + 0.5 - d, 0.0, 1.0) * a;
  sum.x = max(sum.x, c); sum.y = max(sum.y, a * exp(-max(d - 0.5 * w, 0.0) / (1.1 * w + 1.0)));
}
float dash(float s, float d, float n, float own){                    // px to line number n when it is broken into dashes; s: px along it
  if (line.z < 0.02) return d;
  float P = line.x * (2.6 + 2.2 * hash(vec2(n, own * 91.0))), dir = mod(n, 2.0) < 0.5 ? 1.0 : -1.0;
  float x = s / P - dir * beat.x * (0.7 + 0.6 * hash(vec2(own * 37.0, n))), open = 0.62 * line.z * (0.55 + 0.45 * hash(vec2(floor(x), n)));
  float gap = (abs(fract(x) - 0.5) - 0.5 * (1.0 - open)) * P + 0.5 * line.y;
  return length(vec2(max(gap, 0.0), d));
}
void nested(float d, float s, float own, float upto){                // the outline again and again, further in; every third line whole
  float n = floor(d / line.x + 0.5);
  if (n < 1.0 || n > upto) return;
  float a = abs(d - n * line.x);
  float whole = mod(n, 3.0);
  put(whole < 0.5 ? a : dash(s, a, n, own), line.y * (whole < 0.5 ? 1.0 : 0.85), whole < 0.5 ? 0.85 : 0.72);
}
float hexa(vec2 p, float r){                                         // px outside a hexagon with soft corners, below 0 inside
  p = abs(p); float k = 0.22 * r; r -= k;
  p -= 2.0 * min(dot(vec2(-0.8660254, 0.5), p), 0.0) * vec2(-0.8660254, 0.5);
  p -= vec2(clamp(p.x, -0.57735 * r, 0.57735 * r), r);
  return length(p) * sign(p.y) - k;
}
void main(){
  vec2 px = vec2(gl_FragCoord.x, view_.y - gl_FragCoord.y) * view_.x;
  ivec2 at = ivec2(px); ivec2 last = textureSize(ids, 0) - 1; at = clamp(at, ivec2(0), last);
  int id = int(texelFetch(ids, at, 0).r);
  sum = vec2(0.0);
  vec4 g = vec4(0.0), sn = vec4(0.0);
  if (solids > 0) g = texelFetch(solid, ivec2(gl_FragCoord.xy), 0);
  bool body = g.z > 0.5;
  float own, w = line.y, on_form = 0.0; vec2 mid; float kind = 0.0, big = 1.0, rim_ = 0.0;
  vec4 fm = vec4(0.0);
  if (!body && formK.z > 0.5) { fm = texture(form, px * formK.xy); on_form = smoothstep(0.45, 0.55, fm.b); }
  if (body) {
    own = fract(g.z * 0.61803 + 0.31); mid = view_.zw * 0.5; kind = 9.0;
    sn = texelFetch(facing_, ivec2(gl_FragCoord.xy), 0);
    // rings across the form, of even width whichever way it is turned; where they would run together they fade
    float t = g.x - 0.15 * beat.x, grad = g.y, n = floor(t + 0.5);
    float ring = abs(t - n) / max(grad, 1e-5), room = 1.0 / max(grad, 1e-5);
    put(ring, w * (mod(n, 3.0) < 0.5 ? 1.0 : 0.8), smoothstep(2.0 * w, 4.0 * w, room) * (mod(n, 3.0) < 0.5 ? 0.95 : 0.65));
    // outline and creases: what the pixels round this one are
    float edge = 0.0, fold = 0.0;
    for (int i = 0; i < 12; i++) {
      float a = float(i) * 0.5235988 + (i % 2 == 0 ? 0.0 : 0.26), r = i % 2 == 0 ? w * 1.35 + 0.5 : w * 0.7 + 0.4;
      ivec2 k = ivec2(floor(gl_FragCoord.xy + vec2(cos(a), sin(a)) * r));
      vec4 q = texelFetch(solid, k, 0);
      if (q.z < 0.5 || q.w > g.w * (1.0 + 0.035 + 0.05 * (1.0 - sn.z))) edge += 1.0;
      else if (abs(q.w - g.w) < 0.05 * g.w) { float c = dot(texelFetch(facing_, k, 0).xyz, sn.xyz); fold += smoothstep(0.86, 0.72, c); }
    }
    float e = smoothstep(0.3, 3.0, edge), f = smoothstep(1.6, 5.0, fold);
    sum.x = max(sum.x, max(1.15 * e, f * 0.85)); sum.y = max(sum.y, max(e, f * 0.8));
    float rim = pow(1.0 - clamp(sn.z, 0.0, 1.0), 2.0);
    sum.y = max(sum.y, 0.55 * rim);
  } else if (on_form > 0.0) {
    own = 0.37; mid = view_.zw * 0.5; kind = 8.0;
    // rings cut slantwise through space: round a trunk they bow as rings do, on flat ground they run level
    vec3 P = vec3((px - formL.xy) / formL.z, 1.0) * mix(fm.g, fm.r, 0.6);
    float t = dot(P, vec3(0.16, 0.80, -0.70)) * formL.z / (line.x * 1.6) - 0.15 * beat.x, grad = max(length(vec2(dFdx(t), dFdy(t))) / view_.x, 1e-5), n = floor(t + 0.5);
    put(abs(t - n) / grad, w * (mod(n, 3.0) < 0.5 ? 1.0 : 0.8), smoothstep(2.0 * w, 4.0 * w, 1.0 / grad) * (mod(n, 3.0) < 0.5 ? 0.95 : 0.65));
    vec2 cell = 1.0 / vec2(textureSize(form, 0)); float jump = 0.0, here = fm.b;
    for (int i = 0; i < 8; i++) { float a = float(i) * 0.785398; vec4 q = texture(form, px * formK.xy + vec2(cos(a), sin(a)) * cell * 1.3);
      here += q.b; jump = max(jump, max((q.r - fm.r) / fm.r - 0.025, 0.0) * q.b); }
    here /= 9.0;                                                       // its rim is as coarse as the measurement: smoothed over the cells beside it
    float rim = max(length(vec2(dFdx(here), dFdy(here))) / view_.x, 1e-4);
    put(here > 0.97 ? 9.0 : abs((here - 0.62) / rim), w * 1.15, 1.0);  rim_ = smoothstep(0.98, 0.90, here);
    float step_ = smoothstep(0.002, 0.02, jump); put(mix(6.0, 0.0, step_), w, step_ * 0.95);
    sum *= on_form;
  } else {
    if (id == 0 || formK.z > 0.5) { o = vec4(0.0); return; }             // beside a measured form nothing may be lit
    vec4 p0 = texelFetch(parts, ivec2(0, id - 1), 0), p1 = texelFetch(parts, ivec2(1, id - 1), 0), fd = texelFetch(field, at, 0);
    own = p0.w; mid = p0.xy; big = p1.w; kind = line.w > 0.5 ? line.w : p0.z;
    float d = fd.x, s = fd.y, S = line.x;
    put(abs(d - w - 0.5), w * 1.15, 1.0); rim_ = smoothstep(3.0 * w, 1.5 * w, d);                            // the outline itself, whole and brightest
    if (kind > 2.5) {
      nested(d, s, own, 1.0);
      // rings bow as they would round an arm; strands gather at the ends, as the sides do
      float half_ = max(p1.x, 8.0), b = clamp(fd.w, -1.0, 1.0), num = max(floor(half_ / (S * 1.15)), 2.0);
      float t = kind < 3.5 ? (fd.z + 0.75 * half_ * sqrt(max(1.0 - b * b, 0.0))) / (S * 1.55) - beat.x * 0.8 : b * num;
      vec2 gr = vec2(dFdx(t), dFdy(t)); float grad = clamp(length(gr) / view_.x, 1e-4, 2.0), n = floor(t + 0.5), way = abs(t - n) / grad;
      float clear_ = smoothstep(1.45 * S, 1.75 * S, d) * smoothstep(2.0 * w, 3.6 * w, 1.0 / grad);
      if (kind < 3.5) put(way, w * (mod(n, 4.0) < 0.5 ? 1.2 : 0.85), clear_ * (mod(n, 4.0) < 0.5 ? 1.0 : 0.72));
      else put(mod(abs(n), 2.0) < 0.5 ? way : dash(abs(fd.z), way, abs(n), own), w * 0.9, clear_ * (mod(abs(n), 2.0) < 0.5 ? 0.85 : 0.7));
    } else if (kind > 1.5) {
      // rosettes on a honeycomb round the part's middle; between them, and round them, lines that repeat both the outline and the rosettes
      float P = S * 5.0; vec2 q = px - mid, c = vec2(1.0, 1.7320508) * P;
      vec2 a = mod(q + 0.5 * c, c) - 0.5 * c, b = mod(q, c) - 0.5 * c, l = dot(a, a) < dot(b, b) ? a : b, spot = q - l;
      float n = hash(floor(abs(spot) / P * 4.0 + 0.5) + own * 50.0), R = P * (0.31 + 0.10 * n);
      ivec2 cp = ivec2(spot + mid); bool in_ = all(greaterThanEqual(cp, ivec2(0))) && all(lessThanEqual(cp, last)) && int(texelFetch(ids, cp, 0).r) == id
               && texelFetch(field, clamp(cp, ivec2(0), last), 0).x > R + 1.3 * S;
      if (in_) {
        float h = hexa(l, R), h2 = hexa(l.yx, R * 0.62), h3 = hexa(l, R * 0.26), an = atan(abs(l.x), l.y) * R;
        put(abs(h), w * 1.05, 0.95); put(dash(an, abs(h2), 1.0, fract(n * 7.0)), w * 0.9, 0.9); put(abs(h3), w, 1.0);
        if (h > 0.0) { float m = min(h, d), k = floor(m / (S * 0.95) + 0.5); if (k > 0.5) { float e = abs(m - k * S * 0.95); put(h < d ? dash(an * 1.4, e, k, n) : dash(s, e, k, own), w * 0.8, 0.62); } }
      } else nested(d, s, own, 40.0);
    } else nested(d, s, own, 400.0);
  }
  // the state this spot is in: the fronts that have passed it, one after the other
  float W = view_.z, r = length(px - mix(mid, from_.xy, from_.z)) / W;
  vec3 col = vec3(0.0); float lit = 1.0, fill = 0.0, ride = 0.0;
  for (int i = 0; i <= 4; i++) {
    float k = i == 0 ? 1.0 : smoothstep(0.0, from_.w, fronts[i - 1] - r);
    if (k <= 0.0) break;
    float st = float((steps + i) % 4096), all_ = hash(vec2(st, 3.0)), mine = hash(vec2(st + 7.0, own * 173.0));
    float h = tone.x + tone.y * (all_ + (mine > 0.70 ? 0.42 : 0.10 * (mine - 0.35)));       // one colour carries the picture, some parts answer it
    float off = big > 0.12 ? 1.0 : hash(vec2(own * 61.0, st + 1.0)) < 0.16 ? 0.10 : 1.0;      // a large part never goes dark, nor does it fill
    float full = big > 0.12 ? 0.0 : step(hash(vec2(own * 29.0 + 2.0, st)), 0.12);
    col = mix(col, hue(h + 0.10 * tone.y * rim_), k); lit = mix(lit, off, k); fill = mix(fill, full, k);
    if (i > 0) ride += k * (1.0 - k) * 4.0;
  }
  float loud = 0.72 + 0.40 * beat.y + 0.25 * beat.z;
  vec3 core = mix(col, vec3(1.0), 0.42) * (1.05 + 0.5 * min(ride, 1.0)), c = core * sum.x * loud + col * sum.y * (0.30 + 0.12 * beat.z) * loud;
  c = c * lit + col * (0.022 + 0.20 * fill);
  c = 1.0 - exp(-c * 1.7 * tone.z);
  o = vec4(c, body ? 1.0 : clamp(max(c.r, max(c.g, c.b)) * 1.4, 0.0, 1.0));
}
"""


class Neon:
    """The drawing part, one for a window's context."""

    def __init__(self, ctx, models_dir=None):
        import moderngl
        self.ctx, self.mgl = ctx, moderngl
        self.show = ctx.program(vertex_shader=_FULL, fragment_shader=NEON_FS)
        self.solid = ctx.program(vertex_shader=SOLID_VS, fragment_shader=SOLID_FS)
        self.vao = ctx.vertex_array(self.show, [])
        self.fields = Fields()
        self.models = Models(models_dir) if models_dir else None
        self.field = self.mesh = self.hand = self.target = self.space = None
        self._forms = None                                             # (the source of measured forms, their textures)

    def _drop(self, *names):
        for n in names:
            for o in getattr(self, n) or ():
                if hasattr(o, "release"):
                    o.release()
            setattr(self, n, None)

    def release(self):
        self._drop("field", "mesh", "hand", "target", "space")
        for o in (self.vao, self.show, self.solid):
            o.release()

    def measured_form(self, room_file, sset):
        """(texture, its px across, down, its lens) of the form measured for organic things, or None. It lies beside the room's file."""
        path = room_file.with_name("form.npz") if room_file is not None else None
        if path is None or not path.exists():
            return None
        try:
            from . import forms as F
        except ImportError:                                            # this Stage cannot measure forms
            return None
        if self._forms is None:
            self._forms = (F.Source(), F.Forms(self.ctx))
        form = self._forms[0].get(path, sset)
        if form is None or not form.measured:
            return None
        rows, cols = form.data.shape[:2]
        return self._forms[1].texture(form), cols * form.step, rows * form.step, (*form.centre, form.focal, 0.0)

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

    def _hand(self, points):
        """The vertex array of the hands, whose points are new in every frame."""
        data = points.tobytes()
        if self.hand is None:
            from . import hands
            vbo, ibo = self.ctx.buffer(reserve=len(data), dynamic=True), self.ctx.buffer(hands.triangles().tobytes())
            self.hand = (self.ctx.vertex_array(self.solid, [(vbo, "3f 3f 2f", "pos", "nrm", "of")], index_buffer=ibo), vbo, ibo)
        self.hand[1].write(data)
        return self.hand[0]

    def _solids(self, size, s):
        """The things in 3D, as what lies nearest at every pixel. Gives how many there are."""
        ctx, todo = self.ctx, []                                       # (vertex array, its matrix, rings to a length of 1)
        if self.models:
            self.models.want(s["model"])
            got = self.models.ready()
            if got is not None:
                self._drop("mesh")
                if got[0] is not None and len(got[0]):
                    vbo = ctx.buffer(got[0].tobytes())
                    self.mesh = (ctx.vertex_array(self.solid, [(vbo, "3f 3f 2f", "pos", "nrm", "of")]), vbo)
        if self.mesh and s["model"]:
            todo.append((self.mesh[0], s["place"], s["rings"][0]))
        for points, place in s["bodies"]:
            todo.append((self._hand(points), place, s["rings"][1]))
        if not todo:
            return 0
        if self.space is None or self.space[0].size != size:
            self._drop("space")
            tex = [ctx.texture(size, 4, dtype=k) for k in ("f4", "f2")]
            for t in tex:
                t.filter = (self.mgl.NEAREST, self.mgl.NEAREST)
                t.repeat_x = t.repeat_y = False
            deep = ctx.depth_renderbuffer(size)
            self.space = (*tex, deep, ctx.framebuffer(tex, deep))
        f = self.space[3]
        f.use()
        ctx.viewport = (0, 0, *size)
        f.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        ctx.enable(self.mgl.DEPTH_TEST)
        try:
            self.solid["lens"].write(lens(size[0] / size[1]).T.astype("f4").tobytes())
            for vao, view, rings in todo:
                self.solid["view"].write(np.asarray(view, "f4").T.tobytes())
                self.solid["rings"].value = rings
                vao.render(self.mgl.TRIANGLES)
        finally:
            ctx.disable(self.mgl.DEPTH_TEST)
        return len(todo)

    def draw(self, sset, size, s, form=None):
        """The picture for a window of `size`; None until the shapes are worked out. s: what `settings` gives. form: what `measured_form` gives."""
        self.fields.want(sset)
        f = self.fields.ready()
        if f is not None:
            self.load(f)
        if self.field is None:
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
            if form is not None:
                form[0].use(5)
            x, y = s["from"]
            values = dict(field=0, ids=1, parts=2, solid=3, facing_=4, form=5, solids=n, view_=(out[0] / size[0], float(size[1]), float(out[0]), float(out[1])),
                          formK=(1.0 / form[1], 1.0 / form[2], 1.0, 0.0) if form is not None else (1.0, 1.0, 0.0, 0.0), formL=form[3] if form is not None else (0.0, 0.0, 1.0, 0.0), line=s["line"], tone=s["tone"],
                          beat=s["beat"], from_=(x * out[0], y * out[1], s["one"], s["soft"]), fronts=tuple(s["fronts"]), steps=s["steps"])
            for k, v in values.items():
                if k in self.show:
                    self.show[k].value = v
            self.target[1].use()
            ctx.viewport = (0, 0, *size)
            self.vao.render(self.mgl.TRIANGLES, vertices=3)
        finally:
            if back is not None:
                back.use()
        return self.target[0]


def settings(v, sweeps, t, watch=(0.5, 0.5), model="", size=(1920, 1080), hands=None):
    """The numbers of one frame from the controls (room.State.values), the sweeps, the clock and the hands. size: the output's."""
    at, space = v["room_sweep_at"], max(v["room_size"] * 0.25, 5.0)
    width, aspect = size[0], size[0] / size[1]
    shape = (0.5 + 0.5 * v["room_px"], 0.5 - 0.5 * v["room_py"] * aspect)
    k = min(max(2 * at - 1, 0.0), 1.0)
    x, y = (a + (b - a) * k for a, b in zip((watch[0], 1.0 - watch[1]), shape))
    one, bodies = min(2 * at, 1.0), ()
    if hands is not None and hands.on:                                 # they cast it
        (x, y), one, bodies = hands.between(aspect), 1.0, hands.bodies(aspect)
    thick = min(max(space * v["room_width"] * 0.36 * (1.0 + 0.25 * sweeps.bass), 1.0), 0.6 * space)
    turn = 0.55 * math.sin(t * v["room_turn"] * 0.9) if abs(v["room_turn"]) <= 0.5 else t * v["room_turn"]
    u = sweeps.uniforms()
    per = 0.5 * width / (space * 1.5)                                   # rings stand about as far apart as the lines
    return dict(line=(space, thick, v["room_dash"], float(round(v["room_pattern"]))), tone=(v["room_hue"], v["room_range"], v["room_strength"], 0.0), rings=(per * v["room_big"], per * v["room_hand_big"] / 3.0),
                beat=(u["clock"] * 4.0, sweeps.loud, sweeps.bass, v["room_fine"]), one=one, soft=u["soft"], fronts=u["fronts"], steps=u["steps"],
                model=model if int(round(v["room_shape"])) == 2 else "", place=placed(v["room_px"], v["room_py"], v["room_big"], turn, 0.12), bodies=bodies, **{"from": (x, y)})
