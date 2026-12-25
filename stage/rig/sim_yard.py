"""A simulated yard at night: a tree trunk with bark, roots and a branch, a bush of single leaves, a rock, and nothing behind them. For the tests and pictures of
stage.rig.form and the looks drawn on it. The light, the webcam and their faults are sim.Room's.

World as in sim.py. The projector is a short throw that stands low and throws upwards, as the one these tools were first tried with."""
from types import SimpleNamespace

import numpy as np

from . import sim
from .object_room import ObjectRoom

PLACES = [((-0.62, -0.45, 0.15), (0.0, -1.0, 1.7)), ((0.70, -0.60, 0.10), (0.0, -1.0, 1.7))]
LENSES = dict(projector=dict(focal=1329.0, centre=(960.0, 1410.0), size=(1920, 1080)), cameras=[dict(focal=940.0, bend=0.09, size=(1280, 720))])      # as a room.json says it


def _grid(P):
    """Triangles of a surface given as points (rows, cols, 3)."""
    a, b, c, d = P[:-1, :-1], P[:-1, 1:], P[1:, 1:], P[1:, :-1]
    return np.concatenate([np.stack([a, b, c], 2).reshape(-1, 3, 3), np.stack([a, c, d], 2).reshape(-1, 3, 3)])


def _waves(a, b, seed, n=14, f=(3, 11), g=(1.5, 5)):
    """A bumpy field over two coordinates, the first one a full turn."""
    rng = np.random.default_rng(seed)
    out = np.zeros(np.broadcast(a, b).shape)
    for _ in range(n):
        out += np.sin(rng.integers(*f) * a + rng.uniform(*g) * b * rng.choice([-1, 1]) + rng.uniform(0, 6.28)) / n ** 0.5
    return out


def trunk(at=(-0.12, 0.05, 1.75), radius=0.17, top=2.2, bark=0.009, seed=1):
    a, h = np.meshgrid(np.linspace(0, 2 * np.pi, 241), np.linspace(-0.1, top, 260))
    flare = np.exp(-np.maximum(h, 0) / 0.16) * (0.55 + 0.55 * np.maximum(np.sin(5 * a + 0.6), 0) ** 2)
    ridge = 1.0 - np.abs(np.sin(9 * a + 1.3 * np.sin(4.3 * h + 2 * np.sin(a)) + 0.8 * np.sin(11 * h + 3 * a)))
    r = radius * (1 - 0.09 * h + 0.05 * _waves(a, h, seed, f=(1, 4))) + radius * flare + bark * (1.6 * ridge - 0.6 + 0.4 * _waves(a, 9 * h, seed + 1))
    P = np.stack([at[0] + r * np.cos(a) + 0.05 * np.sin(1.4 * h), at[1] - h, at[2] + r * np.sin(a)], -1)
    t, u = np.meshgrid(np.linspace(0, 1, 90), np.linspace(0, 2 * np.pi, 73))                         # a branch, to the left and towards us
    mid = np.stack([at[0] - 0.10 - 0.75 * t, at[1] - 1.15 - 0.42 * t - 0.1 * np.sin(5 * t), at[2] - 0.05 - 0.16 * t], -1)
    q = 0.052 * (1 - 0.55 * t) + 0.004 * np.sin(5 * u + 14 * t)
    return np.concatenate([_grid(P), _grid(mid + np.stack([0.4 * q * np.cos(u), -q * np.cos(u), q * np.sin(u)], -1))])


def bush(at=(0.72, -0.72, 1.62), radius=0.30, leaves=420, long=0.075, seed=3, sway=0.0):
    """Leaves, each a small bent sheet; sway: how far the wind has moved them, metres."""
    rng, out = np.random.default_rng(seed), []
    unit = lambda v: v / np.linalg.norm(v)
    s, t = np.meshgrid(np.linspace(-1, 1, 7), np.linspace(0, 1, 9))
    for k in range(leaves):
        d = unit(rng.normal(size=3))
        root = np.array(at) + d * radius * rng.uniform(0.55, 1.0) * np.array([1.0, 1.1, 0.8])
        n = unit(d + rng.normal(0, 0.45, 3))
        up = unit(np.cross(n, rng.normal(size=3)))
        size = long * rng.uniform(0.7, 1.3)
        wide = 0.33 * size * np.sin(np.pi * np.clip(t, 0.02, 0.98)) ** 0.8
        P = root + up * (t * size)[..., None] + np.cross(n, up) * (s * wide)[..., None] - n * (0.25 * size * t ** 2 + 0.05 * size * s ** 2)[..., None]
        out.append(_grid(P + sway * np.array([np.sin(k * 1.7), 0.4 * np.cos(k * 2.3), 0.5 * np.sin(k * 0.9)]) * t[..., None]))
    return np.concatenate(out)


def rock(at=(-0.85, -0.62, 1.55), size=(0.24, 0.17, 0.16), seed=5):
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 160), np.linspace(0.02, np.pi - 0.02, 80))
    r = 1 + 0.07 * _waves(a, 2 * b, seed, f=(1, 6))
    return _grid(np.array(at) + np.stack([size[0] * r * np.sin(b) * np.cos(a), -size[1] * r * np.cos(b), size[2] * r * np.sin(b) * np.sin(a)], -1))


MAKE = dict(trunk=trunk, bush=bush, rock=rock)


def cast(origin, rays, tris, cell=0.004):
    """As stage.mapping.objmatch.cast, for very many tiny triangles: rays and triangles are sorted into small windows of direction, and all pairs that share one are
    asked at once."""
    n, best, who = len(rays), np.full(len(rays), np.inf), np.full(len(rays), -1)
    q = tris - origin
    k = np.nonzero((q[..., 2] > 1e-6).all(1))[0]
    if not n or not len(k):
        return best, who
    w = q[k][..., :2] / q[k][..., 2:]
    s = rays[:, :2] / rays[:, 2:]
    low, high = s.min(0), s.max(0)
    lo, hi = w.min(1) - 1e-9, w.max(1) + 1e-9
    on = ((hi >= low) & (lo <= high)).all(1)
    k, lo, hi = k[on], lo[on], hi[on]
    wide = int((high[0] - low[0]) / cell) + 1
    a, b = (np.clip(np.floor((v - low) / cell), 0, np.floor((high - low) / cell)).astype(int) for v in (lo, hi))
    m = b - a + 1
    each = np.repeat(np.arange(len(k)), m.prod(1))                                                   # every window a triangle touches
    nth = np.arange(len(each)) - np.repeat(np.cumsum(m.prod(1)) - m.prod(1), m.prod(1))
    at = a[each, 0] + nth % m[each, 0] + wide * (a[each, 1] + nth // m[each, 0])
    order = np.argsort(at, kind="stable")
    at, each = at[order], each[order]
    mine = np.floor((s - low) / cell).astype(int) @ np.array([1, wide])
    first, last = np.searchsorted(at, mine), np.searchsorted(at, mine, side="right")
    many = last - first
    part = np.concatenate([[0], np.cumsum(many)])
    e, f, p0 = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0], q[:, 0]
    g = np.cross(-p0, e)
    cut = 0
    while cut < n:                                                                                   # in parts that fit into memory
        end = max(cut + 1, int(np.searchsorted(part, part[cut] + 1_500_000, side="right")) - 1)
        r = np.repeat(np.arange(cut, end), many[cut:end])
        t_ = k[each[np.arange(len(r)) - (part[r] - part[cut]) + first[r]]]
        d = rays[r]
        h = np.cross(d, f[t_])
        det = (h * e[t_]).sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            u, v, t = -(h * p0[t_]).sum(1) / det, (d * g[t_]).sum(1) / det, (f[t_] * g[t_]).sum(1) / det
            t = np.where((u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 1e-6), t, np.inf)
        o = np.lexsort((t, r))
        r, t, t_ = r[o], t[o], t_[o]
        one = np.concatenate([[True], r[1:] != r[:-1]]) if len(r) else np.zeros(0, bool)
        r, t, t_ = r[one], t[one], t_[one]
        good = np.isfinite(t)
        best[r[good]], who[r[good]] = t[good], t_[good]
        cut = end
    return best, who


class Webcam:
    """What a cheap webcam in a real room does, on top of sim.Room's faults; learnt from the first scan that went wrong.
    flicker: how strong the bands are at the exposure it begins with; twice as long exposed, half of it. Elsewhere in every frame. tone: its own drawing of the tones (a curve
    with a shoulder), and `adapt`: other tones for a darker picture. drift: the room's own light (a window at one side) that comes and goes, as a share of the projector's."""
    flicker, tone, adapt, drift = 0.0, False, 0.0, 0.0

    def picture(self, t):
        img = super().picture(t)
        if not (self.flicker or self.tone or self.adapt or self.drift):
            return img
        x = (img.astype(np.float32) / 255) ** 2.2
        h, w = x.shape[:2]
        row, col = np.linspace(0, 1, h, dtype=np.float32)[:, None], np.linspace(1, 0.2, w, dtype=np.float32)[None]
        if self.drift:
            x = x + self.drift * self.gain * col * (0.5 + 0.35 * np.sin(t / 7.0) + 0.15 * np.sin(t / 2.3 + 1))
        if self.adapt:
            x = x * (1 + self.adapt * (0.3 - float(x.mean())))
        if self.flicker:
            x = x * (1 + self.flicker / self.gain * np.sin(2 * np.pi * (10 * row + 3.7 * t)) * (0.8 + 0.2 * np.sin(5 * t)))
        y = np.clip(x, 0, None) ** (1 / 2.2)
        if self.tone:
            y = 1.12 * y / (0.35 * y * y + 0.12 + 0.65 * y) * y                   # lifts the middle, flattens the top
        return np.clip(np.rint(y * 255), 0, 255).astype(np.uint8)


class Yard(Webcam, ObjectRoom):
    """things: names of what stands there. behind: reflectance of a wall 3 m away; 0: nothing there. wind: metres the leaves move, another way every 0.4 s."""
    cast = staticmethod(cast)

    def __init__(self, things=("trunk", "bush", "rock"), albedo=(0.30, 0.22, 0.40), behind=0.0, place=0, wind=0.0, projector=(1920, 1080), camera=(1280, 720), **kw):
        self.parts = {n: MAKE[n]() for n in things}
        self.behind, self.wind, self.pose = float(behind), float(wind), 0
        self.colours = dict(zip(MAKE, albedo))
        tris, ids = self._tris()
        kw = dict(dict(distance=3.0, camera_at=PLACES[place][0], look=PLACES[place][1], k1=0.09, noise=1.5, ambient=0.004), **kw)
        super().__init__(SimpleNamespace(positions=tris.reshape(-1, 3), normals=self._normals(tris)), at=(0, 0, 0), radius=1.0, ids=ids, projector=projector, camera=camera, **kw)
        self.pf, self.pc = 1329.0 * projector[0] / 1920, np.array([projector[0] / 2, 1410.0 * projector[1] / 1080])
        self.cf = 940.0 * camera[0] / 1280
        self._set(tris, ids)

    def _tris(self):
        parts = dict(self.parts)
        if self.wind and "bush" in parts:
            parts["bush"] = bush(sway=self.wind * np.sin(2.4 * self.pose + 0.5))
        return np.concatenate(list(parts.values())), np.concatenate([np.full(len(t), k) for k, t in enumerate(parts.values())])

    @staticmethod
    def _normals(t):
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        n = np.where((n * t.mean(1)).sum(1, keepdims=True) > 0, -n, n)                               # lit from the projector's side: a leaf has two
        return np.repeat(n[:, None], 3, 1).reshape(-1, 3)

    def _set(self, tris, ids):
        self.tris, self.ids, self.nrm = tris, ids, self._normals(tris).reshape(-1, 3, 3)

    def stand(self, place):
        """The webcam somewhere else: a number of PLACES, or (its place, what it looks at)."""
        at, look = PLACES[place] if isinstance(place, int) else place
        self.cam_at = np.array(at, float)
        d = np.array(look, float) - self.cam_at
        self.cam_R = sim.rot(np.arctan2(d[0], d[2]), -np.arctan2(d[1], np.hypot(d[0], d[2])))
        self._mine, self._maps, self._still = {}, {}, (None, None)
        return self

    def _map(self, knocked, shoved=False):
        key = (knocked, shoved, self.pose)
        if key not in self._mine:
            if self.wind:
                self._set(*self._tris())
            uv, lit, on, thing, _ = self._trace(knocked, shoved)
            if not self.behind:
                lit, on = np.where(thing > 0, lit, 0).astype(np.float32), on & (thing > 0)
            self._mine[key] = (uv, lit, on, thing, np.array([max(self.behind, 1e-3), *[self.colours[n] for n in self.parts]], np.float32)[thing])
        return self._mine[key]

    def picture(self, t):
        if self.wind and int(t / 0.4) % 5 != self.pose:
            self.pose, self._still = int(t / 0.4) % 5, (None, None)
        return super().picture(t)

    def view(self, place=0, noise=0.15, seed=0, lost=0.0):
        """What a good scan from there says, without simulating the light. noise: photo px; lost: share of the spots without an answer."""
        import cv2
        self.stand(place)
        rng = np.random.default_rng(seed)
        uv, lit, on, _, paint = self._map(False)
        s = on.shape
        ok = (cv2.erode(on.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (rng.random(s) >= lost)
        for k in (0, 1):
            ok &= np.abs(cv2.morphologyEx(uv[..., k], cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))) < 12      # not across an edge
        px, py = (np.where(ok, uv[..., k] + rng.normal(0, 1.7 * noise, s), 0).astype(np.float32) for k in (0, 1))
        ok &= (px > 0) & (px < self.psize[0] - 1) & (py > 0) & (py < self.psize[1] - 1)
        white = (12 + 230 * np.maximum(lit * paint, 0) ** 0.45).astype(np.float32)
        return dict(px=px, py=py, ok=ok, white=white, black=np.full(s, 6.0, np.float32), sigma=np.full(s, 0.2, np.float32), size=tuple(self.psize), photo=np.repeat(white[..., None], 3, 2))

    def truth_form(self, step=4):
        """(depth, number of the thing) at the middle of every cell of the projector's picture; nothing: inf, 0."""
        w, h = self.psize
        x, y = np.meshgrid(np.arange(step / 2, w, step), np.arange(step / 2, h, step))
        d = np.stack([(x - self.pc[0]) / self.pf, (y - self.pc[1]) / self.pf, np.ones(x.shape)], -1).reshape(-1, 3)
        t, k = cast(np.zeros(3), d, self.tris)
        return np.where(k >= 0, t, np.inf).reshape(x.shape), np.where(k >= 0, self.ids[k] + 1, 0).reshape(x.shape)
