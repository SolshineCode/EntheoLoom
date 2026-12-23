"""A simulated room with walls, a ceiling, a floor and boxes, for the room model's tests and pictures: what a scan of it would say, exactly
known, without simulating the light (stage.rig.sim does that, for a wall with things on it).

World: metres, x right, y down, z forward, the projector's lens at the origin, as in sim.py. A view is a dict as `scan.scan` makes it."""
import numpy as np

from .sim import rot

# (name, a point on it, its normal into the room, reflectance)
ROOM = [("back", (0, 0, 3.0), (0, 0, -1), 0.8), ("left", (-1.6, 0, 0), (1, 0, 0), 0.7), ("ceiling", (0, -1.5, 0), (0, 1, 0), 0.9)]
# (middle, half sizes, turned about the upright axis in degrees, reflectance)
BOXES = [((-0.75, -0.25, 2.2), (0.30, 0.20, 0.20), 25.0, 0.35), ((0.75, -0.55, 2.5), (0.12, 0.30, 0.12), -30.0, 0.5)]


class BoxRoom:
    def __init__(self, walls=ROOM, boxes=BOXES, psize=(1920, 1080), focal=1350.0, centre=(960.0, 1400.0), csize=(640, 360), cfocal=460.0, bend=0.04):
        self.walls = [(n, np.array(p, float), np.array(v, float) / np.linalg.norm(v), a) for n, p, v, a in walls]
        self.boxes = [(np.array(c, float), np.array(h, float), rot(np.radians(t), 0.0), a) for c, h, t, a in boxes]
        self.psize, self.pf, self.pc, self.csize, self.cf, self.bend = psize, float(focal), np.array(centre, float), csize, float(cfocal), bend

    def cast(self, o, d):
        """(distance along each ray, number of the thing hit, cosine to it): walls first, then boxes; nothing: infinity, -1."""
        t, k, cos = np.full(len(d), np.inf), np.full(len(d), -1), np.zeros(len(d))
        for i, (_, p, n, _) in enumerate(self.walls):
            down = d @ n
            with np.errstate(divide="ignore", invalid="ignore"):
                s = ((p - o) @ n) / down
            m = (down < 0) & (s > 1e-6) & (s < t)
            t[m], k[m], cos[m] = s[m], i, -down[m]
        for j, (c, h, R, _) in enumerate(self.boxes):
            q, v = (o - c) @ R, d @ R
            v = np.where(np.abs(v) < 1e-12, 1e-12, v)
            a, b = (-h - q) / v, (h - q) / v
            near, far = np.minimum(a, b), np.maximum(a, b)
            s = near.max(1)
            m = (s < far.min(1)) & (s > 1e-6) & (s < t)
            ax = near.argmax(1)
            t[m], k[m], cos[m] = s[m], len(self.walls) + j, np.abs(v[np.arange(len(v)), ax])[m]
        return t, k, cos

    def pixel(self, X):
        return X[..., :2] / X[..., 2:] * self.pf + self.pc

    def camera(self, at, look):
        d = np.array(look, float) - np.array(at, float)
        return np.array(at, float), rot(np.arctan2(d[0], d[2]), -np.arctan2(d[1], np.hypot(d[0], d[2])))

    def rays(self, u):
        q = (np.asarray(u, float) - np.array(self.csize) / 2) / self.cf
        x = q
        for _ in range(12):
            x = q / (1 + self.bend * (x ** 2).sum(-1, keepdims=True))
        return np.concatenate([x, np.ones(x.shape[:-1] + (1,))], -1)

    def view(self, at, look, noise=0.15, seed=0):
        """What a scan from there says. noise: photo px each measured place is off."""
        at, R = self.camera(at, look)
        w, h = self.csize
        x, y = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        u = np.stack([x.ravel(), y.ravel()], 1)
        rng = np.random.default_rng(seed)
        d = self.rays(u + rng.normal(0, noise, u.shape)) @ R.T
        t, k, _ = self.cast(at, d)
        seen = np.isfinite(t)
        X = at + d * np.where(seen, t, 1.0)[:, None]
        p = self.pixel(X)
        lit = seen & (X[:, 2] > 0.05) & (p[:, 0] > 0) & (p[:, 0] < self.psize[0]) & (p[:, 1] > 0) & (p[:, 1] < self.psize[1])
        first, _, cos = self.cast(np.zeros(3), X)
        lit &= first > 1 - 2e-3                                        # nothing stands between it and the projector
        paint = np.array([a for *_, a in self.walls] + [a for *_, a in self.boxes])[np.maximum(k, 0)]
        white = np.where(lit, 25 + 200 * paint * cos ** 0.5, 8.0)
        s = (h, w)
        put = lambda a, kind=np.float32: a.astype(kind).reshape(s)
        photo = np.repeat(put(white)[..., None], 3, 2)
        return dict(px=put(np.where(lit, p[:, 0], 0)), py=put(np.where(lit, p[:, 1], 0)), ok=put(lit, bool), white=put(white), black=np.full(s, 6.0, np.float32),
                    sigma=np.full(s, 0.2, np.float32), size=tuple(self.psize), photo=photo, truth=X.reshape(h, w, 3), thing=put(np.where(lit, k, -1), int))


PLACES = [((-1.0, 0.1, 0.3), (0.1, -0.8, 3.0)), ((1.1, -0.1, 0.4), (-0.3, -0.7, 3.0)), ((0.2, -0.9, -0.3), (-0.2, -0.7, 3.0))]


def three_views(room=None, **kw):
    room = room or BoxRoom()
    return room, [room.view(*p, seed=i, **kw) for i, p in enumerate(PLACES)]
