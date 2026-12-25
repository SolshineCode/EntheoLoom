"""The simulated room (sim.Room) with a solid object standing in it: any 3D model, at a known place. The projector, the webcam and all
their faults are the room's; here is only what the object does to the light: it catches it, shades itself and throws a shadow on
the wall behind it.

World as in sim.py: metres, x right, y down, z forward, the projector's lens at the origin. `truth_p` is the exact 3 x 4 matrix that a
calibration should find (the model's own space, radius 1, to projector pixels)."""
import numpy as np

from stage.mapping.objmatch import cast

from . import sim


def turned(yaw, pitch=0.0, roll=0.0):
    """How the object stands, from its own axes (x right, y up, z to the front) to the room's: at 0 its front looks at the
    projector; yaw turns it about its upright axis, pitch tips its top to the front, roll leans it (degrees)."""
    a, b, c = np.radians([yaw, pitch, roll])
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return np.diag([1.0, -1.0, -1.0]) @ rz @ rx @ ry


class ObjectRoom(sim.Room):
    cast = staticmethod(cast)      # who meets a ray first; a scene of very many small triangles brings its own

    def __init__(self, mesh, at=(0.0, 0.45, 1.5), yaw=30.0, pitch=0.0, roll=0.0, radius=0.27, albedo=0.8, ids=None, scene="flat", high=True, **kw):
        """`high`: the projector stands above the picture (a shelf, a ceiling) and looks down on the object; else below it, on the floor."""
        kw = dict(dict(distance=2.2, camera_at=(0.75, -0.25 if high else -0.55, -0.15), look=(0.0, at[1], at[2])), **kw)
        super().__init__(scene, **kw)
        if high:
            self.pc = np.array([self.psize[0] / 2, -0.05 * self.psize[1]])
        self.R, self.at, self.radius = turned(yaw, pitch, roll), np.array(at, float), float(radius)
        self.local = np.asarray(mesh.positions, float).reshape(-1, 3, 3)
        self.tris = (self.local.reshape(-1, 3) @ self.R.T * self.radius + self.at).reshape(-1, 3, 3)
        self.nrm = np.asarray(mesh.normals, float).reshape(-1, 3, 3) @ self.R.T
        self.ids = np.zeros(len(self.tris), int) if ids is None else np.asarray(ids, int)
        self.albedo = albedo
        K = np.array([[self.pf, 0, self.pc[0]], [0, self.pf, self.pc[1]], [0, 0, 1.0]])
        self.truth_p = K @ np.hstack([self.R * self.radius, self.at[:, None]])
        self._mine = {}

    def world(self, model_points):
        """Where points of the model (radius 1) are in the room."""
        return np.asarray(model_points, float) @ self.R.T * self.radius + self.at

    def _map(self, knocked, shoved=False):
        key = (knocked, shoved)
        if key not in self._mine:
            self._mine[key] = self._trace(knocked, shoved)
        return self._mine[key]

    def _trace(self, knocked, shoved):
        uv, lit, on, _, paint = super()._map(knocked, shoved)
        eye = self.cam_at + (np.array([0.012, 0.004, 0.0]) if knocked else 0.0)
        w, h = self.csize
        x, y = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        rays = self.cam_rays(np.stack([x, y], -1)).reshape(-1, 3)
        # `cast` wants rays that go forward: turn everything into the camera's own axes
        t, k = self.cast(np.zeros(3), rays @ self.cam_R, (self.tris - eye) @ self.cam_R)
        hit = k >= 0
        p = eye + rays[hit] * t[hit][:, None]
        # the smooth normal at the place that is seen
        a, b, c = (self.tris[k[hit], i] for i in range(3))
        n0 = np.cross(b - a, c - a)
        den = (n0 ** 2).sum(1)
        wa = (np.cross(c - b, p - b) * n0).sum(1) / den
        wb = (np.cross(a - c, p - c) * n0).sum(1) / den
        n = self.nrm[k[hit]]
        n = n[:, 0] * wa[:, None] + n[:, 1] * wb[:, None] + n[:, 2] * (1 - wa - wb)[:, None]
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        r = np.linalg.norm(p, axis=1)
        q = self.proj_pixel(p, shoved)
        inside = (q[:, 0] >= 0) & (q[:, 0] <= self.psize[0]) & (q[:, 1] >= 0) & (q[:, 1] <= self.psize[1])
        first, _ = self.cast(np.zeros(3), p / p[:, 2:], self.tris)
        clear = first >= p[:, 2] * (1 - 2e-4) - 1e-4                   # nothing of the object stands before this place
        facing = np.clip(-(n * p).sum(1) / r, 0, 1)
        see = inside & clear & (facing > 0)
        uv, lit, on, paint = uv.reshape(-1, 2).copy(), lit.ravel().copy(), on.ravel().copy(), paint.ravel().copy()
        thing = np.zeros(w * h, int)
        # its shadow on the wall
        wall = self._hit(eye, rays[~hit]) if (~hit).any() else np.zeros((0, 3))
        d, _ = self.cast(np.zeros(3), wall / wall[:, 2:], self.tris)
        dark = np.nonzero(~hit)[0][d < wall[:, 2]]
        lit[dark], on[dark] = 0.0, False
        uv[hit], lit[hit] = q, np.where(see, facing * (self.wall / r) ** 2, 0.0)
        on[hit], paint[hit], thing[hit] = see, self.albedo, self.ids[k[hit]] + 1
        s = (h, w)
        return (uv.reshape(h, w, 2).astype(np.float32), lit.reshape(s).astype(np.float32), on.reshape(s), thing.reshape(s), paint.reshape(s).astype(np.float32))

    def lit_spots(self, step=8):
        """Places of the model that the projector lights, on an even raster of its pixels: (model points, their exact pixels)."""
        x, y = np.meshgrid(np.arange(step / 2, self.psize[0], step), np.arange(step / 2, self.psize[1], step))
        px = np.stack([x.ravel(), y.ravel()], 1)
        d = np.hstack([(px - self.pc) / self.pf, np.ones((len(px), 1))])
        t, k = self.cast(np.zeros(3), d, self.tris)
        on = k >= 0
        return ((d[on] * t[on][:, None] - self.at) / self.radius) @ self.R, px[on]

    def off_by(self, p, same_after=()):
        """How far a calibration `p` puts light beside the place it is meant for, over all that the projector lights: an array of
        pixels. `same_after`: turns about the upright axis (degrees) after which the thing looks the same: the best one counts."""
        X, px = self.lit_spots()
        p, best = np.asarray(p, float).reshape(3, 4), None
        for a in np.radians((0.0, *same_after)):
            c, s = np.cos(a), np.sin(a)
            h = X @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T @ p[:, :3].T + p[:, 3]
            e = np.linalg.norm(h[:, :2] / h[:, 2:] - px, axis=1)
            if best is None or np.median(e) < np.median(best):
                best = e
        return best
