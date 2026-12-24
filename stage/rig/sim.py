"""A simulated room: a short-throw projector, a webcam and an uneven wall, all with known positions.

Everything a real one does to a scan is in here and can be switched: lens distortion, blur, noise, room light, the curves of
projector and camera, the camera's delay, shadows the wall throws on itself, a person walking through, a light switched on, a
knocked camera, a shoved projector, a camera or display that goes away, bands of a colour wheel. `truth()` is the exact projector place behind every camera pixel, so an
error can be given in pixels. Time is simulated too: an hour's session runs in minutes.

What it does not have: light bouncing between surfaces, glossy or coloured walls, a driver that ignores settings. A real room will be worse."""
import functools
import json

import numpy as np

from .room import Frame, Stop


@functools.lru_cache(maxsize=16)
def curve(power, steps):
    """x ** power for x = 0..steps in steps: a table, because the power itself is most of the work."""
    return (np.arange(steps + 1, dtype=np.float32) / steps) ** np.float32(power)


class SimClock:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += max(0.0, float(s))


@functools.lru_cache(maxsize=1)
def _speckle():
    """Marks of all sizes, the same in every room: 4 m of wall over 1024 places, 0..1."""
    rng, a = np.random.default_rng(12), np.zeros((1024, 1024), np.float32)
    import cv2
    for n, much in ((32, 1.0), (64, 1.0), (128, 0.9), (256, 0.7)):
        a += much * cv2.resize(rng.random((n, n), np.float32), (1024, 1024), interpolation=cv2.INTER_CUBIC)
    a = (a - a.min()) / (a.max() - a.min())
    return np.clip((a - 0.5) * 2.2 + 0.5, 0, 1)


def rot(yaw, pitch):
    """Right-handed, x right, y down, z forward: turn right by yaw, then up by pitch (radians)."""
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    return np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])


GEOMETRY = {}                  # the last few rooms' maps: working one out takes longer than a scan in it
SCENES = {
    # metres. bumps: (x, y, size, how far out of the wall); ledge: (x, how far out to its right); boxes: (left, top, right,
    # bottom, out); discs: (x, y, half width, half height, out); wedges: (x, half width, top, bottom, out at the middle)
    "flat": dict(bumps=[], ledge=None),
    "uneven": dict(bumps=[(-0.45, -0.75, 0.28, 0.16), (0.40, -0.35, 0.22, 0.12), (0.1, -1.0, 0.35, 0.10)], ledge=None),
    "ledge": dict(bumps=[(-0.45, -0.7, 0.25, 0.12)], ledge=(0.35, 0.12)),
    "objects": dict(bumps=[], ledge=None, boxes=[(0.25, -1.05, 0.75, -0.60, 0.25)], discs=[(-0.55, -0.80, 0.27, 0.20, 0.15)]),
    "corner": dict(bumps=[], ledge=None, wedges=[(0.0, 0.40, -1.10, -0.45, 0.34)]),
}


class Room:
    def __init__(self, scene="uneven", projector=(1280, 800), camera=(1280, 720), distance=2.0, camera_at=(0.65, -0.35, -0.25),
                 look=(0.0, -0.68, 2.0), k1=-0.06, blur=0.7, noise=2.0, ambient=0.03, light=0.75, gamma=2.2, camera_gamma=2.2, fps=30.0,
                 delay=0.09, seed=1, events=(), window_fps=60.0, native=None, wheel=0.0,
                 texture=0.0, bounce=0.0, creep=(0.0, 0.0), checks=None, marks=0.0, k2=0.0, lens_off=(0.0, 0.0), shove=(0.004, -0.003, 0.002)):
        self.scene, self.psize, self.csize, self.wall = SCENES[scene], projector, camera, distance
        self.pf, self.pc = 0.9 * projector[0], np.array([projector[0] / 2, projector[1] * 1.05])     # throw 0.9, lens at the lower edge
        self.cf = 0.72 * camera[0]
        self.cam_at = np.array(camera_at, float)
        d = np.array(look, float) - self.cam_at
        self.cam_R = rot(np.arctan2(d[0], d[2]), -np.arctan2(d[1], np.hypot(d[0], d[2])))
        self.k2, self.lens_off = k2, np.array(lens_off, float)      # what a real lens has besides one simple bend
        self.k1, self.blur, self.noise, self.ambient, self.light = k1, blur, noise, ambient, light
        self.gamma, self.camera_gamma, self.fps, self.delay = gamma, camera_gamma, fps, delay
        self.events, self.window_fps, self.native = [dict(e) for e in events], window_fps, native or projector
        self.rng = np.random.default_rng(seed)
        self.gain = 1.0
        self.texture = texture                                     # how much the wall's own pattern (stains, posters) varies
        self.marks = marks                                         # how strong the wall's own small marks are (plaster, wood, cloth): what a place can be known again by
        self.bounce = bounce                                       # light the wall throws on to the rest of the room
        self.creep = creep                                         # photo px a second the camera's picture wanders: a webcam that warms up
        self.checks = checks                                       # (thing, reflectance of its dark checks, their size in metres)
        self.shove = shove                                         # what a `shove` does to the projector: turned, tipped, rolled (radians)
        self.wheel = wheel                                         # bands a colour wheel leaves in short exposures
        self.clock = SimClock()
        self.display = SimDisplay(self)
        self.camera = SimCamera(self)
        self._maps, self._fields, self._still = {}, {}, (None, None)

    # ---- geometry
    def out(self, x, y):
        """Distance from the projector's plane to the wall at (x, y)."""
        shape = np.shape(x)
        z = np.full(shape, self.wall, float)
        for bx, by, s, a in self.scene["bumps"]:
            z = z - a * np.exp(-((x - bx) ** 2 + (y - by) ** 2) / (2 * s * s))
        if self.scene["ledge"]:
            lx, a = self.scene["ledge"]
            z = z - a / (1 + np.exp(-(x - lx) / 0.004))
        def edge(a, b):                                          # 1 well inside, 0 outside, over a millimetre or two
            return 1 / (1 + np.exp(np.clip((a - b) / 0.0012, -60, 60)))

        def stands(x0, y0, x1, y1, how):                         # worked out only near a thing: further off it adds nothing
            m = (x > x0 - 0.08) & (x < x1 + 0.08) & (y > y0 - 0.08) & (y < y1 + 0.08)
            if np.any(m):
                z[m] -= how(x[m], y[m])
        x, y, z = np.atleast_1d(x), np.atleast_1d(y), np.atleast_1d(z)
        for x0, y0, x1, y1, a in self.scene.get("boxes", ()):
            stands(x0, y0, x1, y1, lambda x, y: a * edge(x0, x) * edge(x, x1) * edge(y0, y) * edge(y, y1))
        for cx, cy, w, h, a in self.scene.get("discs", ()):
            stands(cx - 1.1 * w, cy - 1.1 * h, cx + 1.1 * w, cy + 1.1 * h, lambda x, y: a * edge(np.hypot((x - cx) / w, (y - cy) / h) * min(w, h), min(w, h)))
        for cx, w, y0, y1, a in self.scene.get("wedges", ()):
            stands(cx - w, y0, cx + w, y1, lambda x, y: a * np.maximum(1 - np.abs(x - cx) / w, 0) * edge(y0, y) * edge(y, y1))
        return z.reshape(shape)

    def most(self):
        """How far anything can stand out from the wall: only there is there something to hit."""
        s = self.scene
        return (sum(a for *_, a in s["bumps"]) + (s["ledge"][1] if s["ledge"] else 0.0) + max([a for *_, a in s.get("boxes", ())], default=0.0)
                + max([a for *_, a in s.get("discs", ())], default=0.0) + max([a for *_, a in s.get("wedges", ())], default=0.0))

    def thing(self, x, y):
        """Which object of the scene is at a place of the wall: 0 the wall itself, then boxes, discs, and a wedge's two faces."""
        n, k = np.zeros(np.shape(x), int), 0
        for x0, y0, x1, y1, _ in self.scene.get("boxes", ()):
            k += 1
            n = np.where((x > x0) & (x < x1) & (y > y0) & (y < y1), k, n)
        for cx, cy, w, h, _ in self.scene.get("discs", ()):
            k += 1
            n = np.where(np.hypot((x - cx) / w, (y - cy) / h) < 1, k, n)
        for cx, w, y0, y1, _ in self.scene.get("wedges", ()):
            k += 2
            n = np.where((np.abs(x - cx) < w) & (y > y0) & (y < y1), k - (x < cx), n)
        return n

    def _hit(self, o, d):
        """First point of the wall along rays."""
        if d.ndim > 1 and d[..., 0].size > 60000:                    # in parts that fit the processor's cache
            flat = d.reshape(-1, 3)
            return np.concatenate([self._hit(o, flat[k:k + 30000]) for k in range(0, len(flat), 30000)]).reshape(d.shape)
        most = self.most()
        steps = max(1, int(np.ceil(most / 0.0075)))
        lo = np.full(d.shape[:-1], (self.wall - most - 0.005 - o[2])) / d[..., 2]
        hi = np.full(d.shape[:-1], (self.wall + 0.01 - o[2])) / d[..., 2]
        a, done = lo.copy(), np.zeros(lo.shape, bool)
        b = hi.copy()
        for k in range(1, steps + 1):
            t = lo + (hi - lo) * k / steps
            p = o + d * t[..., None]
            under = (p[..., 2] >= self.out(p[..., 0], p[..., 1])) & ~done
            b[under] = t[under]
            a[~done & ~under] = t[~done & ~under]
            done |= under
        for _ in range(16):
            m = (a + b) / 2
            p = o + d * m[..., None]
            under = p[..., 2] >= self.out(p[..., 0], p[..., 1])
            b, a = np.where(under, m, b), np.where(under, a, m)
        return o + d * b[..., None]

    def cam_rays(self, px):
        """Directions of camera places (continuous pixels), the lens distortion undone."""
        q = (np.asarray(px, float) - np.array(self.csize) / 2.0 - self.lens_off) / self.cf
        u = q
        for _ in range(12):
            r2 = (u ** 2).sum(-1, keepdims=True)
            u = q / (1 + self.k1 * r2 + self.k2 * r2 * r2)
        d = np.concatenate([u, np.ones(u.shape[:-1] + (1,))], axis=-1) @ self.cam_R.T
        return d

    def cam_pixel(self, p):
        q = (np.asarray(p, float) - self.cam_at) @ self.cam_R
        u = q[..., :2] / q[..., 2:]
        r2 = (u ** 2).sum(-1, keepdims=True)
        return u * (1 + self.k1 * r2 + self.k2 * r2 * r2) * self.cf + np.array(self.csize) / 2.0 + self.lens_off

    def ideal(self, p):
        """Where a perfect lens at the camera's place would draw a point of the room."""
        q = (np.asarray(p, float) - self.cam_at) @ self.cam_R
        return q[..., :2] / q[..., 2:] * self.cf + np.array(self.csize) / 2.0

    def wall_at(self, proj_px):
        """The point of the room a projector pixel lights (continuous pixels)."""
        d = np.concatenate([(np.asarray(proj_px, float) - self.pc) / self.pf, np.ones(np.shape(proj_px)[:-1] + (1,))], axis=-1)
        return self._hit(np.zeros(3), d)

    def proj_pixel(self, p, shoved=False):
        p = np.asarray(p, float)
        if shoved:
            a, b, c = self.shove
            p = p @ (rot(a, b) @ np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]]))
        return p[..., :2] / p[..., 2:] * self.pf + self.pc

    def _map(self, knocked, shoved=False):
        """(projector place, light 0..1) behind every camera pixel; light 0 where the projector does not reach."""
        key = (id(self.scene), self.psize, self.csize, self.wall, tuple(self.cam_at), tuple(self.cam_R.ravel()), self.k1, self.k2, tuple(self.lens_off), self.texture, self.marks, self.checks, knocked,
               self.shove if shoved else None)
        at_ = (knocked, shoved)
        if at_ not in self._maps and key in GEOMETRY:
            self._maps[at_] = GEOMETRY[key]
        if at_ not in self._maps:
            at = self.cam_at
            if knocked:
                self.cam_at = at + np.array([0.012, 0.004, 0.0])
            try:
                x, y = np.meshgrid(np.arange(self.csize[0]) + 0.5, np.arange(self.csize[1]) + 0.5)
                p = self._hit(self.cam_at, self.cam_rays(np.stack([x, y], axis=-1)))
            finally:
                self.cam_at = at
            uv = self.proj_pixel(p, shoved)
            on = (uv[..., 0] >= 0) & (uv[..., 0] <= self.psize[0]) & (uv[..., 1] >= 0) & (uv[..., 1] <= self.psize[1])
            seen, rows = np.ones(on.shape, bool), p.reshape(-1, 3)
            first = (self.wall - self.most()) / self.wall
            for f in np.linspace(first, 0.995, max(1, int(np.ceil((0.995 - first) / 0.0063)))):      # does the wall itself stand in the way?
                for k in range(0, len(rows), 60000):
                    q = rows[k:k + 60000] * f
                    seen.reshape(-1)[k:k + 60000] &= q[..., 2] <= self.out(q[..., 0], q[..., 1]) + 1e-4
            e = 1e-4
            nx = (self.out(p[..., 0] + e, p[..., 1]) - self.out(p[..., 0] - e, p[..., 1])) / (2 * e)
            ny = (self.out(p[..., 0], p[..., 1] + e) - self.out(p[..., 0], p[..., 1] - e)) / (2 * e)
            r = np.linalg.norm(p, axis=-1)
            facing = (p[..., 2] - p[..., 0] * nx - p[..., 1] * ny) / (r * np.sqrt(1 + nx ** 2 + ny ** 2))
            lit = np.where(on & seen, np.clip(facing, 0, 1) * (self.wall / r) ** 2, 0.0)
            paint = np.ones(on.shape)
            if self.texture:                                     # fixed to the wall, so it moves with the camera only
                x, y = p[..., 0], p[..., 1]
                paint = 1 - self.texture * (0.5 + 0.5 * np.sin(9 * x + 2 * np.sin(5 * y)) * np.sin(11 * y + 2 * np.sin(4 * x)))
            if self.marks:
                import cv2
                at = [((p[..., k] + 2.0 + o) * 256.0 % 1023).astype(np.float32) for k, o in ((0, 0.0), (1, 1.0))]
                paint = paint * (1 - self.marks * cv2.remap(_speckle(), *at, cv2.INTER_LINEAR))
            if self.checks:
                which, dark, m = self.checks
                x, y = p[..., 0], p[..., 1]
                paint = np.where((self.thing(x, y) == which) & ((np.floor(x / m) + np.floor(y / m)) % 2 == 0), dark, paint)
            self._maps[at_] = GEOMETRY[key] = (uv.astype(np.float32), lit.astype(np.float32), seen & on, self.thing(p[..., 0], p[..., 1]),
                                               paint.astype(np.float32))
            while len(GEOMETRY) > 4:
                GEOMETRY.pop(next(iter(GEOMETRY)))
        return self._maps[at_]

    def truth(self, knocked=False, shoved=False):
        """(px, py, lit): the exact projector place behind each camera pixel."""
        uv, _, lit = self._map(knocked, shoved)[:3]
        return uv[..., 0], uv[..., 1], lit

    def things(self):
        """Which object each camera pixel sees (see `thing`)."""
        return self._map(False)[3]

    # ---- what happens in the room
    def on(self, kind, t):
        return next((e for e in self.events if e["kind"] == kind and e["from"] <= t < e.get("to", 1e18)), None)

    def dimmed(self, t):
        """What is left of the projector's light: an event dict(kind="dim", from, to, amount) takes `amount` away little by little and leaves it so."""
        e = next((e for e in self.events if e["kind"] == "dim" and e["from"] <= t), None)
        return 1.0 if e is None else 1.0 - e.get("amount", 0.15) * min((t - e["from"]) / max(e["to"] - e["from"], 1e-3), 1.0)

    def picture(self, t):
        """The camera's picture of the room at time t, uint8. Only the noise is new in every one while nothing changes."""
        d = self.display
        still = t >= d.start + d.dur and not self.wheel and self.on("person", t) is None
        key = (len(d.history), self.gain, bool(self.on("knock", t)), bool(self.on("shove", t)), (self.on("lamp", t) or {}).get("from"), round(self.dimmed(t), 3))
        if not still or self._still[0] != key:
            self._still = (key if still else None, self._clean(t))
        img = self._still[1]
        if any(self.creep):
            import cv2
            img = cv2.warpAffine(img, np.float32([[1, 0, self.creep[0] * t], [0, 1, self.creep[1] * t]]), (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        if self.noise:
            img = img + self._grain(img.shape)
        return np.clip(np.rint(img), 0, 255).astype(np.uint8)

    def _grain(self, shape):
        """Noise from a few stored fields, each time another one at another shift: new for every frame, and quick."""
        if shape not in self._fields:
            self._fields[shape] = [self.noise * self.rng.standard_normal(shape, np.float32) for _ in range(6)]
        f = self._fields[shape][self.rng.integers(6)]
        return np.roll(f, int(self.rng.integers(shape[0])), axis=0)

    def _clean(self, t):
        import cv2
        knocked = self.on("knock", t) is not None
        uv, lit, _, _, paint = self._map(knocked, self.on("shove", t) is not None)
        shown = self.display.light(t)                              # linear light, float32
        mx, my = uv[..., 0] - 0.5, uv[..., 1] - 0.5
        seen = cv2.remap(shown, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        amb = self.ambient
        lamp = self.on("lamp", t)
        if lamp:
            amb += lamp.get("amount", 0.08)
        if seen.ndim == 3:
            lit, paint = lit[..., None], paint[..., None]
        img = self.light * (0.0015 + 0.9985 * seen) * lit
        if self.wheel:
            band = 1 + self.wheel * np.sin(2 * np.pi * (3.0 * np.arange(img.shape[0]) / img.shape[0] + t * 7.3))
            img = img * band.reshape((-1,) + (1,) * (img.ndim - 1)).astype(np.float32)
        img = img * np.float32(self.dimmed(t))
        if self.bounce:
            w, h = img.shape[1] // 16, img.shape[0] // 16
            soft = cv2.GaussianBlur(cv2.resize(img.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA), (0, 0), 0.2 * w)
            img = img + self.bounce * cv2.resize(soft, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
        img = (img + amb) * paint
        img = img.astype(np.float32)
        who = self.on("person", t)
        if who:
            w, h = self.csize
            c = w * (0.15 + 0.7 * (((t - who["from"]) * 0.12) % 1.0))
            sway = 0.01 * w * np.sin(t * 5.0)
            x0, x1 = int(c + sway - 0.06 * w), int(c + sway + 0.06 * w)
            img[int(0.15 * h):, max(x0, 0):max(x1, 0)] = 0.35 * img[int(0.15 * h):, max(x0, 0):max(x1, 0)] + 0.02
        if self.blur > 0:
            img = cv2.GaussianBlur(img, (0, 0), self.blur)
        return curve(1 / self.camera_gamma, 65535)[np.clip(img * (self.gain * 65535), 0, 65535).astype(np.uint16)] * np.float32(255)


class SimDisplay:
    name = "simulated projector"

    def __init__(self, room):
        self.room, self.size, self.refresh = room, room.psize, 60.0
        b = np.zeros((self.size[1], self.size[0]), np.uint8)
        self.a, self.b, self.start, self.dur = b, b, -1.0, 0.001
        self.history = []                                          # (start, seconds, mean before, mean after)
        self.closed = False

    def native(self):
        return self.room.native

    def alive(self):
        return self.room.on("display_gone", self.room.clock.now()) is None and not self.closed

    def fade(self, picture, seconds):
        if not self.alive():
            raise Stop("display", "the projector's display is gone")
        c = self.room.clock
        picture = np.asarray(picture)
        if picture.shape[:2] != (self.size[1], self.size[0]) or picture.dtype != np.uint8:
            raise ValueError("a picture must have the display's size")
        self.a, self.b, self.start, self.dur = self.b, picture.copy(), c.now(), float(seconds)
        self.history.append((self.start, self.dur, float(self.a.mean()), float(self.b.mean())))
        c.sleep(seconds)
        return self.start, c.now()

    def hold(self, seconds):
        self.room.clock.sleep(seconds)

    def measure(self, seconds=3.0):
        self.room.clock.sleep(seconds)
        f = self.room.window_fps
        return dict(fps=f, worst_ms=1000.0 / f * 1.5, late=max(0.0, 1.0 - f / self.refresh))

    def light(self, t):
        """What stands on the wall at t, in linear light."""
        k = float(np.clip((t - self.start) / self.dur, 0, 1))
        a, b = self.a, self.b
        if a.ndim != b.ndim:
            a, b = (np.repeat(v[..., None], 3, axis=2) if v.ndim == 2 else v for v in (a, b))
        v = b.astype(np.float32) if k >= 1 else a * np.float32(1 - k) + b * np.float32(k)
        return curve(self.room.gamma, 4080)[(v * np.float32(16)).astype(np.uint16)]

    def close(self):
        if not self.closed:
            self.b = np.zeros_like(self.b)
            self.closed = True


class SimCamera:
    name = "simulated webcam"

    def __init__(self, room):
        self.room, self.size, self.k = room, room.csize, 0
        self.step = 0

    def read(self):
        r = self.room
        self.k = max(self.k + 1, int(np.ceil((r.clock.now() - r.delay) * r.fps)))
        t = self.k / r.fps
        r.clock.sleep(t + r.delay - r.clock.now())
        if r.on("camera_gone", r.clock.now()):
            raise Stop("camera", "the camera stopped sending pictures")
        return Frame(r.clock.now(), r.picture(t))

    def lock(self):
        return dict(exposure="locked", gain="locked", white_balance="locked", focus="locked")

    def exposure(self, step):
        if not -6 <= self.step + step <= 3:
            return False
        self.step += step
        self.room.gain = 2.0 ** self.step
        return True

    def close(self):
        pass


def draw_flat_card(store, rgb, size):
    """Stage's picture of a mapped surface without a graphics card, for quick tests: the first surface only, no masks and no
    soft edge, good to about a fifth of a pixel. The night's work uses Stage's own output pass (stage_picture.py)."""
    import cv2
    s = store.output().set.surfaces[0]
    m, there = _flat_card_map(json.dumps(s), store.output().size, size)
    img = cv2.remap(rgb, m[0] * rgb.shape[1] - 0.5, m[1] * rgb.shape[0] - 0.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    img[~there] = 0
    return img


@functools.lru_cache(maxsize=2)
def _flat_card_map(surface, out, size):
    from stage.mapping import warp as W
    s = json.loads(surface)
    w, h = size
    n = int(1.5 * max(size))
    t = (np.arange(n) + 0.5) / n
    H = np.array(W.to_px_matrix(s))
    P = W.surface_at(s["warp"], t, t) if W.active(s) else np.stack(np.meshgrid(t, t), axis=-1)
    q = np.concatenate([P, np.ones(P.shape[:2] + (1,))], axis=-1) @ H.T
    q = (q[..., :2] / q[..., 2:]).reshape(-1, 2) * (w / out[0], h / out[1])
    st = np.stack(np.meshgrid(t, t), axis=-1).reshape(-1, 2)
    ok = (q >= 0).all(1) & (q[:, 0] < w) & (q[:, 1] < h)
    at = q[ok, 1].astype(int) * w + q[ok, 0].astype(int)
    c = np.bincount(at, minlength=w * h).astype(np.float32)
    m = [(np.bincount(at, st[ok, k], w * h) / np.maximum(c, 1)).astype(np.float32).reshape(h, w) for k in (0, 1)]
    return m, c.reshape(h, w) > 0
