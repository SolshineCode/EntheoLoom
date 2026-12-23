"""Whole scenes as loops: the block wall, the hands and the brick transition, full screen, seen by an ordinary camera from the audience's
place. Nothing of any real room is in them: `front` is one wall straight ahead, `corner` a neutral room of our own.

    s = Scene("blocks", room="corner", model="jaguar_face", colours=1.0, beats=16, bpm=120)
    for rgba in s.frames((1920, 1080), 60, models_dir): ...          uint8 (h, w, 4), straight alpha, rows from the top

What moves is driven by stage.bake.beatgrid and the clock of stage.mapping.looptime, so the last picture runs into the first by itself: nothing is
blended over. Everything is drawn by the looks of the live show (stage.mapping.blocks, .neon) at twice the size and then made smaller."""
import math
import time
from dataclasses import dataclass, field, replace

import numpy as np

from . import beatgrid as G

KINDS = ("blocks", "hands", "wipe")
ROOMS = ("front", "corner")
LAYERS = ("whole", "base", "accent", "hands")
TURN = math.radians(27.0)      # the corner's back wall against the picture


def corner(size):
    """A neutral room: the back wall turned by 27 degrees, a side wall square to it, the corner a third from the left, the edge of the ceiling in sight."""
    from ..mapping import blocks as B
    w, h = size
    f = 0.95 * w
    c, s = math.cos(TURN), math.sin(TURN)
    at = np.array([(w / 3 - w / 2) / f, 0.0, 1.0]) * 1.12                       # where the walls meet
    top = np.array([at[0], -0.34 * h / f * 1.12, at[2]])
    up, wall = np.array([0.0, -1.0, 0.0]), []
    for n in (np.array([-s, 0.0, -c]), np.array([c, 0.0, -s])):
        wall.append((n, at.copy(), np.cross(n, up) * -1.0, up))
    back = np.array([-s, 0.0, -c])
    n = np.array([0.0, 1.0, 0.0])
    wall.append((n, top, np.cross(n, back) * -1.0, back))
    g = B.Geometry(tuple(wall), f, (w / 2, h / 2), (w, h), np.diag([1.0, -1.0, -1.0]), np.zeros(3), False)
    x, y = np.meshgrid(np.linspace(0.04, 0.96, 13) * w, np.linspace(0.04, 0.96, 9) * h)
    X, _ = B.on_walls(g, np.stack([x.ravel(), y.ravel()], 1))
    return g._replace(middle=np.median(X[np.isfinite(X).all(1)], axis=0))


def stage_set(size):
    """Shapes of our own for the neon hands to stand before: an arch, columns, discs. {corners, mask, ...} surfaces."""
    from ..mapping import surfaces as S
    w, h = size
    k = h / 1080.0
    mid = w / 2

    def ring(cx, cy, rx, ry=None, n=72, a0=0.0, a1=math.tau):
        t = np.linspace(a0, a1, n, endpoint=a1 - a0 < math.tau - 1e-6)
        return [[float(cx + rx * k * math.cos(a)), float(cy + (ry or rx) * k * math.sin(a))] for a in t]

    def box(x0, y0, x1, y1):
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    shapes = [("wall", box(0, 0, w, h))]
    arch = lambda r, foot: ring(mid, 0.56 * h, r, a0=math.pi, a1=math.tau, n=60) + [[mid + r * k, foot * h], [mid - r * k, foot * h]]
    shapes.append(("wall", arch(430, 1.02)))
    for side in (-1, 1):
        shapes.append(("thing", box(*sorted((mid + side * 560 * k, mid + side * 660 * k))[:1], 0.18 * h, sorted((mid + side * 560 * k, mid + side * 660 * k))[1], 1.02 * h)))
        shapes.append(("thing", ring(mid + side * 800 * k, 0.30 * h, 120)))
        shapes.append(("thing", ring(mid + side * 800 * k, 0.74 * h, 88)))
    out = []
    for i, (kind, pts) in enumerate(shapes):
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        s = S.new_surface(i + 1, size, f"Set {i + 1}", [[min(xs), min(ys)], [max(xs), min(ys)], [max(xs), max(ys)], [min(xs), max(ys)]])
        if len(pts) > 4:
            s["cut"] = dict(rings=[pts])
        if kind == "thing":
            s["role"] = "object"
        out.append(s)
    return out


@dataclass(frozen=True)
class Scene:
    kind: str
    room: str = "front"
    model: str = ""
    colours: float = 0.0           # 0 one stone, 1 pixel art
    beats: int = 16
    bpm: float = 120.0
    layer: str = "whole"
    values: dict = field(default_factory=dict)      # controls of the Room look that differ from the scene's own

    def __post_init__(self):
        if self.kind not in KINDS or self.room not in ROOMS or self.layer not in LAYERS:
            raise ValueError(f"a scene is one of {', '.join(KINDS)}, in {' or '.join(ROOMS)}, as {', '.join(LAYERS)}")

    @property
    def alpha(self):
        return self.kind == "wipe" or self.layer == "hands"

    def count(self, fps):
        return max(1, round(self.beats * 60.0 / self.bpm * fps))

    def controls(self, size):
        """The look's numbers for a picture of that size. In a small one the blocks are larger and the lines thicker, or they would break up."""
        from ..mapping import room as R
        small = size[1] < 700
        v = dict(R.DEFAULTS, room_on=1.0, room_seen=0.0)
        if self.kind == "hands":
            v.update(room_kind=6.0, room_size=(66.0 if small else 57.0), room_width=0.62 if small else 0.46, room_strength=1.15, room_hands=2.0, room_shape=0.0, room_sweep=0.5, room_sweep_at=0.5, room_music=0.6,
                     room_hue=0.55, room_range=0.55, room_lift=0.0)
        else:
            v.update(room_kind=2.0, room_block=0.031 if small else 0.024, room_gap=0.11 if small else 0.09, room_depth=0.12, room_ripple=0.45, room_light_x=0.85, room_light_y=0.6, room_light2=0.45, room_strength=1.15, room_music=0.5,
                     room_shape=2.0 if self.model else 0.0, room_colours=self.colours, room_big=0.42, room_stand=0.55, room_turn=0.35, room_px=0.0, room_py=0.0)
        v.update(self.values)
        return v

    def frames(self, size, fps, models_dir=None, over=2, every=1, ctx=None):
        """The loop's pictures. `over`: drawn so many times larger. `every`: only each so-manieth, to look at."""
        import moderngl
        own = ctx is None
        ctx = ctx or moderngl.create_standalone_context(require=330)
        try:
            yield from _Player(self, ctx, size, fps, models_dir, over).run(every)
        finally:
            if own:
                ctx.release()


class _Player:
    def __init__(self, scene, ctx, size, fps, models_dir, over):
        self.s, self.ctx, self.size, self.big = scene, ctx, tuple(size), (size[0] * over, size[1] * over)
        self.n, self.fps, self.models_dir = scene.count(fps), fps, models_dir
        self.secs = scene.beats * 60.0 / scene.bpm
        self.dt = self.secs / self.n
        self.v = scene.controls(size)

    def run(self, every):
        yield from (self._hands if self.s.kind == "hands" else self._wipe if self.s.kind == "wipe" else self._blocks)(every)

    # ---- parts
    def _state(self):
        from ..mapping import room as R
        st = R.State()
        st.loop, st.model = self.secs, self.s.model
        return st

    def _read(self, fbo):
        import cv2
        a = np.frombuffer(fbo.read(components=4), np.uint8).reshape(self.big[1], self.big[0], 4)[::-1]
        if self.big == self.size:
            return a.copy()
        p = cv2.resize(a.astype(np.float32), self.size, interpolation=cv2.INTER_AREA)      # still premultiplied, as light is
        return p

    def _done(self, p, alpha):
        """uint8, straight alpha; a grain of less than a step keeps soft shades from banding."""
        p = np.asarray(p, np.float32)
        if not alpha:
            g = np.random.default_rng(7).random(p.shape[:2] + (1,), np.float32) - 0.5
            return np.dstack([np.clip(np.rint(p[..., :3] + 0.9 * g * (p[..., :3] > 0.4)), 0, 255), np.full(p.shape[:2], 255.0)]).astype(np.uint8)
        a = p[..., 3:4]
        rgb = np.where(a > 0.5, p[..., :3] * 255.0 / np.maximum(a, 0.5), 0)
        return np.dstack([np.clip(np.rint(rgb), 0, 255), np.rint(a)]).astype(np.uint8)

    def _geometry(self):
        from ..mapping import blocks as B
        return B.flat(self.big) if self.s.room == "front" else corner(self.big)

    def _drawer(self, st, g, v):
        """A Blocks with its 3D model loaded."""
        from ..mapping import blocks as B
        b = B.Blocks(self.ctx, self.models_dir)
        if self.s.model:
            end = time.monotonic() + 60
            while b.mesh is None:
                b._model(self.s.model, 0.0, 0.0)
                if b.models.error if hasattr(b.models, "error") else False:
                    raise RuntimeError(f"the model {self.s.model!r}: {b.models.error}")
                if time.monotonic() > end:
                    raise RuntimeError(f"the model {self.s.model!r} did not load")
                time.sleep(0.02)
        return b

    def _blocks(self, every):
        from ..mapping import blocks as B
        g, st, v = self._geometry(), self._state(), self.v
        b = self._drawer(st, g, v)
        try:
            before = max(self.n, int(math.ceil(6.0 / self.dt / self.n)) * self.n)
            for i in range(-before, self.n):
                beat = (i % self.n) * self.s.beats / self.n
                st.frame(v, self.dt, sig=G.signals(beat), loud=G.signals(beat)["level"])
                show = i >= 0 and i % every == 0
                if i < -before + 1 or show or i > -1.6 / self.dt:           # what stands before that is only needed by the followers
                    p = self._block_picture(b, g, st, v, beat, show)
                    if show:
                        yield self._done(p, False)
        finally:
            b.release()

    def _block_picture(self, b, g, st, v, beat, show):
        from ..mapping import blocks as B
        up = G.rise(beat, self.s.beats) if self.s.model else 1.0

        def one(strength, dt):
            s = B.settings(dict(v, room_strength=strength), g, st.t, dt, st.beat, model=st.model, rise=up)
            if self.s.model:                                                # the head sinks away; the wall goes on breathing
                s["depth"] = v["room_depth"] * (1.0 + 0.55 * st.beat["bass"] + 0.25 * st.beat["level"])
                s["place"] = (*s["place"][:3], up)
            b.draw(g, self.big, s)
            return self._read(b.target[1]) if show else None
        k = dict(whole=1.0, base=0.78, accent=0.78)[self.s.layer]
        p = one(v["room_strength"] * k, self.dt)
        if self.s.layer != "accent" or not show:
            return p
        return np.maximum(one(v["room_strength"] * 1.9, 0.0) - p, 0.0)      # the same picture in more light, less what the base shows already

    def _wipe(self, every):
        """Not a loop: from nothing to nothing. The wall is whole in the middle, and there the scene behind it changes."""
        from ..mapping import blocks as B
        g, st, v = self._geometry(), self._state(), self.v
        b = self._drawer(st, g, v)
        try:
            b.flat()
            for i in range(-int(2.0 / self.dt), 0):
                st.frame(v, self.dt, sig=G.signals(i * self.dt * self.s.bpm / 60.0), loud=0.6)
            for i in range(self.n):
                beat = i * self.s.beats / self.n
                st.frame(v, self.dt, sig=G.signals(beat), loud=G.signals(beat)["level"])
                run = dict(phase=i / max(self.n - 1, 1), shows=False, soft=0.35, x=0.0, y=0.0, dir=1)
                b.draw(g, self.big, B.settings(v, g, st.t, self.dt, st.beat, model=st.model, run=run), None, run=run)
                if i % every == 0:
                    yield self._done(self._read(b.target[1]), True)
        finally:
            b.release()

    def _hands(self, every):
        from ..mapping import facing, neon as N, surfaces as S
        W, H = self.big
        g, st, v = self._geometry(), self._state(), dict(self.v)
        k = W / 1920.0
        v["room_size"] *= k
        sset = S.SurfaceSet(self.big, stage_set(self.big))
        space, n = facing.Space(g), N.Neon(self.ctx, self.models_dir)
        casts = [b for b in range(0, self.s.beats, 4)]
        st.sweeps.states = len(casts)
        try:
            end = time.monotonic() + 120
            t0 = None
            before = max(2 * self.n, int(math.ceil(12.0 / self.dt / self.n)) * self.n)
            if self.s.layer == "base":
                v["room_hands"] = 0.0
            for i in range(-before, self.n):
                beat = (i % self.n) * self.s.beats / self.n
                if any(abs(beat - c) < 0.5 * self.s.beats / self.n for c in casts):
                    st.sweeps._since = max(st.sweeps._since, 9.0)
                    st.sweeps.cast()
                sig = G.signals(beat)
                st.frame(v, self.dt, sig=sig, loud=sig["level"])
                if i < 0:
                    if n.field is None:                                    # the shapes are worked out beside the show: here it waits for them
                        while n.field is None:
                            n.draw(sset, self.big, self._neon(N, st, v, space))
                            if time.monotonic() > end:
                                raise RuntimeError("the set's shapes were not ready in two minutes")
                            time.sleep(0.02)
                    continue
                if i % every:
                    continue
                yield self._done(*self._neon_picture(N, n, sset, st, v, space))
        finally:
            n.release()

    def _neon(self, N, st, v, space, strength=1.0):
        return N.settings(dict(v, room_strength=v["room_strength"] * strength), st.sweeps, st.t, space, (0.5, 0.52), "", st.sweeps.hands)

    def _neon_picture(self, N, n, sset, st, v, space):
        def one(strength, only=0):
            n.draw(sset, self.big, dict(self._neon(N, st, v, space, strength), only=only))
            return self._read(n.target[1])
        if self.s.layer == "hands":
            return one(1.0, 1), True
        if self.s.layer == "accent":
            p = one(0.62)
            return np.maximum(one(1.7) - p, 0.0), False
        return one(dict(whole=1.0, base=0.62)[self.s.layer]), False
