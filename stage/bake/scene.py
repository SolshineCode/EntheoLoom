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

KINDS = ("blocks", "hands", "wipe", "mudra", "turn")
ROOMS = ("front", "corner")
LAYERS = ("whole", "base", "accent", "hands")
HANDS_LIGHT, SET_LIGHT = 1.0, 0.13      # a gesture is lit from its own point (casting.embers); the set behind it is only just there
RISING = ("prana", "apana", "surya", "karana", "abhaya", "anjali")      # their arms leave the picture below: what stands behind them stays hidden while their light fades
ONE_HAND = ("karana", "abhaya", "varada")
ASIDE = dict(abhaya=0.07, varada=0.095, dharmachakra=0.05)      # to the right, in widths of the picture: the single hands stand in the middle of the arch, and no finger covers a column
FROM_ABOVE = ("gyan", "chin", "varada")      # their arms come from the top of the picture, so that is where they come from and go to
RISES, RISE_BY = 6.0, 0.16      # seconds a gesture takes to come up out of the dark, and to go again; how far it rises, in heights of the picture
AIM = math.radians(-14.0)       # so far a head in the corner is turned to look at the viewer (stills at 0 and -27 looked past them to either side)
TURN = math.radians(27.0)      # the corner's back wall against the picture


def _deeper_mouth(got):
    """The jaguar's mouth a little further in: at its corner it stood as far out as the cheek beside it."""
    if got is None or got[1] is None:
        return got
    name, v = got[0], got[1].copy()
    r, g, b = v[:, 3], v[:, 4], v[:, 5]
    inside = (r > 0.08) & (r < 0.20) & (g < 0.05) & (b < 0.05)          # the dark red of the mouth; the nose is a lighter one
    v[inside, 2] -= 0.08
    return name, v


def _ease(k):
    k = min(max(k, 0.0), 1.0)
    return k * k * (3 - 2 * k)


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
    """Shapes of our own for the neon hands to stand before: a gate, columns, discs, and the dark between them. Surfaces."""
    from ..mapping import surfaces as S
    w, h = size
    k = h / 1080.0
    mid = w / 2

    def ring(cx, cy, r, n=72, a0=0.0, a1=math.tau):
        t = np.linspace(a0, a1, n, endpoint=a1 - a0 < math.tau - 1e-6)
        return [[float(cx + r * k * math.cos(a)), float(cy + r * k * math.sin(a))] for a in t]

    def gate(r, wide, foot=0.97):
        out, inn = ring(mid, 0.56 * h, r, 60, math.pi, math.tau), ring(mid, 0.56 * h, r - wide, 60, math.pi, math.tau)
        return [out + [[mid + r * k, foot * h], [mid + (r - wide) * k, foot * h]] + inn[::-1] + [[mid - (r - wide) * k, foot * h], [mid - r * k, foot * h]]]
    shapes = [gate(500, 92), gate(372, 40)]
    for side in (-1, 1):
        a, b = sorted((mid + side * 590 * k, mid + side * 672 * k))
        shapes.append([[[a, 0.10 * h], [b, 0.10 * h], [b, 0.97 * h], [a, 0.97 * h]]])
        shapes.append([ring(mid + side * 812 * k, 0.27 * h, 104)])
        shapes.append([ring(mid + side * 812 * k, 0.74 * h, 82)])
    out = []
    for i, rings in enumerate(shapes):
        xs, ys = [p[0] for r in rings for p in r], [p[1] for r in rings for p in r]
        s = S.new_surface(i + 1, size, f"Set {i + 1}", [[min(xs), min(ys)], [max(xs), min(ys)], [max(xs), max(ys)], [min(xs), max(ys)]])
        s["cut"], s["role"] = dict(rings=rings, off=False), "object"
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
    gesture: str = ""              # for "mudra": which one (stage.mapping.mudras); layer "hands" is the gesture alone, "whole" before a quiet set
    way: str = "front"             # for "turn": "front" from the left across, "ring" from the middle outwards (stage.bake.turning)
    glow: bool = False             # hands: light round them that swells with the beat, and rings that light up the set as they pass
    facing: bool = False           # the head keeps looking at the viewer; without it, it swings by seventeen degrees and stands square to its wall
    calm: bool = False             # the beat swells instead of striking
    values: dict = field(default_factory=dict)      # controls of the Room look that differ from the scene's own

    def __post_init__(self):
        if self.kind not in KINDS or self.room not in ROOMS or self.layer not in LAYERS:
            raise ValueError(f"a scene is one of {', '.join(KINDS)}, in {' or '.join(ROOMS)}, as {', '.join(LAYERS)}")
        if self.kind == "mudra":
            from ..mapping.mudras import MUDRAS
            if self.gesture not in MUDRAS or self.layer not in ("whole", "hands") or self.beats * 60.0 / self.bpm < 16.0:
                raise ValueError(f"a mudra is one of {', '.join(MUDRAS)}, alone or before its set, and is shown for 16 seconds or more: it is not decoration")

    @property
    def alpha(self):
        return self.kind in ("wipe", "turn") or self.layer == "hands"

    def count(self, fps):
        return max(1, round(self.beats * 60.0 / self.bpm * fps))

    def controls(self, size):
        """The look's numbers for a picture of that size. In a small one the blocks are larger and the lines thicker, or they would break up."""
        from ..mapping import room as R
        small = size[1] < 700
        v = dict(R.DEFAULTS, room_on=1.0, room_seen=0.0)
        if self.kind == "mudra":                                         # as its makers show it: still, whole, before all else
            v.update(room_act=0.0, room_kind=6.0, room_size=(66.0 if small else 57.0), room_width=0.62 if small else 0.46, room_strength=1.15, room_hands=2.0, room_shape=0.0, room_sweep=0.0, room_music=0.0, room_hue=0.55, room_range=0.42, room_lift=0.0,
                     room_hand_big=0.73 if self.gesture in ONE_HAND else 0.62, room_hand_skin=0.0, room_hand_life=0.35, room_speed=0.12)
        elif self.kind == "hands":
            v.update(room_act=0.0, room_kind=6.0, room_size=(66.0 if small else 57.0), room_width=0.62 if small else 0.46, room_strength=1.15, room_hands=2.0, room_shape=0.0, room_sweep=0.5, room_sweep_at=0.5, room_music=0.6,
                     room_hue=0.55, room_range=0.42, room_lift=0.0, room_hand_big=0.685, room_hand_life=0.6)
        else:
            v.update(room_kind=2.0, room_block=0.031 if small else 0.024, room_gap=0.11 if small else 0.09, room_depth=0.12, room_ripple=0.45, room_light_x=0.85, room_light_y=0.6, room_light2=0.45, room_strength=1.15, room_music=0.5,
                     room_shape=2.0 if self.model else 0.0, room_colours=self.colours, room_big=0.42, room_stand=0.55, room_turn=0.5, room_px=0.0, room_py=0.0)
            if self.model:                                              # a face needs many blocks, and room to push
                v.update(room_block=(0.0098 if small else 0.0086) * (1.0 if self.room == "front" else 1.35), room_gap=0.12 if small else 0.10, room_depth=0.13 if self.room == "front" else 0.17, room_ripple=0.12, room_big=0.215 if self.room == "front" else 0.27, room_strength=1.3, room_light2=0.35)
            if self.room == "front" and not self.model:                  # a landscape: large swells from one corner, a low lamp from the side, dark towards the edges
                v.update(room_block=0.026 if small else 0.019, room_depth=0.24, room_ripple=1.0, room_light_x=1.0, room_light_y=0.10, room_light2=0.30, room_strength=0.62)
            if self.model and self.colours < 0.5:                      # one stone: only light and shadow draw the face, so less light and more of it from the side
                v.update(room_strength=0.80, room_light2=0.55, room_depth=1.15 * v["room_depth"])
            if self.room == "corner":                                    # the first lamp over the side wall, so that it rakes the back wall
                v.update(room_light_x=-0.75, room_light_y=0.5, room_px=0.13 if self.model else 0.0, room_py=-0.02 if self.model else 0.0)
        if self.kind in ("wipe", "turn") and self.calm:                            # fewer, larger blocks and shallow shadows: many small ones that fly past flicker
            v.update(room_block=v["room_block"] * (1.6 if self.model else 1.9), room_strength=0.62 * v["room_strength"], room_light2=0.75, room_ripple=0.10, room_gap=0.05)
        v.update(self.values)
        return v

    def frames(self, size, fps, models_dir=None, over=0, every=1, ctx=None, start=0):
        """The loop's pictures. `over`: drawn so many times larger; 0: twice for a large picture, four times for a small one. `every`: only each so-manieth, to look at.
        `start`: begin with that one; those before it are gone through without drawing them in full, so it is the same picture as in one go."""
        import moderngl
        own = ctx is None
        ctx = ctx or moderngl.create_standalone_context(require=330)
        try:
            yield from _Player(self, ctx, size, fps, models_dir, over or (2 if size[1] >= 900 else 3 if size[1] >= 600 else 4)).run(every, start)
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
        self.rest = ctx.framebuffer([ctx.texture((4, 4), 4)])          # bound between two drawings: a look binds again what it found, and its own target may be gone by then
        self._glow = None
        self._small = None                                             # what makes the pictures smaller

    def run(self, every, start=0):
        self.start = start
        yield from (self._hands if self.s.kind in ("hands", "mudra") else self._wipe if self.s.kind == "wipe" else self._turning if self.s.kind == "turn" else self._blocks)(every)

    # ---- parts
    def _music(self, beat):
        return G.signals(beat, calm=self.s.calm)

    def _state(self):
        from ..mapping import room as R
        st = R.State()
        st.loop, st.model = self.secs, self.s.model
        return st

    def _smaller(self, tex, alpha=None, less=None, under=False, low=0.0, seen=1.0, soft=0, palms=None, aside=0.0, sparks=None):
        """The picture averaged to its final size, all on the graphics card. alpha None: a texture of floats, to go on with; else uint8 (h, w, 4), straight alpha, rows
        from the top. `less`: such a texture that is taken away first, or with `under` lies behind. `low`: so much of its height it stands below its place. `seen`: how much of it there is. `soft`: 1 it goes over into the dark at the picture's lower edge and its sides, 2 at the upper edge and the sides, 3 the same but further down, for arms that end inside the picture, 4 as 1, but the arm goes on hiding what is behind it. `aside`: so much of its width further to the right. `palms`: where the hands are (as stage.mapping.neon says it) and how large: beyond them the arms go over into the dark. Without alpha a grain of less than a step keeps soft shades from banding."""
        ctx, k = self.ctx, self.big[0] // self.size[0]
        if self._small is None:
            prog = ctx.program(vertex_shader="#version 330\nvoid main(){ vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0); gl_Position = vec4(p, 0.0, 1.0); }",
                                   fragment_shader="""#version 330
uniform sampler2D big, less;
uniform int k, kind, minus; uniform int low, soft; uniform int aside; uniform float seen; uniform vec3 spark[2]; uniform vec2 wide; uniform vec4 palms; uniform float far;
out vec4 o;
float grain(vec2 p){ vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
void main(){
    ivec2 at = ivec2(gl_FragCoord.xy) * k + ivec2(-aside, low); bool in_ = at.y >= 0 && at.y < textureSize(big, 0).y && at.x >= 0 && at.x < textureSize(big, 0).x;
    vec4 s = vec4(0.0);
    for (int y = 0; y < k; y++) for (int x = 0; x < k; x++) if (in_) s += texelFetch(big, at + ivec2(x, y), 0);
    s *= seen / float(k * k);
    float cover = s.a / max(seen, 1e-4) * smoothstep(0.0, 0.30, seen) * smoothstep(0.0, 0.012, gl_FragCoord.y * float(k) / float(textureSize(big, 0).y));      // the arm hides what is behind it before its own light comes, and until it has gone
    if (soft > 0) { vec2 at_ = gl_FragCoord.xy / vec2(textureSize(big, 0) / k); s *= (soft == 3 ? smoothstep(0.23, 0.45, 1.0 - at_.y) : soft == 2 ? smoothstep(0.0, 0.26, 1.0 - at_.y) : smoothstep(0.0, 0.17, at_.y)) * smoothstep(0.0, 0.07, min(at_.x, 1.0 - at_.x)); }
    if (far > 0.0) { vec2 z = vec2(textureSize(big, 0)) / float(textureSize(big, 0).y), p = vec2(gl_FragCoord.x * float(k) - float(aside), gl_FragCoord.y * float(k) + float(low)) / float(textureSize(big, 0).y);
      float d = min(length(p - vec2(palms.x * z.x, 1.0 - palms.y)), length(p - vec2(palms.z * z.x, 1.0 - palms.w))); s *= 1.0 - smoothstep(0.40 * far, 0.66 * far, d); cover *= soft == 3 ? 1.0 - smoothstep(0.48 * far, 0.66 * far, d) : 1.0 - smoothstep(0.64 * far, 0.80 * far, d); }
    if (soft == 3) cover *= smoothstep(0.20, 0.38, 1.0 - gl_FragCoord.y * float(k) / float(textureSize(big, 0).y));      // two arms from above lie across the whole arch: it comes back where they fade, or it falls to pieces
    if (soft > 0) s.a = max(s.a, cover);                                 // its light fades first: what is behind an arm stays hidden until nothing of the arm is seen
    for (int i = 0; i < 2; i++) if (spark[i].z > 0.0) {                  // the point a gesture is lit from, and its shine in the air
      float d = length(vec2(at) + 0.5 * float(k) - spark[i].xy) / wide.x, core = exp(-pow(d / wide.y, 2.0)), air = 0.16 * exp(-d / 1.5) + 0.05 * exp(-d / 4.5);
      if (wide.y < 0.0) { core = 0.0; air = (0.50 * exp(-pow(d / 6.0, 2.0)) + 0.10 * exp(-d / 6.0)) * (1.0 - s.a); }      // hidden between two palms: only its shine round them
     
      vec3 l = seen * spark[i].z * (vec3(1.0, 0.84, 0.56) * core * clamp(0.5 / wide.y, 0.0, 0.85) + vec3(1.0, 0.58, 0.22) * air); s.rgb = 1.0 - (1.0 - clamp(s.rgb, 0.0, 1.0)) * (1.0 - clamp(l, 0.0, 1.0)); s.a = max(s.a, max(l.r, max(l.g, l.b))); }
    if (minus == 2) s = vec4(s.rgb + texelFetch(less, ivec2(gl_FragCoord.xy), 0).rgb * (1.0 - s.a), 1.0);
    if (minus == 1) s = max(s - texelFetch(less, ivec2(gl_FragCoord.xy), 0), 0.0);
    if (kind == 1) s = vec4(s.rgb + (0.9 / 255.0) * (grain(gl_FragCoord.xy) - 0.5) * step(0.4 / 255.0, s.rgb), 1.0);
    if (kind == 2) s = s.a > 0.5 / 255.0 ? vec4(s.rgb / s.a, s.a) : vec4(0.0);
    o = s; }""")
            fine, last = ctx.texture(self.size, 4, dtype="f4"), ctx.texture(self.size, 4)
            self._small = (prog, ctx.vertex_array(prog, []), fine, ctx.framebuffer([fine]), last, ctx.framebuffer([last]))
        prog, vao, fine, fine_fbo, _, last_fbo = self._small
        fbo = fine_fbo if alpha is None else last_fbo
        fbo.use()
        ctx.viewport = (0, 0, *self.size)
        ctx.disable(ctx.BLEND | ctx.DEPTH_TEST)
        tex.use(0)
        if less is not None:
            less.use(1)
        prog["aside"].value = int(round(aside * self.big[0]))
        rows, wide = sparks or ((), (1.0, 1.0))
        prog["spark"].value = [tuple(rows[i]) if i < len(rows) else (0.0, 0.0, 0.0) for i in (0, 1)]
        prog["wide"].value = wide
        prog["far"].value = 0.0 if palms is None else palms[1]
        if palms is not None:
            prog["palms"].value = tuple(palms[0])
        prog["big"].value, prog["less"].value, prog["k"].value, prog["kind"].value, prog["seen"].value, prog["soft"].value, prog["low"].value, prog["minus"].value = 0, 1, k, {None: 0, False: 1, True: 2}[alpha], seen, soft, int(round(low * self.big[1])), (2 if under else 1) if less is not None else 0
        vao.render(vertices=3)
        if alpha is None:
            return fine
        return np.frombuffer(fbo.read(components=4), np.uint8).reshape(self.size[1], self.size[0], 4)[::-1]

    def _geometry(self):
        from ..mapping import blocks as B
        return B.flat(self.big) if self.s.room == "front" else corner(self.big)

    def _drawer(self, st, g, v):
        """A Blocks with its 3D model loaded."""
        from ..mapping import blocks as B
        b = B.Blocks(self.ctx, self.models_dir)
        b.cast = 4096
        if self.s.facing and self.s.model == "jaguar_painted":
            own = b.models.ready
            b.models.ready = lambda: _deeper_mouth(own())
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
                st.frame(v, self.dt, sig=self._music(beat), loud=self._music(beat)["level"])
                show = i >= self.start and i % every == 0
                if i < -before + 1 or show or i > -1.6 / self.dt:           # what stands before that is only needed by the followers
                    p = self._block_picture(b, g, st, v, beat, show)
                    if show:
                        yield p
        finally:
            b.release()

    def _block_picture(self, b, g, st, v, beat, show):
        from ..mapping import blocks as B
        up = G.rise(beat, self.s.beats) if self.s.model else 1.0

        def one(strength, dt):
            s = B.settings(dict(v, room_strength=strength), g, st.t, dt, st.beat, model=st.model, rise=up, rays=1)                 # four or sixteen samples a pixel come from the size
            if self.s.model:                                                # the head sinks away; the wall goes on breathing
                s["depth"] = v["room_depth"] * (1.0 + 0.55 * st.beat["bass"] + 0.25 * st.beat["level"])
                s["push"], s["turn"], s["hollow"] = up, self._look(beat, s["turn"]), float(self.s.facing)
            self._stage(s, g)
            self.rest.use()
            b.draw(g, self.big if show else (64, 36), s)                 # nobody sees the run-up, only the blocks' places count
            return b.target[2] if show else None
        k = dict(whole=1.0, base=0.78, accent=0.78)[self.s.layer]
        p = one(v["room_strength"] * k, self.dt)
        if not show:
            return None
        if self.s.layer != "accent":
            return self._smaller(p, False)
        p = self._smaller(p)
        return self._smaller(one(v["room_strength"] * 1.9, 0.0), False, p)      # the same picture in more light, less what the base shows already

    def _look(self, beat, turn):
        """Which way the head looks, in radians: at the viewer, and never more than ten degrees past them; straight at them for the half second before it bursts. In the corner it
        stands on a wall that is turned, so it is turned back by as much."""
        if not self.s.facing:
            return turn
        swing = math.radians(9.0) * math.sin(math.tau * beat / self.s.beats)
        if self.s.kind == "wipe":
            left = (0.5 - beat / self.s.beats) * self.secs                 # seconds to the burst, halfway
            swing *= _ease((left - 0.5) / 0.8)
        return swing + (AIM if self.s.room == "corner" else 0.0) + math.pi * self.v.get("room_front", 0.0)

    def _stage(self, s, g):
        """What the controls cannot say: the plain wall's long swells, and light that falls off."""
        if self.s.room == "front" and not self.s.model and self.s.kind == "blocks":
            s["mid"] = (-0.50, 0.30, 1.0)
            s["wave"] = (0.95, 10.0, s["wave"][2], 0.35 * s["wave"][3])
            s["aim"] = (0.06, -0.02, 1.0, 0.33)

    def _wipe(self, every):
        """Not a loop: from nothing to nothing. The wall is whole in the middle, and there the scene behind it changes."""
        from ..mapping import blocks as B
        g, st, v = self._geometry(), self._state(), self.v
        b = self._drawer(st, g, v)
        try:
            b.flat()
            for i in range(-int(2.0 / self.dt), 0):
                st.frame(v, self.dt, sig=self._music(i * self.dt * self.s.bpm / 60.0), loud=0.6)
            for i in range(self.n):
                beat = i * self.s.beats / self.n
                st.frame(v, self.dt, sig=self._music(beat), loud=self._music(beat)["level"])
                if i < self.start:
                    size = (64, 36)
                else:
                    size = self.big
                run = dict(phase=i / max(self.n - 1, 1), shows=False, soft=0.35, x=0.0, y=0.0, dir=1)
                self.rest.use()
                s = dict(B.settings(v, g, st.t, self.dt, st.beat, model=st.model, run=run, rays=1), easy=float(self.s.calm))
                s["turn"], s["hollow"] = self._look(beat, s["turn"]), float(self.s.facing)
                b.draw(g, size, s, None, run=run)
                if i >= self.start and i % every == 0:
                    yield self._smaller(b.target[2], True)
        finally:
            b.release()

    def _turning(self, every):
        """The wall as it stands, drawn once, and then block by block turned in and out of its place: every point of the picture changes once in and once out."""
        from ..mapping import blocks as B
        from . import turning
        g, st, v = self._geometry(), self._state(), dict(self.v, room_ripple=0.0, room_music=0.0)
        b = self._drawer(st, g, v)
        try:
            still = dict.fromkeys(self._music(0.0), 0.0)
            for _ in range(int(3.0 / self.dt)):                           # the wall comes to rest
                st.frame(v, self.dt, sig=still, loud=0.0)
                s = B.settings(v, g, 0.0, self.dt, st.beat, model=st.model, rise=1.0, rays=1)
                s["push"], s["turn"], s["hollow"] = 1.0, math.pi * v.get("room_front", 0.0), 1.0
                self.rest.use()
                b.draw(g, (64, 36), s)
            self.rest.use()
            b.draw(g, self.big, s)
            stone = np.ascontiguousarray(self._smaller(b.target[2], False)[..., :3])
        finally:
            b.release()
        d = turning.Drawer(self.ctx, stone)
        try:
            for i in range(self.start, self.n):
                if i % every == 0:
                    yield d.picture(i / max(self.n - 1, 1), self.secs, self.s.way, (0.5, 0.47)).copy()
        finally:
            d.release()

    def _hands(self, every):
        from ..mapping import facing, neon as N, surfaces as S
        W, H = self.big
        g, st, v = self._geometry(), self._state(), dict(self.v)
        k = W / 1920.0
        v["room_size"] *= k
        sset = S.SurfaceSet(self.big, stage_set(self.big))
        space, n = facing.Space(g), N.Neon(self.ctx, self.models_dir)
        still, self.low, self.seen = self.s.kind == "mudra", 0.0, 1.0
        self.edge = 0 if not still else 4 if self.s.gesture in RISING else 1 if self.s.gesture not in FROM_ABOVE else 2 if self.s.gesture in ONE_HAND else 3
        fronts, casts = (range(0), range(0)) if still else (range(0, self.s.beats, 4), range(0, self.s.beats, 8))      # a front leaves on every bar; the hands gather for two and cast
        self.turns = 99 if still else len(fronts)                       # a quiet set keeps one colour
        st.sweeps.states = max(len(fronts), 1)
        if not still:
            from . import casting
            self.casts = casting.Gentle() if self.s.glow else casting.Hands()
            st.sweeps.hands.show = self.casts.tell
        try:
            end = time.monotonic() + 120
            t0 = None
            before = max(2 * self.n, int(math.ceil(12.0 / self.dt / self.n)) * self.n)
            if self.s.layer == "base":
                v["room_hands"] = 0.0
            for i in range(-before, self.n):
                beat = (i % self.n) * self.s.beats / self.n
                now = lambda beats: any(abs(beat - c) < 0.5 * self.s.beats / self.n for c in beats)      # noqa: E731
                if now(fronts):
                    st.sweeps.fronts.append(-0.09)
                if now(casts):
                    st.sweeps.hands.cast()
                sig = self._music(beat)
                if not still:
                    self.casts.beat = beat
                if still:                                                  # the gesture is whole from the first picture on: it comes slowly out of the dark, stays, and goes again; both ends are empty
                    if i == -before:
                        st.mudras.play([self.s.gesture])
                    t = i * self.dt
                    takes = min(RISES, 0.19 * self.secs)
                    here = _ease(t / takes) * _ease((self.secs - 0.2 - t) / takes)
                    self.low, self.seen = (-RISE_BY if self.edge in (2, 3) else RISE_BY) * (1.0 - here), here
                    sig = dict.fromkeys(sig, 0.0)
                st.frame(v, self.dt, sig=sig, loud=sig["level"])
                if i < 0:
                    first = self._neon(N, st, v, space)                    # the hands look for their place in every picture, drawn or not
                    if n.field is None:                                    # the shapes are worked out beside the show: here it waits for them
                        while n.field is None:
                            n.draw(sset, self.big, first)
                            if n.fields.error or time.monotonic() > end:
                                raise RuntimeError(f"the set's shapes could not be worked out: {n.fields.error or 'it took too long'}")
                            time.sleep(0.02)
                    continue
                if i < self.start or i % every:
                    self._neon(N, st, v, space)
                    continue
                self.now = i * self.dt
                yield self._neon_picture(N, n, sset, st, v, space)
        finally:
            n.release()

    def _neon(self, N, st, v, space):
        return N.settings(v, st.sweeps, st.t, space, (0.5, 0.52), "", st.sweeps.hands)

    def _glowing(self, N, n, sset, s):
        """The set and the hands drawn apart and laid together: a soft copy of the hands' own light behind them, and rings from the palms that light up the set."""
        from . import casting
        ctx = self.ctx
        if self._glow is None:
            prog = ctx.program(vertex_shader="#version 330\nvoid main(){ vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0); gl_Position = vec4(p, 0.0, 1.0); }",
                               fragment_shader="""#version 330
uniform sampler2D set_, hands; uniform vec4 palms; uniform vec2 wave[4]; uniform float swell; out vec4 o;
float g(float x, float s){ x /= s; return exp(-x * x); }
float grain(vec2 p){ vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
void main(){
    vec2 size = vec2(textureSize(set_, 0)), uv = gl_FragCoord.xy / size, z = vec2(size.x / size.y, 1.0), p = uv * z;
    float r = min(length(p - vec2(palms.x, 1.0 - palms.y) * z), length(p - vec2(palms.z, 1.0 - palms.w) * z)), ring = 0.0;
    for (int i = 0; i < 4; i++) ring += wave[i].y * g(r - wave[i].x, 0.10);
    vec3 soft = vec3(0.0); float all_ = 0.0;
    for (int i = 0; i < 24; i++) { float k = sqrt((float(i) + 0.5) / 24.0), a = float(i) * 2.399963, w = exp(-2.2 * k * k); soft += w * textureLod(hands, uv + 0.085 * k * vec2(cos(a), sin(a)) / z, 3.5).rgb; all_ += w; }
    vec4 h = texelFetch(hands, ivec2(gl_FragCoord.xy), 0);
    vec3 c = texelFetch(set_, ivec2(gl_FragCoord.xy), 0).rgb * (0.85 + 3.0 * ring);
    c = c * (1.0 - h.a) + h.rgb * (1.05 + 0.35 * swell) + soft / all_ * (0.9 + 1.2 * swell) * (1.0 - 0.86 * h.a);
    c = clamp((1.0 - exp(-1.25 * c)) / 0.92, 0.0, 1.0);
    o = vec4(c + (0.9 / 255.0) * (grain(gl_FragCoord.xy) - 0.5) * step(0.4 / 255.0, c), 1.0); }""")
            last = ctx.texture(self.size, 4)
            light = ctx.texture(self.size, 4, dtype="f4")
            self._glow = (prog, ctx.vertex_array(prog, []), ctx.framebuffer([last]), light, ctx.framebuffer([light]))
        prog, vao, out, light, light_fbo = self._glow

        def one(only, bodies):
            self.rest.use()
            n.draw(sset, self.big, dict(s, bodies=s["bodies"] if bodies else [], holes=[], only=only, by_turns=self.turns))
            return n.target[0]
        self._smaller(one(1, True), soft=4)
        ctx.copy_framebuffer(light_fbo, self._small[3])                   # kept while the set is drawn
        light.build_mipmaps()
        light.filter = (ctx.LINEAR_MIPMAP_LINEAR, ctx.LINEAR)
        set_ = self._smaller(one(0, False))
        out.use()
        ctx.viewport = (0, 0, *self.size)
        ctx.disable(ctx.BLEND | ctx.DEPTH_TEST)
        set_.use(0)
        light.use(1)
        beat = self.casts.beat
        prog["set_"].value, prog["hands"].value, prog["palms"].value, prog["swell"].value = 0, 1, tuple(s["palms"]), casting.swell(beat)
        prog["wave"].value = casting.waves(beat, 60.0 / self.s.bpm)
        vao.render(vertices=3)
        return np.frombuffer(out.read(components=4), np.uint8).reshape(self.size[1], self.size[0], 4)[::-1]

    def _neon_picture(self, N, n, sset, st, v, space):
        s = self._neon(N, st, v, space)                                 # once a picture: asking moves the hands on

        if self.s.kind == "hands" and s["bodies"]:
            from .casting import cast
            gather, thrown = cast(self.casts.beat)
            s["cast"] = (max(0.8 * gather, thrown), 1.0)                     # light gathers in the palms and is thrown
            s["holes"] = [(np.array([*c[:3], 0.55 * float(c[3])]), u, w, at) for c, u, w, at in s["holes"]]      # what they come out of stays behind them
        near = None
        if self.s.kind == "mudra":                                         # the gesture alone: no opening in the wall, both arms begin in the dark
            s["holes"] = []
            near = (s["palms"], self.v["room_hand_big"] / 0.62 * (0.78 if self.s.gesture == "dhyana" else 1.0)) if s["bodies"] else None      # Dhyana's arms end sooner

        sparks = None
        if self.s.kind == "mudra":                                         # and it is lit from its own point
            from . import casting
            points, much = casting.embers(self.s.gesture, s["bodies"]), casting.breath(self.now) * self.seen
            if points:
                W, H = self.big
                cm, wide = points[0][1:]
                s.update(ember=[(*map(float, p), much) for p, _, _ in points] + [(*map(float, casting.leaf(s["bodies"])), -1.0) if self.s.gesture == "anjali" else (0.0,) * 4] * (2 - len(points)), ember_cm=cm)
                at = [space.pixel(p) for p, _, _ in points]
                one_cm = abs(space.pixel(points[0][0] + space.right * cm)[0] - at[0][0]) * W
                sparks = [(x * W, (1.0 - y) * H, much) for x, y in at], (one_cm, wide if self.s.gesture != "anjali" else -3.0)

        if self.s.glow and self.s.layer == "whole":
            return self._glowing(N, n, sset, s)

        def one(strength, only=0):
            self.rest.use()
            n.draw(sset, self.big, dict(s, tone=(*s["tone"][:2], s["tone"][2] * strength, s["tone"][3]), only=only, by_turns=self.turns))
            return n.target[0]
        if self.s.layer == "hands":
            return self._smaller(one(HANDS_LIGHT if self.s.kind == "mudra" else 1.0, 1), True, low=self.low, seen=self.seen, soft=self.edge, palms=near, aside=ASIDE.get(self.s.gesture, 0.0), sparks=sparks)
        if self.s.kind == "mudra":
            hands, s["bodies"], s["holes"] = (s["bodies"], s["holes"]), [], []      # the set by itself: the gesture may still be below its place
            p = self._smaller(one(SET_LIGHT))
            s["bodies"], s["holes"] = hands
            return self._smaller(one(HANDS_LIGHT, 1), False, p, under=True, low=self.low, seen=self.seen, soft=self.edge, palms=near, aside=ASIDE.get(self.s.gesture, 0.0), sparks=sparks)
        if self.s.layer == "accent":
            p = self._smaller(one(0.62))
            return self._smaller(one(1.7), False, p)
        return self._smaller(one(dict(whole=1.0, base=0.62)[self.s.layer]), False)
