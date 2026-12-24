"""Hands as figures of a scene: one, or a pair that takes turns. They come out of the wall beside the middle and reach at the audience; what they do with a thing is stage.mapping.handplay
(the fingertip lands on it exactly, whichever way the fingers are bent), how they are built and move is stage.mapping.hands. The scene says what, where and when.
(Hands that play by themselves, and a person's own hands seen by a camera, are the Room's: comp/room_play, Live hands.)"""
import math
from types import SimpleNamespace

import numpy as np

from ...mapping import hands as H, handplay as P, mudras as M, neon as N
from ...mapping.hiding import GLSL
from .. import acts
from ..at import colour
from . import Figure, add

DO = dict(knock="knock", stroke="stroke", drum="drum", press="press", pinch="pinch", draw="draw", hold="hold", throw="throw")
SPREAD = np.r_[0.05, 0.1, 0.05, np.tile([0.04, 0.06, 0.04], 4), 0.95, 1.15, 0.0, 1.0, 0.25, 0.0, 0.2, 0.0, 0.0, 0.0]      # open, the palm at the audience


_KEYS = [(0, np.array([0.0, 1.0, 0.0, 1.0])), (0, np.array([0.0, 7.0, 0.0, 1.0]))] + [(H._TB[j], H._TP[j]) for j in range(5)]      # wrist, palm, fingertips


KEEP = 9.0                          # seconds a cue is kept while the hands still do something else
REST = 40.0                         # seconds without a cue after which the hands come out by themselves again
SLOW = 1 / 35                       # seconds from frame to frame


class _Touches:
    """Takes what stage.mapping.handplay reports and hands it on to the scene."""

    def __init__(self):
        self.new, self.ball = [], None

    def touched(self, touch, answer="own", held=False):
        self.new.append(touch)
        return len(self.new)

    def move(self, key, x, y):
        pass

    def release(self, key):
        pass


class _Play(P.Player):
    """handplay's own player, but the scene decides when and what."""

    def _schedule(self, t, space, hands):
        pass

    def _feel(self, dt, hands, t):
        pass

    def _clock(self, dt, sig):
        self.beat, self.spb = sig["at"], sig["spb"]


class Troupe:
    own_touches = True

    def __init__(self, seed, pair):
        self.pair, self.hands, self.seen = pair, H.Hands(), None
        self.room = SimpleNamespace(values={k: d for k, _, _, d, *_ in H.CONTROLS + P.CONTROLS}, sweeps=SimpleNamespace(hands=self.hands), things=SimpleNamespace(now=None), touches=_Touches(), lean="",
                                    space=lambda size: self.space)
        self.room.values.update(room_on=1.0, room_kind=6.0, room_play=1.0, room_hands=2.0 if pair else 1.0)
        self.play, self.space, self.bodies, self.holes, self.hue, self.look = _Play(self.room, seed), None, [], [], [0.5, 0.5], "neon"
        self.spb, self.was, self.greet, self.doing, self.away = 0.5, None, 0.0, None, [0.0, 0.0]
        self.new = self.shown = None                                  # (bodies, holes): the newest, and what is seen
        self.half, self.later, self.since, self.draft = False, [], 0.0, None
        self.todo, self.cue, self.idle, self.cannot = None, None, REST, {}      # the cue that waits, the one that is done now, seconds since the last; rule: why no arm can do it
        self.waited, self.casts, self.map = 0.0, False, None
        self.play.threaded = False                                     # a scene is the same every time, also when it is made faster than time
        self.hands.live, self.mudras = self._live, M.Player()
        self.hands.show = self.mudras.tell

    def _live(self, n):
        """Greeting: an open palm that sways. Or giving way: a hand that would lie over the other one draws back into the wall and comes again."""
        if self.away[n] > 0.01:
            g = self.hands.each[n].x[:25].copy()
            g[18] = 0.0
            return g, self.away[n], (0.0, 0.0, 0.0, 0.0)
        if self.greet <= 0.01:
            return None
        g = SPREAD.copy()
        g[17] = 0.38 * math.sin(6.5 * self.hands.t)
        return g, self.greet, (0.0, 0.0, 0.0, 0.0)

    def _apart(self, dt, space, W):
        """Two hands never lie over each other, but in what they do together (a throw, a mudra, a greeting)."""
        plans, near = self.play.plans, 1.0
        if len(self.bodies) == 2 and len(plans) == 1 and min(o.x[18] for o in self.hands.each) > 0.6:      # both are out
            a, b = (H.pixels(space, np.array([(m @ (B[j] @ p))[:3] for j, p in _KEYS])) for B, m in self.bodies)
            near = float(np.abs(a[:, None] - b[None]).max(-1).min())
        for n in (0, 1):
            give = False
            if n in self.play.clear:                                   # it waits in the wall anyway; giving way by halves would let it peep out
                self.away[n] = 0.0
                continue
            if self.pair and len(plans) == 1 and n not in plans:
                p = plans[1 - n]
                xs = [p.target.x] + [q[0] for q in p.target.path]
                home = self.play._home(n, self.room.things.now)[0]
                give = near < 0.13 or min(abs(x - home) for x in xs) < 0.24 * W or self.away[n] > 0.5
            self.away[n] = min(max(self.away[n] + (dt / 0.35 if give else -dt / 0.6), 0.0), 1.0)

    def step(self, drawn, room, dt, sig, space, beat):
        """Gives the touches of this frame."""
        if space is None:
            return ()
        if self.was is not None and dt > 0 and 0 < beat - self.was < 1:
            self.spb += (min(max(dt / (beat - self.was), 0.25), 1.5) - self.spb) * 0.2
        self.was, self.space = beat, space
        self.since += dt
        if dt >= SLOW or not self.shown:                              # few frames a second: all at once
            touched = [*self.later, *self._think(drawn, room, self.since, sig, space, beat, 1)]
            self.new = self.shown = self._shape(space)
            self.half, self.later, self.since = False, [], 0.0
        elif not self.half:                                            # one frame thinks and shows the last shape whole, the next one works out the new shape and shows the middle on the way to it
            touched, self.shown = self.later, self.new
            self.later = self._think(drawn, room, self.since, sig, space, beat + 2 * dt / self.spb, 2)
            self.half, self.since = True, 0.0
        else:
            old, self.new = self.new, self._shape(space)
            touched, self.shown, self.half = (), self._between(old, self.new), False
        self.bodies, self.holes = self.shown
        return touched

    def _shape(self, space):
        """(bodies, where their arms come out of the wall)."""
        bodies = self.hands.bodies(space)
        return bodies, [next(iter(H.openings([b], space)), None) for b in bodies]      # here the arms go far from one thing to the next: the sleeve always lies along its arm

    @staticmethod
    def _between(a, b):
        if len(a[0]) != len(b[0]) or any((p is None) != (q is None) or p is not None and p[3] != q[3] for p, q in zip(a[1], b[1])):
            return b
        half = lambda p, q: 0.5 * (p + q)
        return [(half(p[0], q[0]), half(p[1], q[1])) for p, q in zip(a[0], b[0])], [None if p is None else (half(p[0], q[0]), half(p[1], q[1]), half(p[2], q[2]), q[3]) for p, q in zip(a[1], b[1])]

    def _think(self, drawn, room, dt, sig, space, beat, pace):
        """What the hands do in the next `dt` seconds (`pace` frames); gives what they touch."""
        h, play, d = self.hands, self.play, drawn[0]
        h._pace = pace
        self.room.things.now, touches = room.things, self.room.touches
        self.room.values["room_hand_big"] = 0.56 * d.big / (BIG * max(d.at.size, 1e-3))
        self.hue, self.look = [d.hue, (d.hue + 0.42) % 1.0], d.look
        get = lambda k: min(max(float(sig.get(k) or 0.0), 0.0), 1.0)
        extra = []
        if d.doing is not None and (d.doing.rule, d.doing.start) != self.seen:
            self.seen = d.doing.rule, d.doing.start
            self.doing = d.doing
            if d.doing.act in DO:
                self._cue(d.doing)
            self.casts = d.doing.act == "cast"
        if self.casts and (d.doing is None or d.doing.act != "cast"):
            self.casts = False
        if self.casts and all(o.x[18] > 0.85 for o in (h.each if self.pair else h.each[1:])):      # out of the wall first
            self.casts, self.cue = False, d.doing
            h.cast()
            w = [x for x in room.walls] or list(room.all)
            for o, b, m, _ in (self.hands._tips or ((), None))[0]:
                x, y = H.palms([(b, m)], space)[0]
                on = room.top(x * room.output[0], y * room.output[1]) or (w[0] if w else None)
                if on is not None:
                    extra.append(SimpleNamespace(thing=on.id, x=x, y=y, how="cast", much=1.0))
        self._act(dt, room, space, beat, d)
        held = d.doing.act[6:] if d.doing is not None and d.doing.act.startswith("mudra_") else None
        if (held,) != self.mudras.names and (held or self.mudras.names):    # calmly in, whole, calmly out
            self.mudras.play([held] if held else [])
        self.mudras.frame(dt)
        waving = d.doing is not None and d.doing.act == "wave"
        self.greet += ((1.0 if waving else 0.0) - self.greet) * (1 - math.exp(-dt / 0.25))
        self._apart(dt, space, room.output[0])
        play.frame(dt, dict(at=beat, spb=self.spb))
        h.frame(dict(self.room.values), dt, get("level"), max(get("low"), 0.8 * get("kick")))
        got, touches.new = touches.new + extra, []
        return got

    def _cue(self, doing):
        """An act takes an arm longer than most rules last: it waits here until the hands are back. One waits at most, the newest; but not the same thing again before another."""
        now = self.cue.rule if self.cue is not None and self.play.plans else None
        if self.todo is None or doing.rule != now or self.todo.rule == now:
            self.todo, self.waited, self.map = doing, 0.0, self.room.things.now
        self.idle = 0.0

    def _act(self, dt, room, space, beat, d):
        """The hands wait in the wall between the things they touch: for each the arm comes out where it can reach it as an arm does."""
        h, play = self.hands, self.play
        self.idle, self.waited = self.idle + dt, self.waited + dt
        if self.todo is not None and (self.waited > KEEP and not play.plans or self.map is not room.things):      # too old, or the numbers of things mean others now
            self.todo = None
        self.map = room.things
        free = d.doing is not None and (d.doing.act in ("wave", "cast") or d.doing.act.startswith("mudra_"))
        if free:                                                       # what touches just now goes back first
            for p in play.plans.values():
                play._break_off(p)
        play.clear = {0, 1} if (self.todo is not None or self.idle < REST) and not free else set()
        if self.todo is None or free:
            return
        t = self.todo
        thing = room.things.all[t.n - 1] if t.n and t.n <= len(room.things.all) else None
        if self.draft is None or self.draft[0] is not t or self.draft[1] is not room.things:      # how an arm can do that is worked out meanwhile
            side = thing.centre[0] / room.output[0] - 0.5 if thing is not None and thing.hides else 0.0
            hand = 1 if not self.pair or side > 0.06 else 0 if side < -0.06 else play.turn      # the one that is on that side
            self.draft = t, room.things, play._think_of(play._first_of, DO[t.act], thing, room.things, (hand, 1 - hand) if self.pair else (hand,), space, h) if self.pair or t.act != "throw" else None
        got = self.draft[2]
        if play.plans or self.greet > 0.01 or any(o.told is not None or o.x[18] > 0.03 for o in h.each) or got is not None and play.threaded and not got.done():
            return
        self.todo, self.cue, self.away = None, t, [0.0, 0.0]
        ready = got.result() if got is not None and got.exception() is None else None
        if ready is None:                                              # what no arm could do is left out, and the tab says so
            self.cannot[t.rule] = f"No arm could reach {(thing.name or thing.kind) if thing is not None else 'that'} from the wall like this"
            return
        self.cannot.pop(t.rule, None)
        play.next = None
        play._begin(DO[t.act], thing, math.ceil(beat + P.COME / self.spb - 1e-6), ready[0], room.things, space, h, ready[1])
        if not self.pair:
            play.turn = 1

    @property
    def ball(self):
        """(x, y, radius, how bright), 0..1 of the picture, of the light they throw to and fro; None."""
        return self.room.touches.ball

    def far(self):
        return self.space


_VS = """#version 330
in vec3 pos; in vec3 nrm; in vec2 of; in vec4 bone; in vec4 much; in vec2 skin; uniform mat4 bones[17]; uniform mat4 place, window; uniform vec4 near_; uniform mat3 look; out vec3 n; out vec2 o_; out vec2 skin_; out vec3 at; out float d;
void main(){ mat4 m = mat4(0.0); for (int i = 0; i < 4; i++) m += bones[int(bone[i] + 0.5)] * much[i]; vec4 p = place * m * vec4(pos, 1.0); p.w = 1.0; n = look * (mat3(place) * mat3(m) * nrm); o_ = of; skin_ = skin; at = p.xyz; d = dot(near_, p);
  vec4 q = window * p; q.z = (2.0 * d - 1.0) * q.w; gl_Position = q; }"""
_LINE = """
uniform float w; vec2 sum = vec2(0.0);          // a line's width in px; light of the lines here: their core, the glow round them
void put(float d, float wide, float a){ sum = max(sum, vec2(clamp(0.5 * wide + 0.5 - d, 0.0, 1.0) * a, a * exp(-max(d - 0.5 * wide, 0.0) / (1.1 * wide + 1.0)))); }
"""
# The hands' own skin of arcs, as stage.mapping.neon draws it (stage.mapping.hands.arcs lays the lines out): lit from above, black below; near the wall the arm is dark, where its sleeve goes on
_FS = """#version 330
in vec3 n; in vec2 o_; in vec2 skin_; in vec3 at; in float d; uniform vec3 hue, other; uniform vec4 root; uniform vec3 up; uniform float light, held, cuts[70]; uniform int style; out vec4 f;
""" + N._WALL + GLSL + _LINE + """
void main(){ if (d > 1.0 || d < 0.02) discard; only(); vec2 v = veil_at(); if (v.y > 254.5 && v.x < 1.0) discard;
  vec3 m = normalize(n); float z = clamp(abs(m.z), 0.0, 1.0), rim = smoothstep(0.42, 0.10, z), risen = root.w > 0.0 ? smoothstep(0.0, 0.9, dot(up, at - root.xyz) / root.w) : 1.0; vec3 c;
  float t = skin_.x; int r = int(floor(t / 32.0)) * 10; float x = t - 3.2 * float(r) - 16.0, per = cuts[r + 1] - cuts[r], g = max(length(vec2(dFdx(t), dFdy(t))), 1e-6); t = (x - cuts[r]) / per;
  for (int i = 0; i < 9; i++) if (x >= cuts[r + i]) { per = cuts[r + i + 1] - cuts[r + i]; t = float(i) + (x - cuts[r + i]) / per; }
  if (style == 1) c = hue * (0.22 + 0.5 * z + 0.5 * rim) + vec3(0.25) * pow(z, 8.0);
  else { float after = fract(t), px = per / g, much = clamp(skin_.y, 0.0, 1.0), top = max(smoothstep(0.02, 0.80, dot(m, vec3(0.0, 0.62, 0.78))), 0.62 * held) * much;
    float a = smoothstep(1.7 * w, 4.0 * w, px) * smoothstep(0.0, 0.25, much), many = smoothstep(6.0 * w, 11.0 * w, px), wd = w * (0.40 + 0.45 * top);
    put(min(after, 1.0 - after) * px, wd * 1.15, a * (0.10 + 1.05 * top)); put(abs(after - 0.15) * px, wd * 0.75, many * top * 0.85); put(abs(after - 0.31) * px, wd * 0.55, smoothstep(11.0 * w, 20.0 * w, px) * top * 0.55);
    sum.y = max(sum.y * (0.35 + 0.65 * top), 0.34 * exp(-after * px / (5.0 * w)) * top * top + 0.05 * top * top * top); sum += vec2(0.20, 0.55) * rim * (0.35 + 0.65 * top) * (0.5 + 0.5 * held);
    c = mix(mix(hue, other, 0.15 + 0.35 * held), vec3(1.0), 0.30 * clamp(sum.x, 0.0, 1.0)) * (1.9 * sum.x + 0.65 * sum.y); }
  f = vec4(min(c * risen * (0.6 + 0.4 * light), vec3(1.0)), 1.0); }"""
# Where an arm comes out of the wall: a leaf of strands that narrows into the arm, dark within (quieter than in stage.mapping.neon, where a pattern lies on the wall: here the wall is dark)
_LEAF_VS = """#version 330
uniform vec3 mid, along, across; uniform mat4 window; uniform vec4 near_; out vec2 q;
void main(){ q = mix(vec2(-2.7, -1.5), vec2(1.5, 1.5), vec2(gl_VertexID & 1, gl_VertexID >> 1)); vec4 p = window * vec4(mid + along * q.x + across * q.y, 1.0); p.z = 0.9995 * p.w; gl_Position = p; }"""
_LEAF_FS = """#version 330
in vec2 q; uniform float open_, light; uniform vec3 hue; out vec4 f;
""" + N._WALL + GLSL + _LINE + """
void main(){ only(); vec2 v = veil_at(); if (v.y > 254.5 && v.x < 1.0) discard;
  float s = -q.x / 2.5, k = clamp(s, 0.0, 1.0), wide = (1.0 + 0.25 * sin(3.14159 * k)) * sqrt(max(1.0 - k * k, 0.0)), b = q.y / max(wide, 0.05), t = b * 4.0, n = floor(t + 0.5), l = length(q);
  float gt = max(length(vec2(dFdx(t), dFdy(t))), 1e-5), in_ = q.x < 0.0 ? smoothstep(1.02, 0.98, abs(b)) * step(s, 1.0) : smoothstep(1.15, 0.75, l), a = 0.75 * pow(1.0 - k, 1.6);
  if (q.x < 0.0 && s < 1.0 && abs(b) < 1.4) { if (abs(n) < 3.5) put(abs(t - n) / gt, w * 0.9, a * 0.85 * smoothstep(1.6 * w, 3.2 * w, 1.0 / gt)); }
  vec3 c = mix(hue, vec3(1.0), 0.35) * sum.x + hue * sum.y * 0.35; float cover = max(in_, clamp(max(c.r, max(c.g, c.b)), 0.0, 1.0));
  if (cover * open_ < 0.004) discard; f = vec4(min(c * (0.6 + 0.4 * light), vec3(1.0)) * open_, cover * open_); }"""


class Painter:
    def __init__(self, ctx, veil):
        import moderngl
        self.ctx, self.mgl, self.veil = ctx, moderngl, veil
        self.prog = ctx.program(vertex_shader=_VS, fragment_shader=_FS)
        self.leaf = ctx.program(vertex_shader=_LEAF_VS, fragment_shader=_LEAF_FS)
        points, tri = H.skin()
        on, cuts = H.arcs()
        self.prog["cuts"].write(cuts.tobytes())
        self.vbo, self.ibo = ctx.buffer(np.concatenate([points, on], 1).tobytes()), ctx.buffer(tri.tobytes())
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "3f 3f 2f 4f 4f 2f" if "of" in self.prog else "3f 3f 8x 4f 4f 2f", *(k for k in ("pos", "nrm", "of", "bone", "much", "skin") if k in self.prog))], index_buffer=self.ibo)
        self.quad = ctx.vertex_array(self.leaf, [])
        self.room = None

    def _walls(self, space, size):
        """[(number, matrix, how near)] of the walls the projector lights, and what the shader needs of them."""
        if self.room is None or self.room[0] is not space or self.room[1] != size:
            g, k = space.g, size[0] / space.g.size[0]
            planes = np.zeros((N.WALLS, 4), "f4")
            for i, (n, p, _, _) in enumerate(g.walls):
                planes[i] = (*n, float(np.dot(n, p)))
            self.room = (space, size, [(i, space.matrix(i), space.nearness(i)) for i in range(len(g.walls))], planes, (g.centre[0] * k, g.centre[1] * k, g.focal * k, float(size[1])))
        return self.room[2:]

    def draw(self, troupe, drawn, space, output, size):
        from ..draw import put                                       # (draw.py reads the figures)
        if not troupe.bodies or not drawn or not all(self.veil.use(p, output=output, size=size) for p in (self.prog, self.leaf)):
            return
        gl, (walls, planes, eye) = self.mgl, self._walls(space, size)
        held = max((o.told[2] for o in troupe.hands.each if o.told is not None), default=0.0)
        line = max(2.6 * size[1] / 1080, 1.2)
        for p in (self.prog, self.leaf):
            put(p, wn=planes, walls=len(walls), eyeL=eye, w=line, light=1.0)
        put(self.prog, look=np.stack([space.right, space.over, -space.ahead]).T, style=int(troupe.look == "solid"), held=held)
        hues = troupe.hue if len(troupe.bodies) > 1 else troupe.hue[:1]
        ctx, holes = self.ctx, [h if h is not None and h[0][3] > 0.004 else None for h in troupe.holes]
        try:
            if troupe.look != "solid":
                ctx.enable(gl.BLEND)
                ctx.blend_func = gl.ONE, gl.ONE_MINUS_SRC_ALPHA
                for hole, h in zip(holes, hues):
                    if hole is not None:
                        c, u, v, i = hole
                        put(self.leaf, mid=c[:3], along=u, across=v, open_=float(c[3]), hue=colour(h), mine=i, window=next(w for k, w, _ in walls if k == i).T)
                        self.quad.render(gl.TRIANGLE_STRIP, vertices=4)
                ctx.disable(gl.BLEND)
            ctx.enable(gl.DEPTH_TEST)
            for (bones, m), h, hole in zip(troupe.bodies, hues, holes):
                root = (*hole[0][:3], float(np.linalg.norm(hole[2]))) if hole is not None and troupe.look != "solid" else (0.0,) * 4
                put(self.prog, bones=bones.transpose(0, 2, 1), place=m.T, hue=colour(h), other=colour(h + 0.30), root=root, up=tuple(space.normals[hole[3]]) if hole is not None else (0.0, 0.0, 1.0))
                for i, window, near in walls:
                    put(self.prog, mine=i, near_=tuple(near), window=window.T)
                    self.vao.render(gl.TRIANGLES)
        finally:
            ctx.disable(gl.DEPTH_TEST)
            ctx.disable(gl.BLEND)

    def release(self):
        for o in (self.vao, self.quad, self.vbo, self.ibo, self.prog, self.leaf):
            o.release()


BIG = 0.30
CAN = ("knock", "stroke", "press", "drum", "pinch", "draw", "hold", "wave", "cast")
add(Figure("hands", "Two hands", "a pair of hands that come out of the wall and take turns; their fingertips land exactly on things", ("neon", "solid"), 0.5, BIG, None, cost=3.0, troupe=lambda seed: Troupe(seed, True), painter=Painter, can=CAN + ("throw",) + tuple(f"mudra_{k}" for k in M.MUDRAS), many=True))
add(Figure("hand", "Hand", "one hand that comes out of the wall and reaches at the audience", ("neon", "solid"), 0.88, BIG, None, cost=2.0, troupe=lambda seed: Troupe(seed, False), painter=Painter, can=CAN))

_still = lambda u, a, s, big: a                                        # where the hand goes is handplay's matter
_BOTH, _TOLD = ("hands", "hand"), 9.0                                  # the touches are reported by the hands themselves, when the finger is there
for _name, _label, _words, _likes, _beats, _how in (
        ("stroke", "Stroke", "strokes", ("leaf", "plant"), 8, "pluck"), ("press", "Press a palm on", "presses a palm on", ("wall", "cloth"), 8, "press"), ("drum", "Drum on", "drums on", ("ledge", "pot"), 8, "drum"),
        ("pinch", "Pull a line out of", "pulls a line out of", ("wall", "cloth"), 8, "pinch"), ("draw", "Draw light on", "draws light on", ("wall", "ceiling", "cloth"), 8, "draw"), ("hold", "Hold", "holds", ("pot", "thing"), 12, "hold"),
        ("throw", "Throw a ball of light past", "throws a ball of light past", ("leaf", "plant", "pot", "wall"), 12, "knock")):
    acts.act(_name, _label, _words, _likes, _beats, ((_TOLD, _how, 1.0),), _BOTH)(_still)
for _k, _m in M.MUDRAS.items():                                        # gestures of living religions: held long and whole, never as a quick effect (docs/MUDRAS.md)
    acts.act(f"mudra_{_k}", f"Hold the mudra {_m.label}", f"holds the mudra {_m.label}", beats=16, only=("hands",), target=False, group="Mudras")(_still)
acts.act("cast", "Cast light", "casts light", beats=4, touches=((_TOLD, "cast", 1.0),), only=_BOTH, target=False)(_still)
