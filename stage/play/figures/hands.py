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
        self.play, self.space, self.bodies, self.hue, self.look = _Play(self.room, seed), None, [], [0.5, 0.5], "neon"
        self.spb, self.was, self.greet, self.doing, self.away = 0.5, None, 0.0, None, [0.0, 0.0]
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
        h, play, d = self.hands, self.play, drawn[0]
        if self.was is not None and dt > 0 and 0 < beat - self.was < 1:
            self.spb += (min(max(dt / (beat - self.was), 0.25), 1.5) - self.spb) * 0.2
        self.was, self.space = beat, space
        self.room.things.now, touches = room.things, self.room.touches
        self.room.values["room_hand_big"] = 0.56 * d.big / (BIG * max(d.at.size, 1e-3))
        self.hue, self.look = [d.hue, (d.hue + 0.42) % 1.0], d.look
        get = lambda k: min(max(float(sig.get(k) or 0.0), 0.0), 1.0)
        extra = []
        busy = d.doing is not None and d.doing.act in DO and any(o.told is not None for o in h.each)      # a mudra first ends calmly, then the hands do the next thing
        if d.doing is not None and not busy and (d.doing.rule, d.doing.start) != self.seen:
            self.seen = d.doing.rule, d.doing.start
            self.doing = d.doing
            if d.doing.act in DO:
                thing = room.things.all[d.doing.n - 1] if d.doing.n else None
                side = thing.centre[0] / room.output[0] - 0.5 if thing is not None and thing.hides else 0.0
                hand = 1 if not self.pair or side > 0.06 else 0 if side < -0.06 else play.turn      # the one that is on that side
                if self.pair and len(play.plans) == 1 and d.doing.act != "throw":
                    hand = next(iter(play.plans))                      # it is out still: it goes on from there, and the other one need not cross it
                for k in [hand] if not self.pair or d.doing.act != "throw" else (0, 1):
                    play.plans.pop(k, None)                            # it is told something else now
                if d.doing.act != "throw" or self.pair:
                    play.next = None
                    play._begin(DO[d.doing.act], thing, beat + P.COME / self.spb, hand, room.things, space, h)
                    if not self.pair:
                        play.turn = 1
            elif d.doing.act == "cast":
                h.cast()
                w = [x for x in room.walls] or list(room.all)
                for o, b, m, _ in (self.hands._tips or ((), None))[0]:
                    x, y = H.palms([(b, m)], space)[0]
                    on = room.top(x * room.output[0], y * room.output[1]) or (w[0] if w else None)
                    if on is not None:
                        extra.append(SimpleNamespace(thing=on.id, x=x, y=y, how="cast", much=1.0))
        held = d.doing.act[6:] if d.doing is not None and d.doing.act.startswith("mudra_") else None
        if (held,) != self.mudras.names and (held or self.mudras.names):    # calmly in, whole, calmly out
            self.mudras.play([held] if held else [])
        self.mudras.frame(dt)
        waving = d.doing is not None and d.doing.act == "wave"
        self.greet += ((1.0 if waving else 0.0) - self.greet) * (1 - math.exp(-dt / 0.25))
        self._apart(dt, space, room.output[0])
        play.frame(dt, dict(at=beat, spb=self.spb))
        h.frame(dict(self.room.values), dt, get("level"), max(get("low"), 0.8 * get("kick")))
        self.bodies = h.bodies(space)
        new, touches.new = touches.new + extra, []
        return new

    def far(self):
        return self.space


_VS = """#version 330
in vec3 pos; in vec3 nrm; in vec2 of; in vec4 bone; in vec4 much; uniform mat4 bones[17]; uniform mat4 place, window; uniform vec4 near_; uniform mat3 look; out vec3 n; out vec2 o_; out float d;
void main(){ mat4 m = mat4(0.0); for (int i = 0; i < 4; i++) m += bones[int(bone[i] + 0.5)] * much[i]; vec4 p = place * m * vec4(pos, 1.0); p.w = 1.0; n = look * (mat3(place) * mat3(m) * nrm); o_ = of; d = dot(near_, p);
  vec4 q = window * p; q.z = (2.0 * d - 1.0) * q.w; gl_Position = q; }"""
_FS = """#version 330
in vec3 n; in vec2 o_; in float d; uniform vec3 hue, other; uniform float light, rings, clock; uniform int style; out vec4 f;
""" + N._WALL + GLSL + """
void main(){ if (d > 1.0 || d < 0.02) discard; only(); vec2 v = veil_at(); if (v.y > 254.5 && v.x < 1.0) discard;
  vec3 m = normalize(n); float z = clamp(abs(m.z), 0.0, 1.0), t = o_.x * rings - clock, g = max(fwidth(t), 1e-5), l = 1.0 - smoothstep(0.8, 1.9, (0.5 - abs(fract(t) - 0.5)) / g), fade = smoothstep(0.55, 0.25, g);
  float rim = smoothstep(0.42, 0.10, z); vec3 c = style == 1 ? hue * (0.22 + 0.5 * z + 0.5 * rim) + vec3(0.25) * pow(z, 8.0) : mix(hue, other, 0.5 + 0.5 * sin(o_.x * 0.16)) * (rim * 1.15 + 0.62 * l * fade) + vec3(0.30) * rim * l;
  f = vec4(min(c * (0.6 + 0.4 * light), vec3(1.0)), 1.0); }"""


class Painter:
    def __init__(self, ctx, veil):
        import moderngl
        self.ctx, self.mgl, self.veil = ctx, moderngl, veil
        self.prog = ctx.program(vertex_shader=_VS, fragment_shader=_FS)
        points, tri = H.skin()
        self.vbo, self.ibo = ctx.buffer(points.tobytes()), ctx.buffer(tri.tobytes())
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "3f 3f 2f 4f 4f", "pos", "nrm", "of", "bone", "much")], index_buffer=self.ibo)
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
        if not troupe.bodies or not drawn or not self.veil.use(self.prog, output=output, size=size):
            return
        p, gl = self.prog, self.mgl
        walls, planes, eye = self._walls(space, size)
        p["wn"].write(planes.tobytes())
        p["walls"].value, p["eyeL"].value = len(walls), eye
        p["look"].write(np.stack([space.right, space.over, -space.ahead]).T.astype("f4").tobytes())
        p["rings"].value, p["clock"].value, p["light"].value, p["style"].value = 1.1, (0.6 * troupe.hands.t) % 1000.0, 1.0, int(troupe.look == "solid")
        self.ctx.enable(gl.DEPTH_TEST)
        try:
            for (bones, m), h in zip(troupe.bodies, troupe.hue if len(troupe.bodies) > 1 else troupe.hue[:1]):
                p["bones"].write(bones.transpose(0, 2, 1).astype("f4").tobytes())
                p["place"].write(m.T.astype("f4").tobytes())
                p["hue"].value, p["other"].value = colour(h), colour(h + 0.12)
                for i, window, near in walls:
                    p["mine"].value, p["near_"].value = i, tuple(near)
                    p["window"].write(window.T.astype("f4").tobytes())
                    self.vao.render(gl.TRIANGLES)
        finally:
            self.ctx.disable(gl.DEPTH_TEST)

    def release(self):
        for o in (self.vao, self.vbo, self.ibo, self.prog):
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
