"""What the light on a real thing does when something touches it. Who touched does not matter: a drawn hand, a person's own hand seen by a camera, a small creature that lands.

    Touch      where, how, how hard, by whom. Places are 0..1 of the output's picture, y down.
    Answers    touched(touch, answer) starts an answer; move() while the touch lasts, release() ends it; frame(dt) once a frame. Nothing of it jumps, and everything dies away.

    how        knock, drum, land, pluck, brush, press, pinch, draw, hold
    answer     own      what suits the thing and the touch (`own` below)
               ripple   rings run out from the spot through the lines; blocks sink in round it and spring back in a wave
               tremble  the lines of a leaf tremble like a string, and light runs along it to both sides
               glow     the thing fills with light from within
               sparks   a few sparks jump up from it
               print    a breath of light where the hand lay: its own edge, as it was drawn when it touched (`shape`), and the pads of its fingers
               pull     the lines are drawn along to where the finger is and snap back when it lets go
               trail    a line of light where the finger went
               none     nothing
               (spot)   only the small light under the finger: a large surface between two of its answers

A LARGE surface (a wall, a cloth: more than LARGE of the picture, or nothing in particular) answers calmly, always and whatever the flash limiter does, for what it does the whole picture does: its rings run so slowly that a spot sees CRESTS of them a second, they begin within a quarter of a
second, they are the weaker the larger it is and the more extra light it has, and there is one such answer at a time, REST seconds apart. What touches it in between lights up under the finger only (`spot`). Drumming on a wall sent four trains of rings a second through all its lines: 10 swings a second where more than 6 is too much.

The drawing: SWAY_GLSL is put into stage.mapping.neon's shader (where the pattern is looked up, and how much light is added), BLOCKS_GLSL into the block wall's. `uniforms` and `solid` give
what they need. While nothing is touched, `count` is 0 and both cost one comparison."""
import math
from typing import NamedTuple

import numpy as np

from . import stories as _stories

MOST, TRAIL = 8, 12
HOW = ("knock", "drum", "land", "pluck", "brush", "press", "pinch", "draw", "hold")
ANSWERS = ("own", "ripple", "tremble", "glow", "sparks", "print", "pull", "trail", "none")
CODE = dict(spot=0, ripple=1, tremble=2, glow=3, sparks=4, print=5, pull=6, trail=7)
LASTS = dict(spot=0.9, ripple=4.0, tremble=3.8, glow=4.2, sparks=1.3, print=1.3, pull=2.0, trail=4.5)      # seconds after the touch is over
LARGE, REST, CRESTS = 0.04, 3.2, 1.1      # share of the picture; seconds between two answers of large surfaces (as long as one train of rings takes to pass); rings a second at one spot: each pushes a bright line over it and back, and that is two
_WIDE = ("ripple", "sparks", "tremble")      # answers that run through all the lines of what was touched


class Touch(NamedTuple):
    thing: int                 # the surface's id; None: nothing in particular
    x: float
    y: float
    how: str = "knock"
    much: float = 1.0          # 0..1
    who: str = ""              # "hand 0", "hand 1", or a name of yours
    age: float = 0.0
    finger: int = 1            # 0 thumb .. 4 little finger, 5 the palm
    shape: tuple = None        # for press: the drawn hand itself, (its bones, its matrix), as stage.mapping.hands gives them. Without it the thing glows


def own(how, thing):
    """What suits a touch. thing: things.Thing or None."""
    kind = thing.kind if thing is not None else "wall"
    if how in ("press", "pinch", "draw", "hold"):
        return dict(press="print", pinch="pull", draw="trail", hold="glow")[how]
    if kind in ("leaf", "plant") or how == "pluck":
        return "tremble"
    if how == "brush":
        return "tremble" if kind == "cloth" else "trail"
    return "sparks" if how == "drum" and kind in ("ledge", "pot", "thing") else "ripple"


class _One:
    def __init__(self, touch, code, thing, held):
        self.touch, self.code, self.thing, self.held = touch, code, thing, held
        self.light = 0.0                                               # as `level`, but it rises softly on a large surface: that is how bright the lines get. A block sinks at once
        self.age, self.level, self.at, self.trail = 0.0, 0.0, np.array([touch.x, touch.y]), [(touch.x, touch.y, 0.0)]
        self.to = self.at.copy()                                       # where the finger is now
        self.way, self.wide, self.long = (0.0, 0.0), 1e4, 0.0
        self.large = thing is None or thing.area > LARGE
        self.fits = min(1.0, max(0.4, (LARGE / max(thing.area, 1e-6)) ** 0.5)) if thing is not None else 0.4      # how strong an answer suits its size


class Answers:
    def __init__(self):
        self.each, self.things, self.calm, self.ball = {}, None, False, None
        self.story = None                                              # stories.Light while one is told
        self.clock = 0.0
        self.duck = 0.0                                                # 0..1: the pattern steps back a little while something answers; slowly, or it would flash
        self.lens = (1.0, 0.0, 0.0)                                    # the projector's focal length and centre, px
        self._key, self._rest = 0, 0.0                                 # seconds until a large surface may answer again
        self.last = None                                               # the newest touch, for tests and words
        self.light = {}                                                # surface: its extra light now, 1 to 4 (set by the output pass)

    def touched(self, touch, answer="own", held=False):
        """Starts an answer; its key, for `move` and `release`, or None. held: the touch goes on until `release`."""
        if answer not in ANSWERS or touch.how not in HOW:
            raise ValueError(f"no such touch or answer: {touch.how}, {answer}")
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (touch.x, touch.y, touch.much)):
            raise ValueError("a touch needs a place and a strength")
        thing = next((t for t in self.things.all if t.id == touch.thing), None) if self.things is not None and touch.thing is not None else None
        answer = own(touch.how, thing) if answer == "own" else answer
        self.last = touch
        if answer == "print" and touch.shape is None:
            answer = "glow"
        if answer == "none":
            return None
        if len(self.each) >= MOST:
            self.each.pop(min(self.each, key=lambda k: self.each[k].level * (2.0 if self.each[k].held else 1.0)))
        a = _One(touch._replace(much=min(max(touch.much, 0.0), 1.0)), answer, thing, held)
        a.fits /= max(self.light.get(touch.thing, 1.0), 1.0) ** 0.5
        if a.large and answer in _WIDE:
            if self._rest > 0.0 and not held:
                a.code = "spot"
            else:
                self._rest = REST
        if thing is not None:
            w, h = self.things.output
            a.way, a.long, a.wide = thing.axis, max(math.dist(thing.foot, thing.tip), 40.0), 1e4
            if thing.leaves:                                           # of a plant only the leaf that was touched
                leaf = min(thing.leaves, key=lambda l: _to_line((touch.x * w, touch.y * h), l.base, l.tip))
                a.long = max(math.dist(leaf.base, leaf.tip), 20.0)
                a.way, a.wide = ((leaf.tip[0] - leaf.base[0]) / a.long, (leaf.tip[1] - leaf.base[1]) / a.long), 0.8 * leaf.width
        self._key += 1
        self.each[self._key] = a
        return self._key

    def move(self, key, x, y):
        a = self.each.get(key)
        if a is None or not a.held:
            return
        a.to = np.array([x, y], float)
        if a.code != "pull":                                           # a line that is pulled keeps the place it was taken at
            a.at = a.to
        if a.code == "trail" and math.dist(a.trail[-1][:2], (x, y)) > 0.018:
            a.trail = (a.trail + [(x, y, 0.0)])[-TRAIL:]

    def release(self, key):
        a = self.each.get(key)
        if a is not None and a.held:
            a.held, a.age = False, 0.0

    def frame(self, dt, things=None, calm=False):
        """calm: the flash limiter is on."""
        if things is not None:
            self.things = things
        self.calm = calm
        self.clock += dt
        self._rest = REST if any(a.held and a.large and a.code in _WIDE for a in self.each.values()) else max(self._rest - dt, 0.0)
        up = 0.35 if calm else 0.05
        goal = max((a.level * a.touch.much for a in self.each.values()), default=0.0)
        if self.story is not None:
            goal = max(goal, 0.85 * self.story.level)                  # one shall see where the light goes
        self.duck += (goal - self.duck) * (1 - math.exp(-dt / (0.45 if goal > self.duck else 0.9)))
        for k, a in list(self.each.items()):
            a.age += dt
            soft = 0.5 if a.code == "glow" else up
            goal = 1.0 if a.held else math.exp(-1.3 * a.age * 2.6 / LASTS[a.code])
            if a.code == "ripple":
                goal = math.exp(-0.45 * a.age) * min(1.0, max(0.0, 1.5 * (LASTS["ripple"] - a.age)))
            if a.code in ("glow", "print") and not a.held:
                x = min(max(1.0 - (a.age - 0.35 * LASTS[a.code]) / (0.65 * LASTS[a.code]), 0.0), 1.0)
                goal = x * x * (3 - 2 * x)
            a.level += (goal - a.level) * (1 - math.exp(-dt / soft)) if a.held or a.level < goal else goal - a.level
            a.light = min(a.level, a.light + (a.level - a.light) * (1 - math.exp(-dt / 0.25))) if a.large and a.code in _WIDE else a.level
            a.trail = [(x, y, t + dt) for x, y, t in a.trail]
            if not a.held and a.age > LASTS[a.code] * 1.15:
                del self.each[k]

    @property
    def count(self):
        return len(self.each)

    def _pulled(self, a):
        """How far the lines are drawn along: with the finger, then swinging back."""
        d = a.to - a.at
        if a.large and not a.held:                                     # among the many lines of a wall it glides back: swinging, it would sweep them over the same spot again and again
            return d * math.exp(-3.0 * a.age) * (1 + 3.0 * a.age)
        return d if a.held else d * math.exp(-4.0 * a.age) * math.cos(2 * math.pi * (1.6 if self.calm else 3.2) * a.age)

    def uniforms(self, output, spacing=14.0):
        """For SWAY_GLSL: places in the output's px. spacing: from line to line."""
        w, h = output
        A, B, C = (np.zeros((MOST, 4), "f4") for _ in range(3))
        trail, ends, stamp, pads = np.zeros((TRAIL, 4), "f4"), 0, None, np.full((6, 3), -1e5, "f4")
        near, i, S = np.zeros((MOST, 2), "f4"), 0, spacing                # px from where to where each one can be seen: the graphics card skips the rest
        for a in list(self.each.values())[:MOST]:
            slow = self.calm or a.large
            t, much = a.touch, a.touch.much * a.light * (0.55 if self.calm else a.fits if a.large and a.code != "spot" else 1.0)
            A[i] = a.at[0] * w, a.at[1] * h, -1.0 if a.held else a.age, much
            B[i] = CODE[a.code], a.thing.order + 1 if a.thing is not None else 0, *a.way
            if a.code == "pull":
                D = self._pulled(a) * (w, h)
                C[i] = (*(D * min(1.0, 3.0 * S / max(float(np.hypot(*D)), 1e-6)) if a.large else D), 0, 0)      # as far as three lines on a large surface
            elif a.code == "tremble":
                C[i] = a.long / (0.9 if slow else 0.45), a.wide, 1.2 if slow else 3.4, 0
            else:
                C[i] = min((0.16 if self.calm else 0.30) * w, (1.6 if self.calm and not a.large else CRESTS) * 5.6 * spacing) if slow else 0.30 * w, float(t.finger), 0, 0
            age, at = max(a.age, 0.0) if not a.held else 0.0, a.at * (w, h)
            front = age * float(C[i, 0])
            near[i] = dict(spot=(0.0, 5.0 * S), ripple=(front - 20.5 * S, front + 3.6 * S), sparks=(0.0, max(24.0 * S, front + 12.0 * S)), print=(0.0, 0.45 * w), trail=(0.0, 0.6 * w),
                           pull=(0.0, 4.0 * (3.0 * S + 0.95 * float(np.hypot(*(self._pulled(a) * (w, h)))))), tremble=(0.0, 2.2 * a.long + 12.0 * S)).get(a.code, (0.0, 4.0 * w))
            if age < 0.8:
                near[i] = min(near[i, 0], 0.0), max(near[i, 1], 5.0 * S)
            far = math.hypot(max(at[0], w - at[0]), max(at[1], h - at[1]))
            if much < 0.006 or near[i, 0] > far:                        # gone out, or past every corner
                continue
            if a.code == "print":
                stamp = a.touch.shape
                C[i], pads = self._palm(stamp, w, h), self._pads(stamp)
            if a.code == "trail":
                pts = (a.trail + [(*a.to, 0.0)])[-TRAIL:]
                for j, (x, y, old) in enumerate(pts):
                    trail[j] = x * w, y * h, math.exp(-0.45 * old), 0
                ends = len(pts)
            i += 1
        ball = (self.ball[0] * w, self.ball[1] * h, self.ball[2] * w, self.ball[3]) if self.ball else (0.0,) * 4
        return dict(touches=i, tR=near, tA=A, tB=B, tC=C, trail=trail, ends=ends, ball=ball, duck=self.duck, stamp=stamp, pads=pads, **_stories.uniforms(self.story, self.clock))

    def _pads(self, shape):
        """(6, 3): the fingertips and the ball of the hand, px, and how large they are."""
        from .hands import _TB, _TP
        b, m = shape
        X = np.concatenate([(b[_TB[:5]] @ _TP[:5, :, None])[:, :, 0], [b[0] @ np.array([-0.4, 5.4, -1.0, 1.0])]]) @ m.T
        z = np.maximum(X[:, 2:3], 1e-3)
        cm = float(np.linalg.norm(m[:3, 1])) * self.lens[0]
        return np.concatenate([X[:, :2] / z * self.lens[0] + self.lens[1:3], cm / z * np.array([[0.9], [0.9], [0.9], [0.9], [0.8], [2.4]])], 1).astype("f4")

    def _palm(self, shape, w, h):
        """Where the wrist of a print is, px, and which way its fingers point, as long as the hand: what lies outside of that is the arm, and no print."""
        b, m = shape
        X = np.stack([m[:3, 3], (m @ (b[0] @ np.array([0.0, 9.0, 0.0, 1.0])))[:3]])
        z = np.maximum(X[:, 2:], 1e-3)
        p = X[:, :2] / z * self.lens[0] + self.lens[1:3]
        return (*p[0], *((p[1] - p[0]) * 2.35))

    def solid(self, g, arms=()):
        """For BLOCKS_GLSL: the same in the room. g: blocks.Geometry. arms: Hands.openings: there the blocks make room."""
        from .blocks import on_walls
        W, V, palm = np.zeros((MOST, 4), "f4"), np.zeros((MOST, 4), "f4"), (0.0,) * 4
        arms = arms[:2]
        some = list(self.each.values())[:MOST - len(arms)]
        for i, (c, u, v, _) in enumerate(arms, len(some)):
            W[i], V[i] = (*c[:3], 8), (0.0, float(c[3]), 1.15 * math.sqrt(float(v @ v)), 0.0)
        if some:
            size = np.array(g.size, float)
            at, who = on_walls(g, np.array([a.to if a.code == "trail" else a.at for a in some]) * size)
            for i, a in enumerate(some):
                if who[i] >= 0:
                    W[i] = (*at[i], CODE[a.code])
                    V[i] = -1.0 if a.held else a.age, a.touch.much * a.level * (0.6 if self.calm else 1.0), 0.35 if self.calm else 0.75, max(a.fits, 0.75) if a.large else 0.0
                if a.code == "print":
                    palm = self._palm(a.touch.shape, *g.size)
        return dict(touches=len(some) + len(arms), tW=W, tV=V, palmW=palm)


def _to_line(p, a, b):
    d = (b[0] - a[0], b[1] - a[1])
    t = min(max(((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / max(d[0] ** 2 + d[1] ** 2, 1e-9), 0.0), 1.0)
    return math.dist(p, (a[0] + t * d[0], a[1] + t * d[1]))


SWAY_GLSL = """
float sq_(float x);""" + _stories.GLSL + """
uniform int touches; uniform vec2 tR[%(M)d]; uniform vec4 tA[%(M)d], tB[%(M)d], tC[%(M)d];      // place (px), seconds since it (-1: it lasts), strength | what, which part, the way along it | see touches.py
uniform vec4 trail[%(T)d]; uniform float duck; uniform int ends; uniform sampler2D stamp; uniform vec3 pads[6]; uniform vec4 ball;      // where a finger went, how many places; a hand's own shape, as it was when it pressed, and where its pads lay (px, radius); a ball of light: place, radius, strength
float sq_(float x){ return x * x; }                                   // pow of what may be below 0 is undefined
bool of_(int i, int id){ return tB[i].y < 0.5 || abs(tB[i].y - float(id)) < 0.5; }
float crest(int i, float r, float S){ float x = (tA[i].z * tC[i].x - r) / (5.6 * S);      // rings that run outwards, the first the highest
  return tA[i].z < 0.0 || x < -0.6 || x > 3.6 ? 0.0 : cos(6.2831853 * x) * exp(-0.8 * max(x, 0.0)) * smoothstep(-0.6, 0.0, x) * smoothstep(3.6, 2.6, x); }
vec2 sway(vec2 px, int id, float S, float d){      // d: px to the part's outline; rings and pulls never reach over it
                                  // where the pattern is looked up instead: this is what makes lines tremble and bend
  vec2 s = vec2(0.0), e = vec2(0.0);
  for (int i = 0; i < touches; i++) {
    vec2 q = px - tA[i].xy; float L = tA[i].w, r = length(q); if (r < tR[i].x || r > tR[i].y) continue; int k = int(tB[i].x + 0.5);
    if (k == 1) { e += q / max(r, 1.0) * crest(i, r, S) * L * 1.35 * S * (of_(i, id) ? 1.0 : 0.3); }
    else if (k == 2 && of_(i, id)) {
      vec2 a = tB[i].zw, b = vec2(-a.y, a.x); float z = dot(q, a), y = abs(dot(q, b)), in_ = smoothstep(tC[i].y * 1.15, tC[i].y * 0.85, y);
      if (tA[i].z < 0.0) s += b * 1.1 * S * L * exp(-z * z / (32.0 * S * S)) * in_;      // a finger lies on it and bends it
      else s += b * 0.85 * S * L * in_ * sin(6.2831853 * (abs(z) / (9.0 * S) - tC[i].z * tA[i].z)) * smoothstep(0.0, 3.0 * S, tA[i].z * tC[i].x - abs(z) + 3.0 * S);
    } else if (k == 6) { vec2 D = tC[i].xy; q -= D; float w = 3.0 * S + 0.95 * length(D); e -= D * exp(-dot(q, q) / (2.0 * w * w)); }
  }
  return s + e * min(1.0, 0.8 * d / max(length(e), 1e-3));
}
float line_(vec2 p, vec2 a, vec2 b){ vec2 d = b - a; return length(p - a - d * clamp(dot(p - a, d) / max(dot(d, d), 1e-3), 0.0, 1.0)); }
vec3 answer(vec2 px, int id, float d, float S, bool body){             // how much brighter the lines are, white light, light from within; d: px to the part's outline
  vec3 o = vec3(0.0);
  for (int i = 0; i < touches; i++) {
    vec2 q = px - tA[i].xy; float L = tA[i].w, r = length(q), t = max(tA[i].z, 0.0); if (r < tR[i].x || r > tR[i].y) continue; int k = int(tB[i].x + 0.5);
    if (r < 5.0 * S && t < 0.8 && !(body && kin >= 0.0)) o.y += L * exp(-7.0 * t) * exp(-r * r / (2.4 * S * S)) * 0.9;      // the spot itself
    if (body) continue;
    bool in_ = of_(i, id);
    if (k == 1) { float c = crest(i, r, S) * L * (in_ ? 1.0 : 0.35) * (1.0 - 0.5 * smoothstep(0.15, 0.7, r / view_.z)); o += c > 0.0 ? vec3(2.4, 0.40, 0.25) * c * c : vec3(0.75, 0.0, 0.0) * c; }
    else if (k == 2 && in_) {
      vec2 a = tB[i].zw; float z = abs(dot(q, a)), y = abs(dot(q, vec2(-a.y, a.x))), f = smoothstep(tC[i].y * 1.15, tC[i].y * 0.85, y), x = (z - t * tC[i].x) / (3.0 * S);
      if (tA[i].z < 0.0) o += vec3(3.6, 0.25, 0.55) * L * f * exp(-r * r / (30.0 * S * S));
      else if (fill_.z < 0.5) o += f * (vec3(5.0, 0.85, 0.6) * exp(-x * x) * exp(-0.7 * t) + vec3(1.8, 0.05, 0.50) * smoothstep(1.0, -1.0, x)) * L;
    } else if (k == 3 && in_) o += vec3(1.2, 0.0, 0.60 + 0.80 * exp(-d / (2.5 * S))) * L;
    else if (k == 4) {
      if (r < 24.0 * S) for (int j = 0; j < 7; j++) {                 // they fly up in bows and go out
        float h = hash(vec2(float(j) + 1.0, tA[i].x)), h2 = hash(vec2(tA[i].y, float(j) + 4.0)), u = t / (0.55 + 0.45 * h);
        if (u < 1.0) { vec2 at = vec2((h2 - 0.5) * 18.0 * u, -(16.0 + 14.0 * h) * u + 19.0 * u * u) * S; float e = length(q - at) / (0.42 * S); o.y += (exp(-e * e) * 1.8 + 0.12 * exp(-0.5 * e)) * (1.0 - u) * tA[i].w / max(exp(-1.3 * t * 2.36), 0.1); }
      }
      if (in_) o += vec3(5.0, 0.35, 0.50) * L * exp(-sq_((r - t * tC[i].x) / (4.0 * S)));
    } else if (k == 5) {
      vec2 a = px - tC[i].xy, d = tC[i].zw; float along_ = dot(a, d) / max(dot(d, d), 1.0), far = length(a - 0.45 * d) / max(length(d), 1.0);
      float only_ = smoothstep(-0.04, 0.10, along_) * smoothstep(0.86, 0.70, far); vec2 u = vec2(px.x / view_.z, 1.0 - px.y / view_.w);      // the hand, not its arm
      float in2 = textureLod(stamp, u, 1.0).r * only_, rim_l = in2 * (1.0 - textureLod(stamp, u, 2.2).r), pad = 0.0;
      for (int j = 0; j < 6; j++) { float e = length(px - pads[j].xy) / max(pads[j].z, 1.0); pad = max(pad, exp(-e * e)); }      // the pads of the fingers, and the ball of the hand
      o += vec3(0.25 * in2, 0.05 * rim_l + 0.05 * pad, 0.16 * rim_l + 0.12 * pad) * L;
    } else if (k == 6) { vec2 D = tC[i].xy; q -= D; float w = 3.0 * S + 0.95 * length(D); o += vec3(2.6, 0.06, 0.1) * L * exp(-dot(q, q) / (2.0 * w * w)); }
    else if (k == 7) for (int j = 1; j < ends; j++) { float e = line_(px, trail[j - 1].xy, trail[j].xy); o.y = max(o.y, trail[j].z * L * (exp(-sq_(e / (0.22 * S))) + 0.16 * exp(-e / (0.9 * S)))); }
  }
  if (fill_.z > 0.0 && !body && abs(told.z - float(id)) < 0.5) { o.x *= mix(1.0, 1.0 - smoothstep(2.6, 4.2, d), fill_.z); o.yz *= mix(1.0, smoothstep(0.0, 1.6, d), fill_.z); o.y *= mix(1.0, exp(-sq_(length(px - gold.xy) / (2.2 * S))), fill_.z); }      // white only right under the finger
  // in a story a leaf shows its veins, not its pattern
  if (told.x + fill_.z > 0.0 && !body) { o += story_(px, id, d, S);
    if (gold.w > 0.003 && abs(told.z - float(id)) < 0.5) {              // where the finger lies the leaf wakes golden; the gold spreads, and turns to the wall's colour further away
      float w = gold.w * smoothstep(1.0, 0.30, length(px - gold.xy) / gold.z); gold_ += (vec3(1.0, 0.47, 0.10) * min(o.z, 0.46) + vec3(1.0, 0.80, 0.44) * min(o.y, 1.4) * 1.15) * w;      // deep gold that never burns out: its veins stay brighter than its skin
      o.yz *= 1.0 - w; o.x *= 1.0 - 0.8 * w; }
    gold_ *= told.x; }
  if (ball.w > 0.0) { float e = length(px - ball.xy) / ball.z; o.y += ball.w * (smoothstep(1.0, 0.75, e) * 0.9 + 0.35 * exp(-max(e - 1.0, 0.0) * 1.3)) * (body ? 0.7 : 1.0); }
  return o;
}
""" % dict(M=MOST, T=TRAIL)

BLOCKS_GLSL = """
uniform int touches; uniform vec4 tW[%(M)d], tV[%(M)d], palmW; uniform sampler2D stamp;      // place in the room, what | seconds since it (-1: it lasts), strength, how fast the wave runs, 0 or how strong it may be on a large surface | a hand's own shape in the projector's picture, its wrist and which way it points (px)
float sq_(float x){ return x * x; }
vec2 dented(vec3 c){                                                  // how far a block is pushed in, and how far the wave lifts it
  vec2 o = vec2(0.0);
  for (int i = 0; i < touches; i++) {
    float r = length(c - tW[i].xyz), L = tV[i].y, t = tV[i].x; int k = int(tW[i].w + 0.5);
    if (k == 5) { vec2 p = c.xy / max(c.z, 1e-3) * lens.x + lens.yz, a = p - palmW.xy, d = palmW.zw; float along_ = dot(a, d) / max(dot(d, d), 1.0), far = length(a - 0.45 * d) / max(length(d), 1.0);
      float m = textureLod(stamp, vec2(p.x * lens.w, 1.0 - p.y * lens.w / tall), 1.6).r * smoothstep(-0.04, 0.10, along_) * smoothstep(0.86, 0.70, far);
      o.x = max(o.x, L * smoothstep(0.30, 0.65, m)); o.y += L * 1.6 * m * (1.0 - m); continue; }
    if (k == 8) { float R = max(tV[i].z, 1.3 * cell); o.x = max(o.x, L * smoothstep(R + 0.7 * cell, R, r)); o.y += L * 0.75 * exp(-sq_((r - R - 1.6 * cell) / (1.3 * cell))); continue; }      // an arm comes out: they part round it
    if (k == 3 || k == 4) continue;
    if (k == 0) { o.x = max(o.x, 0.45 * L * exp(-2.4 * max(t, 0.0)) * exp(-r * r / (10.0 * cell * cell))); continue; }      // under the finger only
    float w = k == 7 ? 1.3 * cell : 3.2 * cell;
    if (t < 0.0) { o.x = max(o.x, L * exp(-r * r / (2.0 * w * w))); o.y += L * 0.30 * exp(-sq_((r - 2.6 * w) / (1.3 * w))); continue; }
    o.x = max(o.x, L * exp(-2.4 * t) * exp(-r * r / (2.0 * w * w)));
    float x = (t * (tV[i].w > 0.0 ? min(tV[i].z, %(C).2f * 4.0 * cell) : tV[i].z) - r) / (6.0 * cell);      // on a large surface slower still: a block that rises shows its bright edge going up and coming down
    if (x > -0.7 && x < 2.8) { float s = cos(6.2831853 * x) * exp(-0.7 * max(x, 0.0)) * smoothstep(-0.7, 0.0, x) * smoothstep(2.8, 1.8, x) * L * (tV[i].w > 0.0 ? tV[i].w : 1.0); o.y += max(s, 0.0) * 1.9 * (1.0 - exp(-r * r / (1.5 * w * w))); o.x = max(o.x, -s * 0.8); }
  }
  return vec2(min(o.x, 1.0), min(o.y, 1.7));
}
""" % dict(M=MOST, C=CRESTS)
