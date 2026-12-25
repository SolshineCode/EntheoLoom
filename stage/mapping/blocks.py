"""The living wall: the measured walls and ceiling as a field of blocks that push out into the room, lit from the side.

How it works. For every projector pixel the room model (stage.rig.roomfit) says which spot of which wall it lights. What must be drawn there is what a
VIEWER would see through that spot: the ray from the viewer to the spot is followed through the blocks in front of it. So the relief is right for whoever sits
at the viewer's place, not for the projector. Blocks are a regular grid, so the ray is walked cell by cell: exact edges, no steps. Shadows are the same walk from
the hit towards the lamp.

    heights   a small picture, one texel a block and one strip a wall: how far each block is pushed out. Made anew each frame from the shape (ripples, an eye, a 3D
              model turning, the show's picture) and eased towards it, so that nothing jumps.
    picture   the blocks as light, for the whole output, black where no wall is. stage.mapping.room shows it on the surfaces whose look is `blocks`.

Relief works near the real wall only: what stands far behind or before it slides against the room as soon as the viewer moves. So `depth` stays small.

Without a room model the whole output is one flat wall, seen from in front. World: as roomfit's, the projector's lens at the origin, x right, y down, z forward."""
import json
import math
import threading
from typing import NamedTuple

import numpy as np

from .. import walltrans as _wt
from .facing import swing
from .looptime import rate

GRID = 128                     # blocks along and across a wall, at most
WALLS = 4
MODEL = 192                    # the 3D model's height picture
RISE_S, FALL_S, TURN_S, CALM_S = 0.10, 0.38, 0.07, 1.2      # how a block follows its goal; under a turning model, or it would smear; with the flash limiter on
PUSHES = 4                     # rings that run outwards at once
STONE = (0.80, 0.74, 0.66)
SHAPES = ("ripples", "eye", "model", "picture")


class Geometry(NamedTuple):
    """Walls as planes, and the projector's lens. All lengths in units of `far`, the distance to the back wall."""
    walls: tuple               # ((normal towards the room, a point, right, up), ...)
    focal: float
    centre: tuple
    size: tuple
    axes: object               # rows: the room's right, up and towards the viewer
    middle: object             # where the walls are looked at
    measured: bool


def flat(size):
    """One wall straight ahead: for a mapping without a room model."""
    w, h = size
    return Geometry(((np.array([0, 0, -1.0]), np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, -1.0, 0])),), 1.35 * w, (w / 2, h / 2), (w, h),
                    np.diag([1.0, -1.0, -1.0]), np.array([0, 0, 1.0]), False)


def geometry(d):
    """From a room.json (its dict). ValueError when it has no walls."""
    P = d["projector"]
    A = np.array(d["axes"], float)
    parts = [p for p in d["parts"] if "square" in p] or list(d["parts"])
    if not parts:
        raise ValueError("this room model has no walls")
    parts = parts[:WALLS]
    n = [np.array(p.get("square", p["normal"]), float) for p in parts]
    at = [np.array(p["at"], float) for p in parts]
    back = max(range(len(parts)), key=lambda i: abs(n[i] @ A[2]))
    far = abs(float(at[back] @ n[back]))
    if not far > 0:
        raise ValueError("this room model has no distance to its walls")
    walls = []
    for m, p in zip(n, at):
        up = A[1] if abs(m @ A[1]) < 0.7 else A[2]                     # on a ceiling "up" is towards the viewer
        up = up - (up @ m) * m
        up /= np.linalg.norm(up)
        walls.append((m, p / far, np.cross(m, up) * -1.0, up))
    w, h = P["size"]
    g = Geometry(tuple(walls), float(P["focal"]), tuple(P["centre"]), (w, h), A, np.zeros(3), True)
    x, y = np.meshgrid(np.linspace(0.04, 0.96, 13) * w, np.linspace(0.04, 0.96, 9) * h)
    X, _ = on_walls(g, np.stack([x.ravel(), y.ravel()], 1))
    return g._replace(middle=np.median(X[np.isfinite(X).all(1)], axis=0))


def load(path):
    with open(path, encoding="utf-8") as f:
        return geometry(json.load(f))


def on_walls(g, px):
    """(points, wall numbers) that projector pixels light: the nearest wall ahead."""
    px = np.asarray(px, float)
    d = np.concatenate([(px - np.array(g.centre)) / g.focal, np.ones(px.shape[:-1] + (1,))], -1)
    best, who = np.full(d.shape[:-1], np.inf), np.full(d.shape[:-1], -1)
    for i, (n, p, _, _) in enumerate(g.walls):
        down = d @ n
        t = np.where(down < -1e-6, (p @ n) / np.where(down < -1e-6, down, 1), np.inf)
        m = (t > 0) & (t < best)
        best[m], who[m] = t[m], i
    return d * np.where(np.isfinite(best), best, np.nan)[..., None], who


def viewer(g, seen, x, y, z):
    """The viewer's place. seen: 0 the projector, 1 the chosen place, between: between. x, y, z: how far the place lies to the right of the projector, above it, and
    towards the back wall, in distances to that wall."""
    A = g.axes
    return float(seen) * (x * A[0] + y * A[1] - z * A[2])


class FilmCamera(NamedTuple):
    """Where a film for a viewer is rendered from, and how: straight at the middle of the walls, wide enough for everything the projector lights."""
    at: object
    right: object
    up: object
    ahead: object
    wide: float                # focal / picture width
    size: tuple


def film_camera(g, eye, size=None):
    """The camera for a film seen from `eye`. ValueError when the walls cannot be seen from there in one picture."""
    size = tuple(size or g.size)
    eye = np.asarray(eye, float)
    ahead = g.middle - eye
    ahead = ahead / np.linalg.norm(ahead)
    right = np.cross(ahead, g.axes[1])
    right /= np.linalg.norm(right)
    up = np.cross(right, ahead)
    w, h = g.size
    x, y = np.meshgrid(np.linspace(0, w, 25), np.linspace(0, h, 15))
    X, who = on_walls(g, np.stack([x.ravel(), y.ravel()], 1))
    q = X[who >= 0] - eye
    z = q @ ahead
    if len(q) < 10 or z.min() < 0.08:
        raise ValueError("from there the walls do not fit into one picture: choose a place further back")
    most = max(np.abs(q @ right / z).max(), np.abs(q @ up / z).max() * size[0] / size[1])
    return FilmCamera(eye, right, up, ahead, float(0.5 / (1.02 * most)), size)


def film_matrix(g, cam, wall):
    """3 x 3: projector pixel -> place in the film's picture (0..1, y down), for what lies on that wall. Exact: a wall is flat."""
    n, p, _, _ = g.walls[wall]
    k = np.linalg.inv(np.array([[g.focal, 0, g.centre[0]], [0, g.focal, g.centre[1]], [0, 0, 1.0]]))
    X = float(n @ p) * np.eye(3) - np.outer(cam.at, n)                          # the spot on the wall less the viewer's place, times a common factor
    asp = cam.size[0] / cam.size[1]
    rows = np.stack([cam.wide * cam.right + 0.5 * cam.ahead, -cam.wide * asp * cam.up + 0.5 * cam.ahead, cam.ahead])
    M = rows @ X @ k
    return M / np.abs(M).max()


class Beat:
    """What the music does to the blocks: slow followers, and rings that a snare sends out. Nothing here jumps."""

    def __init__(self):
        self.bass, self.level, self.rings, self._snare, self._since = 0.0, 0.0, [], 0.0, 9.0

    def step(self, sig, dt, much, calm=False):
        def follow(v, goal, up, down):
            k = CALM_S if calm else (up if goal > v else down)
            return v + (goal - v) * (1 - math.exp(-dt / k))
        get = lambda k: min(max(float(sig.get(k) or 0.0), 0.0), 1.0)
        self.bass = follow(self.bass, max(get("low"), 0.8 * get("kick")), 0.09, 0.40)
        self.level = follow(self.level, get("level"), 0.35, 0.9)
        self._since += dt
        s = get("snare")
        if s > 0.5 and self._snare <= 0.5 and self._since > (0.55 if calm else 0.22):
            self.rings = [[0.0, s]] + self.rings[:PUSHES - 1]
            self._since = 0.0
        self._snare = s
        self.rings = [[t + dt, a] for t, a in self.rings if t < 2.5]
        return dict(bass=self.bass * much, level=self.level * much, rings=[(t, a * much) for t, a in self.rings] + [(9.0, 0.0)] * (PUSHES - len(self.rings)))


# ------------------------------------------------------------------ the transition: when each block comes and goes

LAND, LEAVE = 0.09, 0.20       # how long one block is on its way, as a share of the whole


class Flights:
    """For the `blocks` transition: when each block lands and leaves. A function of the phase alone, so it runs both ways and can stop anywhere."""

    def __init__(self, g, eye, cell, at=None, turn=(0.0, 0.0), soft=0.35):
        """at: where the wall breaks open first, as the viewer sees it (the shape's place); None: `turn`, -1..1 of the picture."""
        eye = np.asarray(eye, float)
        ahead, right, up = _view(g, eye)
        ij = np.arange(GRID) - GRID // 2 + 0.5
        n = len(g.walls)
        self.land, self.leave = np.full((GRID, GRID * WALLS), 2.0, "f4"), np.full((GRID, GRID * WALLS), 2.0, "f4")
        view = np.full((GRID, GRID * WALLS, 2), np.nan)
        for w, (m, p, u, v) in enumerate(g.walls):
            X = p + u * (ij[None, :, None] * cell) + v * (ij[:, None, None] * cell)
            z = np.where(X[..., 2] > 1e-3, X[..., 2], np.nan)
            px = X[..., :2] / z[..., None] * g.focal + np.array(g.centre)
            near = 1.5 * cell * g.focal / z                                     # a block is seen as soon as its edge is
            inside = (px[..., 0] > -near) & (px[..., 0] < g.size[0] + near) & (px[..., 1] > -near) & (px[..., 1] < g.size[1] + near)
            for k, (m2, p2, _, _) in enumerate(g.walls):                        # and not behind another wall
                if k != w:
                    inside &= (X - p2) @ m2 > -1.2 * cell
            q = X - eye
            d = q @ ahead
            inside &= d > 0.02
            d = np.where(d > 0.02, d, np.nan)
            view[:, w * GRID:(w + 1) * GRID] = np.where(inside[..., None], np.stack([q @ right / d, q @ up / d], -1), np.nan)
        self.seen = np.isfinite(view[..., 0])
        rng = np.random.default_rng(11)
        jit, jit2 = rng.random(self.seen.shape), rng.random(self.seen.shape)
        a = view[self.seen]
        if not len(a):
            return
        lo, hi = a.min(0), a.max(0)
        share = (a - lo) / np.maximum(hi - lo, 1e-6)
        order = 0.72 * share[:, 0] + 0.28 * share[:, 1] + 0.30 * jit[self.seen]                      # laid from one side to the other
        self.land[self.seen] = LAND + (_wt.SWEEP - LAND) * np.argsort(np.argsort(order)) / max(len(order) - 1, 1)
        at = np.array(at, float) if at is not None else (lo + hi) / 2 + (hi - lo) / 2 * np.array(turn, float)
        far = np.linalg.norm(a - at, axis=1)
        far = far / far.max() + (0.02 + 0.45 * soft) * (jit2[self.seen] - 0.5)
        far = np.sqrt(np.argsort(np.argsort(far)) / max(len(far) - 1, 1))       # a few at first, then more and more
        self.leave[self.seen] = _wt.BREAK + (1.0 - LEAVE - _wt.BREAK) * far
        self.ys, self.xs = np.nonzero(self.seen)

    def there(self, phase):
        """Which blocks sit in the wall (bytes, for a texture). Blocks nobody sees do as the picture needs."""
        a = (self.land <= phase) & (phase < self.leave)
        return np.where(self.seen, a, _wt.SWEEP <= phase < _wt.BREAK).astype(np.uint8) * 255

    def flying(self, phase):
        """n x 4: the block's texel (x, y), how far on its way, and 0 landing or 1 leaving."""
        if not self.seen.any():
            return np.zeros((0, 4), "f4")
        out = []
        land, leave = self.land[self.ys, self.xs], self.leave[self.ys, self.xs]
        u = (land - phase) / LAND
        k = (u > 0) & (u < 1) & (phase < _wt.BREAK)
        out.append(np.stack([self.xs[k], self.ys[k], u[k], np.zeros(k.sum())], 1))
        u = (phase - leave) / LEAVE
        k = (u >= 0) & (u < 1 - 1e-4)
        out.append(np.stack([self.xs[k], self.ys[k], u[k], np.ones(k.sum())], 1))
        out = np.concatenate(out)
        return out[np.argsort(-out[:, 2], kind="stable")].astype("f4")              # the nearest first: what lies behind them need not be worked out


def _view(g, eye):
    """What the viewer looks along, and their right and up."""
    ahead = g.middle - eye
    ahead = ahead / np.linalg.norm(ahead)
    right = np.cross(ahead, g.axes[1])
    right /= np.linalg.norm(right)
    return ahead, right, np.cross(right, ahead)


# ------------------------------------------------------------------ drawing

_FULL = """#version 330
void main(){ vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }
"""
_HASH = """
float hash(vec2 p){ vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float noise(vec2 p){ vec2 i = floor(p), f = fract(p), u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), u.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), u.x), u.y); }
"""
_WALLS = """
uniform vec3 wn[%(W)d], wa[%(W)d], wu[%(W)d], wv[%(W)d]; uniform int walls;
uniform float cell;            // a block's size
""" % dict(W=WALLS)

MODEL_VS = """#version 330
in vec3 pos; in vec4 stone; uniform vec4 turn; uniform float size; out float z; out vec4 of;
void main(){
  vec3 p = pos; p.xz = mat2(turn.x, turn.y, -turn.y, turn.x) * p.xz; p.yz = mat2(turn.z, turn.w, -turn.w, turn.z) * p.yz;
  of = stone; z = p.z; gl_Position = vec4(p.xy * 0.98, -p.z * 0.5, 1.0);
}"""
MODEL_FS = """#version 330
in float z; in vec4 of; layout(location = 0) out float o; layout(location = 1) out vec4 stone;
void main(){ o = clamp((z + 0.25) / 1.1, 0.04, 1.0); stone = of; }"""

HEIGHT_FS = "#version 330\n" + _HASH + _WALLS + """
layout(location = 0) out float o;
layout(location = 1) out vec4 here;            // the shape's stone (rgb; more than 1: it glows), and whether the shape is here
uniform sampler2D before, model, stones, picture, painted; uniform float colours;
uniform vec3 tone;
uniform int shape;
uniform vec3 eye_, mid, right, up, ahead;      // the viewer, what they look at, and their axes
uniform vec4 place;            // where the shape is (x, y), its size, how much it pushes
uniform vec4 look;             // the eye: where it looks (x, y), how open, its pupil
uniform vec4 wave;             // ripples: strength, waves across the wall, their clock, bass
uniform float wave_too;        // the speed of their unevenness, in theirs
uniform vec2 rings[%(P)d];
uniform vec2 ease;             // how far a block goes to its goal this frame: up, down
uniform vec4 lens;             // focal, centre, 1 / width of the projector's picture
uniform float tall;            // height / width of it
uniform float seam;            // near another wall blocks stay flat, so that they do not run into it

//TOUCHES
float detail(vec2 uv){                                                       // the model's own depth, in full; what differs from its surroundings counts a little more
  float h = textureLod(model, uv, 0.6).r;
  if (h <= 0.0) return 0.0;
  return clamp(1.1 * h + 0.45 * (h - textureLod(model, uv, 3.0).r), 0.03, 1.3);
}
float iris(vec2 q){
  if (abs(q.x) > 1.05 || abs(q.y) > 1.0) return 0.0;
  float bend = max(1.0 - q.x * q.x / 0.92, 0.0), lid = 0.62 * look.z * pow(bend, 0.8);
  float in_ = smoothstep(lid + 0.02, lid - 0.03, abs(q.y)) * step(0.001, bend);
  float ball = 0.46 * sqrt(max(1.05 - dot(q, q), 0.0));
  float r = length(q - look.xy);
  float h = ball + 0.24 * smoothstep(0.44, 0.38, r) + 0.10 * smoothstep(0.05, 0.0, abs(r - 0.41)) - 0.62 * smoothstep(look.w + 0.05, look.w - 0.03, r);
  float brow = 0.34 * exp(-pow((abs(q.y) - lid) / 0.085, 2.0)) * smoothstep(1.04, 0.90, abs(q.x));
  float cheek = 0.16 * exp(-(q.x * q.x + q.y * q.y / 0.55) * 1.4);
  return max(mix(cheek, max(h, 0.0), in_) + brow, 0.0);
}
void main(){
  ivec2 at = ivec2(gl_FragCoord.xy); int w = at.x / %(G)d;
  if (w >= walls) { o = 0.0; here = vec4(0.0); return; }
  vec2 ij = vec2(at.x %% %(G)d, at.y) - float(%(G)d / 2) + 0.5;
  vec3 c = wa[w] + wu[w] * ij.x * cell + wv[w] * ij.y * cell;
  vec3 q = c - eye_; float z = dot(q, ahead);
  float lift = 0.0;
  vec2 s = vec2(9.0);
  if (z > 0.05) s = (vec2(dot(q, right), dot(q, up)) / z - place.xy) / place.z;
  if (shape == 1) lift = iris(s);
  else if (shape == 2) lift = max(abs(s.x), abs(s.y)) < 1.0 ? detail(s * 0.5 + 0.5) : 0.0;
  else if (shape == 3 && c.z > 0.02) {
    vec2 uv = (c.xy / c.z * lens.x + lens.yz) * lens.w; uv.y = 1.0 - uv.y / tall;
    if (uv.x > 0.0 && uv.x < 1.0 && uv.y > 0.0 && uv.y < 1.0) {
      vec2 d = vec2(0.25 * cell / max(c.z, 0.1) * lens.x * lens.w); d.y /= tall; vec3 k = vec3(0.0);
      for (int i = 0; i < 4; i++) k += texture(picture, uv + d * vec2(i %% 2 == 0 ? -1.0 : 1.0, i < 2 ? -1.0 : 1.0)).rgb;
      lift = sqrt(dot(k * 0.25, vec3(0.30, 0.59, 0.11)));
    }
  }
  float now_ = shape == 1 || shape == 2 ? smoothstep(0.02, 0.10, lift) * place.w : 0.0;
  vec3 stone = tone;
  if (shape == 2 && now_ > 0.0) { vec2 uv = s * 0.5 + 0.5; vec4 st = textureLod(stones, uv, 0.8); stone = st.rgb;
    if (st.a > 0.45) stone = 1.0 + 1.6 * stone; stone = mix(tone, stone, colours); }
  lift *= place.w;
  float far = length(c - mid), clear = 1.0 - 0.85 * smoothstep(0.02, 0.25, lift);
  float swell = 0.5 + 0.5 * sin(far * wave.y - wave.z) * (0.75 + 0.25 * sin(c.x * 5.0 + c.y * 3.0 + wave.z * wave_too));
  lift += (wave.x * (0.55 + 0.9 * wave.w) * swell) * clear;
  for (int i = 0; i < %(P)d; i++) { float r = rings[i].x * 0.62; lift += rings[i].y * 0.55 * exp(-pow((far - r) / 0.085, 2.0)) * exp(-rings[i].x * 1.3); }
  lift += 0.05 * hash(ij + float(w) * 31.0);                                     // no two blocks quite alike
  float free = 1.0;
  for (int i = 0; i < walls; i++) if (i != w) free = min(free, smoothstep(0.0, seam, dot(c - wa[i], wn[i])));
  vec2 dent = touches > 0 ? dented(c) : vec2(0.0);                              // a hand is at it
  lift = clamp((lift + dent.y) * (1.0 - dent.x), 0.0, 1.35 + 0.6 * step(0.001, dent.y)) * free - 0.07 * dent.x;
  float was = texelFetch(before, at, 0).r;
  o = was + (lift - was) * (lift > was || dent.x > 0.05 ? ease.x : ease.y);
  vec4 had = texelFetch(painted, at, 0);
  here = had + (vec4(now_ > 0.01 ? stone : had.rgb, now_) - had) * ease.x;
}
""" % dict(P=PUSHES, G=GRID)
from .touches import BLOCKS_GLSL as _DENTS                               # noqa: E402
HEIGHT_FS = HEIGHT_FS.replace("//TOUCHES", _DENTS, 1)

TOPS_FS = """#version 330
out float o; uniform sampler2D heights;                                         // the highest block of each wall: rays start no higher than that
void main(){ int w = int(gl_FragCoord.x); float m = 0.0;
  for (int y = 0; y < %(G)d; y++) for (int x = 0; x < %(G)d; x++) m = max(m, texelFetch(heights, ivec2(x + w * %(G)d, y), 0).r);
  o = m; }""" % dict(G=GRID)
THERE_FS = """#version 330
out float o; uniform sampler2D heights, there;                                  // a block that is not there (yet, or any more): far below the wall
void main(){ ivec2 at = ivec2(gl_FragCoord.xy); o = texelFetch(there, at, 0).r > 0.5 ? texelFetch(heights, at, 0).r : -9.0; }"""

_SHADE = """
uniform sampler2D heights, painted, tops;
uniform float stand;           // how far the blocks round the shape go dark
uniform vec4 lens;             // focal, centre, projector px per pixel of this picture
uniform float rows;            // of this picture
uniform vec3 eye_;
uniform float depth, gap, metal, amb;
uniform float joints;          // 1: one sees through the joints between the blocks, onto what the picture shows below; they end at the wall then, and not deep in it
uniform float missing;         // the share of blocks that are not there, with joints
uniform vec3 lamp[2], light[2]; uniform vec3 tone; uniform vec4 aim;      // the middle of the light and how far it reaches
uniform float around;          // 1 when there is a shape that the rest must make room for
const float NONE = -1.0;
float deep;                    // how far the blocks of this wall push: never near the viewer, or a wall seen from close by would hide itself
#ifdef TRANS
uniform float rest;            // whether there are blocks beyond the grid
uniform sampler2D cast_; uniform mat4 castM; uniform float casts;               // the shadows of the blocks in flight, from the first lamp
#endif

float raw(int w, ivec2 c){
  if (abs(c.x) >= %(H)d || abs(c.y) >= %(H)d) {
#ifdef TRANS
    if (rest < 0.5) return -9.0;
#endif
    return 0.0; }
  return texelFetch(heights, ivec2(c.x + %(H)d + w * %(G)d, c.y + %(H)d), 0).r;
}
float top(int w, ivec2 c){ return raw(w, c) * deep; }
// Follows p + d t through the blocks of one wall. p, d: (along, up, out) in blocks, heights too. Gives t, and which side was hit: 0 the top, 1 along, 2 up; 3 the ground
// between them; 4 the wall itself, where the block is missing; -1 out of reach.
bool gone(int w, ivec2 c){ return joints > 0.5 && missing > 0.0 && hash(vec2(c) + vec2(71.0 * float(w) + 3.0, 17.0)) < missing; }      // here and there a block has fallen out, and one sees what lies below
float walk(int w, vec3 p, vec3 d, float high, int most, out ivec2 cell_, out int side){
  cell_ = ivec2(floor(p.xy)); side = -1;
  ivec2 to = ivec2(d.x < 0.0 ? -1 : 1, d.y < 0.0 ? -1 : 1);
  vec2 ahead_ = vec2(d.x < 0.0 ? 0.0 : 1.0, d.y < 0.0 ? 0.0 : 1.0);
  vec2 inv = 1.0 / vec2(abs(d.x) < 1e-6 ? 1e-6 : d.x, abs(d.y) < 1e-6 ? 1e-6 : d.y);
  vec2 next = (vec2(cell_) + ahead_ - p.xy) * inv, one = abs(inv);
  float t = 0.0;
  for (int i = 0; i < most; i++) {
    float r = raw(w, cell_), h = r * deep / cell, out_ = min(next.x, next.y);
#ifdef TRANS
    if (r < -1.0) {
      if (d.z < 0.0) { float g = -p.z / d.z; if (g < out_) { side = 4; return max(g, t); } }
    } else
#endif
    {
    vec2 a = (vec2(cell_) + gap - p.xy) * inv, b = (vec2(cell_) + 1.0 - gap - p.xy) * inv, lo = min(a, b), hi = max(a, b);
    float in0 = max(max(lo.x, lo.y), t), in1 = min(hi.x, hi.y);
    if (in1 > in0 && !gone(w, cell_)) {
      float z0 = p.z + d.z * in0;
      if (z0 < h) { if (in0 > t || i > 0) { side = lo.x > lo.y ? 1 : 2; return in0; } }
      else if (d.z < 0.0) { float tt = (h - p.z) / d.z; if (tt <= in1) { side = 0; return tt; } }
    }
    if (d.z < 0.0) { float g = ((joints > 0.5 ? 0.0 : -0.35) - p.z) / d.z; if (g < out_) { side = 3; return g; } }
    }
    t = out_;
    if (d.z > 0.0 && p.z + d.z * t > high) return NONE;
    if (next.x < next.y) { cell_.x += to.x; next.x += one.x; } else { cell_.y += to.y; next.y += one.y; }
  }
  return NONE;
}
float reach(int w){ return min(depth, 0.32 * max(dot(eye_ - wa[w], wn[w]), 0.0)); }
// The wall that a projector pixel lights, and the spot on it.
int lit(vec2 px, out vec3 spot){
  vec3 d = vec3((px * lens.w - lens.yz) / lens.x, 1.0);
  float best = 1e9; int w = -1;
  for (int i = 0; i < walls; i++) { float s = dot(d, wn[i]); if (s < -1e-5) { float t = dot(wa[i], wn[i]) / s; if (t > 0.0 && t < best) { best = t; w = i; } } }
  spot = d * best; return w;
}
vec3 inside(int w, vec3 X){ vec3 q = X - wa[w]; return vec3(dot(q, wu[w]), dot(q, wv[w]), dot(q, wn[w])) / cell; }
#ifdef TRANS
float flown(vec3 X, float own){                                                  // how much of the first lamp a flying block takes from X
  if (casts < 0.5) return 0.0;
  vec4 q = castM * vec4(X, 1.0); if (q.w <= 0.0) return 0.0;
  vec2 uv = q.xy / q.w * 0.5 + 0.5; if (any(lessThan(uv, vec2(0.01))) || any(greaterThan(uv, vec2(0.99)))) return 0.0;
  float far = length(X - lamp[0]) - own, k = 1.0 / float(textureSize(cast_, 0).x), s = 0.0;
  for (int i = 0; i < 4; i++) s += textureLod(cast_, uv + k * vec2(i %% 2 == 0 ? -0.8 : 0.8, i < 2 ? -0.8 : 0.8), 0.0).r < far ? 0.25 : 0.0;
  return s;
}
#endif
uniform sampler2D grits;       // random numbers: the same grain as noise(), which would work them out 32 times a pixel
float grit(vec2 p){ vec2 i = floor(p), f = fract(p); return textureLod(grits, (i + 0.5 + f * f * (3.0 - 2.0 * f)) / 256.0, 0.0).r; }
uniform float hollow;          // 1: what lies far behind all that is round it, like the inside of a mouth, is dark
float sunk(int w, ivec2 c){                                                    // 0..1: how deep this block lies in a hollow
  float own = top(w, c), over = 0.0;
  for (int i = 0; i < 8; i++) { float a = float(i) * 0.7853982; vec2 d = vec2(cos(a), sin(a)); over += smoothstep(2.0, 5.0, (max(top(w, c + ivec2(round(d * 4.0))), top(w, c + ivec2(round(d * 8.0)))) - own) / cell); }
  return smoothstep(0.35, 0.70, over / 8.0);
}
// The light from one point of a block. h: where it is; b: where on the block when it rests in the wall (its stone goes with it); g: the face, n: the same with worn edges.
vec3 stone(int w, ivec2 c, vec3 h, vec3 b, int side, vec3 g, vec3 n, vec3 v, float dark, float high, vec3 spot, float own_shadow){
  float own = hash(vec2(c) + float(w) * 17.0);
  vec2 f = side == 0 || side == 3 ? b.xy : side == 1 ? b.yz : b.xz; f += own * 37.0;      // stone: grain, pits and a tint of its own for each block; metal: brushed
  float grain = grit(f * 9.0) * 0.55 + grit(f * 23.0) * 0.30 + grit(f * 61.0) * 0.15;
  vec2 bump = vec2(grit(f * 23.0 + vec2(0.08, 0)) - grit(f * 23.0 - vec2(0.08, 0)), grit(f * 23.0 + vec2(0, 0.08)) - grit(f * 23.0 - vec2(0, 0.08)));
  n = normalize(n + (side == 0 ? vec3(bump, 0) : side == 1 ? vec3(0, bump) : vec3(bump.x, 0, bump.y)) * 0.55 * (1.0 - 0.7 * metal));
  vec3 paint = tone * (0.62 + 0.38 * own) * mix(0.60 + 0.62 * grain, 0.88 + 0.16 * grit(f * vec2(2.0, 90.0)), metal);
  vec4 is = abs(c.x) >= %(H)d || abs(c.y) >= %(H)d ? vec4(0.0) : texelFetch(painted, ivec2(c.x + %(H)d + w * %(G)d, c.y + %(H)d), 0);
  vec3 shine_ = max(is.rgb - 1.0, 0.0) * is.a;                                 // parts of the model that glow by themselves
  if (side == 1 || side == 2) shine_ *= 0.7 * exp(-1.6 * max(top(w, c) / cell - b.z, 0.0));      // their fronts: a side that glowed to its end drew bright lines through the joints
  vec3 its = mix(min(is.rgb, 1.0), max(is.rgb - 1.0, 0.0) / 1.6, smoothstep(1.0, 1.02, min(is.r, min(is.g, is.b))));      // under the lamp a glowing part has its own colour, not white
  paint *= mix(vec3(1.0), its / tone, is.a);
  paint *= mix(1.0, 0.30, stand * around * (1.0 - is.a));                         // the shape itself stays plain stone: only lamps and shadows may model it
  float pool = exp(-pow(length(spot - aim.xyz) / aim.w, 2.0));                  // what matters stands in the light, the rest of the room stays dark
  vec3 sum = paint * amb * dark * (0.35 + 0.65 * pool) + shine_ * (0.5 + 0.5 * dark);
  for (int i = 0; i < 2; i++) {
    vec3 to = inside(w, lamp[i]) - h; float far = length(to); to /= far;
    float face = dot(n, to); if (face <= 0.0 || to.z <= 0.0) continue;
    float fall = 1.0 / (0.22 + 3.2 * pow(far * cell, 2.0)), most = max(light[i].r, max(light[i].g, light[i].b)) * fall * pool;
    if (most < 0.0015) continue;                                               // too little light to show: no need to look for its shadow
    ivec2 c2; int s2; float blocked = walk(w, h + g * 0.004, to, high, 56, c2, s2);
    if (blocked >= 0.0 && blocked < far) continue;
    float free = 1.0;
#ifdef TRANS
    if (i == 0) free = 1.0 - flown(wa[w] + (wu[w] * h.x + wv[w] * h.y + wn[w] * h.z) * cell, own_shadow);
#endif
    vec3 half_ = normalize(to - v);
    float shine = pow(max(dot(n, half_), 0.0), mix(18.0, 60.0, metal)) * mix(0.10, 2.4, metal);
    sum += light[i] * fall * pool * free * (paint * face * mix(1.0, 0.28, metal) + mix(vec3(1.0), paint * 1.5, metal) * shine) * mix(dark, 1.0, 0.35);
  }
  if (hollow > 0.0) {                                                          // and so are the sides that look into the hollow, the deeper the darker
    float deep_ = sunk(w, c);
    if (side == 1 || side == 2) deep_ = max(deep_, sunk(w, c + ivec2(round(g.xy))) * smoothstep(0.0, 4.5, top(w, c) / cell - b.z));
    sum *= 1.0 - 0.92 * hollow * deep_;
  }
  return sum;
}
// Light falls less where blocks stand close together: at the foot of a side, and on a top beside higher ones.
float nook(int w, ivec2 c, int side, vec3 h, vec3 v, vec2 in_){
  if (side == 3) return 0.05;
  if (side == 0) {
    float near_ = 0.0, tall_ = top(w, c) / cell; for (int i = 0; i < 4; i++) { ivec2 o_ = ivec2(i == 0 ? 1 : i == 1 ? -1 : 0, i == 2 ? 1 : i == 3 ? -1 : 0);
      float over = top(w, c + o_) / cell - tall_, d_ = i < 2 ? (i == 0 ? 1.0 - in_.x : in_.x) : (i == 2 ? 1.0 - in_.y : in_.y); near_ += clamp(over, 0.0, 1.0) * exp(-d_ * 3.2); }
    return 1.0 / (1.0 + 1.1 * near_);
  }
  ivec2 o_ = side == 1 ? ivec2(-int(sign(v.x)), 0) : ivec2(0, -int(sign(v.y)));
  return 0.30 + 0.70 * smoothstep(0.0, 0.9, h.z - top(w, c + o_) / cell);
}
vec3 worn(int side, vec3 g, vec2 in_, float below){                              // worn edges catch the light
  if (side == 0) { vec2 away = min(in_ - gap, 1.0 - gap - in_), e = smoothstep(0.075, 0.0, away) * sign(in_ - 0.5); return normalize(vec3(e * 0.8, 1.0)); }
  return side == 3 ? g : normalize(g + vec3(0, 0, 0.7) * smoothstep(0.09, 0.0, below));
}
vec3 tamed(vec3 c){
  c = pow(1.0 - exp(-c * 1.9), vec3(1.0 / 2.2));
  return mix(c, c * c * (3.0 - 2.0 * c), 0.75);                                 // hard contrast: a projector cannot make black, so the dark must be dark
}
"""

PICTURE_FS = "#version 330\n%s" + _HASH + _WALLS + (_SHADE + """
layout(location = 0) out vec4 o;                                               // light, and how much of the scene behind it hides (premultiplied)
#ifdef TRANS
layout(location = 1) out float far_;                                           // how far from the viewer
#endif
uniform int rays;              // samples a pixel
uniform int stage_;            // two samples: 1 the first one of every pixel, 2 the other one where the picture has an edge; 0: all at once
uniform sampler2D first;
#ifdef TRANS
uniform sampler2D far1;
#endif
vec3 told(vec2 at){ vec4 c = texelFetch(first, clamp(ivec2(at), ivec2(0), textureSize(first, 0) - 1), 0); return sqrt(c.rgb) + c.a; }
vec4 shade(vec2 px, out float ends){
  vec3 spot; int w = lit(px, spot); ends = 1e3;
  if (w < 0) return vec4(0.0, 0.0, 0.0, 1.0);
  vec3 r = normalize(spot - eye_), v, p; ivec2 c; int side; float t = NONE, high; int own_wall = w; ends = length(spot - eye_) + 1e-4;
  if (dot(r, wn[w]) > -0.004) return vec4(0.0, 0.0, 0.0, 1.0);
  for (int k = 0; k < walls; k++) {                                            // what stands out from one wall may hide a part of another
    int i = (own_wall + k) %% walls; vec3 vi = vec3(dot(r, wu[i]), dot(r, wv[i]), dot(r, wn[i])); float he = dot(eye_ - wa[i], wn[i]);
    if (vi.z > -0.004) continue;
    deep = reach(i); float hi = texelFetch(tops, ivec2(i, 0), 0).r * deep / cell + 0.01, s0 = max((he - hi * cell) / -vi.z, 0.0);     // from where the highest block could begin
    if (s0 >= ends) continue;
    vec3 pi = inside(i, eye_ + r * s0); ivec2 ci; int si;
    float ti = walk(i, pi, vi, hi, 72, ci, si);
    if (i == own_wall && ti < 0.0) { ti = pi.z / -vi.z; ci = ivec2(floor((pi + vi * ti).xy)); si = raw(i, ci) < -1.0 ? 4 : 0; }     // never a hole
    if (ti < 0.0 || (i != own_wall && (si >= 3 || s0 + ti * cell >= ends))) continue;
    ends = s0 + ti * cell; w = i; v = vi; p = pi; c = ci; side = si; t = ti; high = hi;
  }
  deep = reach(w);
  vec3 h = p + v * t;
  if (joints > 0.5 && side == 3) return vec4(0.0, 0.0, 0.0, 0.12);             // a little of the blocks' shade lies in them
#ifdef TRANS
  if (side == 4) {                                                             // the scene, in the shadow of the blocks that are still there and of those in flight
    float dark = 0.0, all = dot(light[0] + light[1], vec3(1.0)) + 1e-6;
    for (int i = 0; i < 2; i++) {
      vec3 to = inside(w, lamp[i]) - h; float far = length(to); to /= far; if (to.z <= 0.0) continue;
      ivec2 c2; int s2; float blocked = walk(w, vec3(h.xy, 0.004), to, high, 56, c2, s2);
      dark += dot(light[i], vec3(1.0)) / all * (blocked >= 0.0 && blocked < far ? 1.0 : i == 0 ? flown(wa[w] + (wu[w] * h.x + wv[w] * h.y) * cell, 0.002) : 0.0);
    }
    return vec4(0.0, 0.0, 0.0, 0.72 * dark);
  }
#endif
  vec2 in_ = h.xy - vec2(c);
  vec3 g = side == 1 ? vec3(-sign(v.x), 0, 0) : side == 2 ? vec3(0, -sign(v.y), 0) : vec3(0, 0, 1);
  return vec4(stone(w, c, h, h, side, g, worn(side, g, in_, top(w, c) / cell - h.z), v, nook(w, c, side, h, v, in_), high, spot, 0.004), 1.0);
}
void main(){
  vec2 px = vec2(gl_FragCoord.x, rows - gl_FragCoord.y);
  vec4 c = vec4(0.0); float full = 0.0, ends = 1e3, e;
  if (stage_ == 1) { c = shade(px + vec2(0.25, -0.25), ends); c.rgb /= 1.0 + max(c.r, max(c.g, c.b)); o = c;
#ifdef TRANS
    far_ = ends;
#endif
    return; }
  if (stage_ == 2) {
    vec2 at = gl_FragCoord.xy; vec3 me = told(at), d = max(max(abs(told(at + vec2(1, 0)) - me), abs(told(at - vec2(1, 0)) - me)), max(abs(told(at + vec2(0, 1)) - me), abs(told(at - vec2(0, 1)) - me)));
    c = texelFetch(first, ivec2(at), 0); full = c.a < 1.0 ? 0.0 : 1.0; vec4 s = c;
#ifdef TRANS
    ends = texelFetch(far1, ivec2(at), 0).r;
#endif
    if (max(d.r, max(d.g, d.b)) > 0.06) { s = shade(px - vec2(0.25, -0.25), e); s.rgb /= 1.0 + max(s.r, max(s.g, s.b)); ends = min(ends, e); }
    float two = full + (s.a < 1.0 ? 0.0 : 1.0); c.rgb = (c.rgb + s.rgb) / max(two, 1.0); c.a = 0.5 * (c.a + s.a); c.rgb /= max(1.0 - max(c.r, max(c.g, c.b)), 0.02); full = 0.5 * two;
  }
  else if (rays <= 1) { c = shade(px, ends); full = 1.0; }
  else { for (int i = 0; i < rays; i++) { vec2 j = rays == 2 ? (i == 0 ? vec2(0.25, -0.25) : vec2(-0.25, 0.25)) : vec2(i == 0 ? -0.125 : i == 1 ? 0.375 : i == 2 ? 0.125 : -0.375, i == 0 ? -0.375 : i == 1 ? -0.125 : i == 2 ? 0.375 : 0.125);
      vec4 s = shade(px + j, e); ends = min(ends, e); c += vec4(s.rgb / (1.0 + max(s.r, max(s.g, s.b))), s.a); full += s.a < 1.0 ? 0.0 : 1.0; }        // each sample tamed first, or bright edges would still be jagged
    c.a /= float(rays); c.rgb /= max(full, 1.0); c.rgb = c.rgb / max(1.0 - max(c.r, max(c.g, c.b)), 0.02); full /= float(rays); }
  o = vec4(tamed(c.rgb) * full, c.a);
#ifdef TRANS
  far_ = ends;
#endif
}
""") % dict(H=GRID // 2, G=GRID)

# ---- blocks in flight: boxes, with the stone and the lamps of the wall they come from
FLY_VS = "#version 330\n%s" + _HASH + _WALLS + (_SHADE + """
uniform float easy;            // 1: blocks in flight turn less
in vec4 one_;                  // the block (its texel), how far on its way (0 in the wall, 1 away), and 0 when it lands, 1 when it leaves
uniform vec3 up_; uniform vec4 frame_; uniform int dest; uniform sampler2D full_;      // the world's up; lens for the clip space; the wall that is lit here; heights of all blocks
flat out ivec3 who; flat out int side_; flat out vec3 face; out vec3 rest_, X_; flat out float way, tall;
mat3 spin(vec3 a, float t){ float c = cos(t), s = sin(t), k = 1.0 - c; return mat3(k * a.x * a.x + c, k * a.x * a.y + s * a.z, k * a.x * a.z - s * a.y, k * a.x * a.y - s * a.z, k * a.y * a.y + c,
  k * a.y * a.z + s * a.x, k * a.x * a.z + s * a.y, k * a.y * a.z - s * a.x, k * a.z * a.z + c); }
void main(){
  int w = int(one_.x) / %(G)d; ivec2 c = ivec2(int(one_.x) - w * %(G)d, int(one_.y)) - %(H)d; float u = one_.z; deep = reach(w);
  tall = texelFetch(full_, ivec2(one_.xy), 0).r * deep / cell; who = ivec3(c, w); way = u;
  int fc = gl_VertexID / 6, q = gl_VertexID %% 6; vec2 k = vec2(q == 1 || q == 2 || q == 4 ? 1.0 : 0.0, q == 2 || q == 4 || q == 5 ? 1.0 : 0.0);
  float low = mix(-0.35, tall - 1.05, smoothstep(0.0, 0.35, u)), s = fc %% 2 == 0 ? 0.0 : 1.0;                         // a far pushed bar becomes a block on its way
  vec3 at = fc < 2 ? vec3(k, s) : fc < 4 ? vec3(s, k) : vec3(k.x, s, k.y);
  side_ = fc < 2 ? 0 : fc < 4 ? 1 : 2; face = (s * 2.0 - 1.0) * (fc < 2 ? vec3(0, 0, 1) : fc < 4 ? vec3(1, 0, 0) : vec3(0, 1, 0));
  vec3 b = vec3(mix(vec2(gap), vec2(1.0 - gap), at.xy), mix(low, tall, at.z)); rest_ = b + vec3(vec2(c), 0.0);
  vec4 z = vec4(hash(vec2(c) + 3.1), hash(vec2(c) + 7.7), hash(vec2(c) + 13.3), hash(vec2(c) + 29.9));
  vec3 mid_ = vec3(0.5, 0.5, tall - 0.5), axis = normalize(z.xyz - 0.5 + 1e-3), X0 = wa[w] + (wu[w] * (float(c.x) + 0.5) + wv[w] * (float(c.y) + 0.5)) * cell;
  vec3 out_, away = X0 - aim.xyz; away -= wn[w] * dot(away, wn[w]); away /= max(length(away), 0.02); float turn_, size_;
  if (one_.w > 0.5) { out_ = wn[w] * (0.08 + 0.14 * z.x) * (1.0 - (1.0 - u) * (1.0 - u)) + away * (0.05 + 0.20 * z.y) * u - up_ * 1.30 * u * u;
    turn_ = (1.5 + 5.0 * z.w) * pow(u, 1.2); size_ = 1.0 - smoothstep(0.88, 1.0, u); }
  else { float e = pow(u, 1.25); out_ = wn[w] * (0.16 + 0.10 * z.x) * e + up_ * (0.10 + 0.10 * z.y) * e * e; turn_ = 1.4 * (z.w - 0.3) * u; size_ = 1.0 - smoothstep(0.70, 1.0, u); }
  turn_ *= 1.0 - 0.75 * easy;
  mat3 R = spin(axis, turn_); vec3 l = R * (b - mid_) * size_ + mid_; face = R * face;
  X_ = X0 + (wu[w] * (l.x - 0.5) + wv[w] * (l.y - 0.5) + wn[w] * l.z) * cell + out_;
#ifdef LAMP
  gl_Position = castM * vec4(X_, 1.0);
#else
  float he = dot(eye_ - wa[dest], wn[dest]), hx = dot(X_ - wa[dest], wn[dest]); vec3 Y = eye_ * (he - hx) + (X_ - eye_) * he;      // through X from the viewer's place, onto the wall
  gl_Position = vec4(2.0 * (lens.x * Y.x + lens.y * Y.z) / frame_.x - Y.z, Y.z - 2.0 * (lens.x * Y.y + lens.z * Y.z) / frame_.y, Y.z - 0.02, he - hx > 0.0 ? Y.z : -1.0);      // nearer to the viewer on one ray: a smaller Y.z, so a smaller depth
#endif
}""") % dict(H=GRID // 2, G=GRID)
FLY_FS = "#version 330\n%s" + _HASH + _WALLS + (_SHADE + """
flat in ivec3 who; flat in int side_; flat in vec3 face; in vec3 rest_, X_; flat in float way, tall;
#ifdef LAMP
out float o; void main(){ o = length(X_ - lamp[0]); gl_FragDepth = o / 8.0; }
#else
layout(location = 0) out vec4 o; uniform int dest; uniform float single, easy; uniform sampler2D far_;      // easy, 1: in flight the light of their sides comes near the wall's own
void main(){
  vec3 spot; float s = length(X_ - eye_);
  int here_ = lit(vec2(gl_FragCoord.x, rows - gl_FragCoord.y), spot); if ((here_ != dest && single < 0.5) || here_ < 0 || s > texelFetch(far_, ivec2(gl_FragCoord.xy), 0).r + 0.1 * cell) discard;
  int w = who.z; deep = reach(w); vec3 r = normalize(X_ - eye_), v = vec3(dot(r, wu[w]), dot(r, wv[w]), dot(r, wn[w])), h = inside(w, X_), g = face; vec2 in_ = rest_.xy - vec2(who.xy);
  if (dot(g, v) > 0.0) discard;
  float free = smoothstep(0.0, 0.12, way), dark = mix(nook(w, who.xy, side_, rest_, v, in_), 1.0, free);
  vec3 n = way < 0.02 ? worn(side_, g, in_, tall - rest_.z) : g;
  vec3 lit_ = stone(w, who.xy, h, rest_, side_, g, n, v, dark, texelFetch(tops, ivec2(w, 0), 0).r * deep / cell + 0.01, spot, 1.8 * cell);
  if (easy > 0.0) lit_ *= mix(1.0, 0.24 / max(dot(lit_, vec3(0.2126, 0.7152, 0.0722)), 0.02), 0.85 * easy * smoothstep(0.0, 0.25, way));      // its own colour, the wall's middle brightness
  o = vec4(tamed(lit_), 1.0);
}
#endif
""") % dict(H=GRID // 2, G=GRID)
OVER_FS = """#version 330
uniform sampler2D top_; out vec4 o; void main(){ o = texelFetch(top_, ivec2(gl_FragCoord.xy), 0); }"""


class ModelStore:
    """The one 3D model whose height is used: read and prepared in a thread, sent to the graphics card once."""

    def __init__(self, folder):
        self.folder, self.lock = folder, threading.Lock()
        self.name, self._got, self._busy, self.error = None, None, False, ""

    def want(self, name):
        with self.lock:
            if name == self.name or self._busy:
                return
            self.name, self._busy, self.error = name, True, ""
        threading.Thread(target=self._read, args=(name,), name="wall-model", daemon=True).start()

    def _read(self, name):
        from .. import meshes
        try:
            m = meshes.load_glb(meshes.path_of(self.folder, meshes.model_id(name)), max_triangles=300000)
            got = np.asarray(m.positions, np.float32).reshape(-1, 3)
            col = np.asarray(m.colors, np.float32).reshape(-1, 3)
            if not len(col) or np.ptp(col, axis=0).max() < 0.02:      # one colour all over says nothing: plain stone
                col = np.broadcast_to(np.float32(STONE), got.shape)
            glow = np.zeros(len(got), np.float32) if m.glows is None else (np.asarray(m.glows).reshape(-1, 3).max(1) > 0.05).astype(np.float32)
            got = np.concatenate([got, np.clip(col, 0.015, 1), glow[:, None]], 1)
        except Exception as ex:                                       # noqa: BLE001  a missing model leaves the wall flat, and says so
            got, self.error = None, f"{type(ex).__name__}: {ex}"[:200]
        with self.lock:
            self._got, self._busy = (name, got), False

    def ready(self):
        with self.lock:
            g, self._got = self._got, None
            return g


def _bound(ctx):
    """The frame that is being drawn; None when there is none, or when it was released while it was bound."""
    f = ctx.fbo
    return f if f is not None and hasattr(f.mglo, "use") else ctx.screen


def programs(ctx):
    """What walls are drawn with. Several walls may share them; whoever made them releases them after the last wall."""
    return (ctx.program(vertex_shader=_FULL, fragment_shader=HEIGHT_FS), ctx.program(vertex_shader=_FULL, fragment_shader=PICTURE_FS.replace("%s", "")),
            ctx.program(vertex_shader=MODEL_VS, fragment_shader=MODEL_FS), ctx.program(vertex_shader=_FULL, fragment_shader=TOPS_FS))


class Blocks:
    """The drawing part, one for a window's context. `draw` gives the texture with the blocks as light. shared: `programs`, when several walls use them."""

    def __init__(self, ctx, models_dir=None, shared=None):
        import moderngl
        self.ctx, self.mgl = ctx, moderngl
        back = _bound(ctx)
        self.high, self.show, self.solid, self.top = made = shared or programs(ctx)
        self.own = () if shared else made
        self.top_vao = ctx.vertex_array(self.top, [])
        self.high_vao, self.show_vao = ctx.vertex_array(self.high, []), ctx.vertex_array(self.show, [])
        make = lambda size, dtype: ctx.texture(size, 1, dtype=dtype)
        self.fields = [make((GRID * WALLS, GRID), "f4") for _ in (0, 1)]
        self.paints = [ctx.texture((GRID * WALLS, GRID), 4, dtype="f2") for _ in (0, 1)]
        self.field_fbos = [ctx.framebuffer([t, p]) for t, p in zip(self.fields, self.paints)]
        for f in self.field_fbos:
            f.clear()
        self.tops = make((WALLS, 1), "f4")
        self.tops_fbo = ctx.framebuffer([self.tops])
        self.grits = ctx.texture((256, 256), 1, np.random.default_rng(5).random((256, 256)).astype("f2").tobytes(), dtype="f2")
        self.grits.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.cast = CAST                                              # a bake has time for a larger one (stage.bake.scene)
        self.trans = None                                             # what the transition needs besides, made when the first one runs
        for t in (*self.fields, *self.paints, self.tops):
            t.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.relief = make((MODEL, MODEL), "f2")
        self.relief.repeat_x = self.relief.repeat_y = False
        self.stones = ctx.texture((MODEL, MODEL), 4)
        self.stones.repeat_x = self.stones.repeat_y = False
        self.relief_fbo = ctx.framebuffer([self.relief, self.stones], ctx.depth_renderbuffer((MODEL, MODEL)))
        self.relief_fbo.clear()
        self.models = ModelStore(models_dir) if models_dir else None
        self.mesh, self.now, self.target, self.first = None, 0, None, None
        if back is not None:                                          # clearing binds: leave the frame that is being drawn as it was
            back.use()

    def release(self):
        if self.trans is not None:
            self.trans.release()
            self.trans = None
        for o in (self.top_vao, self.tops_fbo, self.tops, self.grits, self.high_vao, self.show_vao, *self.own, *self.field_fbos, *self.fields, *self.paints, self.relief_fbo, self.relief, self.stones, *(self.mesh or ()), *(self.target or ())[1:], *(self.first or ())[1:]):
            o.release()
        self.mesh = self.target = self.first = None

    def _model(self, name, turn, tip):
        got = self.models.ready() if self.models else None
        if self.models and name:
            self.models.want(name)
        if got is not None:
            for o in self.mesh or ():
                o.release()
            self.mesh = None
            if got[1] is not None and len(got[1]):
                vbo = self.ctx.buffer(got[1].tobytes())
                self.mesh = (self.ctx.vertex_array(self.solid, [(vbo, "3f 4f", "pos", "stone")]), vbo)
        self.relief_fbo.use()
        self.ctx.viewport = (0, 0, MODEL, MODEL)
        self.relief_fbo.clear(0, 0, 0, 0, depth=1.0)
        if self.mesh:
            self.solid["turn"].value = (math.cos(turn), math.sin(turn), math.cos(tip), math.sin(tip))
            if "size" in self.solid:
                self.solid["size"].value = 1.0
            self.ctx.enable(self.mgl.DEPTH_TEST)
            self.mesh[0].render(self.mgl.TRIANGLES)
            self.ctx.disable(self.mgl.DEPTH_TEST)
        self.relief.build_mipmaps()
        self.stones.build_mipmaps()
        self.stones.filter = (self.mgl.LINEAR_MIPMAP_LINEAR, self.mgl.LINEAR)
        self.relief.filter = (self.mgl.LINEAR_MIPMAP_LINEAR, self.mgl.LINEAR)

    @staticmethod
    def _set(prog, **values):
        if prog.extra is None:
            prog.extra = {k: prog[k] for k in prog}                      # (`k in prog` goes through all its names each time)
        for k, v in values.items():
            u = prog.extra.get(k)
            if u is not None:
                if isinstance(v, np.ndarray):
                    u.write(v.astype("f4").tobytes()[:4 * u.dimension * u.array_length])      # (a driver may keep less of an array than was written down, when the rest is never read)
                else:
                    u.value = v

    def draw(self, g, size, s, picture=None, run=None):
        """g: Geometry. size: of the window. s: dict of what `settings` gives. picture: the show's texture, for the shape `picture`. run: a running
        `blocks` transition (stage.walltrans.Run.frame). Gives a texture: the light, and in alpha how much of the scene behind it hides (all, without a run)."""
        ctx = self.ctx
        back = _bound(ctx)
        ctx.disable(self.mgl.BLEND)
        W = lambda k: np.concatenate([np.stack([w[k] for w in g.walls]), np.zeros((WALLS - len(g.walls), 3))])
        walls = dict(wn=W(0), wa=W(1), wu=W(2), wv=W(3), walls=len(g.walls), cell=s["cell"])
        if s["shape"] == 2:
            self._model(s["model"], s["turn"], s["tip"])
        eye = np.asarray(s["eye"], float)
        ahead, right, up = _view(g, eye)
        a, b = self.now, 1 - self.now
        self.fields[a].use(0)
        self.relief.use(1)
        self.stones.use(4)
        self.paints[a].use(3)
        if picture is not None:
            picture.use(2)
        push = s["push"]
        self._set(self.high, before=0, model=1, picture=2, painted=3, stones=4, tone=s["tone"], colours=s["colours"], shape=s["shape"] if s["shape"] != 3 or picture is not None else 0, eye_=tuple(eye), mid=tuple(s.get("mid", g.middle)), right=tuple(right), up=tuple(up),
                  ahead=tuple(ahead), place=(*s["place"][:3], push), look=s["look"], wave=s["wave"], wave_too=s["wave_too"], rings=np.array(s["rings"]), ease=s["ease"], lens=(g.focal, *g.centre, 1.0 / g.size[0]),
                  tall=g.size[1] / g.size[0], seam=1.5 * s["cell"], **(s.get("touches") or dict(touches=0)), **walls)
        self._quad(self.high_vao, self.field_fbos[b], (GRID * WALLS, GRID))
        self.now = b
        heights = self.fields[b]
        if run is not None:
            if self.trans is None:
                self.trans = _Trans(self)
            heights = self.trans.before(g, s, run, heights)
        heights.use(0)
        self.top["heights"].value = 0
        self._quad(self.top_vao, self.tops_fbo, (WALLS, 1))
        if self.target is None or self.target[0] != size:
            for o in (self.target or ())[1:]:
                o.release()
            t = ctx.texture(size, 4)
            t.repeat_x = t.repeat_y = False
            self.target = (size, ctx.framebuffer([t]), t)
        heights.use(0)
        self.paints[b].use(1)
        self.tops.use(4)
        self.grits.use(10)
        same = dict(heights=0, painted=1, tops=4, first=5, grits=10, stand=s["stand"], around=push if s["shape"] in (1, 2) else 0.0, lens=(g.focal, *g.centre, g.size[0] / size[0]), rows=float(size[1]), eye_=tuple(eye), depth=s["depth"], gap=s["gap"], metal=s["metal"],
                    amb=s["amb"], lamp=np.array(s["lamps"]), light=np.array(s["lights"]), tone=s["tone"], aim=s["aim"], rays=s["rays"], easy=s.get("easy", 0.0), hollow=s.get("hollow", 0.0), joints=s.get("joints", 0.0), missing=s.get("missing", 0.0), **walls)
        if run is None:
            self.twice(self.show, self.show_vao, self.target[1], size, same)
        else:
            self.trans.draw(g, size, s, run, same, self.fields[b], self.target)
        if back is not None:
            back.use()
        return self.target[2]

    def twice(self, prog, vao, fbo, size, same, far=False):
        """The picture; with two samples a pixel the second one only where there is an edge, which looks the same and costs far less."""
        if same["rays"] == 2:
            if self.first is None or self.first[0] != (size, far):
                for o in (self.first or ())[1:]:
                    o.release()
                ts = [self.ctx.texture(size, 4, dtype="f2")] + ([self.ctx.texture(size, 1, dtype="f4")] if far else [])
                for t in ts:
                    t.filter, t.repeat_x, t.repeat_y = (self.mgl.NEAREST, self.mgl.NEAREST), False, False
                self.first = ((size, far), self.ctx.framebuffer(ts), *ts)
            self._set(prog, stage_=1, far1=9, **same)
            self._quad(vao, self.first[1], size)
            self.first[2].use(5)
            if far:
                self.first[3].use(9)
            prog["stage_"].value = 2
        else:
            self._set(prog, stage_=0, far1=9, **same)
        self._quad(vao, fbo, size)

    def flat(self):
        """Every block back in the wall, at once: before a wall that was not there is built."""
        back = _bound(self.ctx)
        for f in self.field_fbos:
            f.clear()
        if back is not None:
            back.use()

    def warm(self, room, g, size):
        """Make what a transition needs: programs, pictures, the plan of the flights, the model. Draws one frame nobody sees."""
        run = dict(phase=0.15, shows=False, soft=0.35, x=0.0, y=0.0, dir=1)
        self.draw(g, size, settings(room.values, g, room.t, 0.0, room.beat, model=room.model, run=run), None, run=run)
        self.flat()

    def _quad(self, vao, fbo, size):
        fbo.use()
        self.ctx.viewport = (0, 0, *size)
        vao.render(self.mgl.TRIANGLES, vertices=3)


CAST = 1024                    # the shadow picture's side
MOST = 9000                    # blocks in flight at once


class _Trans:
    """The transition's own drawing: which blocks are there, those in flight (real boxes), and their shadows."""

    def __init__(self, blocks):
        self.b, self.ctx, self.mgl = blocks, blocks.ctx, blocks.mgl
        ctx, D = self.ctx, "#define TRANS\n"
        self.show = ctx.program(vertex_shader=_FULL, fragment_shader=PICTURE_FS.replace("%s", D))
        self.fly = ctx.program(vertex_shader=FLY_VS.replace("%s", D), fragment_shader=FLY_FS.replace("%s", D))
        self.lampp = ctx.program(vertex_shader=FLY_VS.replace("%s", D + "#define LAMP\n"), fragment_shader=FLY_FS.replace("%s", D + "#define LAMP\n"))
        self.mask = ctx.program(vertex_shader=_FULL, fragment_shader=THERE_FS)
        self.over = ctx.program(vertex_shader=_FULL, fragment_shader=OVER_FS)
        self.show_vao, self.mask_vao, self.over_vao = (ctx.vertex_array(p, []) for p in (self.show, self.mask, self.over))
        self.buf = ctx.buffer(reserve=MOST * 16)
        self.fly_vao, self.lamp_vao = (ctx.vertex_array(p, [(self.buf, "4f/i", "one_")]) for p in (self.fly, self.lampp))
        near = (self.mgl.NEAREST, self.mgl.NEAREST)
        self.there = ctx.texture((GRID * WALLS, GRID), 1)
        self.field = ctx.texture((GRID * WALLS, GRID), 1, dtype="f4")
        self.cast = ctx.texture((blocks.cast, blocks.cast), 1, dtype="f4")
        for t in (self.there, self.field, self.cast):
            t.filter, t.repeat_x, t.repeat_y = near, False, False
        self.field_fbo = ctx.framebuffer([self.field])
        self.cast_fbo = ctx.framebuffer([self.cast], ctx.depth_renderbuffer((blocks.cast, blocks.cast)))
        self.sized, self.flights, self.key = None, None, None

    def release(self):
        for o in (self.show_vao, self.mask_vao, self.over_vao, self.fly_vao, self.lamp_vao, self.buf, self.show, self.fly, self.lampp, self.mask, self.over,
                  self.field_fbo, self.cast_fbo, self.there, self.field, self.cast, *((self.sized or ())[1:])):
            o.release()

    def before(self, g, s, run, heights):
        """The heights with what is missing marked."""
        eye = tuple(np.round(np.asarray(s["eye"], float), 4))
        at = tuple(np.round(s["place"][:2], 3)) if s["shape"] in (1, 2) else None
        key = (id(g), eye, round(s["cell"], 5), at, round(run["x"], 3), round(run["y"], 3), round(run["soft"], 3))
        if key != self.key:
            self.key, self.flights = key, Flights(g, s["eye"], s["cell"], at, (run["x"], run["y"]), run["soft"])
        self.there.write(self.flights.there(run["phase"]).tobytes())
        heights.use(0)
        self.there.use(1)
        self.b._set(self.mask, heights=0, there=1)
        self.b._quad(self.mask_vao, self.field_fbo, self.field.size)
        return self.field

    def _sized(self, size, target):
        if self.sized is None or self.sized[0] != (size, target[2].glo):
            for o in (self.sized or ())[1:]:
                o.release()
            ctx = self.ctx
            far = ctx.texture(size, 1, dtype="f4")
            far.filter = (self.mgl.NEAREST, self.mgl.NEAREST)
            fbo = ctx.framebuffer([target[2], far])
            many = min(4, int(ctx.max_samples))
            ca, za = ctx.renderbuffer(size, 4, samples=many), ctx.depth_renderbuffer(size, samples=many)
            one = ctx.texture(size, 4)
            self.sized = ((size, target[2].glo), fbo, far, ctx.framebuffer([ca], za), ca, za, ctx.framebuffer([one]), one)
        return self.sized[1:]

    def draw(self, g, size, s, run, same, full, target):
        ctx, mgl, b = self.ctx, self.mgl, self.b
        fbo, far, many, _, _, one_fbo, one = self._sized(size, target)
        fly = self.flights.flying(run["phase"])[:MOST]
        castM = _lamp_matrix(np.array(s["lamps"][0], float), np.array(s["aim"][:3], float))
        same = dict(same, casts=1.0 if len(fly) else 0.0, cast_=6, castM=castM.T, rest=1.0 if _wt.SWEEP <= run["phase"] < _wt.BREAK else 0.0, full_=7, up_=tuple(g.axes[1]), frame_=(*g.size, 0.0, 0.0), far_=8)
        try:
            if len(fly):
                self.buf.write(fly.tobytes())
                full.use(7)
                ctx.enable(mgl.DEPTH_TEST)
                self.cast_fbo.use()
                ctx.viewport = (0, 0, b.cast, b.cast)
                self.cast_fbo.clear(1e3, 1e3, 1e3, 1e3, depth=1.0)
                b._set(self.lampp, **same)
                self.lamp_vao.render(mgl.TRIANGLES, vertices=36, instances=len(fly))
                ctx.disable(mgl.DEPTH_TEST)
            self.cast.use(6)
            b.twice(self.show, self.show_vao, fbo, size, same, far=True)
            if len(fly):
                far.use(8)
                ctx.enable(mgl.DEPTH_TEST)
                many.use()
                ctx.viewport = (0, 0, *size)
                many.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
                b._set(self.fly, **same)
                eye = np.asarray(s["eye"], float)
                single = np.abs(eye).max() < 1e-6                              # from the projector's own place all walls share one picture
                for k in range(1 if single else len(g.walls)):
                    b._set(self.fly, dest=k, single=float(single))
                    self.fly_vao.render(mgl.TRIANGLES, vertices=36, instances=len(fly))
                ctx.disable(mgl.DEPTH_TEST)
                ctx.copy_framebuffer(one_fbo, many)
                one.use(9)
                self.over["top_"].value = 9
                ctx.enable(mgl.BLEND)
                ctx.blend_func = (mgl.ONE, mgl.ONE_MINUS_SRC_ALPHA)
                b._quad(self.over_vao, target[1], size)
        finally:
            ctx.disable(mgl.BLEND)
            ctx.disable(mgl.DEPTH_TEST)
            ctx.blend_func = mgl.DEFAULT_BLENDING


def _lamp_matrix(at, to, wide=2.6):
    """Clip space of a very wide picture from the lamp towards what it lights."""
    f = to - at
    f = f / np.linalg.norm(f)
    r = np.cross(f, [0.0, 1.0, 0.0] if abs(f[1]) < 0.9 else [1.0, 0.0, 0.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    M = np.stack([np.append(r / wide, -(r @ at) / wide), np.append(u / wide, -(u @ at) / wide), np.zeros(4), np.append(f, -(f @ at))])
    return M


def _colour(h):
    return np.array([0.5 + 0.5 * math.cos(6.28318531 * (h + k)) for k in (0.0, 0.33, 0.67)])


def _aimed(g, eye, x, y):
    """The spot of the walls where the shape is, as the viewer sees it: the lamps look there."""
    ahead, right, up = _view(g, eye)
    d = ahead + x * right + y * up
    best = np.inf
    for n, p, _, _ in g.walls:
        if d @ n < -1e-6:
            t = ((p - eye) @ n) / (d @ n)
            best = t if 0 < t < best else best
    return eye + d * best if np.isfinite(best) else g.middle


def settings(v, g, t, dt, beat, calm=False, model="", rays=2, run=None, rise=1.0):
    """The numbers of one frame from the controls (`room.State.values`, by name), the clock and what the music does."""
    eye = viewer(g, v["room_seen"], v["room_vx"], v["room_vy"], v["room_vz"])
    ramp = 1.0 if run is None else _wt._smooth((run["phase"] - _wt.SWEEP + 0.04) / (_wt.BREAK - _wt.SWEEP - 0.02))
    push = 1.0 if run is None or run["shows"] else ramp
    rise = rise if run is None else rise + (1.0 - rise) * ramp                    # a transition that finds a flat wall pushes the shape out
    depth = v["room_depth"] * rise * (1.0 + 0.55 * beat["bass"] + 0.25 * beat["level"])
    A = g.axes
    m = _aimed(g, eye, v["room_px"], v["room_py"])
    side, high = v["room_light_x"], v["room_light_y"]
    out = max(0.26, 1.3 * depth + 0.16)                                # always before the furthest block, or a loud beat would push the face into the dark
    sway = 0.10 * math.sin(t * rate(t, 0.37))
    lamps = [m + A[0] * (0.75 * side + sway) + A[1] * (0.60 * high) + A[2] * out, m - A[0] * (0.80 * side + 0.7 * sway) - A[1] * (0.35 * high) + A[2] * 0.9 * out]
    h = v["room_hue"]
    warm, cold = np.array([1.0, 0.62, 0.32]), np.array([0.22, 0.46, 1.0])
    if h > 0.004:
        warm, cold = 0.25 + 0.75 * _colour(h), 0.15 + 0.85 * _colour(h + 0.5 * v["room_range"])
    power = 2.3 * (0.6 + 1.54 * out) * v["room_strength"] * (0.80 + 0.55 * beat["level"] + 0.15 * beat["bass"])
    blink = math.exp(-((((t * rate(t, 0.11, 1.0)) % 1.0) - 0.5) / 0.016) ** 2) if v["room_blink"] > 0.02 else 0.0
    open_ = max(0.03, 1.0 - 0.97 * blink)
    look = (0.30 * math.sin(t * rate(t, 0.61)) * math.cos(t * rate(t, 0.13)), 0.11 * math.sin(t * rate(t, 0.83) + 1.0), open_, 0.17 - 0.05 * beat["bass"])
    if v["room_watch"] > 0.75:
        look = (0.36 * (2 * v["room_x"] - 1), 0.16 * (2 * v["room_y"] - 1), *look[2:])
    up, down = (CALM_S, CALM_S) if calm else (TURN_S, TURN_S) if int(round(v["room_shape"])) == 2 else (RISE_S, FALL_S)
    return dict(push=push, eye=eye, cell=v["room_block"], depth=depth, gap=0.5 * v["room_gap"], metal=v["room_metal"], amb=0.035 + 0.02 * beat["level"], shape=int(round(v["room_shape"])), model=model,
                stand=v["room_stand"], colours=v["room_colours"], turn=swing(t, v["room_turn"], math.degrees(0.30)) + math.pi * v.get("room_front", 0.0), tip=0.06, place=(v["room_px"], v["room_py"], v["room_big"], 1.0),
                look=look, wave=(0.34 * v["room_ripple"], 26.0, t * rate(t, 2.2), beat["bass"]), wave_too=rate(t, 2.2 * 0.31) / max(rate(t, 2.2), 1e-6) if getattr(t, "loop", 0.0) else 0.31, rings=beat["rings"], ease=(1 - math.exp(-dt / up), 1 - math.exp(-dt / down)),
                aim=(*m, 0.62 + 0.9 * v["room_big"] * (1 if v["room_shape"] >= 0.5 else 2)), lamps=lamps, lights=[warm * power, cold * power * v["room_light2"]], tone=tuple(np.array(STONE) * (1 - v["room_metal"]) + np.array([0.95, 0.72, 0.38]) * v["room_metal"]), rays=rays)
