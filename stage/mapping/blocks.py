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

from .facing import swing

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
uniform vec2 rings[%(P)d];
uniform vec2 ease;             // how far a block goes to its goal this frame: up, down
uniform vec4 lens;             // focal, centre, 1 / width of the projector's picture
uniform float tall;            // height / width of it
uniform float seam;            // near another wall blocks stay flat, so that they do not run into it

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
  float now_ = shape == 1 || shape == 2 ? smoothstep(0.02, 0.10, lift) : 0.0;
  vec3 stone = tone;
  if (shape == 2 && now_ > 0.0) { vec2 uv = s * 0.5 + 0.5; vec4 st = textureLod(stones, uv, 0.8); stone = st.rgb;
    if (st.a > 0.45) stone = 1.0 + 1.6 * stone; stone = mix(tone, stone, colours); }
  lift *= place.w;
  float far = length(c - mid), clear = 1.0 - 0.85 * smoothstep(0.02, 0.25, lift);
  float swell = 0.5 + 0.5 * sin(far * wave.y - wave.z) * (0.75 + 0.25 * sin(c.x * 5.0 + c.y * 3.0 + wave.z * 0.31));
  lift += (wave.x * (0.55 + 0.9 * wave.w) * swell) * clear;
  for (int i = 0; i < %(P)d; i++) { float r = rings[i].x * 0.62; lift += rings[i].y * 0.55 * exp(-pow((far - r) / 0.085, 2.0)) * exp(-rings[i].x * 1.3); }
  lift += 0.05 * hash(ij + float(w) * 31.0);                                     // no two blocks quite alike
  float free = 1.0;
  for (int i = 0; i < walls; i++) if (i != w) free = min(free, smoothstep(0.0, seam, dot(c - wa[i], wn[i])));
  lift = clamp(lift, 0.0, 1.35) * free;
  float was = texelFetch(before, at, 0).r;
  o = was + (lift - was) * (lift > was ? ease.x : ease.y);
  vec4 had = texelFetch(painted, at, 0);
  here = had + (vec4(now_ > 0.01 ? stone : had.rgb, now_) - had) * ease.x;
}
""" % dict(P=PUSHES, G=GRID)

TOPS_FS = """#version 330
out float o; uniform sampler2D heights;                                         // the highest block of each wall: rays start no higher than that
void main(){ int w = int(gl_FragCoord.x); float m = 0.0;
  for (int y = 0; y < %(G)d; y++) for (int x = 0; x < %(G)d; x++) m = max(m, texelFetch(heights, ivec2(x + w * %(G)d, y), 0).r);
  o = m; }""" % dict(G=GRID)

PICTURE_FS = "#version 330\n" + _HASH + _WALLS + """
out vec4 o;
uniform sampler2D heights, painted, tops;
uniform float stand;           // how far the blocks round the shape go dark
uniform vec4 lens;             // focal, centre, projector px per pixel of this picture
uniform float rows;            // of this picture
uniform vec3 eye_;
uniform float depth, gap, metal, amb;
uniform vec3 lamp[2], light[2]; uniform vec3 tone; uniform vec4 aim;      // the middle of the light and how far it reaches
uniform int rays;              // samples a pixel
uniform float around;          // 1 when there is a shape that the rest must make room for
const float NONE = -1.0;
float deep;                    // how far the blocks of this wall push: never near the viewer, or a wall seen from close by would hide itself

float top(int w, ivec2 c){
  if (abs(c.x) >= %(H)d || abs(c.y) >= %(H)d) return 0.0;
  return texelFetch(heights, ivec2(c.x + %(H)d + w * %(G)d, c.y + %(H)d), 0).r * deep;
}
// Follows p + d t through the blocks of one wall. p, d: (along, up, out) in blocks, heights too. Gives t, and which side was hit: 0 the top, 1 along, 2 up; 3 the ground
// between them; -1 out of reach.
float walk(int w, vec3 p, vec3 d, float high, int most, out ivec2 cell_, out int side){
  cell_ = ivec2(floor(p.xy)); side = -1;
  ivec2 to = ivec2(d.x < 0.0 ? -1 : 1, d.y < 0.0 ? -1 : 1);
  vec2 inv = 1.0 / vec2(abs(d.x) < 1e-6 ? 1e-6 : d.x, abs(d.y) < 1e-6 ? 1e-6 : d.y);
  vec2 next = (vec2(cell_) + vec2(d.x < 0.0 ? 0.0 : 1.0, d.y < 0.0 ? 0.0 : 1.0) - p.xy) * inv, one = abs(inv);
  float t = 0.0;
  for (int i = 0; i < most; i++) {
    float h = top(w, cell_) / cell, out_ = min(next.x, next.y);
    vec2 a = (vec2(cell_) + gap - p.xy) * inv, b = (vec2(cell_) + 1.0 - gap - p.xy) * inv, lo = min(a, b), hi = max(a, b);
    float in0 = max(max(lo.x, lo.y), t), in1 = min(hi.x, hi.y);
    if (in1 > in0) {
      float z0 = p.z + d.z * in0;
      if (z0 < h) { if (in0 > t || i > 0) { side = lo.x > lo.y ? 1 : 2; return in0; } }
      else if (d.z < 0.0) { float tt = (h - p.z) / d.z; if (tt <= in1) { side = 0; return tt; } }
    }
    if (d.z < 0.0) { float g = (-0.35 - p.z) / d.z; if (g < out_) { side = 3; return g; } }
    t = out_;
    if (d.z > 0.0 && p.z + d.z * t > high) return NONE;
    if (next.x < next.y) { cell_.x += to.x; next.x += one.x; } else { cell_.y += to.y; next.y += one.y; }
  }
  return NONE;
}
float reach(int w){ return min(depth, 0.32 * max(dot(eye_ - wa[w], wn[w]), 0.0)); }
vec3 shade(vec2 px){
  vec3 d = vec3((px * lens.w - lens.yz) / lens.x, 1.0);
  float best = 1e9; int w = -1;
  for (int i = 0; i < walls; i++) { float s = dot(d, wn[i]); if (s < -1e-5) { float t = dot(wa[i], wn[i]) / s; if (t > 0.0 && t < best) { best = t; w = i; } } }
  if (w < 0) return vec3(0.0);
  vec3 spot = d * best, r = normalize(spot - eye_), v, p; ivec2 c; int side; float t = NONE, ends = length(spot - eye_) + 1e-4, high; int own_wall = w;
  if (dot(r, wn[w]) > -0.004) return vec3(0.0);
  for (int k = 0; k < walls; k++) {                                            // what stands out from one wall may hide a part of another
    int i = (own_wall + k) %% walls; vec3 vi = vec3(dot(r, wu[i]), dot(r, wv[i]), dot(r, wn[i])); float he = dot(eye_ - wa[i], wn[i]);
    if (vi.z > -0.004) continue;
    deep = reach(i); float hi = texelFetch(tops, ivec2(i, 0), 0).r * deep / cell + 0.01, s0 = max((he - hi * cell) / -vi.z, 0.0);     // from where the highest block could begin
    if (s0 >= ends) continue;
    vec3 q = eye_ + r * s0 - wa[i], pi = vec3(dot(q, wu[i]), dot(q, wv[i]), dot(q, wn[i])) / cell; ivec2 ci; int si;
    float ti = walk(i, pi, vi, hi, 72, ci, si);
    if (i == own_wall && ti < 0.0) { ti = pi.z / -vi.z; ci = ivec2(floor((pi + vi * ti).xy)); si = 0; }     // never a hole
    if (ti < 0.0 || (i != own_wall && (si == 3 || s0 + ti * cell >= ends))) continue;
    ends = s0 + ti * cell; w = i; v = vi; p = pi; c = ci; side = si; t = ti; high = hi;
  }
  deep = reach(w);
  vec3 h = p + v * t;
  vec2 in_ = h.xy - vec2(c), away = min(in_ - gap, 1.0 - gap - in_);              // where on the block, and how far from its edges
  float own = hash(vec2(c) + float(w) * 17.0), tall_ = top(w, c) / cell;
  vec3 n = side == 1 ? vec3(-sign(v.x), 0, 0) : side == 2 ? vec3(0, -sign(v.y), 0) : vec3(0, 0, 1);
  float dark = 1.0;
  if (side == 0) {                                                             // worn edges catch the light
    vec2 e = smoothstep(0.075, 0.0, away) * sign(in_ - 0.5); n = normalize(vec3(e * 0.8, 1.0));
    float near_ = 0.0; for (int i = 0; i < 4; i++) { ivec2 o_ = ivec2(i == 0 ? 1 : i == 1 ? -1 : 0, i == 2 ? 1 : i == 3 ? -1 : 0);
      float over = top(w, c + o_) / cell - tall_, d_ = i < 2 ? (i == 0 ? 1.0 - in_.x : in_.x) : (i == 2 ? 1.0 - in_.y : in_.y); near_ += clamp(over, 0.0, 1.0) * exp(-d_ * 3.2); }
    dark = 1.0 / (1.0 + 1.1 * near_);
  } else if (side == 3) dark = 0.05;
  else { ivec2 o_ = side == 1 ? ivec2(-int(sign(v.x)), 0) : ivec2(0, -int(sign(v.y))); dark = 0.30 + 0.70 * smoothstep(0.0, 0.9, h.z - top(w, c + o_) / cell);
         n = normalize(n + vec3(0, 0, 0.7) * smoothstep(0.09, 0.0, tall_ - h.z)); }
  // stone: grain, pits and a tint of its own for each block; metal: brushed
  vec2 f = side == 0 || side == 3 ? h.xy : side == 1 ? h.yz : h.xz; f += own * 37.0;
  float grain = noise(f * 9.0) * 0.55 + noise(f * 23.0) * 0.30 + noise(f * 61.0) * 0.15;
  vec2 bump = vec2(noise(f * 23.0 + vec2(0.08, 0)) - noise(f * 23.0 - vec2(0.08, 0)), noise(f * 23.0 + vec2(0, 0.08)) - noise(f * 23.0 - vec2(0, 0.08)));
  n = normalize(n + (side == 0 ? vec3(bump, 0) : side == 1 ? vec3(0, bump) : vec3(bump.x, 0, bump.y)) * 0.55 * (1.0 - 0.7 * metal));
  vec3 paint = tone * (0.62 + 0.38 * own) * mix(0.60 + 0.62 * grain, 0.88 + 0.16 * noise(f * vec2(2.0, 90.0)), metal);
  vec4 is = abs(c.x) >= %(H)d || abs(c.y) >= %(H)d ? vec4(0.0) : texelFetch(painted, ivec2(c.x + %(H)d + w * %(G)d, c.y + %(H)d), 0);
  vec3 shine_ = max(is.rgb - 1.0, 0.0) * is.a;                                 // parts of the model that glow by themselves
  paint *= mix(vec3(1.0), min(is.rgb, 1.0) / tone, is.a);
  paint *= mix(1.0, 0.30, stand * around * (1.0 - is.a));                         // the shape itself stays plain stone: only lamps and shadows may model it
  float pool = exp(-pow(length(spot - aim.xyz) / aim.w, 2.0));                  // what matters stands in the light, the rest of the room stays dark
  vec3 sum = paint * amb * dark * (0.35 + 0.65 * pool) + shine_ * (0.5 + 0.5 * dark);
  for (int i = 0; i < 2; i++) {
    if (dot(light[i], light[i]) < 1e-8) continue;
    vec3 lq = lamp[i] - wa[w], lp = vec3(dot(lq, wu[w]), dot(lq, wv[w]), dot(lq, wn[w])) / cell, to = lp - h; float far = length(to); to /= far;
    float face = dot(n, to); if (face <= 0.0 || to.z <= 0.0) continue;
    ivec2 c2; int s2; vec3 from = h + (side == 0 ? vec3(0, 0, 0.004) : side == 1 ? vec3(-sign(v.x), 0, 0) * 0.004 : side == 2 ? vec3(0, -sign(v.y), 0) * 0.004 : vec3(0, 0, 0.004));
    float blocked = walk(w, from, to, high, 56, c2, s2);
    if (blocked >= 0.0 && blocked < far) continue;
    vec3 half_ = normalize(to - v); float fall = 1.0 / (0.22 + 3.2 * pow(far * cell, 2.0));
    float shine = pow(max(dot(n, half_), 0.0), mix(18.0, 60.0, metal)) * mix(0.10, 2.4, metal);
    sum += light[i] * fall * pool * (paint * face * mix(1.0, 0.28, metal) + mix(vec3(1.0), paint * 1.5, metal) * shine) * mix(dark, 1.0, 0.35);
  }
  return sum;
}
void main(){
  vec2 px = vec2(gl_FragCoord.x, rows - gl_FragCoord.y);
  vec3 c = vec3(0.0);
  if (rays <= 1) c = shade(px);
  else for (int i = 0; i < rays; i++) { vec2 j = rays == 2 ? (i == 0 ? vec2(0.25, -0.25) : vec2(-0.25, 0.25)) : vec2(i == 0 ? -0.125 : i == 1 ? 0.375 : i == 2 ? 0.125 : -0.375, i == 0 ? -0.375 : i == 1 ? -0.125 : i == 2 ? 0.375 : 0.125);
    vec3 s = shade(px + j); c += s / (1.0 + max(s.r, max(s.g, s.b))); }        // each sample tamed first, or bright edges would still be jagged
  if (rays > 1) { c /= float(rays); c = c / max(1.0 - max(c.r, max(c.g, c.b)), 0.02); }
  c = 1.0 - exp(-c * 1.9);
  c = pow(c, vec3(1.0 / 2.2));
  o = vec4(mix(c, c * c * (3.0 - 2.0 * c), 0.75), 1.0);                         // hard contrast: a projector cannot make black, so the dark must be dark
}
""" % dict(H=GRID // 2, G=GRID)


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


class Blocks:
    """The drawing part, one for a window's context. `draw` gives the texture with the blocks as light."""

    def __init__(self, ctx, models_dir=None):
        import moderngl
        self.ctx, self.mgl = ctx, moderngl
        back = _bound(ctx)
        self.high = ctx.program(vertex_shader=_FULL, fragment_shader=HEIGHT_FS)
        self.show = ctx.program(vertex_shader=_FULL, fragment_shader=PICTURE_FS)
        self.solid = ctx.program(vertex_shader=MODEL_VS, fragment_shader=MODEL_FS)
        self.top = ctx.program(vertex_shader=_FULL, fragment_shader=TOPS_FS)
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
        for t in (*self.fields, *self.paints, self.tops):
            t.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.relief = make((MODEL, MODEL), "f2")
        self.relief.repeat_x = self.relief.repeat_y = False
        self.stones = ctx.texture((MODEL, MODEL), 4)
        self.stones.repeat_x = self.stones.repeat_y = False
        self.relief_fbo = ctx.framebuffer([self.relief, self.stones], ctx.depth_renderbuffer((MODEL, MODEL)))
        self.relief_fbo.clear()
        self.models = ModelStore(models_dir) if models_dir else None
        self.mesh, self.now, self.target = None, 0, None
        if back is not None:                                          # clearing binds: leave the frame that is being drawn as it was
            back.use()

    def release(self):
        for o in (self.top_vao, self.top, self.tops_fbo, self.tops, self.high_vao, self.show_vao, self.high, self.show, self.solid, *self.field_fbos, *self.fields, *self.paints, self.relief_fbo, self.relief, self.stones, *(self.mesh or ()), *(self.target or ())[1:]):
            o.release()
        self.mesh = self.target = None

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
        for k, v in values.items():
            if k in prog:
                u = prog[k]
                if isinstance(v, np.ndarray):
                    u.write(v.astype("f4").tobytes())
                else:
                    u.value = v

    def draw(self, g, size, s, picture=None):
        """g: Geometry. size: of the window. s: dict of what `settings` gives. picture: the show's texture, for the shape `picture`."""
        ctx = self.ctx
        back = _bound(ctx)
        ctx.disable(self.mgl.BLEND)
        W = lambda k: np.concatenate([np.stack([w[k] for w in g.walls]), np.zeros((WALLS - len(g.walls), 3))])
        walls = dict(wn=W(0), wa=W(1), wu=W(2), wv=W(3), walls=len(g.walls), cell=s["cell"])
        if s["shape"] == 2:
            self._model(s["model"], s["turn"], s["tip"])
        eye = np.asarray(s["eye"], float)
        ahead = g.middle - eye
        ahead = ahead / np.linalg.norm(ahead)
        right = np.cross(ahead, g.axes[1])
        right /= np.linalg.norm(right)
        up = np.cross(right, ahead)
        a, b = self.now, 1 - self.now
        self.fields[a].use(0)
        self.relief.use(1)
        self.stones.use(4)
        self.paints[a].use(3)
        if picture is not None:
            picture.use(2)
        self._set(self.high, before=0, model=1, picture=2, painted=3, stones=4, tone=s["tone"], colours=s["colours"], shape=s["shape"] if s["shape"] != 3 or picture is not None else 0, eye_=tuple(eye), mid=tuple(g.middle), right=tuple(right), up=tuple(up),
                  ahead=tuple(ahead), place=s["place"], look=s["look"], wave=s["wave"], rings=np.array(s["rings"]), ease=s["ease"], lens=(g.focal, *g.centre, 1.0 / g.size[0]),
                  tall=g.size[1] / g.size[0], seam=1.5 * s["cell"], **walls)
        self.field_fbos[b].use()
        ctx.viewport = (0, 0, GRID * WALLS, GRID)
        self.high_vao.render(self.mgl.TRIANGLES, vertices=3)
        self.now = b
        self.fields[b].use(0)
        self.top["heights"].value = 0
        self.tops_fbo.use()
        ctx.viewport = (0, 0, WALLS, 1)
        self.top_vao.render(self.mgl.TRIANGLES, vertices=3)
        if self.target is None or self.target[0] != size:
            for o in (self.target or ())[1:]:
                o.release()
            t = ctx.texture(size, 4)
            t.repeat_x = t.repeat_y = False
            self.target = (size, ctx.framebuffer([t]), t)
        self.fields[b].use(0)
        self.paints[b].use(1)
        self.tops.use(4)
        self._set(self.show, heights=0, painted=1, tops=4, stand=s["stand"], around=1.0 if s["shape"] in (1, 2) else 0.0, lens=(g.focal, *g.centre, g.size[0] / size[0]), rows=float(size[1]), eye_=tuple(eye), depth=s["depth"], gap=s["gap"], metal=s["metal"], amb=s["amb"],
                  lamp=np.array(s["lamps"]), light=np.array(s["lights"]), tone=s["tone"], aim=s["aim"], rays=s["rays"], **walls)
        self.target[1].use()
        ctx.viewport = (0, 0, *size)
        self.show_vao.render(self.mgl.TRIANGLES, vertices=3)
        if back is not None:
            back.use()
        return self.target[2]


def _colour(h):
    return np.array([0.5 + 0.5 * math.cos(6.28318531 * (h + k)) for k in (0.0, 0.33, 0.67)])


def _aimed(g, eye, x, y):
    """The spot of the walls where the shape is, as the viewer sees it: the lamps look there."""
    ahead = g.middle - eye
    ahead = ahead / np.linalg.norm(ahead)
    right = np.cross(ahead, g.axes[1])
    right /= np.linalg.norm(right)
    d = ahead + x * right + y * np.cross(right, ahead)
    best = np.inf
    for n, p, _, _ in g.walls:
        if d @ n < -1e-6:
            t = ((p - eye) @ n) / (d @ n)
            best = t if 0 < t < best else best
    return eye + d * best if np.isfinite(best) else g.middle


def settings(v, g, t, dt, beat, calm=False, model="", rays=2):
    """The numbers of one frame from the controls (`room.State.values`, by name), the clock and what the music does."""
    eye = viewer(g, v["room_seen"], v["room_vx"], v["room_vy"], v["room_vz"])
    depth = v["room_depth"] * (1.0 + 0.55 * beat["bass"] + 0.25 * beat["level"])
    A = g.axes
    m = _aimed(g, eye, v["room_px"], v["room_py"])
    side, high = v["room_light_x"], v["room_light_y"]
    out = max(0.26, 1.3 * depth + 0.16)                                # always before the furthest block, or a loud beat would push the face into the dark
    sway = 0.10 * math.sin(t * 0.37)
    lamps = [m + A[0] * (0.75 * side + sway) + A[1] * (0.60 * high) + A[2] * out, m - A[0] * (0.80 * side + 0.7 * sway) - A[1] * (0.35 * high) + A[2] * 0.9 * out]
    h = v["room_hue"]
    warm, cold = np.array([1.0, 0.62, 0.32]), np.array([0.22, 0.46, 1.0])
    if h > 0.004:
        warm, cold = 0.25 + 0.75 * _colour(h), 0.15 + 0.85 * _colour(h + 0.5 * v["room_range"])
    power = 2.3 * (0.6 + 1.54 * out) * v["room_strength"] * (0.80 + 0.55 * beat["level"] + 0.15 * beat["bass"])
    blink = math.exp(-((((t * 0.11) % 1.0) - 0.5) / 0.016) ** 2) if v["room_blink"] > 0.02 else 0.0
    open_ = max(0.03, 1.0 - 0.97 * blink)
    look = (0.30 * math.sin(t * 0.61) * math.cos(t * 0.13), 0.11 * math.sin(t * 0.83 + 1.0), open_, 0.17 - 0.05 * beat["bass"])
    if v["room_watch"] > 0.75:
        look = (0.36 * (2 * v["room_x"] - 1), 0.16 * (2 * v["room_y"] - 1), *look[2:])
    up, down = (CALM_S, CALM_S) if calm else (TURN_S, TURN_S) if int(round(v["room_shape"])) == 2 else (RISE_S, FALL_S)
    return dict(eye=eye, cell=v["room_block"], depth=depth, gap=0.5 * v["room_gap"], metal=v["room_metal"], amb=0.035 + 0.02 * beat["level"], shape=int(round(v["room_shape"])), model=model,
                stand=v["room_stand"], colours=v["room_colours"], turn=swing(t, v["room_turn"], math.degrees(0.30)) + math.pi * v.get("room_front", 0.0), tip=0.06, place=(v["room_px"], v["room_py"], v["room_big"], 1.0),
                look=look, wave=(0.34 * v["room_ripple"], 26.0, t * 2.2, beat["bass"]), rings=beat["rings"], ease=(1 - math.exp(-dt / up), 1 - math.exp(-dt / down)),
                aim=(*m, 0.62 + 0.9 * v["room_big"] * (1 if v["room_shape"] >= 0.5 else 2)), lamps=lamps, lights=[warm * power, cold * power * v["room_light2"]], tone=tuple(np.array(STONE) * (1 - v["room_metal"]) + np.array([0.95, 0.72, 0.38]) * v["room_metal"]), rays=rays)
