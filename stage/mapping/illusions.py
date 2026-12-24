"""Optical illusions on a measured room: light that seems to belong to the real things in it.

WHAT THE EYE SHALL BELIEVE
    lamp       Somebody carries a lamp slowly through this room, and I cannot see it: every leaf, stem and fold throws its own shadow, and it moves.

WHAT GOOD MEANS HERE, as things that can be checked (stage.mapping.looking measures them, tests/stage/test_stage_illusions.py asks for them)
    dark ground       at least 45 % of the picture is darker than 4 % of full light: a projector cannot make black, so what is not lit must be left alone
    bright rims       a rim is at least 4 times as bright as the ground beside it, and no more than 2 % of the picture is blown out
    three scales      fine (2 to 6 px), middle (8 to 24 px) and large (40 to 160 px) detail each hold at least 8 % of the picture's variation. For looks with ornament; plain light has the
                      detail of the real things
    little at once    in a sixtieth of a second no more than 12 % of the picture changes by more than 2 % of full light: nothing jumps, nothing swims
    in its place      light ends where the real thing ends: within 2 px; shadows lie where geometry puts them: within 3 px,
                      or within the size to which the shadow enlarges one cell of the scan

HOW THE LAMP WORKS
A projector pixel lights exactly one real spot, and the measurement says where that spot is and which way it faces. So the light that a lamp at any place would throw on it can be worked out, and
the projector gives it that light. What the projector's own light does by itself is taken out first: it falls off with distance and on slanted surfaces, and would give the trick away.

    shadow     the measured surface as a mesh, seen from the lamp: how far each way is free. Leaves are sheets, as they are in life.
    light      for each pixel: is the lamp in view of its spot (a lamp has a size, so shadows get softer the further they fall), how does the spot face it, how far is it

World and lengths as in stage.mapping.forms: the projector's lens is the origin, x right, y down, z forward, 1 is the room's middle distance."""
import math
from typing import NamedTuple

import numpy as np

from .blocks import _FULL, _bound

KINDS = ("lamp",)
JUMP = 0.025                   # share of the distance: neighbours further apart are two surfaces
CAST = 2048                    # the shadow picture's side
WIDE = 3.2                     # the most it sees: tan of half its angle. As a rule it is cut to what there is


class Space(NamedTuple):
    """A measured room for the graphics card: rows from the top, one cell is `step` projector px."""
    form: object               # stage.mapping.forms.Form
    way: object                # float32 (rows, cols, 4): the way each spot faces (towards the lens), and how deep the thing goes behind its face
    light: object              # float32 (rows, cols, 3): how strongly each spot gives light back, 0..1, or None


def places(f):
    """(rows, cols, 3): where every cell's spot is."""
    rows, cols = f.data.shape[:2]
    x = (np.arange(cols) + 0.5) * f.step
    y = (np.arange(rows) + 0.5) * f.step
    ray = np.stack([np.broadcast_to((x - f.centre[0]) / f.focal, (rows, cols)), np.broadcast_to(((y - f.centre[1]) / f.focal)[:, None], (rows, cols)), np.ones((rows, cols))], -1)
    return ray * f.data[..., :1]


def facing(f, rounds=3):
    """The way each spot faces: from neighbours on the same surface only, then smoothed on it. Never across an edge."""
    P, z = places(f).astype(np.float32), f.data[..., 0]

    def side(ax):
        a, b = np.roll(P, -1, ax) - P, P - np.roll(P, 1, ax)
        da, db = np.abs(np.roll(z, -1, ax) - z), np.abs(z - np.roll(z, 1, ax))
        lim = JUMP * z
        wa, wb = (da < lim).astype(np.float32), (db < lim).astype(np.float32)
        n = np.maximum(wa + wb, 1e-6)
        both = (a * wa[..., None] + b * wb[..., None]) / n[..., None]
        return np.where((wa + wb > 0)[..., None], both, np.where((da < db)[..., None], a, b))
    n = np.cross(side(0), side(1))
    n *= np.where((n * P).sum(-1) > 0, -1.0, 1.0)[..., None]                 # towards the lens
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    for _ in range(rounds):
        s, w = n * 1.0, np.ones_like(z)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            m = np.roll(n, (dy, dx), (0, 1))
            k = np.exp(-(np.abs(np.roll(z, (dy, dx), (0, 1)) - z) / (0.4 * JUMP * z)) ** 2) * np.clip(4 * ((m * n).sum(-1) - 0.6), 0, 1)
            s += m * k[..., None]
            w += k
        n = s / np.maximum(np.linalg.norm(s, axis=-1, keepdims=True), 1e-12)
    return n.astype(np.float32)


def space(f, light=None):
    """What the looks need besides the form itself."""
    n = facing(f)
    return Space(f, np.concatenate([n, np.zeros(n.shape[:2] + (1,), np.float32)], -1), light)


# ------------------------------------------------------------------ drawing

_ROOM = """
uniform sampler2D form, way_; uniform vec4 lens; uniform vec2 cells;            // lens: focal, centre, px a cell
vec3 spot(vec2 px, float z){ return vec3((px - lens.yz) / lens.x, 1.0) * z; }
vec2 uv_(vec2 px){ return px / (lens.w * cells); }
"""
SHADOW_VS = "#version 330\n" + _ROOM + """
uniform mat4 cast; uniform vec3 lamp; out float far_; flat out float torn;
void main(){                                                                    // two triangles a cell; one at an edge belongs to what is nearer, up to its middle
  int n = int(cells.x) - 1, k = gl_VertexID / 6, q = gl_VertexID %% 6; ivec2 c = ivec2(k %% n, k / n);
  ivec2 o = q == 0 ? ivec2(0, 0) : q == 1 || q == 4 ? ivec2(1, 0) : q == 2 || q == 3 ? ivec2(0, 1) : ivec2(1, 1);
  vec4 z = vec4(texelFetch(form, c, 0).r, texelFetch(form, c + ivec2(1, 0), 0).r, texelFetch(form, c + ivec2(0, 1), 0).r, texelFetch(form, c + ivec2(1, 1), 0).r);
  vec4 here = vec4(texelFetch(form, c, 0).b, texelFetch(form, c + ivec2(1, 0), 0).b, texelFetch(form, c + ivec2(0, 1), 0).b, texelFetch(form, c + ivec2(1, 1), 0).b);
  float lo = min(min(z.x, z.y), min(z.z, z.w)), hi = max(max(z.x, z.y), max(z.z, z.w));
  torn = min(min(here.x, here.y), min(here.z, here.w)) < 0.5 ? 1.0 : 0.0;
  float mine = o.y == 0 ? (o.x == 0 ? z.x : z.y) : (o.x == 0 ? z.z : z.w); vec2 at = vec2(c + o) + 0.5;
  if (hi - lo > %(J)f * lo && mine > lo * (1.0 + 0.5 * %(J)f)) {
    vec2 near_ = vec2(0.0); float n = 0.0; for (int i = 0; i < 4; i++) if (z[i] <= lo * (1.0 + 0.5 * %(J)f)) { near_ += vec2(c) + vec2(i %% 2, i / 2) + 0.5; n += 1.0; }
    near_ /= n; at = n > 1.5 && n < 2.5 && abs(near_.x - float(c.x) - 1.0) > 0.1 ? vec2(float(c.x) + 1.0, at.y) : n > 1.5 && n < 2.5 && abs(near_.y - float(c.y) - 1.0) > 0.1 ? vec2(at.x, float(c.y) + 1.0) : mix(near_, at, 0.5); mine = lo; }
  vec3 P = spot(at * lens.w, mine);
  far_ = length(P - lamp); gl_Position = torn > 0.5 ? vec4(2.0, 2.0, 2.0, 1.0) : cast * vec4(P, 1.0);
}""" % dict(J=JUMP)
SHADOW_FS = "#version 330\nin float far_; flat in float torn; out float o; void main(){ if (torn > 0.5) discard; o = far_; }"

LAMP_FS = "#version 330\n" + _ROOM + """
out vec4 o;
uniform sampler2D shadow; uniform mat4 cast; uniform vec3 lamp, tint, sky; uniform float power, size, reach, rows, rim, low, seed; uniform vec2 open_;
float free_(vec3 P, vec3 N, vec2 at, out float blur){                            // how much of the lamp P sees
  vec3 to = lamp - P; float far = length(to), slant = clamp(dot(N, to / far), 0.0, 1.0); blur = 0.0;
  vec4 q = cast * vec4(P, 1.0); if (q.w <= 0.0) return 1.0;
  vec2 uv = q.xy / q.w * 0.5 + 0.5; if (any(lessThan(uv, vec2(0.002))) || any(greaterThan(uv, vec2(0.998)))) return 1.0;
  float turn = 6.2832 * fract(52.9829189 * fract(dot(at, vec2(0.06711056, 0.00583715)))), bias = 0.0016 + 0.0030 * (1.0 - slant), wide = size;
  mat2 R = mat2(cos(turn), sin(turn), -sin(turn), cos(turn));
  float n = 0.0, sum = 0.0;
  for (int i = 0; i < 12; i++) { float r = sqrt((float(i) + 0.5) / 12.0), a = 2.39996 * float(i); float d = textureLod(shadow, uv + R * vec2(cos(a), sin(a)) * r * wide * 1.2 / max(q.w, 0.05) * open_, 0.0).r;
    if (d < far - bias) { n += 1.0; sum += d; } }
  if (n < 0.5) return 1.0;
  float d = sum / n; blur = clamp((far - d) / d, 0.02, 3.0) * wide / max(q.w, 0.05) * 1.4;          // the further the shadow falls behind the thing, the softer
  float s = 0.0; for (int i = 0; i < 20; i++) { float r = sqrt((float(i) + 0.5) / 20.0), a = 2.39996 * float(i) + 1.0; vec2 k = R * vec2(cos(a), sin(a)) * r * max(blur * open_, vec2(0.7 / %(C)f));
    float e = textureLod(shadow, uv + k, 0.0).r; s += smoothstep(-bias, 0.0, e - far + 0.5 * bias); }
  return s / 20.0;
}
void main(){
  vec2 px = vec2(gl_FragCoord.x, rows - gl_FragCoord.y) * reach, uv = uv_(px);
  vec4 g = textureLod(form, uv, 0.0); if (g.b < 0.02) { o = vec4(0.0, 0.0, 0.0, 1.0); return; }
  ivec2 c = ivec2(px / lens.w); float mine = texelFetch(form, c, 0).r; if (abs(g.r - mine) > %(J)f * 0.5 * mine) g.r = mine;       // beside an edge the nearest cell says which surface this is
  vec3 P = spot(px, g.r), N = normalize(textureLod(way_, uv, 0.0).xyz), own = texelFetch(way_, c, 0).xyz; if (dot(N, own) < 0.8) N = own;
  vec3 to = lamp - P; float far = length(to); to /= far; float blur, face = dot(N, to), see = free_(P, N, gl_FragCoord.xy, blur);
  float lit = max(face, 0.0) * see / (far * far + size * size);
  // the projector's own light: weaker with distance and on slanted surfaces; ours makes up for it, as far as it can
  float d2 = dot(P, P), own_ = max(dot(N, -P) / sqrt(d2), 0.0) / d2;
  float make = 1.0 / max(own_, 0.22);
  // a rim: the thing ends here, towards the lamp, and what lies beyond is further away
  vec3 ahead = P + to * 0.02; vec2 way2 = ahead.xy / max(ahead.z, 0.05) * lens.x + lens.yz - px; float edge = 0.0;
  if (length(way2) > 1e-4) { way2 = normalize(way2); for (int i = 1; i <= 6; i++) { float r = float(i) * 1.6; vec2 at = px + way2 * r; float z = texelFetch(form, ivec2(at / lens.w), 0).r; if (z > mine * 1.03) edge = max(edge, 1.0 - (r - 1.6) / 9.6); } }
  float glow = edge * edge * rim * mix(0.25, 1.0, see) / (far * far + 0.05);
  vec3 sum = (tint * (power * lit + glow) + sky * low * (0.35 + 0.65 * max(-N.y, 0.0)) ) * make * g.b;
  sum = sum / (1.0 + max(max(sum.r, max(sum.g, sum.b)) - 0.75, 0.0));            // straight up to three quarters of full light, then it bends: nothing burns out
  vec3 e = pow(max(sum, 0.0), vec3(1.0 / 2.2));
  float d = fract(52.9829189 * fract(dot(gl_FragCoord.xy + 5.588238 * seed, vec2(0.06711056, 0.00583715)))) - 0.5;
  o = vec4(max(e + d / 255.0 * step(0.002, max(e.r, max(e.g, e.b))), 0.0), 1.0);
}""" % dict(C=CAST, J=JUMP)


class Illusions:
    """The drawing part, one for a window's context."""

    def __init__(self, ctx):
        import moderngl
        self.ctx, self.mgl = ctx, moderngl
        self.cast = ctx.program(vertex_shader=SHADOW_VS, fragment_shader=SHADOW_FS)
        self.lamp = ctx.program(vertex_shader=_FULL, fragment_shader=LAMP_FS)
        self.cast_vao, self.lamp_vao = ctx.vertex_array(self.cast, []), ctx.vertex_array(self.lamp, [])
        self.shadow = ctx.texture((CAST, CAST), 1, dtype="f4")
        self.shadow.filter, self.shadow.repeat_x, self.shadow.repeat_y = (moderngl.NEAREST, moderngl.NEAREST), False, False      # distances of two things must not be mixed
        self.cast_fbo = ctx.framebuffer([self.shadow], ctx.depth_renderbuffer((CAST, CAST)))
        self.space, self.some, self.texs, self.target = None, None, (), None

    def release(self):
        for o in (self.cast_vao, self.lamp_vao, self.cast, self.lamp, self.cast_fbo, self.shadow, *self.texs, *(self.target or ())[1:]):
            o.release()

    def _use(self, sp):
        if self.space is not sp:
            for t in self.texs:
                t.release()
            rows, cols = sp.form.data.shape[:2]
            self.texs = tuple(self.ctx.texture((cols, rows), 4, a.astype("f4").tobytes(), dtype="f4") for a in (sp.form.data, sp.way))
            for t in self.texs:
                t.filter, t.repeat_x, t.repeat_y = (self.mgl.LINEAR, self.mgl.LINEAR), False, False
            P, m = places(sp.form)[::12, ::12], sp.form.data[::12, ::12, 2] > 0.5
            self.some = P[m]
            self.space = sp
        for k, t in enumerate(self.texs):
            t.use(k)

    @staticmethod
    def _set(prog, **values):
        for k, v in values.items():
            if k in prog:
                if isinstance(v, np.ndarray):
                    prog[k].write(v.astype("f4").tobytes())
                else:
                    prog[k].value = v

    def draw(self, sp, size, s):
        """s: what `settings` gives. The light as a texture for the whole output, black where nothing was measured."""
        ctx, back = self.ctx, _bound(self.ctx)
        self._use(sp)
        f = sp.form
        rows, cols = f.data.shape[:2]
        M, half = lamp_matrix(s["lamp"], s["aim"], self.some)
        same = dict(form=0, way_=1, lens=(f.focal, *f.centre, f.step), cells=(float(cols), float(rows)), cast=M.T, lamp=tuple(float(x) for x in s["lamp"]))
        ctx.disable(self.mgl.BLEND | self.mgl.CULL_FACE)
        ctx.enable(self.mgl.DEPTH_TEST)
        self._set(self.cast, **same)
        self.cast_fbo.use()
        ctx.viewport = (0, 0, CAST, CAST)
        self.cast_fbo.clear(1e3, 1e3, 1e3, 1e3, depth=1.0)
        self.cast_vao.render(self.mgl.TRIANGLES, vertices=(cols - 1) * (rows - 1) * 6)
        ctx.disable(self.mgl.DEPTH_TEST)
        if self.target is None or self.target[0] != size:
            for o in (self.target or ())[1:]:
                o.release()
            t = ctx.texture(size, 4)
            self.target = (size, ctx.framebuffer([t]), t)
        self.shadow.use(2)
        self._set(self.lamp, shadow=2, open_=tuple(0.5 / half), reach=f.size[0] / size[0], rows=float(size[1]), **{k: s[k] for k in ("tint", "sky", "power", "size", "rim", "low", "seed")}, **same)
        self.target[1].use()
        ctx.viewport = (0, 0, *size)
        self.lamp_vao.render(self.mgl.TRIANGLES, vertices=3)
        if back is not None:
            back.use()
        return self.target[2]


def lamp_matrix(at, to, points=None):
    """(clip space of what the lamp sees, half its width and height as tangents), cut to `points`. w is the distance along its view."""
    at, to = np.asarray(at, float), np.asarray(to, float)
    f = to - at
    f /= np.linalg.norm(f)
    r = np.cross(f, [0.0, 1.0, 0.0] if abs(f[1]) < 0.9 else [1.0, 0.0, 0.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    near, far = 0.03, 6.0
    lo, hi = np.full(2, -WIDE), np.full(2, WIDE)
    if points is not None and len(points):
        q = np.asarray(points) - at
        w = q @ f
        q = np.stack([q @ r, q @ u], 1)[w > 0.02] / w[w > 0.02][:, None]
        if len(q):
            lo, hi = np.clip(q.min(0) - 0.03, -WIDE, WIDE - 0.2), np.clip(q.max(0) + 0.03, -WIDE + 0.2, WIDE)
    half, mid = np.maximum((hi - lo) / 2, 0.1), (hi + lo) / 2
    row = lambda v, k, m: np.append((v - f * m) * k, -((v - f * m) @ at) * k)
    depth = np.append(f, -(f @ at)) * (far + near) / (far - near) - np.array([0, 0, 0, 2 * far * near / (far - near)])
    return np.stack([row(r, 1 / half[0], mid[0]), row(u, 1 / half[1], mid[1]), depth, np.append(f, -(f @ at))]), half


def settings(sp, t, strength=0.7, speed=0.5, level=0.0, bass=0.0, hue=0.0, calm=False, lamp=None):
    """The numbers of one frame. t: seconds of this look's own clock (it runs with `speed`). level, bass: what the music does, already slow."""
    f = sp.form
    P = sp_middle(sp)
    k = 0.35 if calm else 1.0
    a = t * 0.16
    x, y, z, wide, high = P
    if lamp is None:                                                              # close to things, so that it lights a part of the room and its shadows are long; now before them, now behind
        lamp = np.array([x + wide * (0.80 * math.sin(a) + 0.12 * math.sin(2.7 * a + 1.0)), y + high * (-0.15 + 0.55 * math.sin(1.31 * a + 0.6)), z * (0.80 + 0.08 * math.sin(0.83 * a + 2.0))])
    warm = np.array([1.0, 0.72, 0.42])
    if hue > 0.004:
        from .blocks import _colour
        warm = 0.25 + 0.75 * _colour(hue)
    return dict(lamp=np.asarray(lamp, float), aim=np.array([x, y, z * 1.02]), tint=tuple(warm), sky=(0.16, 0.26, 0.55), power=0.018 * (0.4 + 0.9 * strength) * (1 + 0.35 * k * level), size=0.030 + 0.012 * k * bass,
                rim=0.008 * strength, low=0.004, seed=float(int(t * 60) % 64))


def sp_middle(sp):
    """(x, y, z, half width, half height) of what was measured."""
    f = sp.form
    P, m = places(f)[::4, ::4], f.data[::4, ::4, 2] > 0.5
    q = P[m] if m.any() else P.reshape(-1, 3)
    lo, hi = np.percentile(q, 4, axis=0), np.percentile(q, 96, axis=0)
    c = (lo + hi) / 2
    return float(c[0]), float(c[1]), float(np.percentile(q[:, 2], 80)), float(hi[0] - lo[0]) / 2, float(hi[1] - lo[1]) / 2
