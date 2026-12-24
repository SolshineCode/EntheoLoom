"""The wall opens: behind the hanging cloth lies a temple of light, and it goes on for ever.

WHAT THE EYE SHALL BELIEVE
    There is no cloth. There is an opening in the wall, as thick as my hand, and behind it a hall of arches that leads to a light far away. When I move my head, near things pass before far ones.

WHAT GOOD MEANS HERE (tests/stage/test_stage_sanctuary.py asks for it, stage.mapping.looking measures it)
    one vanishing point    all lines into the depth meet in one point, the same from every fold of the cloth: within 3 px of where the seat puts it
    true order             a nearer arch hides a further one, and when the eye moves the nearer one moves more, as much as its distance says
    nothing outside        no light of the hall falls beside the cloth: not one pixel
    dark ground, bright rims, three scales, little at once: as in stage.mapping.illusions

HOW IT WORKS
The measurement says where each projector pixel meets the cloth, folds and all. The ray from the seat through that spot goes on into the hall, so the picture is right from the seat however the cloth
hangs. The hall is a row of thin walls with openings, one behind the other, each a flat drawing worked out exactly where the ray meets it. What the nearer ones cover is not drawn.

Colours, agreed with the other looks: pale gold for what stands, blue-white for the finest lines, rose violet in the depth."""
import math
from typing import NamedTuple

import numpy as np

from .blocks import _FULL, _bound
from .illusions import _ROOM, places

GOLD, WHITE, ROSE = (1.0, 0.72, 0.34), (0.55, 0.80, 1.0), (0.62, 0.20, 0.95)
ARCHES = 9


class Window(NamedTuple):
    """The opening: the plane the cloth hangs in."""
    at: object                 # its middle
    right: object              # unit vectors in it, and out of it into the wall
    up: object
    into: object
    half: tuple                # half its width, and how far down its foot is: it is a round arch on straight legs
    rim: object                # float32 (rows, cols): projector px to the cloth's outline, above 0 on the cloth and nowhere on things before it


def window(f, rim, up=(0.0, -1.0, 0.0), whole=None):
    """From the cells of the form that lie on the cloth (rim > 3 there). ValueError when there are too few."""
    whole = rim if whole is None else whole                                                   # the cloth with what hangs before it
    rows, cols = f.data.shape[:2]
    ky, kx = rim.shape[0] / rows, rim.shape[1] / cols
    y, x = np.minimum(((np.arange(rows) + 0.5) * ky).astype(int), rim.shape[0] - 1), np.minimum(((np.arange(cols) + 0.5) * kx).astype(int), rim.shape[1] - 1)
    m = (rim[np.ix_(y, x)] > 3) & (f.data[..., 2] > 0.5)
    if m.sum() < 400:
        raise ValueError("no cloth was found that is large enough for an opening")
    P = places(f)[m]
    mid = np.median(P, axis=0)
    for _ in range(4):                                                                       # the plane through most of it: folds stand out on both sides
        _, _, v = np.linalg.svd((P - mid)[:: max(len(P) // 20000, 1)], full_matrices=False)
        n = v[2] * (1 if v[2] @ mid > 0 else -1)
        d = (P - mid) @ n
        P = P[np.abs(d - np.median(d)) < 2.5 * np.median(np.abs(d - np.median(d))) + 1e-4]
        mid = P.mean(0)
    up = np.asarray(up, float) - (np.asarray(up, float) @ n) * n
    up /= np.linalg.norm(up)
    right = np.cross(up, n) * -1.0
    right *= 1 if right[0] > 0 else -1
    a, b = (P - mid) @ right, (P - mid) @ up
    lo, hi = np.percentile(b, 0.5), np.percentile(b, 99.5)
    best = None
    for r in np.linspace(0.30, 0.62, 33) * (hi - lo) * 1.02:                                 # the widest arch that lies on what is lit nearly everywhere: the picture may end before the cloth does
        for x in np.linspace(np.percentile(a, 2), np.percentile(a, 98), 41):
            top = hi - 0.02 * (hi - lo) - r
            t = np.linspace(0, math.pi, 25)
            X = np.concatenate([x + 1.02 * r * np.cos(t), np.full(8, x - r), np.full(8, x + r)])
            Y = np.concatenate([top + 1.02 * r * np.sin(t), np.linspace(lo + 0.02 * (hi - lo), top, 8), np.linspace(lo + 0.02 * (hi - lo), top, 8)])
            W = mid + right * X[:, None] + up * Y[:, None]
            q = W[:, :2] / W[:, 2:] * f.focal + np.array(f.centre)
            u, v2 = np.round(q[:, 0] * rim.shape[1] / f.size[0]).astype(int), np.round(q[:, 1] * rim.shape[0] / f.size[1]).astype(int)
            in_ = (u >= 2) & (v2 >= 2) & (u < rim.shape[1] - 2) & (v2 < rim.shape[0] - 2)
            on = np.zeros(len(u), bool)
            on[in_] = whole[v2[in_], u[in_]] > 0
            if on.mean() >= 0.97 and (best is None or r > best[0]):
                best = (r, x, top)
    if best is None:
        raise ValueError("the cloth is too narrow for an opening")
    r, x, top = best
    return Window(mid + right * x + up * top, right, up, n, (float(r), float(top - lo)), rim.astype(np.float32))


HALL_FS = "#version 330\n" + _ROOM + """
out vec4 o;
uniform sampler2D cloth_, leaves_; uniform vec3 eye, at_, right_, up_, into_, gold, white, rose; uniform vec2 half_;
uniform vec2 axis_; uniform float LOW; uniform float bare; uniform float reach, rows, T, strength, thick_, bass, level, seed, plants, pulse;
const float PI = 3.14159265;
float h1(float n){ return fract(sin(n * 91.3458) * 47453.5453); }
float n2(vec2 p){ vec2 i = floor(p), f = fract(p), u = f * f * (3.0 - 2.0 * f); float a = i.x + i.y * 57.0; return mix(mix(h1(a), h1(a + 1.0), u.x), mix(h1(a + 57.0), h1(a + 58.0), u.x), u.y); }
// Light of a line at distance d (its own units), w wide, px one pixel: a hard core and glow in three widths, so that it shines instead of being drawn.
float line_(float d, float w, float px){ d = abs(d); float c = smoothstep(w + px, max(w - px, 0.0), d) * min(1.0, w / px * 1.6); return c + 0.20 * exp(-d / (2.0 * w + px)) + 0.035 * exp(-d / (8.0 * w + px)) + 0.006 * exp(-d / (30.0 * w + px)); }
float arch(vec2 p, float r){ return p.y > 0.0 ? length(p) - r : abs(p.x) - r; }         // below 0 inside: a round arch on straight legs
// One wall of the hall: its light, and in alpha how much of what lies behind it hides. p: 0 the middle, 1 the opening's half width. px: a pixel there.
vec4 wall(vec2 p, float n, float px, float far){
  float R = 0.90, d = arch(p, R), a = atan(p.x, max(p.y, 1e-4)), along = p.y > 0.0 ? a * R : sign(p.x) * (R * PI * 0.5 - p.y);
  float count = 7.0 / (R * PI * 0.5), blend = clamp((far - 1.0) / 6.0, 0.0, 1.0); vec3 main_ = mix(gold, rose, blend * 0.72), fine = mix(white, rose, blend * 0.45), c = vec3(0.0);
  float hang = 2.0 * abs(fract(along * count + 0.5) - 0.5), e = d + 0.040 * (1.0 - sqrt(max(1.0 - 0.96 * hang * hang, 0.0))) * smoothstep(-0.45, -0.05, p.y);      // the opening's edge is made of small round lobes
  float body = smoothstep(-px, px, e);
  c += main_ * 0.030 * smoothstep(0.10, 0.0, abs(d - 0.02)) * step(0.0, e) * (0.7 + 0.3 * sin(d * 190.0));                         // the stone of the arch, turned on a lathe
  c += main_ * line_(e, 0.0028, px) * 0.42 + main_ * line_(d - 0.018, 0.0050, px) * 0.95;                                      // large: the arch; its lobes only as a thin line
  c += main_ * 0.32 * line_(d - 0.030, 0.0022, px) + main_ * 0.38 * line_(d - 0.150, 0.0032, px);
  // middle: a wreath of pointed petals, two rows, one behind the other
  for (int k = 0; k < 2; k++) { float K = float(k), u = abs(fract(along * count * 2.0 + 0.5 * K + 0.02 * T * (1.0 - 2.0 * K)) - 0.5), v = clamp((d - 0.036) / (0.105 - 0.022 * K), 0.0, 1.0), w = 0.47 * pow(1.0 - v, 0.62) * smoothstep(-0.12, 0.35, v + 0.10);
    float in_ = step(0.034, d) * step(v, 0.999); c += mix(main_, fine, 0.35 * K) * (0.46 - 0.26 * K) * line_((u - w) / (count * 2.0), 0.0017, px) * in_; c += mix(main_, rose, 0.4) * 0.07 * smoothstep(w, 0.0, u) * (1.0 - v) * (1.0 - v) * in_;
    c += fine * 0.30 * smoothstep(0.030, 0.0, u) * smoothstep(1.0, 0.2, v) * in_ * min(1.0, 0.002 / px); }
  // fine: pearls, and a net of hair lines on the stone that follows the arch
  float bead = length(vec2(fract(along * count * 8.0) - 0.5, (d - 0.172) * count * 8.0)) - 0.24; c += fine * 0.75 * line_(bead / (count * 8.0), 0.0011, px);
  vec2 q = vec2(along * count, d * count) * 3.0; float net = min(abs(fract(q.x + q.y) - 0.5), abs(fract(q.x - q.y) - 0.5)) / (count * 3.0) / 1.414, knot = length(fract(vec2(q.x + q.y, q.x - q.y)) - 0.5) / (count * 3.0);
  float on = smoothstep(0.185, 0.23, d) * exp(-2.0 * max(d - 0.2, 0.0)); c += main_ * 0.09 * on * smoothstep(0.0011 + px, 0.0, net) * min(1.0, 0.0015 / px) + fine * 0.30 * on * line_(knot, 0.0022, px);
  // fire: fine tongues that rise from the arch
  float rise = max(d - 0.150, 0.0), f = n2(vec2(along * 15.0, d * 20.0 - T * 0.85 + n * 7.0)) * n2(vec2(along * 39.0 + 3.0, d * 34.0 - T * 1.6)); c += mix(gold, vec3(1.0, 0.40, 0.10), 0.65) * pow(f, 1.8) * exp(-rise / (0.040 + 0.025 * bass)) * smoothstep(0.146, 0.156, d) * 1.7 * exp(-0.12 * far);
  // two slender columns carry each arch
  float x = abs(p.x) - 0.955; if (p.y < 0.02) { float col = abs(x) - 0.026, round_ = sqrt(max(1.0 - x * x / 0.000676, 0.0)); c = mix(c, main_ * (0.015 + 0.09 * round_ * (0.6 + 0.4 * cos(x * 620.0) * smoothstep(0.004, 0.0, px))), step(col, 0.0) * 0.8); c += main_ * line_(col, 0.0016, px) * 0.26 + main_ * line_(max(abs(p.y + 0.02) - 0.012, abs(x) - 0.040), 0.0018, px) * 0.6; }
  return vec4(c, body * 0.99);
}
void main(){
  vec2 px = vec2(gl_FragCoord.x, rows - gl_FragCoord.y) * reach; float z = surface(px); o = vec4(0.0, 0.0, 0.0, 1.0); if (here_ < 0.02) return;
  bool edge_only = false; vec3 X = spot(px, z), sum = vec3(0.0); float in_ = textureLod(cloth_, uv_(px), 0.0).r, line = textureLod(rim_, uv_(px), 0.0).r, leaf = facing_.w;
  if (in_ > -0.7 && line < 0.7) {
    vec3 ray = X - eye; float along = dot(ray, into_), H = half_.x; vec2 d = vec2(dot(ray, right_), dot(ray, up_)) / along;             // the view through the opening: sideways per depth
    float back_ = dot(at_ - eye, into_); vec2 E = vec2(dot(eye - at_, right_), dot(eye - at_, up_)), p0 = (E + d * back_) / H;           // where it crosses the opening; 1 is its half width
    float pix = reach / lens.x * z / H, cut = arch(p0, 1.0);                                                                              // a pixel on the opening
    if (cut < 0.0 && p0.y < -LOW) sum = mix(gold, rose, 0.30) * 0.035 * (0.6 + 0.4 * n2(vec2(p0.x * 30.0, p0.y * 30.0))) + gold * 0.45 * line_(p0.y + LOW, 0.004, pix);      // the first step, from the front
    else if (cut < 0.0) {
      vec2 side = p0 + d * thick_;
      float sill = (-LOW - p0.y) / d.y;
      if (d.y < 0.0 && sill >= 0.0 && sill < thick_) sum = mix(gold, rose, 0.30) * (0.012 + 0.10 * pow(sill / thick_, 2.0)) * (0.7 + 0.3 * n2(vec2((p0.x + d.x * sill) * 30.0, sill * 30.0))) + gold * 0.5 * line_(sill - thick_, 0.004, pix);      // the sill
      else if (arch(side, 1.0) > 0.0) {                                                                                                        // the opening's own side: where does the ray meet it
        float lo = 0.0, hi = thick_; for (int i = 0; i < 9; i++) { float m = 0.5 * (lo + hi); if (arch(p0 + d * m, 1.0) > 0.0) hi = m; else lo = m; }
        float w = hi / thick_; vec2 q = p0 + d * hi; float a = q.y > 0.0 ? atan(q.x, q.y) : sign(q.x) * (PI * 0.5 - q.y); vec3 stone = mix(gold, rose, 0.30);
        sum = stone * (0.010 + 0.13 * w * w * w) * (0.70 + 0.30 * n2(vec2(a * 34.0, w * 4.0))) * (0.85 + 0.15 * step(0.04, abs(fract(a * 7.0) - 0.5))) + gold * (0.75 * line_((w - 1.0) * thick_, 0.0045, pix) + 0.30 * line_((w - 0.42) * thick_, 0.0015, pix) + 0.30 * line_((w - 0.52) * thick_, 0.0015, pix));
      } else {
        float open = 1.0; vec3 c = vec3(0.0); vec2 lean = d - axis_;                                                                      // the hall runs away from the seat: its far end lies in the middle of the opening
        for (int i = 0; i < %(A)d && open > 0.02; i++) {                                                                                  // the walls of the hall, near to far
          float n = float(i), w = thick_ + 0.28 + 0.56 * n + 0.085 * n * n; vec2 p = p0 + lean * w; float far = back_ / H + w, q = pix * far / (back_ / H);
          float g = (-LOW - p0.y) / lean.y, before = i == 0 ? 0.0 : thick_ + 0.28 + 0.56 * (n - 1.0) + 0.085 * (n - 1.0) * (n - 1.0);
          if (lean.y < -1e-4 && g > before && g <= w) {                                                                                   // the floor between this wall and the one before: a lattice of light, and what the arch above throws on it
            vec2 f = vec2(p0.x + lean.x * g, g); float fq = pix * (back_ / H + g) / (back_ / H), fw = fq * (back_ / H + g) / 1.3; vec2 cell = abs(fract(f * 2.5 + 0.5) - 0.5) / 2.5; float cross_ = min(abs(fract((f.x + f.y) * 2.5) - 0.5), abs(fract((f.x - f.y) * 2.5) - 0.5)) / 3.5;
            c += open * (0.12 + 0.88 * exp(-0.75 * g)) * (mix(gold, rose, 0.6) * 0.34 * (smoothstep(0.003 + fq, 0.0, cell.x) * min(1.0, 0.004 / fq) + smoothstep(0.003 + fw, 0.0, cell.y) * min(1.0, 0.004 / fw)) + white * 0.13 * smoothstep(0.002 + fw, 0.0, cross_) * min(1.0, 0.003 / fw)
              + mix(gold, white, 0.4) * 0.035 * exp(-f.x * f.x * 5.0) + gold * 0.07 * exp(-12.0 * abs(w - g)) * smoothstep(1.0, 0.6, abs(f.x)));
            open = 0.0; break;
          }
          vec4 a = wall(p, n, q, w); c += a.rgb * open * (0.10 + 0.95 * pow(0.60, n)); open *= 1.0 - a.a;
        }
        // the light at the end: rings that never quite close, thin rays, and a soft glow
        vec2 e = lean * 4.2; float r = length(e), a = atan(e.y, e.x), q = pix / (back_ / H) * 4.2; float rays = pow(0.5 + 0.5 * cos(a * 24.0 + sin(r * 9.0 - T * 0.15) * 0.8), 14.0) * smoothstep(0.02, 0.22, r) * exp(-r * 3.0);
        vec3 heart_ = mix(white, vec3(1.0, 0.93, 0.80), 0.6) * (0.85 * exp(-r * r * 300.0) + 0.26 * exp(-r * 9.0)) + rose * 0.07 * exp(-r * 2.8) + gold * 0.30 * rays;
        for (int i = 0; i < 4; i++) { float n = float(i), R = 0.055 * pow(1.55, n) * (1.0 + 0.03 * sin(T * 0.23 + n)), wave = 0.10 * R * cos(a * (12.0 + 4.0 * n) + T * 0.05 * (mod(n, 2.0) * 2.0 - 1.0)); heart_ += mix(white, gold, n / 3.0) * 0.50 * line_(r - R - wave, 0.0016, q); }
        c += open * heart_ * (0.75 + 0.45 * level); sum = c;
      }
    }
    if (bare > 0.5) { sum = vec3(0.0); if (cut < 0.0) { vec2 lean = d - axis_; float w = thick_ + 0.28 + 0.56 * (bare - 1.0); vec2 p = p0 + lean * w; sum = vec3(smoothstep(0.012, 0.0, length(p))); } edge_only = true; }      // for tests: only the middle of one wall
    if (!edge_only) sum += gold * (0.85 * line_(cut, 0.0055, pix) + 0.30 * line_(cut - 0.030, 0.0020, pix)) * (cut > 0.0 ? 1.0 : 0.6);                   // the front edge
    float edge = smoothstep(-0.7, 0.7, in_) * smoothstep(0.7, -0.7, line);
    sum *= edge;
    if (line < 0.7 && line > -16.0) {                                             // a leaf hangs before the opening, and beside it lies the shadow the projector makes of it: light from the hall draws its outline
      vec2 g = vec2(textureLod(rim_, uv_(px + vec2(2, 0)), 0.0).r - textureLod(rim_, uv_(px - vec2(2, 0)), 0.0).r, textureLod(rim_, uv_(px + vec2(0, 2)), 0.0).r - textureLod(rim_, uv_(px - vec2(0, 2)), 0.0).r);
      float mine = textureLod(way_, uv_(px + normalize(g + 1e-5) * (4.0 - line)), 0.0).a; if (cut < 0.0) sum += mix(gold, white, 0.35) * edge * smoothstep(0.3, 0.6, mine) * (0.62 * exp(-max(-line - 0.8, 0.0) / 1.5) + 0.10 * exp(-max(-line, 0.0) / 5.5));
    }
  } else if (plants > 0.0 && line > -0.7 && leaf > 0.45) {                      // the real plants as if they were glass: light runs up through stem and vein
    vec4 w = textureLod(leaves_, uv_(px), 0.0); float beat_ = 0.0, foot = w.x / 900.0;
    for (int i = 0; i < 2; i++) { float x = fract(foot * 0.85 - pulse + 0.5 * float(i)); beat_ += exp(-pow((x - 0.5) * 9.0, 2.0)); }
    float v = w.a < 0.5 ? smoothstep(0.0, 2.2, line) * 0.85 : leaf_veins(w), rim = exp(-max(line - 0.8, 0.0) / 1.6);
    vec3 inner = mix(vec3(0.02, 0.10, 0.05), rose * 0.10, 0.5) * smoothstep(0.0, 14.0, line);
    sum = (inner + mix(gold, white, clamp(w.y, 0.0, 1.0)) * v * (0.16 + 0.85 * beat_) + mix(gold, white, 0.5) * rim * (0.20 + 0.45 * beat_)) * plants * smoothstep(-0.7, 0.7, line);
  }
  float d2 = dot(X, X), own_ = max(dot(facing_.xyz, -X) / sqrt(d2), 0.0) / d2; sum *= strength * here_ / max(own_, 0.35);                // the projector's own fall-off and slant taken out: folds do not show
  float m = max(sum.r, max(sum.g, sum.b)); sum *= pow(1.0 + pow(m / 0.95, 3.0), -1.0 / 3.0);
  vec3 e = pow(max(sum, 0.0), vec3(1.0 / 2.2)); float dn = fract(52.9829189 * fract(dot(gl_FragCoord.xy + 5.588238 * seed, vec2(0.06711056, 0.00583715)))) - 0.5;
  o = vec4(max(e + dn / 255.0 * step(0.002, max(e.r, max(e.g, e.b))), 0.0), 1.0);
}""" % dict(A=ARCHES)
_VEINS = """
vec3 N_(){ return facing_.xyz; }
float leaf_veins(vec4 w){
  float c = abs(w.z), a = clamp(w.y, 0.0, 1.0), k = (a - 0.95 * c - 0.55 * c * c) * 7.5 + 0.35 * step(0.0, w.z), f = abs(fract(k) - 0.5);
  float mid = smoothstep(0.024, 0.004, c * (1.0 + 1.5 * a)), side = smoothstep(0.42 + 0.06 * c, 0.485, f) * smoothstep(0.75, 0.25, c), net = 0.30 * smoothstep(0.42, 0.5, abs(fract((c + 0.12 * sin(k * 6.2832)) * 26.0) - 0.5)) * smoothstep(0.6, 0.1, c);
  return max(mid, max(0.7 * side, net));
}
"""
HALL_FS = HALL_FS.replace("const float PI", _VEINS + "const float PI", 1)


class Sanctuary:
    """The drawing part, one for a window's context."""

    def __init__(self, ctx):
        import moderngl
        self.ctx, self.mgl = ctx, moderngl
        self.prog = ctx.program(vertex_shader=_FULL, fragment_shader=HALL_FS)
        self.vao = ctx.vertex_array(self.prog, [])
        self.key, self.texs, self.target = None, (), None

    def release(self):
        for o in (self.vao, self.prog, *self.texs, *(self.target or ())[1:]):
            o.release()

    def draw(self, sp, win, size, s):
        """sp: stage.mapping.illusions.Space. win: Window. The light as a texture for the whole output, black beside the cloth and the plants."""
        ctx, back, f = self.ctx, _bound(self.ctx), sp.form
        if self.key is not sp:
            for t in self.texs:
                t.release()
            tex = lambda a, n: ctx.texture((a.shape[1], a.shape[0]), n, np.ascontiguousarray(a, "f4").tobytes(), dtype="f4")
            leaves = sp.leaves if sp.leaves is not None else np.zeros((2, 2, 4), np.float32)
            self.texs = (tex(f.data, 4), tex(sp.way, 4), tex(sp.rim, 1), tex(leaves, 4), tex(win.rim, 1))
            for t in self.texs:
                t.filter, t.repeat_x, t.repeat_y = (self.mgl.LINEAR, self.mgl.LINEAR), False, False
            self.key = sp
        for k, t in enumerate(self.texs):
            t.use(k)
        if self.target is None or self.target[0] != size:
            for o in (self.target or ())[1:]:
                o.release()
            t = ctx.texture(size, 4)
            self.target = (size, ctx.framebuffer([t]), t)
        rows, cols = f.data.shape[:2]
        v = lambda a: tuple(float(x) for x in a)
        vals = dict(form=0, way_=1, rim_=2, leaves_=3, cloth_=4, lens=(f.focal, *f.centre, f.step), cells=(float(cols), float(rows)), reach=f.size[0] / size[0], rows=float(size[1]),
                    at_=v(win.at), right_=v(win.right), up_=v(win.up), into_=v(win.into), half_=win.half, LOW=win.half[1] / win.half[0] * 0.97, gold=GOLD, white=WHITE, rose=ROSE, **s)
        for k, x in vals.items():
            if k in self.prog:
                self.prog[k].value = x
        ctx.disable(self.mgl.BLEND)
        self.target[1].use()
        ctx.viewport = (0, 0, *size)
        self.vao.render(self.mgl.TRIANGLES, vertices=3)
        if back is not None:
            back.use()
        return self.target[2]


def settings(win, seat, t, strength=0.7, level=0.0, bass=0.0, calm=False, sway=1.0):
    """seat: where the eyes are, in the room's lengths. sway: how far the view moves by itself, slowly, so that near and far part."""
    k = 0.35 if calm else 1.0
    move = np.asarray(win.right) * 0.045 * sway * math.sin(t * 0.21) + np.asarray(win.up) * 0.020 * sway * math.sin(t * 0.149 + 1.0)
    ray = np.asarray(win.at) - np.asarray(seat, float) - np.asarray(win.up) * 0.12 * win.half[0]
    axis = (float(ray @ win.right / (ray @ win.into)), float(ray @ win.up / (ray @ win.into)))
    return dict(axis_=axis, eye=tuple(float(x) for x in np.asarray(seat, float) + move), T=float(t), strength=0.25 + 0.85 * strength, thick_=0.13, bass=k * bass, level=k * level, seed=float(int(t * 60) % 64),
                bare=0.0, plants=0.8, pulse=float(t * 0.055))
