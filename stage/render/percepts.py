"""Perception morphs: one 3D model becoming another by a change in how the picture is READ, not by blending shapes
(DESIGN.md "Perception morphs"; the timing is stage.morph.percept_plan, the shape-blending family is morphs.py).

Everything here works on the two models' own pictures: each frame the triangle pass draws both models from the same
camera (lit colour, view normal, view depth: sharp, with their own colours and the video skin), this module keeps a
copy of each, and builds from them:

  a height map for each (how far every pixel stands towards the viewer from the plane through the object's middle),
  carried on smoothly outside the outline by the distance to the outline (a jump flood at a quarter of the size), so
  the level lines of it are closed curves that never break;

and then one of three pictures, written as the triangle pass writes its own (surface, geometry, plus glowing lines
as the see-through shells are), so the model look, the bloom and every effect work unchanged:

  relief   hollow (4) and flat (5): the height map times a factor (1 as it is, 0 a flat sheet, -1 inside out), seen
           from a camera that sways a little, so depth is felt; the colours are the lit pictures themselves, so an
           inside-out face is still lit like a face (the hollow-mask illusion). Flat shows the level lines only.
  pivot    (6): a solid cut by the first model's outline seen from the front and the second's seen from the side,
           each model's picture printed on the faces that look its way; the view turns a quarter round it.
  nest     (7): the first model's picture is rebuilt from small pictures of the second, a lattice of two sizes that
           swirls a little; the view goes into the one in the middle until it is the whole frame.

At t 0 and t 1 the caller draws the plain model, and every picture here tends to exactly that model's picture."""
import math
import time
from collections import OrderedDict

import moderngl
import numpy as np

from .. import morph as _morph
from . import shaders as _sh

TARGETS = 3
IDLE_S = 4.0                     # render targets not drawn into for this long are let go (66 bytes a pixel each)
SMOKE_MAX = (1280, 720)          # the smoke's points are laid out on at most this picture: no more of them at 4K
JFA_DIV = 4                      # the outline distance is found at this fraction of the size
JFA_STEPS = (64, 32, 16, 8, 4, 2, 1, 1)
SWAY = 0.36                      # radians either way at the middle of a hollow flip (morph_flow 1)
NEST = 6.0                      # small copies per frame height before the view goes in
RELIEF_STEPS = 40
PIVOT_STEPS = 48
UNIT_SA, UNIT_GA, UNIT_SB, UNIT_GB, UNIT_HA, UNIT_HB, UNIT_J = 9, 10, 11, 12, 13, 14, 15

HEAD = """#version 330
in vec2 uv;
uniform vec2 p_tan;            // the tangent of half the view's angle, across and up
uniform vec3 p_c;              // the object's middle, in the view's space
uniform float p_r;             // its radius
uniform float p_asp;
const float TAU = 6.28318530718;
vec2 proj(vec3 p) { return (p.xy / max(-p.z, 1.0e-4)) / p_tan * 0.5 + 0.5; }
vec3 dir_of(vec2 t) { return normalize(vec3((2.0 * t - 1.0) * p_tan, -1.0)); }
"""

GRAB = HEAD + """
uniform sampler2D src_s, src_g;
layout(location = 0) out vec4 o_s;
layout(location = 1) out vec4 o_g;
void main() {
    ivec2 i = ivec2(gl_FragCoord.xy);
    o_s = texelFetch(src_s, i, 0);
    o_g = texelFetch(src_g, i, 0);
}"""

SEED = HEAD + """
uniform sampler2D geo;
out vec4 o;
void main() { o = texture(geo, uv).w > 0.0 ? vec4(uv, 0.0, 1.0) : vec4(-1.0, -1.0, 0.0, 1.0); }"""

FLOOD = HEAD + """
uniform sampler2D seeds;
uniform vec2 step_;
out vec4 o;
void main() {
    vec2 best = vec2(-1.0);
    float bd = 1.0e9;
    for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
        vec2 s = texture(seeds, uv + vec2(i, j) * step_).xy;
        if (s.x < 0.0) continue;
        vec2 d = (s - uv) * vec2(p_asp, 1.0);
        float dd = dot(d, d);
        if (dd < bd) { bd = dd; best = s; }
    }
    o = vec4(best, 0.0, 1.0);
}"""

# r: the height towards the viewer from the plane through the object's middle (world units), carried on outside the
# outline from the nearest outline point and falling away with the distance; g: 1 on the model; b: the distance to
# the outline in frame heights (0 on the model).
HEIGHT = HEAD + """
uniform sampler2D geo, seeds;
out vec4 o;
void main() {
    float w = texture(geo, uv).w;
    float d0 = -p_c.z;
    if (w > 0.0) { o = vec4(d0 - w, 1.0, 0.0, 1.0); return; }
    vec2 s = texture(seeds, uv).xy;
    if (s.x < 0.0) { o = vec4(-2.5 * p_r, 0.0, 1.0, 1.0); return; }
    float m = length((s - uv) * vec2(p_asp, 1.0));
    float ws = texture(geo, s).w;
    float hs = ws > 0.0 ? d0 - ws : 0.0;
    o = vec4(hs - 1.6 * m * 2.0 * p_tan.y * d0 - 0.04 * p_r * smoothstep(0.0, 0.02, m), 0.0, m, 1.0);
}"""

LOOK = """
uniform sampler2D sa, ga, sb, gb, ha, hb;
uniform float m_bump, m_lines, m_color, m_wave, m_shiver, m_time, m_wph, m_flow;
uniform float u_hue, u_saturation;
uniform int m_copies;
uniform float m_spread;
layout(location = 0) out vec4 surf;
layout(location = 1) out vec4 geo;
layout(location = 2) out vec4 aura;
vec3 hsv(vec3 c) {
    vec3 p = abs(fract(c.xxx + vec3(1.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0);
    return c.z * mix(vec3(1.0), clamp(p - 1.0, 0.0, 1.0), c.y);
}
void nothing() { surf = vec4(0.0); geo = vec4(0.0); aura = vec4(0.0); }
// Symmetry: `copies` mirrored wedges round the middle of the picture, each the mirror of its neighbour; every copy
// is the same picture, so all of them change in step.
vec2 tile(vec2 t) {
    if (m_copies < 2) return t;
    vec2 c = proj(p_c);
    vec2 s = (t - c) * vec2(p_asp, 1.0);
    float seg = TAU / float(m_copies);
    float a = abs(mod(atan(s.x, s.y) + 0.5 * seg, seg) - 0.5 * seg);
    float k = 1.9 + 0.5 * m_spread;
    s = length(s) * k * vec2(sin(a), cos(a));
    s.y -= 0.24 * k * (0.6 + 0.4 * m_spread);
    return c + s / vec2(p_asp, 1.0);
}
// Level lines of a height (in radii): thin, of even width on the screen, flowing slowly; the highs make them tremble.
float lines(float h, vec2 t) {
    float v = h * 11.0 + 0.2 * m_time;
    v += m_shiver * 0.22 * sin(170.0 * t.x + 9.0 * m_time) * sin(150.0 * t.y - 7.0 * m_time);
    float w = fwidth(v);
    // (none on a level face: a line there would be the whole face, lit and dark again as the lines drift)
    return (1.0 - smoothstep(0.0, 1.3 * w + 0.03, abs(fract(v + 0.5) - 0.5))) / (1.0 + 2.5 * w) * smoothstep(0.003, 0.012, w);
}
vec3 line_colour(float h) { return hsv(vec3(fract(u_hue + 0.08 + 0.12 * h), 0.5 * u_saturation + 0.2, 1.0)); }
vec3 drift(vec3 c, float h) {            // the colour drifts while it changes, like oil on water
    float k = m_color * m_bump;
    if (k <= 0.0) return c;
    vec3 film = 0.5 + 0.5 * cos(TAU * (u_hue + 0.1 * m_time + 0.9 * h + vec3(0.0, 0.33, 0.67)));
    return mix(c, film * (0.2 + 0.8 * max(c.r, max(c.g, c.b))), 0.6 * k);
}
mat3 turn_y(float a) { float c = cos(a), s = sin(a); return mat3(c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c); }
mat3 turn_x(float a) { float c = cos(a), s = sin(a); return mat3(1.0, 0.0, 0.0, 0.0, c, s, 0.0, -s, c); }
"""

RELIEF = HEAD + LOOK + """
uniform float wA, wB, mix_, flat_, swap_;
uniform vec2 sway;             // the camera's sway round the object, radians (yaw, pitch)
uniform float dive;            // 0..1: how far in the camera has come
float H(vec2 t) {
    float h = wA * texture(ha, t).r + wB * texture(hb, t).r;
    if (m_wave > 0.0) h += m_wave * 0.07 * p_r * sin(5.0 * t.x * p_asp + m_wph) * sin(4.0 * t.y - 0.7 * m_wph);
    return h;
}
void main() {
    vec2 t0 = tile(uv);
    float reach = 0.06 + 0.45 * (abs(sway.x) + abs(sway.y)) + 0.3 * dive + 0.05 * m_wave;
    if (flat_ <= 0.0 && min(texture(ha, t0).b, texture(hb, t0).b) > reach) { nothing(); return; }
    mat3 rot = turn_y(sway.x) * turn_x(sway.y);
    vec3 ro = p_c + rot * (-p_c) * (1.0 - 0.3 * dive);
    vec3 rd = rot * dir_of(t0);
    float d0 = -p_c.z, span = 1.6 * p_r;
    float ta = (-(d0 - span) - ro.z) / rd.z, tb = (-(d0 + span) - ro.z) / rd.z;
    ta = max(ta, 0.0);
    float dt = (tb - ta) / float(STEPS), tp = ta, t = ta;
    bool hit = false;
    for (int i = 0; i <= STEPS; i++) {
        vec3 p = ro + rd * t;
        if (-p.z >= d0 - H(proj(p))) { hit = true; break; }
        tp = t; t += dt;
    }
    if (!hit) { nothing(); return; }
    for (int i = 0; i < 6; i++) {
        float tm = 0.5 * (tp + t);
        vec3 p = ro + rd * tm;
        if (-p.z >= d0 - H(proj(p))) t = tm; else tp = tm;
    }
    vec3 p = ro + rd * t;
    vec2 q = proj(p);
    if (q.x < 0.0 || q.x > 1.0 || q.y < 0.0 || q.y > 1.0) { nothing(); return; }
    vec4 A = texture(ha, q), B = texture(hb, q);
    float ka = A.g * (1.0 - mix_), kb = B.g * mix_;
    float cov = clamp(ka + kb, 0.0, 1.0);
    float h = ((1.0 - mix_) * A.r + mix_ * B.r) / p_r;
    vec3 c = texture(sa, q).rgb * ka + texture(sb, q).rgb * kb;
    c = drift(c, h) * (1.0 - 0.55 * flat_);          // the sheet keeps a dim print of the picture: no blackout on the way
    float ground = (1.0 - cov) * swap_ * exp(-4.0 * min(A.b, B.b));   // figure and ground change over: the space round it lights up
    c = c * (1.0 - 0.45 * swap_) + hsv(vec3(fract(u_hue + 0.45), 0.6 * u_saturation, 0.3)) * ground;
    float ln = lines(h, q);
    float la = m_lines * ln * max(0.3 * m_bump, flat_) * (1.0 - 0.7 * sin(3.14159 * mix_) * sin(3.14159 * mix_)) * mix(exp(-5.0 * min(A.b, B.b)), 1.0, cov);   // fewer, fainter far from it
    vec3 lc = line_colour(h);
    float shown = max(cov, smoothstep(0.0, 0.25, ground));
    if (shown < 0.02 && la < 0.004) { nothing(); return; }
    vec2 e = vec2(1.5 / float(textureSize(ha, 0).y)) * vec2(1.0 / p_asp, 1.0);
    float gx = (H(q + vec2(e.x, 0.0)) - H(q - vec2(e.x, 0.0))) / (2.0 * e.x * 2.0 * p_tan.x * d0);
    float gy = (H(q + vec2(0.0, e.y)) - H(q - vec2(0.0, e.y))) / (2.0 * e.y * 2.0 * p_tan.y * d0);
    vec3 n = normalize(vec3(-gx, -gy, 1.0));
    vec3 n0 = texture(ga, q).xyz * ka + texture(gb, q).xyz * kb;   // at the ends: the models' own normals
    n = normalize(mix(dot(n0, n0) > 0.01 ? normalize(n0) : n, n, clamp(max(m_bump, flat_) * 3.0, 0.0, 1.0)));
    surf = vec4(c + lc * la * 0.6 * shown, 0.0);
    geo = shown >= 0.02 ? vec4(n, max(dot(p - ro, rot * vec3(0.0, 0.0, -1.0)), 1.0e-4)) : vec4(0.0);
    aura = vec4(lc * la, la);
}""".replace("STEPS", str(RELIEF_STEPS))

PIVOT = HEAD + LOOK + """
uniform float turn_, cutA, cutB;
uniform vec2 sway;
uniform float dive;
// How far outside the cone through a model's outline (negative inside). The mask is read smoothly, so the wall
// stands where the full-size outline is; the distance (a quarter-size map) only says how far a ray may step.
float edge(sampler2D hm, vec2 t, float w) {
    if (t.x < 0.0 || t.x > 1.0 || t.y < 0.0 || t.y > 1.0) return 0.2 * p_r;
    vec4 v = texture(hm, t);
    return v.g > 0.5 ? (0.5 - v.g) * 0.06 * p_r : max(v.b * 1.6 * p_tan.y * w, (0.5 - v.g) * 0.004 * p_r);
}
vec3 side(vec3 p) { return p_c + turn_y(-0.25 * TAU) * (p - p_c); }
vec3 parts(vec3 p) {                               // outside the first model's cone, the second's, the ball round both
    vec3 q = side(p);
    return vec3(edge(ha, proj(p), -p.z) - (1.0 - cutA) * 3.0 * p_r, edge(hb, proj(q), -q.z) - (1.0 - cutB) * 3.0 * p_r,
                length(p - p_c) - 1.02 * p_r);
}
float map(vec3 p) { vec3 d = parts(p); return max(max(d.x, d.y), d.z); }
vec3 wall(sampler2D hm, vec2 t) {                  // which way a cone's wall looks, in its own view (it has no depth part)
    vec2 e = 1.5 / vec2(textureSize(hm, 0));
    vec2 g = vec2(texture(hm, t + vec2(e.x, 0.0)).g - texture(hm, t - vec2(e.x, 0.0)).g,
                  texture(hm, t + vec2(0.0, e.y)).g - texture(hm, t - vec2(0.0, e.y)).g);
    return dot(g, g) > 1.0e-6 ? normalize(vec3(-g, 0.0)) : vec3(0.0, 0.0, 1.0);
}
void main() {
    vec2 t0 = tile(uv);
    mat3 rot = turn_y(0.25 * TAU * turn_ + sway.x) * turn_x(sway.y);
    vec3 ro = p_c + rot * (-p_c) * (1.0 - 0.3 * dive);
    vec3 rd = rot * dir_of(t0);
    vec3 oc = ro - p_c;
    float b = dot(oc, rd), disc = b * b - dot(oc, oc) + 1.05 * 1.05 * p_r * p_r;
    if (disc <= 0.0) { nothing(); return; }
    float t = max(-b - sqrt(disc), 0.0), t1 = -b + sqrt(disc), lo = t;
    bool hit = false;
    for (int i = 0; i < STEPS; i++) {
        float d = map(ro + rd * t);
        if (d < 0.0) { hit = true; break; }
        lo = t;
        t += max(d * 0.9, 0.006 * p_r);
        if (t > t1) break;
    }
    if (!hit) { nothing(); return; }
    for (int i = 0; i < 6; i++) {                  // the exact place: no steps along an outline
        float m = 0.5 * (lo + t);
        if (map(ro + rd * m) < 0.0) t = m; else lo = m;
    }
    vec3 p = ro + rd * t;
    vec3 d = parts(ro + rd * lo);                  // just outside: the part it is outside of is the face that was hit
    vec2 qa = proj(p), qb = proj(side(p));
    vec4 A = texture(ha, qa), B = texture(hb, qb);
    vec3 pa = texture(sa, qa).rgb, pb = texture(sb, qb).rgb;
    float ka = smoothstep(0.3, 0.7, A.g), kb = smoothstep(0.3, 0.7, B.g);
    vec3 c, n;
    float h;
    // Each wall carries the other model's picture: the first model's outline, seen from the side, is filled with
    // the second (which is what stands there from that side), and the other way round. The ball's face, which is
    // all there is at the two ends, carries the picture of the model the view is on.
    if (d.z >= max(d.x, d.y)) { n = normalize(p - p_c); c = mix(pa * ka, pb * kb, turn_); h = mix(A.r, B.r, turn_); }
    else if (d.x >= d.y) { n = wall(ha, qa); c = mix(pa * 0.5, pb, kb); h = B.r; }
    else { n = turn_y(0.25 * TAU) * wall(hb, qb); c = mix(pb * 0.5, pa, ka); h = A.r; }
    h /= p_r;
    float mid = cutA * cutB;
    vec3 vn = transpose(rot) * n;
    if (vn.z < 0.0) vn = -vn;
    c = drift(c, h) * mix(1.0, 0.65 + 0.35 * vn.z, mid);
    surf = vec4(c, 0.0);
    geo = vec4(vn, max(dot(p - ro, rot * vec3(0.0, 0.0, -1.0)), 1.0e-4));
    aura = vec4(0.0);                              // (lines printed on a turning wall shimmer: none here)
}""".replace("STEPS", str(PIVOT_STEPS))

NESTED = HEAD + LOOK + """
uniform float emerge, zoom, clear_, nest_n;
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
vec3 g_body;                                                 // the first model's picture at this place, and whether it is there
float g_on;
// The small copies of one size: `q` is the place in cells. Returns the nearest copy that covers this place: its
// colour (rgb) and 1 in a, with `g` its geometry. The copy in the middle (cell 0 of the first size) is upright and
// unmoved: it is the one the view goes into.
vec4 copies_at(vec2 q, float size_, bool first, float seed, vec2 c0, out vec4 g) {
    vec4 best = vec4(0.0);
    float bd = 1.0e9;
    g = vec4(0.0);
    vec2 base = floor(vec2(q.x, q.y / 0.87) + 0.5);
    for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
        vec2 cell = base + vec2(i, j);
        vec2 ctr = vec2(cell.x + 0.5 * mod(cell.y, 2.0), cell.y * 0.87);
        bool mid = first && cell == vec2(0.0);
        float far_ = mid ? 0.0 : 1.0;
        float h1 = hash(cell + seed), h2 = hash(cell.yx + 3.1 + seed);
        ctr += far_ * 0.30 * vec2(h1 - 0.5, h2 - 0.5);
        vec2 at = c0 + ctr / (nest_n * size_) / vec2(p_asp, 1.0);          // where this copy sits on the first model's picture
        if (at.x < 0.0 || at.x > 1.0 || at.y < 0.0 || at.y > 1.0) continue;
        vec4 ga_ = texture(ga, at);
        if (ga_.w <= 0.0 && !mid) continue;
        vec3 ca = texture(sa, at).rgb;
        float lum = max(ca.r, max(ca.g, ca.b));
        float grow = emerge * (mid ? 1.0 : mix(0.55, 1.0, clamp(lum * 1.6, 0.0, 1.0))) * (mid ? 1.0 : 1.0 - clear_);
        if (grow < 0.02) continue;
        float ang = far_ * ((h1 - 0.5) * 1.1 + 0.25 * sin(0.2 * m_wph + 6.283 * h2)) * (1.0 - clear_);   // each leans its own way, and sways slowly
        vec2 l = q - ctr;
        l = mat2(cos(ang), -sin(ang), sin(ang), cos(ang)) * l;
        float kappa = mix(1.75, 1.0, mid ? smoothstep(0.0, 1.0, zoom) : 0.0) * grow;
        vec2 t = c0 + (l / kappa) / vec2(p_asp, 1.0);
        if (t.x < 0.0 || t.x > 1.0 || t.y < 0.0 || t.y > 1.0) continue;
        vec4 gb_ = texture(gb, t);
        if (gb_.w <= 0.0) continue;
        float d = dot(l, l);
        if (d >= bd) continue;
        bd = d;
        vec3 cb = texture(sb, t).rgb;
        float lb = min(max(cb.r, max(cb.g, cb.b)), 0.75);        // (its bright outline flattened: it would glitter)
        // the first model's own picture at this place, shaded by the second's: a copy is a gentle print on it, so one
        // going past changes a place's brightness by a fifth at most
        vec3 under = g_on > 0.0 ? g_body : ca * mix(1.0, 0.3, smoothstep(0.04, 0.45, zoom));
        vec3 tint = mix(under, cb / max(lb, 0.08) * max(under.r, max(under.g, under.b)), 0.3) * (0.84 + 0.32 * lb);
        best = vec4(mid ? mix(tint, cb, smoothstep(0.45, 1.0, zoom)) : tint * (1.0 - clear_), 1.0);
        g = vec4(gb_.xyz, mix(ga_.w > 0.0 ? ga_.w : gb_.w, gb_.w, mid ? smoothstep(0.3, 1.0, zoom) : 0.0));
    }
    return best;
}
void main() {
    vec2 t0 = tile(uv);
    vec2 c0 = proj(p_c);
    float z = pow(nest_n, zoom);
    vec2 s = (t0 - c0) * vec2(p_asp, 1.0) / z;                 // the place on the first model's picture, from the middle
    vec2 ta = c0 + s / vec2(p_asp, 1.0);
    vec2 q = s * nest_n;
    float r = length(q);
    q += smoothstep(0.7, 2.5, r) * (0.10 + 0.25 * m_wave) * vec2(sin(1.3 * q.y + m_wph), sin(1.1 * q.x - 0.8 * m_wph));
    vec4 g1, g2;
    // three sizes, each 2.6 times finer and turned against the last (a plain grid would read as wallpaper); the
    // finest comes in as the view goes in, so there is always a smaller one: the same picture at every depth
    vec4 body = texture(sa, ta);
    vec4 gbody = texture(ga, ta);
    float on = gbody.w > 0.0 ? 1.0 : 0.0;
    // going in, the first model's picture is enlarged many times and its light and dark parts sweep the frame: it
    // dims to a third on the way (and its copies with it), which also leaves the middle copy the brightest thing
    float deep = mix(1.0, 0.3, smoothstep(0.04, 0.45, zoom));
    body.rgb *= deep;
    g_body = body.rgb; g_on = on;
    vec4 c1 = copies_at(q, 1.0, true, 0.0, c0, g1);
    vec4 c2 = vec4(0.0);
    float fine = 1.0;
    if (c1.a <= 0.0) {
        mat2 r2 = mat2(0.921, -0.389, 0.389, 0.921), r3 = mat2(0.766, 0.643, -0.643, 0.766);
        c2 = copies_at(r2 * q * 2.6 + 0.37, 2.6, false, 17.0, c0, g2);
        if (c2.a <= 0.0) { c2 = copies_at(r3 * q * 6.76 + 0.61, 6.76, false, 41.0, c0, g2); fine = smoothstep(0.1, 0.45, zoom); }
    }
    // the first model stays under its copies, a little dimmer, and they carry its light: a copy going past changes a
    // place's brightness only a little (they move fast near the frame's edge; see the flash numbers in DESIGN.md).
    // All of it but the middle copy fades in one go at the end.
    vec3 c = body.rgb * on * mix(1.0, 0.85, emerge) * (1.0 - clear_);
    vec4 g = gbody * on * (1.0 - step(0.98, clear_));
    if (c1.a > 0.0) { c = c1.rgb; g = g1; }
    else if (c2.a > 0.0) c = mix(c, c2.rgb, fine * emerge * (1.0 - clear_));
    if (g.w <= 0.0) { nothing(); return; }
    float h = (-p_c.z - g.w) / p_r;
    surf = vec4(drift(c, h), 0.0);
    geo = g;
    aura = vec4(0.0);
}"""


# Smoke (mode 8). The matter of both models as points: one for every SMOKE_DIV-th pixel of each model's picture. A point
# of the first model starts where its pixel is on that model (the depth buffer gives the place) and ends on the second
# model, at a place a part-turn round the middle from its own (the nearest covered one); a point of the second model
# ends on its own pixel and starts on the first the same way. So at the start all of them make the first form, at the
# end the second, and it is the same points throughout: nothing fades. On the way the air carries them: a
# divergence-free flow (the curl of a slow potential, so wisps neither bunch nor thin as they would in plain noise), a
# draft that turns round the upright axis and one that lifts. They leave and arrive by height, layer by layer.
SMOKE_DIV = 3
SMOKE_VS = """#version 330
uniform sampler2D sa, ga, sb, gb, na, nb;
uniform vec2 p_tan;
uniform vec3 p_c;
uniform float p_r, p_asp;
uniform ivec2 grid;
uniform int pop;
uniform float t_, fluid, m_wave, m_shiver, m_time, m_wph, px;
out vec4 v_col;
const float PI = 3.14159265;
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
vec3 at(sampler2D g, vec2 t) { float w = texture(g, t).w; return vec3((2.0 * t - 1.0) * p_tan, -1.0) * w; }
vec3 flow(vec3 q, float w) {              // the curl of a potential: no sources, no sinks
    return vec3(1.55 * cos(3.1 * q.y + 2.0 * w) - 1.1 * cos(1.1 * q.z + 1.7 * w),
                1.45 * cos(2.9 * q.z - w) - 1.5 * cos(1.5 * q.x - w),
                1.35 * cos(2.7 * q.x + w) - 1.3 * cos(1.3 * q.y + w));
}
void main() {
    v_col = vec4(0.0);
    gl_Position = vec4(-3.0, -3.0, 0.0, 1.0);
    gl_PointSize = 1.0;
    vec2 cell = vec2(gl_VertexID % grid.x, gl_VertexID / grid.x);
    float h1 = hash(cell), h2 = hash(cell + 7.3), h3 = hash(cell.yx + 19.1);
    vec2 own = (cell + vec2(h1, h2)) / vec2(grid);
    vec2 c0 = (p_c.xy / max(-p_c.z, 1.0e-4)) / p_tan * 0.5 + 0.5;
    float ang = (h3 > 0.5 ? 0.7 : -0.7) * (0.5 + h1);
    vec2 d = (own - c0) * vec2(p_asp, 1.0);
    vec2 far_ = c0 + mat2(cos(ang), -sin(ang), sin(ang), cos(ang)) * d * (0.55 + 0.8 * h2) / vec2(p_asp, 1.0);
    vec2 ua, ub;
    if (pop == 0) {
        if (texture(ga, own).w <= 0.0) return;
        ua = own;
        ub = texture(gb, far_).w > 0.0 ? far_ : texture(nb, clamp(far_, 0.0, 1.0)).xy;
    } else {
        if (texture(gb, own).w <= 0.0) return;
        ub = own;
        ua = texture(ga, far_).w > 0.0 ? far_ : texture(na, clamp(far_, 0.0, 1.0)).xy;
    }
    if (ua.x < 0.0 || ub.x < 0.0 || texture(ga, ua).w <= 0.0 || texture(gb, ub).w <= 0.0) return;
    vec3 pa = at(ga, ua), pb = at(gb, ub);
    float s = clamp(t_ * 1.5 - 0.5 * (0.8 * ub.y + 0.2 * h3), 0.0, 1.0);        // by height: layer by layer
    float e = s * s * (3.0 - 2.0 * s);
    float air = sin(PI * s);
    vec3 pos = mix(pa, pb, e);
    vec3 q = (pos - p_c) / p_r;
    float amp = p_r * (0.10 + 0.34 * fluid) * air * (1.0 + 0.6 * m_wave);
    vec3 v = flow(1.3 * q, 0.35 * m_wph) + 0.7 * flow(3.4 * q + 4.0, 0.5 * m_wph + 2.0) + 0.35 * flow(7.9 * q + 1.0, 0.7 * m_wph);
    q += amp / p_r * 0.42 * v;
    float turn = (0.5 + 0.9 * fluid) * air * (0.5 + 0.5 * h1) * (q.y > 0.0 ? 1.0 : -1.0) * 0.6;   // the drafts: round the axis...
    q.xz = mat2(cos(turn), -sin(turn), sin(turn), cos(turn)) * q.xz;
    q.y += 0.22 * fluid * air;                                                                  // ...and up
    q += m_shiver * 0.02 * air * vec3(sin(40.0 * h1 + 9.0 * m_time), sin(40.0 * h2 - 7.0 * m_time), 0.0);
    pos = p_c + q * p_r;
    if (pos.z > -1.0e-3) return;
    gl_Position = vec4(pos.xy / (-pos.z) / p_tan, 0.0, 1.0);
    float big = 1.0 + 1.3 * air;
    gl_PointSize = clamp(px * big * (-p_c.z) / (-pos.z), 1.0, 48.0);
    v_col = vec4(mix(texture(sa, ua).rgb, texture(sb, ub).rgb, e), 1.0) / (big * big);     // spread thin: as much light, over more
}"""
SMOKE_FS = """#version 330
in vec4 v_col;
out vec4 o;
void main() {
    vec2 d = 2.0 * gl_PointCoord - 1.0;
    float a = exp(-3.5 * dot(d, d)) * step(dot(d, d), 1.0);
    o = v_col * a;
}"""
SMOKE = HEAD + LOOK + """
uniform sampler2D acc;
uniform float wA, wB, gain;
void main() {
    vec2 t0 = tile(uv);
    vec4 a = texture(acc, t0);
    float o = (1.0 - exp(-gain * a.a)) * (1.0 - pow(max(wA, wB), 6.0));   // (a solid form has no haze round it)
    vec3 c = a.a > 1.0e-5 ? a.rgb / a.a * o : vec3(0.0);
    vec4 GA = texture(ga, t0), GB = texture(gb, t0);
    float ka = GA.w > 0.0 ? wA : 0.0, kb = GB.w > 0.0 ? wB : 0.0;
    c = mix(c, texture(sa, t0).rgb, ka);
    c = mix(c, texture(sb, t0).rgb, kb);
    float shown = max(o, max(ka, kb));
    if (shown < 0.10) { nothing(); return; }     // (thin haze is left out: the picture has no half-covered places)
    surf = vec4(c, 0.0);
    geo = ka > 0.5 ? GA : kb > 0.5 ? GB : vec4(0.0, 0.0, 1.0, -p_c.z);
    aura = vec4(0.0);
}"""


def smoke_grid(size):
    """Points across and down for a picture of `size`: one every SMOKE_DIV pixels of at most SMOKE_MAX."""
    return (max(min(int(size[0]), SMOKE_MAX[0]) // SMOKE_DIV, 1), max(min(int(size[1]), SMOKE_MAX[1]) // SMOKE_DIV, 1))


def sway_of(vals, m):
    """The camera's sway round the object (yaw, pitch in radians) for a relief or a pivot: none on a form, most at the
    middle of a change, slow (one swing every 8 beats), as far as `morph_flow` says. Pure."""
    bump = min(max(float(m.get("bump", 0.0)), 0.0), 1.0)
    flow = min(max(float(vals.get("morph_flow", 0.5)), 0.0), 1.0)
    beat = float(m.get("beat", 0.0))
    amp = SWAY * (0.35 + 0.65 * flow) * bump
    return (amp * math.sin(2.0 * math.pi * beat / 8.0), 0.3 * amp * math.sin(2.0 * math.pi * beat / 11.0 + 1.0))


class Percepts:
    def __init__(self, ctx, created):
        self.ctx, self.created = ctx, created
        self._progs = None
        self._tgts = OrderedDict()

    def _programs(self):
        if self._progs is None:
            out = {}
            try:
                prog = self.ctx.program(vertex_shader=SMOKE_VS, fragment_shader=SMOKE_FS)
                out["points"] = (prog, self.ctx.vertex_array(prog, []))
                for name, fs in (("grab", GRAB), ("seed", SEED), ("flood", FLOOD), ("height", HEIGHT), ("relief", RELIEF),
                                 ("pivot", PIVOT), ("nest", NESTED), ("smoke", SMOKE)):
                    prog = self.ctx.program(vertex_shader=_sh.VERTEX, fragment_shader=fs)
                    out[name] = (prog, self.ctx.vertex_array(prog, []))
            except moderngl.Error as e:
                raise RuntimeError(f"stage.render: the perception morph shaders failed to compile:\n{e}") from None
            for prog, _ in out.values():
                for name, unit in (("sa", UNIT_SA), ("ga", UNIT_GA), ("sb", UNIT_SB), ("gb", UNIT_GB), ("ha", UNIT_HA),
                                   ("hb", UNIT_HB), ("seeds", UNIT_J), ("geo", UNIT_GA), ("src_s", UNIT_SA), ("src_g", UNIT_GA),
                                   ("na", UNIT_HA), ("nb", UNIT_HB), ("acc", UNIT_J)):
                    u = prog.get(name, None)
                    if u is not None:
                        u.value = unit
            self._progs = out
            self.created["program"] += len(out)
        return self._progs

    def _target(self, size):
        t = self._tgts.get(size)
        if t is not None:
            self._tgts.move_to_end(size)
            t["t_used"] = time.monotonic()
            return t
        while len(self._tgts) >= TARGETS:
            self._release_target(self._tgts.popitem(last=False)[1])
        ctx = self.ctx
        small = (max(size[0] // JFA_DIV, 1), max(size[1] // JFA_DIV, 1))
        t = dict(size=size, small=small, t_used=time.monotonic())

        def tex(name, sz, comps, dtype, linear):
            x = ctx.texture(sz, comps, dtype=dtype)
            x.filter = (moderngl.LINEAR, moderngl.LINEAR) if linear else (moderngl.NEAREST, moderngl.NEAREST)
            x.repeat_x = x.repeat_y = False
            t[name] = x
            return x

        for i in (0, 1):
            t[f"grab{i}"] = ctx.framebuffer([tex(f"s{i}", size, 4, "f1", True), tex(f"g{i}", size, 4, "f2", False)])
            t[f"hf{i}"] = ctx.framebuffer([tex(f"h{i}", size, 4, "f2", True)])
            t[f"jf{i}"] = ctx.framebuffer([tex(f"j{i}", small, 2, "f4", False)])
            t[f"nf{i}"] = ctx.framebuffer([tex(f"n{i}", small, 2, "f4", False)])     # the nearest covered place (smoke)
        t["accf"] = ctx.framebuffer([tex("acc", size, 4, "f2", True)])
        t["fbo"] = ctx.framebuffer([tex("surf", size, 4, "f1", True), tex("geo", size, 4, "f2", False), tex("aura", size, 4, "f2", True)])
        self._tgts[size] = t
        self.created["model_target"] += 14
        return t

    @staticmethod
    def _release_target(t):
        for k, v in list(t.items()):
            if k not in ("size", "small", "t_used"):
                v.release()

    @staticmethod
    def _set(prog, name, value):
        u = prog.get(name, None)
        if u is not None:
            u.value = value

    def tidy(self, now=None):
        """Let go of the render targets no morph has drawn into for IDLE_S (they are made again when one does)."""
        now = time.monotonic() if now is None else now
        for size in [s for s, t in self._tgts.items() if now - t["t_used"] > IDLE_S]:
            self._release_target(self._tgts.pop(size))

    def bytes(self):
        return sum(t["size"][0] * t["size"][1] * (2 * (4 + 8 + 8) + 4 + 8 + 8 + 8) + t["small"][0] * t["small"][1] * 32
                   for t in self._tgts.values())

    def _view(self, prog, view, size, radius):
        ty = math.tan(self._fov() / 2.0)
        aspect = size[0] / float(size[1])
        self._set(prog, "p_tan", (ty * aspect, ty))
        self._set(prog, "p_c", tuple(float(x) for x in np.asarray(view, np.float64)[:3, 3]))
        self._set(prog, "p_r", float(radius))
        self._set(prog, "p_asp", aspect)

    @staticmethod
    def _fov():
        from . import models
        return models.FOV_Y

    def grab(self, which, surf, geo, size, view, radius):
        """Keep model `which`'s (0 the first, 1 the second) pictures as the triangle pass has just drawn them, and
        build its height map."""
        progs = self._programs()
        t = self._target(size)
        ctx = self.ctx
        ctx.disable(moderngl.BLEND)
        ctx.disable(moderngl.DEPTH_TEST)
        for prog, _ in (progs["grab"], progs["seed"], progs["flood"], progs["height"]):
            self._view(prog, view, size, radius)
        surf.use(UNIT_SA)
        geo.use(UNIT_GA)
        t[f"grab{which}"].use()
        progs["grab"][1].render(moderngl.TRIANGLES, vertices=3)
        t[f"g{which}"].use(UNIT_GA)
        src, dst = 0, 1
        t["jf0"].use()
        progs["seed"][1].render(moderngl.TRIANGLES, vertices=3)
        fprog, fvao = progs["flood"]
        for step in JFA_STEPS:
            if step > max(t["small"]):
                continue
            t[f"j{src}"].use(UNIT_J)
            self._set(fprog, "step_", (step / t["small"][0], step / t["small"][1]))
            t[f"jf{dst}"].use()
            fvao.render(moderngl.TRIANGLES, vertices=3)
            src, dst = dst, src
        t[f"j{src}"].use(UNIT_J)
        t[f"hf{which}"].use()
        progs["height"][1].render(moderngl.TRIANGLES, vertices=3)
        self._set(fprog, "step_", (0.0, 0.0))                 # and a copy of the nearest covered places, kept per model
        t[f"nf{which}"].use()
        fvao.render(moderngl.TRIANGLES, vertices=3)

    def render(self, m, vals, view, size, radius, u):
        """The picture of perception mode `m["mode"]` at `m["t"]` from the two grabbed models. `u` is
        morphs.uniforms(...) (the shared morph numbers). Returns (surface, geometry, lines or None)."""
        progs = self._programs()
        t = self._target(size)
        mode = int(m.get("mode", _morph.PERCEPT))
        plan = _morph.percept_plan(mode, m.get("t", 0.0))
        if mode == 8:
            self._points(t, progs, m, vals, view, size, radius, u, plan)
        prog, vao = progs["pivot" if mode == 6 else "nest" if mode == 7 else "smoke" if mode == 8 else "relief"]
        self._view(prog, view, size, radius)
        for k in ("m_bump", "m_lines", "m_color", "m_wave", "m_shiver", "m_time", "m_wph", "m_flow", "m_copies", "m_spread"):
            self._set(prog, k, u[k])
        self._set(prog, "u_hue", float(vals.get("hue", 0.0)))
        self._set(prog, "u_saturation", float(vals.get("saturation", 0.0)))
        sway = sway_of(vals, m)
        dive = min(max(float(vals.get("morph_dive", 0.0)), 0.0), 1.0) * u["m_bump"]
        self._set(prog, "sway", sway)
        self._set(prog, "dive", dive)
        self._set(prog, "wA", plan["wA"])
        self._set(prog, "wB", plan["wB"])
        self._set(prog, "mix_", plan["mix"])
        self._set(prog, "flat_", plan["flat"])
        self._set(prog, "swap_", plan["swap"])
        self._set(prog, "turn_", plan["turn"])
        self._set(prog, "cutA", plan["cutA"])
        self._set(prog, "cutB", plan["cutB"])
        self._set(prog, "emerge", plan["emerge"])
        self._set(prog, "zoom", plan["zoom"])
        self._set(prog, "clear_", plan["clear"])
        self._set(prog, "nest_n", NEST)
        self._set(prog, "gain", 1.6)
        t["acc"].use(UNIT_J)
        for name, unit in (("s0", UNIT_SA), ("g0", UNIT_GA), ("s1", UNIT_SB), ("g1", UNIT_GB), ("h0", UNIT_HA), ("h1", UNIT_HB)):
            t[name].use(unit)
        ctx = self.ctx
        ctx.disable(moderngl.BLEND)
        ctx.disable(moderngl.DEPTH_TEST)
        t["fbo"].use()
        vao.render(moderngl.TRIANGLES, vertices=3)
        lines = mode < 7 and u["m_lines"] > 0.0 and (u["m_bump"] > 0.0 or plan["flat"] > 0.0)
        return t["surf"], t["geo"], (t["aura"] if lines else None)

    def _points(self, t, progs, m, vals, view, size, radius, u, plan):
        """The smoke's points, added up into t["acc"] (rgb: colour times weight, a: weight)."""
        ctx = self.ctx
        prog, vao = progs["points"]
        self._view(prog, view, size, radius)
        grid = smoke_grid(size)
        self._set(prog, "grid", grid)
        self._set(prog, "t_", plan["mix"])
        self._set(prog, "fluid", u.get("m_fluid", 0.6))
        self._set(prog, "px", 2.4 * size[1] / float(grid[1]))        # a point covers its share of the picture, whatever the size
        for k in ("m_wave", "m_shiver", "m_time", "m_wph"):
            self._set(prog, k, u[k])
        for name, unit in (("s0", UNIT_SA), ("g0", UNIT_GA), ("s1", UNIT_SB), ("g1", UNIT_GB), ("n0", UNIT_HA), ("n1", UNIT_HB)):
            t[name].use(unit)
        t["accf"].use()
        t["accf"].clear(0.0, 0.0, 0.0, 0.0)
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        ctx.enable(moderngl.PROGRAM_POINT_SIZE)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        for pop in (0, 1):
            self._set(prog, "pop", pop)
            vao.render(moderngl.POINTS, vertices=grid[0] * grid[1])
        ctx.disable(moderngl.BLEND)
        ctx.disable(moderngl.PROGRAM_POINT_SIZE)
        ctx.blend_func = moderngl.DEFAULT_BLENDING

    def release(self):
        for t in self._tgts.values():
            self._release_target(t)
        self._tgts.clear()
        for prog, vao in (self._progs or {}).values():
            vao.release()
            prog.release()
        self._progs = None
