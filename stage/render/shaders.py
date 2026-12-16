"""GLSL sources for the Stage compositor: one fragment shader per effect, blend, transition and helper pass.

This module is only text. It builds the source strings; stage.render.compositor compiles them (all at start-up)
and decides which pass runs when. It holds no GL objects and does not import moderngl.

Coordinate conventions used by every shader:
  uv      texture coordinates of the pass, (0,0) bottom-left as OpenGL stores render targets.
  p       screen units: uv * 2 - 1, so x and y run -1..1 and y points UP. x = 1 is the right edge.
  q       aspect-corrected screen units: (p.x * aspect, p.y). One unit is half the screen height, so a circle in
          q is a circle on screen.
All colours are premultiplied light; render targets are RGBA16F. By default the working space is the encoded
(sRGB) space, as Resolume mixes. With the compositor's linear_light option (uniform lin_mode = 1) DRAW decodes every
clip to linear light, so fades, transitions, layer blends and the glow blur mix light; effects and selections still
see encoded values (EFFECT_MAIN and the SRC helpers convert at their edges, so their controls keep their meaning), and
the output stage encodes again.

The output stage (FINAL, and the flash limiter's passes, which must see what is shown) is out_enc(): encode if
linear, master, then tone(): with soft_hl on, a hue-preserving shoulder that leaves every pixel whose largest channel
is at or below `knee` untouched and rolls brighter ones off smoothly toward 1 (scaling the channels together, plus a
little white for extreme overload); with it off, the old hard clamp. FINAL then adds animated triangular-PDF noise
of 1 LSB before the 8-bit output (dither), faded out at exact black and white so they stay exact.
"""
import math


VERTEX = """
#version 330
out vec2 uv;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    uv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

COMMON = """
in vec2 uv;
out vec4 frag;
uniform vec2 res;
uniform float aspect;
const float PI = 3.14159265358979;
const float TAU = 6.28318530717959;
float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
vec3 rgb2hsv(vec3 c) {
    vec4 K = vec4(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
    vec4 p = mix(vec4(c.bg, K.wz), vec4(c.gb, K.xy), step(c.b, c.g));
    vec4 q = mix(vec4(p.xyw, c.r), vec4(c.r, p.yzx), step(p.x, c.r));
    float d = q.x - min(q.w, q.y);
    float e = 1.0e-10;
    return vec3(abs(q.z + (q.w - q.y) / (6.0 * d + e)), d / (q.x + e), q.x);
}
vec3 hsv2rgb(vec3 c) {
    vec3 p = abs(fract(c.xxx + vec3(1.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0);
    return c.z * mix(vec3(1.0), clamp(p - 1.0, 0.0, 1.0), c.y);
}
float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}
float vnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash12(i), hash12(i + vec2(1.0, 0.0)), u.x),
               mix(hash12(i + vec2(0.0, 1.0)), hash12(i + vec2(1.0, 1.0)), u.x), u.y);
}
float vnoise_per(vec2 p, float period) {     // value noise that repeats every `period` cells on both axes
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    vec2 a = mod(i, period), b = mod(i + 1.0, period);
    return mix(mix(hash12(a), hash12(vec2(b.x, a.y)), u.x), mix(hash12(vec2(a.x, b.y)), hash12(b), u.x), u.y);
}
vec3 srgb_lin(vec3 c) {
    c = clamp(c, 0.0, 1.0);
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));
}
vec3 lin_srgb(vec3 c) {
    c = clamp(c, 0.0, 1.0);
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
}
vec3 enc_x(vec3 c) {                         // linear -> encoded, NOT clamped above 1 (overbright light survives)
    c = max(c, 0.0);
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
}
vec3 dec_x(vec3 c) {                         // encoded -> linear, NOT clamped above 1
    c = max(c, 0.0);
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));
}
uniform float lin_mode;                      // 1: the working buffers hold linear light (compositor linear_light)
float pm_a(vec4 c) { return clamp(max(c.a, max(c.r, max(c.g, c.b))), 0.0, 1.0); }
vec4 to_enc(vec4 c) {                        // a working-space premultiplied colour, encoded (identity by default)
    if (lin_mode < 0.5) return c;
    float a = pm_a(c);
    return a > 1.0e-6 ? vec4(enc_x(c.rgb / a) * a, c.a) : c;
}
vec4 to_lin(vec4 c) {                        // back to the working space
    if (lin_mode < 0.5) return c;
    float a = pm_a(c);
    return a > 1.0e-6 ? vec4(dec_x(c.rgb / a) * a, c.a) : c;
}
float rel_lum(vec3 lin) { return dot(lin, vec3(0.2126, 0.7152, 0.0722)); }
float red_energy(vec3 lin) { return max(lin.r - lin.g - lin.b, 0.0); }
vec2 to_p(vec2 t) { return t * 2.0 - 1.0; }
vec2 to_q(vec2 t) { vec2 p = t * 2.0 - 1.0; return vec2(p.x * aspect, p.y); }
vec2 from_q(vec2 q) { return vec2(q.x / aspect, q.y) * 0.5 + 0.5; }
mat2 rot(float a) { float c = cos(a), s = sin(a); return mat2(c, s, -s, c); }   // rot(a) * v turns v CCW by a
vec4 tex0(sampler2D s, vec2 t) {            // transparent black outside the picture, never smeared edges
    if (t.x < 0.0 || t.y < 0.0 || t.x > 1.0 || t.y > 1.0) return vec4(0.0);
    return texture(s, t);
}
vec2 mirror_uv(vec2 t) { return 1.0 - abs(1.0 - mod(t, 2.0)); }
vec2 mirror_dir(vec2 t) { return 1.0 - 2.0 * step(1.0, mod(t, 2.0)); }   // d mirror_uv / dt per axis: +1 or -1
float cov(vec4 c) { return max(c.a, min(1.0, max(c.r, max(c.g, c.b)))); }    // how much picture is here
vec3 unpm(vec4 c, float a) { return a > 1.0e-4 ? c.rgb / a : vec3(0.0); }
"""

# Selection masks. sel_p holds the selection's controls in the registry order of stage.effects.SELECTIONS.
SELECTION = """
uniform int sel_kind;          // 0 all, 1 luma, 2 hue, 3 radial, 4 band, 5 depth
uniform float sel_p[6];
// depth: the clip's depth map (a texture array, frame-locked with the clip) and the draw's transform, so a pixel of
// the pass finds its place in the clip as DRAW placed it (dep_a = x, y, scale, turn; dep_b = clip aspect, zoom
// centre x, y, zoom; dep_fit 1 = contain)
uniform sampler2DArray sel_depth;
uniform float dep_frame, dep_fit;
uniform vec4 dep_a, dep_b;
float edge(float e, float s, float x) { s = max(s, 1.0e-5); return smoothstep(e - 0.5 * s, e + 0.5 * s, x); }
float depth_at(vec2 t) {
    vec2 p = to_p(t);
    p = dep_b.yz + (p - dep_b.yz) / dep_b.w;
    vec2 q = rot(-dep_a.w * TAU) * vec2((p.x - dep_a.x) * aspect, p.y - dep_a.y) / dep_a.z;
    float ca = dep_b.x;
    vec2 hs = ca >= aspect ? vec2(ca, 1.0) : vec2(aspect, aspect / ca);
    if (dep_fit > 0.5) hs = ca >= aspect ? vec2(aspect, aspect / ca) : vec2(ca, 1.0);
    vec2 k = q / hs;
    if (abs(k.x) > 1.0 || abs(k.y) > 1.0) return 0.0;            // outside the clip: as far as can be
    return texture(sel_depth, vec3(k.x * 0.5 + 0.5, 0.5 - k.y * 0.5, dep_frame)).g;   // green: DXT1's finest steps
}
float sel_mask(vec4 c, vec2 t) {
    if (sel_kind == 0) return 1.0;
    float m = 1.0, inv = 0.0;
    if (sel_kind == 5) {                                           // (near, far, soft, invert): far..near selected
        float d = depth_at(t);
        m = (sel_p[1] <= 0.0 ? 1.0 : edge(sel_p[1], sel_p[2], d)) * (sel_p[0] >= 1.0 ? 1.0 : 1.0 - edge(sel_p[0], sel_p[2], d));
        inv = sel_p[3];
    } else if (sel_kind == 1) {
        float l = luma(c.rgb);
        m = (sel_p[0] <= 0.0 ? 1.0 : edge(sel_p[0], sel_p[2], l)) * (sel_p[1] >= 1.0 ? 1.0 : 1.0 - edge(sel_p[1], sel_p[2], l));
        inv = sel_p[3];
    } else if (sel_kind == 2) {
        vec3 h = rgb2hsv(clamp(c.rgb, 0.0, 1.0));
        float d = abs(fract(h.x - sel_p[0] + 0.5) - 0.5);
        m = (1.0 - edge(sel_p[1], sel_p[2], d)) * edge(sel_p[3], 0.02, h.y + 0.01);
        inv = sel_p[4];
    } else if (sel_kind == 3) {
        float d = length(to_q(t) - vec2(sel_p[0] * aspect, sel_p[1]));
        float r = sel_p[2], w = sel_p[3], s = sel_p[4];
        m = (1.0 - edge(r, s, d)) * clamp(r / max(0.5 * s, 1.0e-5), 0.0, 1.0);   // radius 0: nothing
        if (w < 2.0) {                                         // a ring of thickness w inside the radius
            if (r - w > 0.0) m *= edge(r - w, s, d);
            m *= clamp(w / max(0.5 * s, 1.0e-5), 0.0, 1.0);    // thickness 0: nothing
        }
        inv = sel_p[5];
    } else if (sel_kind == 4) {
        float a = sel_p[2] * TAU;
        vec2 n = vec2(cos(a), sin(a));
        float sd = dot(to_q(t), n) / dot(abs(n), vec2(aspect, 1.0));
        m = (1.0 - edge(0.5 * sel_p[1], sel_p[3], abs(sd - sel_p[0])))
            * clamp(sel_p[1] / max(sel_p[3], 1.0e-5), 0.0, 1.0);                  // width 0: nothing
        inv = sel_p[4];
    }
    return inv > 0.5 ? 1.0 - m : m;
}
"""

EFFECT_HEAD = """
const float FX_CEILING = 16.0;    // no effect may push a value past this (half floats saturate at 65504)
const float GLOW_GAIN = 1.5;      // glow amount 1 adds the above-threshold light 1.5 times (screen-style)
uniform sampler2D src;
uniform sampler2D aux;
uniform float beat;
uniform float u_mix;              // every effect: wet / dry (its result is mixed in by mix times the selection)
// effects read their source through these, so they always see encoded values (see the module notes)
vec4 SRC(vec2 t) { return to_enc(texture(src, t)); }
vec4 SRCG(vec2 t, vec2 dx, vec2 dy) { return to_enc(textureGrad(src, t, dx, dy)); }   // explicit footprint
vec4 SRCL(vec2 t, float l) { return to_enc(textureLod(src, t, l)); }
vec4 tex0s(vec2 t) {                       // transparent black outside the picture, never smeared edges
    if (t.x < 0.0 || t.y < 0.0 || t.x > 1.0 || t.y > 1.0) return vec4(0.0);
    return SRC(t);
}
vec4 tex0a(vec2 t) {
    if (t.x < 0.0 || t.y < 0.0 || t.x > 1.0 || t.y > 1.0) return vec4(0.0);
    return to_enc(texture(aux, t));
}
"""

EFFECT_MAIN = """
void main() {
    vec4 c = to_enc(texture(src, uv));
    vec4 e = effect(c, uv);
    if (any(isnan(e)) || any(isinf(e))) e = c;
    frag = to_lin(mix(c, clamp(e, vec4(0.0), vec4(FX_CEILING)), sel_mask(c, uv) * clamp(u_mix, 0.0, 1.0)));
}
"""

# glow applies its selection where the light is EMITTED (the bright pass, GLOW_BLUR), not to its output: "luma
# above 0.6 + glow" makes the bright lines glow, and their halo spills over the dark pixels around them.
EFFECT_MAIN_GLOW = """
void main() {
    vec4 c = to_enc(texture(src, uv));
    vec4 e = effect(c, uv);
    if (any(isnan(e)) || any(isinf(e))) e = c;
    frag = to_lin(mix(c, clamp(e, vec4(0.0), vec4(FX_CEILING)), clamp(u_mix, 0.0, 1.0)));
}
"""

# Each body defines vec4 effect(vec4 c, vec2 t) with uniforms u_<control name> (names from stage.effects).
EFFECTS = {
    "glow": """
uniform float u_amount;
uniform sampler2D aux2;
uniform sampler2D aux3;
uniform sampler2D aux4;
uniform vec4 gw;                  // weights of the four blur levels, summing to 1 (from the radius)
vec4 effect(vec4 c, vec2 t) {
    // the levels hold only the light above the threshold (soft knee), blurred with weights that sum to 1. It is added
    // the way screen adds: strongly on dark pixels, hardly at all on pixels already near white, so bloom spreads
    // around highlights without flattening bright areas to white. In linear mode the levels hold linear light and
    // the add happens in linear light too.
    vec3 b = (gw.x * texture(aux, t).rgb + gw.y * texture(aux2, t).rgb + gw.z * texture(aux3, t).rgb
              + gw.w * texture(aux4, t).rgb) * (GLOW_GAIN * u_amount);
    vec4 w = to_lin(c);
    return to_enc(vec4(w.rgb + b * max(1.0 - w.rgb, 0.0), max(w.a, min(1.0, w.a + luma(b)))));
}""",
    "hue": """
uniform float u_amount, u_saturation;
vec4 effect(vec4 c, vec2 t) {
    float a = cov(c);
    vec3 h = rgb2hsv(max(unpm(c, a), 0.0));
    h.x = fract(h.x + u_amount);
    h.y = clamp(h.y * u_saturation, 0.0, 1.0);
    return vec4(hsv2rgb(h) * a, c.a);
}""",
    "levels": """
uniform float u_brightness, u_contrast, u_gamma;
vec4 effect(vec4 c, vec2 t) {
    float a = cov(c);
    vec3 x = unpm(c, a) * u_brightness;
    x = (x - 0.5) * u_contrast + 0.5;
    x = pow(max(x, 0.0), vec3(1.0 / u_gamma));
    return vec4(x * a, c.a);
}""",
    "kaleidoscope": """
uniform float u_folds, u_angle, u_zoom;
vec4 effect(vec4 c, vec2 t) {
    vec2 q = to_q(t);
    float r = length(q) / u_zoom;
    float a = atan(q.y, q.x) - u_angle * TAU;
    float w = TAU / max(u_folds, 2.0);
    a = mod(a, w);
    a = min(a, w - a) + u_angle * TAU;
    vec4 k = SRC(mirror_uv(from_q(vec2(cos(a), sin(a)) * r)));    // continuous mapping: mip footprint is right
    return k;
}""",
    "mirror": """
uniform float u_mode, u_offset;
vec4 effect(vec4 c, vec2 t) {
    vec2 p = to_p(t);
    int m = int(u_mode + 0.5);
    float o = u_offset;
    if (m == 0 || m == 2) p.x = o - abs(p.x - o);          // the left side is kept
    if (m == 1 || m == 2) p.y = o + abs(p.y - o);          // the top side is kept
    if (m == 3) {                                          // across the 45 degree line, upper-left kept: a true
        vec2 d = to_q(t) - vec2(o * aspect, 0.0);          // reflection (aspect-corrected), and where it lands
        if (d.y < d.x) d = d.yx;                           // outside the picture the picture mirrors on (no hole)
        return SRC(mirror_uv(from_q(d + vec2(o * aspect, 0.0))));
    }
    return tex0s(p * 0.5 + 0.5);
}""",
    "displace": """
uniform float u_amount, u_scale, u_speed, u_angle, phase;    // phase: speed integrated over beats, mod 64
vec4 effect(vec4 c, vec2 t) {
    if (u_amount <= 0.0) return c;
    vec2 q = to_q(t) * u_scale * 0.5;
    float tm = phase;
    vec2 n = vec2(vnoise_per(q + vec2(tm, 0.0), 64.0), vnoise_per(q + vec2(5.2, 1.3 - tm), 64.0)) * 2.0 - 1.0;
    vec2 dir = vec2(cos(u_angle * TAU), sin(u_angle * TAU));
    vec2 d = (n + dir * vnoise_per(q * 0.5 + vec2(9.1 + tm * 0.5), 32.0)) * u_amount * 0.08;
    return SRC(clamp(t + vec2(d.x / aspect, d.y), 0.0, 1.0));
}""",
    "zoom": """
uniform float u_amount, u_x, u_y;
vec4 effect(vec4 c, vec2 t) {
    if (u_amount == 0.0) return c;
    vec2 ctr = vec2(u_x * aspect, u_y);
    return tex0s(from_q(ctr + (to_q(t) - ctr) / exp2(u_amount)));
}""",
    "trails": """
uniform float u_amount, u_zoom, u_rotate, u_hue_drift;
vec4 effect(vec4 c, vec2 t) {
    if (u_amount <= 0.0) return c;
    vec2 q = rot(-u_rotate * TAU * 0.5) * to_q(t) / (1.0 + u_zoom * 0.5);
    vec4 h = tex0a(from_q(q));
    if (u_hue_drift > 0.0) {
        float a = cov(h);
        vec3 hs = rgb2hsv(max(unpm(h, a), 0.0));
        hs.x = fract(hs.x + u_hue_drift * 0.05);
        h.rgb = hsv2rgb(hs) * a;
    }
    return max(c, h * u_amount);
}""",
    "rgb_split": """
uniform float u_amount, u_angle;
vec4 effect(vec4 c, vec2 t) {
    if (u_amount <= 0.0) return c;
    vec2 d = vec2(cos(u_angle * TAU), sin(u_angle * TAU)) * u_amount * 0.03;
    vec2 o = vec2(d.x / aspect, d.y);
    vec4 r = tex0s(t - o), b = tex0s(t + o);
    return vec4(r.r, c.g, b.b, max(c.a, max(r.a, b.a)));
}""",
    "edges": """
uniform float u_amount, u_width;
float L(vec2 t) { return luma(SRC(t).rgb); }
vec4 effect(vec4 c, vec2 t) {
    if (u_amount <= 0.0) return c;
    vec2 d = u_width / res;
    float tl = L(t + d * vec2(-1, 1)), tc = L(t + d * vec2(0, 1)), tr = L(t + d * vec2(1, 1));
    float ml = L(t + d * vec2(-1, 0)), mr = L(t + d * vec2(1, 0));
    float bl = L(t + d * vec2(-1, -1)), bc = L(t + d * vec2(0, -1)), br = L(t + d * vec2(1, -1));
    float gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
    float gy = (tl + 2.0 * tc + tr) - (bl + 2.0 * bc + br);
    float e = clamp(length(vec2(gx, gy)), 0.0, 1.0);
    return mix(c, vec4(vec3(e), max(c.a, e)), u_amount);
}""",
    # each block is the average of its pixels (up to 8 x 8 taps: one per pixel up to 8 pixel blocks, each reading a level of detail as wide as its share
    # of the block) mixed toward the block's brightest tap by `peak`: a thin neon line stays neon instead of vanishing
    "pixelate": """
uniform float u_size, u_peak;
vec4 effect(vec4 c, vec2 t) {
    if (u_size <= 1.0) return c;
    vec2 b = u_size / res;
    vec2 o = floor(t / b) * b;                               // the block's corner: every tap depends on the block only
    int n = int(clamp(u_size, 1.0, 8.0));
    float lod = log2(max(u_size / float(n), 1.0));
    vec4 sum = vec4(0.0), top = vec4(0.0);
    float best = -1.0;
    for (int j = 0; j < 8; j++) {
        if (j >= n) break;
        for (int i = 0; i < 8; i++) {
            if (i >= n) break;
            vec4 s = SRCL(clamp(o + (vec2(float(i), float(j)) + 0.5) / float(n) * b, 0.0, 1.0), lod);
            sum += s;
            float l = luma(s.rgb) + 1.0e-3 * s.a;
            if (l > best) { best = l; top = s; }
        }
    }
    return mix(sum / float(n * n), top, clamp(u_peak, 0.0, 1.0));
}""",
    "strobe": """
uniform float u_amount, u_on;
vec4 effect(vec4 c, vec2 t) { return u_on > 0.5 ? c : c * (1.0 - u_amount); }   // an opacity strobe
""",
    "invert": """
uniform float u_amount;
vec4 effect(vec4 c, vec2 t) { return vec4(mix(c.rgb, max(vec3(cov(c)) - c.rgb, 0.0), u_amount), c.a); }""",
    "tint": """
uniform float u_amount, u_hue_a, u_hue_b, u_contrast;
vec4 effect(vec4 c, vec2 t) {
    if (u_amount <= 0.0) return c;
    float a = cov(c);
    float l = clamp((luma(unpm(c, a)) - 0.5) * u_contrast + 0.5, 0.0, 1.0);
    vec3 g = mix(hsv2rgb(vec3(u_hue_a, 0.9, 1.0)), hsv2rgb(vec3(u_hue_b, 0.55, 1.0)), l);
    g = min(g * l / max(luma(g), 0.05), vec3(1.5));       // keep the brightness of the original
    return vec4(mix(c.rgb, g * a, u_amount), c.a);
}""",
    "fly_tunnel": """
uniform float u_twist, u_turn_x, u_turn_y, u_radius, u_repeat, u_fog, u_mirror, phase;   // phase: 0..2
vec4 effect(vec4 c, vec2 t) {
    vec2 q = to_q(t) - vec2(u_turn_x * aspect, u_turn_y) * 0.5;
    float r = max(length(q), 1.0e-4);
    float z = u_radius / r;                                // depth along the tunnel
    float a = atan(q.y, q.x) / TAU + u_twist * z * 0.05;
    vec2 g = vec2(a * u_repeat, z * 0.25 + phase);         // continuous, except the angle's cut (a jump of repeat)
    vec2 gx = dFdx(g), gy = dFdy(g);                       // the footprint of the CONTINUOUS coordinates: no
    gx.x -= u_repeat * round(gx.x / u_repeat);             // seam line where fract() wraps (with mipmaps on)
    gy.x -= u_repeat * round(gy.x / u_repeat);
    // mirrored tiles (the default): unlike edges of the clip never meet, so no spokes or rings of seams (an odd
    // repeat still meets itself once, along the angle's cut, at the left)
    vec2 s = u_mirror > 0.5 ? mirror_uv(g) : fract(g);
    vec2 md = (u_mirror > 0.5 ? mirror_dir(g) : vec2(1.0)) * vec2(1.0, -1.0);   // the footprint turns with the lookup
    vec4 col = SRCG(vec2(s.x, 1.0 - s.y), gx * md, gy * md);
    col *= mix(1.0, exp(-z * 0.35), u_fog);
    return col;
}""",
    "fly_plane": """
uniform float u_heading, u_tilt, u_height, u_roll, u_ceiling, u_fog, u_mirror;
uniform vec2 pos;                 // where the camera has travelled to, in tiles, each axis wrapped to 0..2
vec4 effect(vec4 c, vec2 t) {
    vec2 q = rot(-u_roll * PI) * to_q(t);
    bool is_ceiling = u_ceiling > 0.5;
    float h = is_ceiling ? 2.0 * u_tilt - 1.0 : 1.0 - 2.0 * u_tilt;     // the horizon line
    float dy = is_ceiling ? q.y - h : h - q.y;
    float z = u_height / max(dy, 1.0e-4);
    vec2 g = (rot(u_heading * TAU) * vec2(q.x * z, z) + pos * 4.0) * 0.25;
    vec2 gx = dFdx(g), gy = dFdy(g);                       // footprint of the continuous plane coordinates
    float edge_aa = clamp(dy / max(fwidth(dy), 1.0e-6), 0.0, 1.0);   // the horizon: one antialiased pixel
    if (dy <= 0.0) return vec4(0.0);
    vec2 s = u_mirror > 0.5 ? mirror_uv(g) : fract(g);         // mirrored tiles: unlike edges never meet
    vec2 md = (u_mirror > 0.5 ? mirror_dir(g) : vec2(1.0)) * vec2(1.0, -1.0);   // the footprint turns with the lookup
    vec4 col = SRCG(vec2(s.x, 1.0 - s.y), gx * md, gy * md) * edge_aa;
    col *= mix(1.0, exp(-z * 0.15), u_fog);
    return col;
}""",
    # the camera is inside a tube of radius `girth` bent into a ring of radius 1, `offset` across the tube from its
    # middle line (+ toward the outside of the ring), heading round the ring. The tube's wall is found by sphere
    # tracing (inside it the distance to the wall is exact: girth - the distance from the middle line), the picture
    # is wrapped round the ring (ring_tiles) and round the tube (tube_tiles), and the wall is lit by a lamp at the
    # camera, with the picture's brightness as a bump (`relief`).
    "fly_torus": """
uniform float u_girth, u_offset, u_turn_x, u_turn_y, u_fov, u_relief, u_shade, u_fog, u_mirror;
uniform float phase, vphase, ring_tiles, tube_tiles;   // phase: where round the ring (0..1); vphase: roll round the tube
vec4 effect(vec4 c, vec2 t) {
    float r = u_girth;
    float th = phase * TAU;
    vec3 radial = vec3(cos(th), 0.0, sin(th)), fwd = vec3(-sin(th), 0.0, cos(th)), up = vec3(0.0, 1.0, 0.0);
    vec3 right = cross(fwd, up);                          // toward the hole of the ring
    vec3 ro = radial * (1.0 + clamp(u_offset, -1.0, 1.0) * r * 0.85);
    vec3 d = normalize(vec3(to_q(t) * tan(u_fov * 0.5), 1.0));
    d.yz = rot(u_turn_y * PI * 0.5) * d.yz;
    d.xz = rot(-u_turn_x * PI * 0.5) * d.xz;
    vec3 rd = normalize(d.x * right + d.y * up + d.z * fwd);
    float tt = 0.0;
    vec3 p = ro;
    for (int i = 0; i < 80; i++) {
        p = ro + rd * tt;
        float dw = r - length(vec2(length(p.xz) - 1.0, p.y));
        if (dw < 2.0e-4 * (1.0 + tt)) break;
        tt += max(dw, 1.0e-4);
    }
    vec2 ring = normalize(p.xz);
    vec2 w = vec2(length(p.xz) - 1.0, p.y);
    float phi = atan(p.z, p.x);                           // round the ring
    float psi = atan(w.y, w.x);                           // round the tube
    vec2 g = vec2(phi / TAU * ring_tiles, (psi / TAU + vphase) * tube_tiles);
    vec2 gx = dFdx(g), gy = dFdy(g);                      // the footprint of the continuous coordinates (no seam
    vec2 per = vec2(ring_tiles, tube_tiles);              // line where atan wraps, with mipmaps on)
    gx -= per * round(gx / per);
    gy -= per * round(gy / per);
    vec2 s = u_mirror > 0.5 ? mirror_uv(g) : fract(g);
    vec2 md = (u_mirror > 0.5 ? mirror_dir(g) : vec2(1.0)) * vec2(1.0, -1.0);
    vec2 dx = gx * md, dy = gy * md, st = vec2(s.x, 1.0 - s.y);
    vec4 col = SRCG(st, dx, dy);
    vec3 n_in = normalize(vec3(ring.x, 0.0, ring.y) - p);          // the wall faces the middle line
    float lamp = clamp(dot(n_in, -rd), 0.0, 1.0);
    float light = mix(1.0, 0.3 + 0.7 * lamp, u_shade);
    if (u_relief > 0.0) {                                 // brightness as height: lit from the camera's side
        vec2 e = max(abs(dx) + abs(dy), vec2(1.0 / 512.0));
        float bx = luma(SRCG(st + vec2(e.x, 0.0), dx, dy).rgb) - luma(SRCG(st - vec2(e.x, 0.0), dx, dy).rgb);
        float by = luma(SRCG(st + vec2(0.0, e.y), dx, dy).rgb) - luma(SRCG(st - vec2(0.0, e.y), dx, dy).rgb);
        light *= max(1.0 + u_relief * 2.0 * (bx - by), 0.0);
    }
    col *= light * mix(1.0, exp(-tt * 1.1), u_fog);
    return col;
}""",
    "fly_sphere": """
uniform float u_yaw, u_pitch, u_roll, u_fov;
vec4 effect(vec4 c, vec2 t) {
    vec3 d = normalize(vec3(to_q(t) * tan(u_fov * 0.5), 1.0));
    d.xy = rot(u_roll * PI) * d.xy;
    d.yz = rot(-u_pitch * PI) * d.yz;
    d.xz = rot(-u_yaw * TAU) * d.xz;
    float u = atan(d.x, d.z) / TAU + 0.5;
    float v = asin(clamp(d.y, -1.0, 1.0)) / PI + 0.5;
    return SRC(vec2(fract(u), v));
}""",
    "fly_into": """
uniform float u_x, u_y, u_spin, u_ratio, u_edge, phase;
vec4 effect(vec4 c, vec2 t) {
    vec2 ctr = vec2(u_x * aspect, u_y);
    vec2 q = to_q(t) - ctr;
    float n = max(max(abs(q.x) / aspect, abs(q.y)), 1.0e-6);    // box norm: 1 on a frame-sized box
    float lr = log(u_ratio);
    float T = log(n) / lr - phase;
    float f = T - floor(T);
    float k = exp((f - 1.0) * lr) / n;                           // inside one ring this is a constant scale
    vec2 q2 = q * k;                                             // into the ring [1/ratio, 1)
    q2 = rot(u_spin * TAU * 0.25 * (log(n) / lr - f)) * q2;      // periodic in phase, so the wrap is seamless
    // the source is at output resolution, so a scale of k samples k texels per pixel: an exact, seam-free level
    float lod = max(log2(k), 0.0);
    vec4 col = SRCL(mirror_uv(from_q(q2 + ctr)), lod);
    // A copy shows only the source's outer part [1/ratio, 1), so its frame border (dark in most clips) rings every
    // level. `edge` fades the outer part of each copy into the picture it sits in: the same direction one level
    // out, which is the source's own inner part. At the copy's rim the fade is complete and equals the next level's
    // inner rim, so the picture stays continuous and the phase wrap stays seamless.
    if (u_edge > 0.0) {
        float a = exp((f - 1.0) * lr);                           // this copy's box norm: 1/ratio .. 1
        float w = smoothstep(1.0 - u_edge * (1.0 - 1.0 / u_ratio), 1.0, a);
        if (w > 0.0) col = mix(col, SRCL(mirror_uv(from_q(q2 / u_ratio + ctr)), max(lod - log2(u_ratio), 0.0)), w);
    }
    return col;
}""",
    # ---- added 2026-12-06 ------------------------------------------------------------------------------------------
    # blur: a separable gaussian. The compositor runs the horizontal pass (BLUR_1D) into a scratch buffer first; at
    # full resolution this pass does the vertical half, at reduced resolution (large radii) both halves ran at 1/2,
    # 1/4 or 1/8 size and this pass only scales the result back up (bilinear).
    "blur": """
uniform float u_radius, blur_v, vsigma;
uniform int vtaps;
uniform vec2 vdir;
vec4 effect(vec4 c, vec2 t) {
    if (blur_v < 0.5) return to_enc(texture(aux, t));
    vec4 acc = texture(aux, t);
    float ws = 1.0, k = -0.5 / max(vsigma * vsigma, 1.0e-6);
    for (int i = 1; i <= 64; i += 2) {           // pairs of taps through one bilinear fetch each side
        if (i > vtaps) break;
        float w1 = exp(k * float(i * i)), w2 = exp(k * float((i + 1) * (i + 1)));
        float w = w1 + w2, o = float(i) + w2 / w;
        acc += (texture(aux, t + vdir * o) + texture(aux, t - vdir * o)) * w;
        ws += 2.0 * w;
    }
    return to_enc(acc / ws);
}""",
    # a box average along a line through the pixel: amount 1 = a streak half the picture height long
    "blur_dir": """
uniform float u_amount, u_angle;
vec4 effect(vec4 c, vec2 t) {
    vec2 d = vec2(cos(u_angle * TAU), sin(u_angle * TAU)) * u_amount * 0.25;      // half length, q units
    vec2 o = vec2(d.x / aspect, d.y) * 0.5;                                       // in texture units
    float len = 2.0 * length(o * res);                                            // the streak, in pixels
    int n = int(clamp(ceil(len), 2.0, 64.0));
    float lod = log2(max(len / float(n), 1.0));    // past 64 taps each tap reads a level as wide as the gap: no comb
    vec4 acc = vec4(0.0);
    for (int i = 0; i < 64; i++) {
        if (i >= n) break;
        acc += SRCL(clamp(t + o * ((float(i) + 0.5) / float(n) * 2.0 - 1.0), 0.0, 1.0), lod);
    }
    return acc / float(n);
}""",
    # zoom blur: the average of the picture scaled about a centre from 1 down to 1 - amount / 2
    "blur_radial": """
uniform float u_amount, u_x, u_y;
vec4 effect(vec4 c, vec2 t) {
    vec2 ctr = vec2(u_x * aspect, u_y), q = to_q(t) - ctr;
    float span = 0.5 * u_amount;
    float len = length(q) * span * 0.5 * res.y;                                   // the streak, in pixels
    int n = int(clamp(ceil(len), 2.0, 64.0));
    float lod = log2(max(len / float(n), 1.0));    // past 64 taps each tap reads a level as wide as the gap: no comb
    vec4 acc = vec4(0.0);
    for (int i = 0; i < 64; i++) {
        if (i >= n) break;
        vec2 u = from_q(ctr + q * (1.0 - span * (float(i) + 0.5) / float(n)));
        acc += (u.x < 0.0 || u.y < 0.0 || u.x > 1.0 || u.y > 1.0) ? vec4(0.0) : SRCL(u, lod);
    }
    return acc / float(n);
}""",
    "posterize": """
uniform float u_levels;
vec4 effect(vec4 c, vec2 t) {
    float a = cov(c), n = max(u_levels - 1.0, 1.0);
    return vec4(floor(clamp(unpm(c, a), 0.0, 1.0) * n + 0.5) / n * a, c.a);
}""",
    "threshold": """
uniform float u_level, u_soft;
vec4 effect(vec4 c, vec2 t) {
    float a = cov(c), w = max(u_soft, 1.0e-5);
    return vec4(vec3(smoothstep(u_level - 0.5 * w, u_level + 0.5 * w, luma(unpm(c, a)))) * a, c.a);
}""",
    # solarize (the Sabattier look), continuous: every channel up to the level is kept, above it it is reflected at
    # the level (2 level - x, held at black; level 0.5 is the classic x -> 1 - x above the middle). Level 1 is the picture; the curve never jumps (the old
    # x -> 1 - x above the level jumped from level to 1 - level: a hard contour in every soft gradient) and its slope
    # is 1 or -1, so highlights fold darker without their hue flipping (a steeper fall turned cyan red)
    "solarize": """
uniform float u_level;
vec4 effect(vec4 c, vec2 t) {
    float a = cov(c);
    vec3 x = clamp(unpm(c, a), 0.0, 1.0);
    return vec4(mix(x, max(2.0 * u_level - x, 0.0), step(vec3(u_level), x)) * a, c.a);
}""",
    # brightness (added), contrast (about mid grey), saturation (toward Rec. 709 luma), hue (a rotation about the grey
    # axis, Rodrigues' formula: a third of a turn takes red to green exactly)
    "color": """
uniform float u_hue, u_saturation, u_brightness, u_contrast;
vec4 effect(vec4 c, vec2 t) {
    float a = cov(c);
    vec3 x = (unpm(c, a) + u_brightness - 0.5) * u_contrast + 0.5;
    x = mix(vec3(luma(x)), x, u_saturation);
    float th = u_hue * TAU, cs = cos(th), sn = sin(th);
    vec3 k = vec3(0.57735026919);
    x = x * cs + cross(k, x) * sn + k * dot(k, x) * (1.0 - cs);
    return vec4(max(x, 0.0) * a, c.a);
}""",
    # sine displacement: x moves with a sine of y (amp_x, freq_x cycles per picture height) and y with a sine of x;
    # amplitude 1 = a tenth of the picture height. phase (0..1, wraps) slides both waves: give it a beat driver.
    "wave": """
uniform float u_amp_x, u_amp_y, u_freq_x, u_freq_y, u_phase;
vec4 effect(vec4 c, vec2 t) {
    vec2 q = to_q(t);
    vec2 d = vec2(u_amp_x * sin(TAU * (u_freq_x * 0.5 * q.y + u_phase)),
                  u_amp_y * sin(TAU * (u_freq_y * 0.5 * q.x / aspect + u_phase))) * 0.2;
    return SRC(mirror_uv(from_q(q + d)));
}""",
    "tile": """
uniform float u_count_x, u_count_y, u_mirror;
vec4 effect(vec4 c, vec2 t) {
    vec2 g = t * vec2(u_count_x, u_count_y);
    vec2 gx = dFdx(g), gy = dFdy(g);                         // the footprint of the continuous coordinates
    vec2 md = u_mirror > 0.5 ? mirror_dir(g) : vec2(1.0);     // a mirrored tile reads its source backwards
    return SRCG(u_mirror > 0.5 ? mirror_uv(g) : fract(g), gx * md, gy * md);
}""",
    # feedback: the last output, shrunk toward the centre (and turned), screened under the picture; frame-rate
    # independent like trails (the compositor scales amount, zoom and rotate per frame)
    "infinite_zoom": """
uniform float u_amount, u_zoom, u_rotate, u_x, u_y;
vec4 effect(vec4 c, vec2 t) {
    vec2 ctr = vec2(u_x * aspect, u_y);
    vec2 q = ctr + rot(-u_rotate * 0.05) * (to_q(t) - ctr) * (1.0 + u_zoom);
    vec4 h = tex0a(from_q(q)) * u_amount;
    return max(c, h);                                        // lighten: copies never pile up past the picture's light
}""",
    # the picture wrapped into rings: its width runs round the circle (folded into `parts` mirrored sectors), its
    # height outward (`rings` mirrored times between the centre and a radius of one picture height)
    "kaleido_polar": """
uniform float u_rings, u_parts, u_angle;
vec4 effect(vec4 c, vec2 t) {
    vec2 q = to_q(t);
    float a = atan(q.y, q.x) / TAU - u_angle;
    vec2 g = vec2(a * 2.0 * u_parts, length(q) * 0.5 * u_rings);
    vec2 gx = dFdx(g), gy = dFdy(g);
    float per = 2.0 * u_parts;                               // the jump of g.x across the angle's cut
    gx.x -= per * round(gx.x / per);
    gy.x -= per * round(gy.x / per);
    vec2 s = mirror_uv(g), md = mirror_dir(g) * vec2(1.0, -1.0);   // the footprint follows the flipped lookup
    return SRCG(vec2(s.x, 1.0 - s.y), gx * md, gy * md);
}""",
    "vignette": """
uniform float u_amount, u_size, u_soft, u_roundness;
vec4 effect(vec4 c, vec2 t) {
    vec2 p = to_p(t);
    float d = length(vec2(p.x * mix(1.0, aspect, u_roundness), p.y));
    float r = mix(0.4, 2.2, u_size), w = max(u_soft * r, 1.0e-3);
    return vec4(c.rgb * (1.0 - u_amount * smoothstep(r - w, r, d)), c.a);   // darker, never more transparent
}""",
    "duotone": """
uniform float u_dark_r, u_dark_g, u_dark_b, u_light_r, u_light_g, u_light_b, u_contrast;
vec4 effect(vec4 c, vec2 t) {
    float a = cov(c);
    float l = clamp((luma(unpm(c, a)) - 0.5) * u_contrast + 0.5, 0.0, 1.0);
    return vec4(mix(vec3(u_dark_r, u_dark_g, u_dark_b), vec3(u_light_r, u_light_g, u_light_b), l) * a, c.a);
}""",
    # keys out a hue band (with a saturation floor); spill pulls what is kept near the key hue toward grey
    "chroma_key": """
uniform float u_hue, u_width, u_soft, u_min_saturation, u_spill;
vec4 effect(vec4 c, vec2 t) {
    float a = cov(c);
    vec3 x = clamp(unpm(c, a), 0.0, 1.0);
    vec3 h = rgb2hsv(x);
    float d = abs(fract(h.x - u_hue + 0.5) - 0.5), s = max(u_soft, 1.0e-5);
    float inkey = (1.0 - smoothstep(u_width - 0.5 * s, u_width + 0.5 * s, d))
                  * smoothstep(max(u_min_saturation - 0.02, 0.0), max(u_min_saturation + 0.02, 0.04), h.y);   // a grey
                  // has no hue to match (rgb2hsv calls it red): never keyed, even with no saturation floor
    float k = 1.0 - inkey;
    float sp = u_spill * (1.0 - smoothstep(u_width, 2.0 * u_width + s, d)) * h.y;
    x = mix(x, vec3(luma(x)), clamp(sp, 0.0, 1.0));
    return vec4(x * a * k, c.a * k);
}""",
    # luma -> a gradient through `count` colours; shift cycles the palette round (then the last blends into the first)
    "palette": """
uniform float u_count, u_shift;
uniform float u_r1, u_g1, u_b1, u_r2, u_g2, u_b2, u_r3, u_g3, u_b3, u_r4, u_g4, u_b4, u_r5, u_g5, u_b5;
vec4 effect(vec4 c, vec2 t) {
    float a = cov(c);
    vec3 cols[5] = vec3[](vec3(u_r1, u_g1, u_b1), vec3(u_r2, u_g2, u_b2), vec3(u_r3, u_g3, u_b3), vec3(u_r4, u_g4, u_b4),
                          vec3(u_r5, u_g5, u_b5));
    int n = int(clamp(u_count, 2.0, 5.0) + 0.5);
    float pos = mod(clamp(luma(unpm(c, a)), 0.0, 1.0) * float(n - 1) + u_shift * float(n), float(n));
    int i = int(floor(pos));
    i = min(i, n - 1);
    int j = i + 1 >= n ? 0 : i + 1;
    return vec4(mix(cols[i], cols[j], pos - float(i)) * a, c.a);
}""",
}

# The 1-D gaussian of the blur effect (one axis per pass): `dir` is one DESTINATION texel along the axis in texture
# units, sigma is in destination texels, taps counts texels each side (pairs share one bilinear fetch). Working space
# in and out (in linear_light the blur mixes light).
BLUR_1D = """
uniform sampler2D src;
uniform vec2 dir;
uniform float sigma;
uniform int ntaps;
void main() {
    vec4 acc = texture(src, uv);
    float ws = 1.0, k = -0.5 / max(sigma * sigma, 1.0e-6);
    for (int i = 1; i <= 64; i += 2) {
        if (i > ntaps) break;
        float w1 = exp(k * float(i * i)), w2 = exp(k * float((i + 1) * (i + 1)));
        float w = w1 + w2, o = float(i) + w2 / w;
        acc += (texture(src, uv + dir * o) + texture(src, uv - dir * o)) * w;
        ws += 2.0 * w;
    }
    frag = acc / ws;
}
"""

# Generators (stage.effects.GENERATORS): each body defines vec3 generate(vec2 q) with q the generator's own aspect
# units (y up, the frame is |q.x| <= aspect, |q.y| <= 1) after the draw's transform, uniforms u_<control>, `phase`
# (speed integrated over beats, cycles), and the sound packet (bands[8], level). GEN_MAIN draws it like DRAW draws a
# clip: the same transform, transition zoom and brightness, opaque (or, on an alpha layer, alpha = its brightness).
GEN_HEAD = """
uniform float scale, turn, zf, bright, luma_alpha, phase, level;
uniform vec2 tr, zc;
uniform float bands[8];
float aa_line_fw(float d, float half_w, float fw) {   // 1 inside a band of half width half_w around d = 0, soft over fw
    return clamp((half_w - abs(d)) / max(fw, 1.0e-6) + 0.5, 0.0, 1.0);
}
float aa_line(float d, float half_w) {       // the same, one pixel soft (d must be continuous: never a wrapped value)
    return aa_line_fw(d, half_w, fwidth(d));
}
// A periodic line pattern x - round(x) jumps by 1 halfway between lines: its pixel footprint must come from the
// continuous x (fwidth of the wrapped value is about 1 there and drew a ghost line in the middle of every gap).
float aa_lines(float x, float half_w) { return aa_line_fw(x - round(x), half_w, fwidth(x)); }
vec2 hash22(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}
// 2-D simplex noise (Perlin 2001; the skewed-grid formulation as published by Gustavson, "Simplex noise demystified",
// 2005), with gradients from a hash. Returns about -1..1.
float snoise(vec2 v) {
    const float F2 = 0.366025403784, G2 = 0.211324865405;
    vec2 i = floor(v + dot(v, vec2(F2)));
    vec2 x0 = v - i + dot(i, vec2(G2));
    vec2 o = x0.x > x0.y ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
    vec2 x1 = x0 - o + G2, x2 = x0 - 1.0 + 2.0 * G2;
    vec3 w = max(0.5 - vec3(dot(x0, x0), dot(x1, x1), dot(x2, x2)), 0.0);
    w = w * w * w * w;
    vec2 g0 = hash22(i) * 2.0 - 1.0, g1 = hash22(i + o) * 2.0 - 1.0, g2 = hash22(i + 1.0) * 2.0 - 1.0;
    return 70.0 * dot(w, vec3(dot(g0, x0), dot(g1, x1), dot(g2, x2)));
}

// Shared helpers for multi-parameter real-time procedural scenes (Ascend Portal, Glass Torus, Hilbert Torus, Twirl Tunnel).
vec3 scene_pal(float t, float hue_shift) {
    vec3 a = vec3(0.50, 0.48, 0.54);
    vec3 b = vec3(0.48, 0.45, 0.46);
    vec3 c = vec3(1.00, 1.00, 1.00);
    vec3 d = vec3(0.00, 0.33, 0.67) + hue_shift;
    return clamp(a + b * cos(TAU * (c * t + d)), 0.0, 1.0);
}
vec2 scene_kfold(vec2 p, float n) {
    if (n < 1.5) return p;
    float a = atan(p.y, p.x);
    float r = length(p);
    float seg = TAU / n;
    a = mod(a, seg);
    a = abs(a - 0.5 * seg);
    return vec2(cos(a), sin(a)) * r;
}
vec2 scene_mirror(vec2 p, float m) {
    if (m > 2.5) return abs(p);
    if (m > 1.5) return vec2(p.x, abs(p.y));
    if (m > 0.5) return vec2(abs(p.x), p.y);
    return p;
}
vec2 scene_warp(vec2 q, float zoom, float tilt, float spin, float kaleido, float mirror_m, float shockwave, float ph) {
    vec2 p = q / max(zoom, 0.15);
    p = scene_mirror(p, mirror_m);
    p = rot(spin * TAU * 0.5) * p;
    p = scene_kfold(p, kaleido);
    // Perspective tilt
    float persp = 1.0 + tilt * p.y * 0.45;
    p = vec2(p.x, p.y + tilt * 0.25) / max(persp, 0.35);
    // Radial shockwave ripple
    if (shockwave > 0.001) {
        float r = length(p);
        float w = sin(r * 18.0 - ph * TAU * 2.0) * exp(-r * 1.4);
        p += normalize(p + vec2(1.0e-5)) * (w * shockwave * 0.16);
    }
    return p;
}
vec3 generate(vec2 q);
"""

GEN_MAIN = """
void main() {
    vec2 p = to_p(uv);
    p = zc + (p - zc) / zf;
    vec2 q = rot(-turn * TAU) * vec2((p.x - tr.x) * aspect, p.y - tr.y) / scale;
    if (abs(q.x) > aspect || abs(q.y) > 1.0) { frag = vec4(0.0); return; }
    vec3 col = clamp(generate(q), 0.0, 16.0);
    if (any(isnan(col)) || any(isinf(col))) col = vec3(0.0);
    float a = luma_alpha > 0.5 ? min(1.0, max(col.r, max(col.g, col.b))) : 1.0;
    if (lin_mode > 0.5) col = dec_x(col);
    frag = vec4(col, a) * bright;                             // premultiplied, as DRAW: a dive_out fades the alpha too
}
"""

GENERATORS = {
    "solid": """
uniform float u_r, u_g, u_b;
vec3 generate(vec2 q) { return vec3(u_r, u_g, u_b); }""",
    "gradient": """
uniform float u_angle, u_offset, u_r1, u_g1, u_b1, u_r2, u_g2, u_b2;
vec3 generate(vec2 q) {
    vec2 d = vec2(cos(u_angle * TAU), sin(u_angle * TAU));
    float s = dot(q, d) / (abs(d.x) * aspect + abs(d.y));      // -1..1 across the frame
    float x = s * 0.5 + 0.5 + u_offset + phase;
    x = 1.0 - abs(1.0 - mod(x, 2.0));                          // scrolling runs on, mirrored, with no seam
    return mix(vec3(u_r1, u_g1, u_b1), vec3(u_r2, u_g2, u_b2), x);
}""",
    "radial": """
uniform float u_x, u_y, u_radius, u_r1, u_g1, u_b1, u_r2, u_g2, u_b2;
vec3 generate(vec2 q) {
    float d = length(q - vec2(u_x * aspect, u_y)) / u_radius;
    return mix(vec3(u_r1, u_g1, u_b1), vec3(u_r2, u_g2, u_b2), smoothstep(0.0, 1.0, clamp(d, 0.0, 1.0)));
}""",
    # fractal sum of octaves (each half the size and half the weight), value or simplex noise, each octave drifting
    # its own way with the phase. The phase wraps (motion.MOTION_PERIOD cycles), so the drift runs round a circle of
    # that period: one cell of travel per cycle, as a straight drift would, but the same picture either side of the wrap
    "noise": """
uniform float u_scale, u_octaves, u_kind, u_contrast, u_hue, u_saturation;
const float NOISE_PERIOD = 1024.0;                                 // stage.render.motion.MOTION_PERIOD
vec3 generate(vec2 q) {
    vec2 x = q * u_scale * 0.5;
    float sum = 0.0, amp = 0.5, norm = 0.0;
    float th = TAU * phase / NOISE_PERIOD, rad = NOISE_PERIOD / TAU;
    for (int o = 0; o < 6; o++) {
        if (float(o) >= u_octaves) break;
        float ang = float(o) * 2.39996;                        // the golden angle: every octave drifts another way
        vec2 drift = (vec2(sin(th + ang), -cos(th + ang)) + vec2(-sin(ang), cos(ang))) * rad * (1.0 + 0.5 * float(o));
        vec2 y = x + drift + float(o) * vec2(17.1, 31.7);
        float n = u_kind > 0.5 ? snoise(y) * 0.5 + 0.5 : vnoise(y);
        sum += amp * n;
        norm += amp;
        amp *= 0.5;
        x *= 2.0;
    }
    float v = clamp((sum / max(norm, 1.0e-6) - 0.5) * u_contrast * 1.6 + 0.5, 0.0, 1.0);
    return hsv2rgb(vec3(fract(u_hue + 0.08 * v), u_saturation, v));
}""",
    # lines converging on a vanishing point: spokes (twisting with depth) and rings flying toward the viewer
    "tunnel_lines": """
uniform float u_count, u_width, u_twist, u_x, u_y, u_r, u_g, u_b;
vec3 generate(vec2 q) {
    vec2 d = q - vec2(u_x * aspect, u_y);
    float r = max(length(d), 1.0e-3), z = 1.0 / r;
    float a = atan(d.y, d.x) / TAU * u_count + u_twist * z * 0.25;
    vec2 ga = vec2(dFdx(a), dFdy(a));                    // the angle's footprint without its cut (a jump of count)
    ga -= u_count * round(ga / u_count);
    // wide lines get edges as soft as half their half width (beams of light, not flat wedges); thin ones one pixel
    float hs = 0.5 * u_width * 0.5;
    float spoke = aa_line_fw(a - round(a), hs * (1.0 - 0.25 * u_width), max(abs(ga.x) + abs(ga.y), hs * u_width));
    float rz = z * 0.5 - phase;
    float hr = 0.25 * u_width * min(z, 1.0);              // thicker as it nears, like the spokes
    float ring = aa_line_fw(rz - round(rz), hr * (1.0 - 0.25 * u_width), max(fwidth(rz), hr * u_width));
    float fade = 1.0 - exp(-r * 4.0);
    return vec3(u_r, u_g, u_b) * max(spoke, ring) * fade;
}""",
    "rings": """
uniform float u_count, u_width, u_x, u_y, u_r, u_g, u_b;
vec3 generate(vec2 q) {
    float d = length(q - vec2(u_x * aspect, u_y)) * u_count * 0.5 - phase;
    return vec3(u_r, u_g, u_b) * aa_lines(d, 0.5 * u_width);
}""",
    "grid": """
uniform float u_cells_x, u_cells_y, u_width, u_r, u_g, u_b;
vec3 generate(vec2 q) {
    vec2 g = (vec2(q.x / aspect, q.y) * 0.5 + 0.5) * vec2(u_cells_x, u_cells_y) + vec2(phase, 0.0);
    return vec3(u_r, u_g, u_b) * max(aa_lines(g.x, 0.5 * u_width), aa_lines(g.y, 0.5 * u_width));
}""",
    "stripes": """
uniform float u_count, u_angle, u_duty, u_checker, u_soft, u_r1, u_g1, u_b1, u_r2, u_g2, u_b2;
float stripe(float s) {
    float f = fract(s), w = max(u_soft * 0.5, fwidth(s));
    return smoothstep(0.0, w, f) * (1.0 - smoothstep(u_duty, u_duty + w, f));
}
vec3 generate(vec2 q) {
    vec2 d = vec2(cos(u_angle * TAU), sin(u_angle * TAU));
    float k = 0.5 * u_count;
    float a = stripe(dot(q, d) * k + phase);
    if (u_checker > 0.5) {
        float b = stripe(dot(q, vec2(-d.y, d.x)) * k);
        a = a + b - 2.0 * a * b;                               // exclusive or: a checkerboard
    }
    return mix(vec3(u_r2, u_g2, u_b2), vec3(u_r1, u_g1, u_b1), a);
}""",
    # six layers of hashed stars at depths that cycle toward the viewer (perspective: nearer = bigger and wider apart)
    "starfield": """
uniform float u_density, u_size, u_twinkle, u_x, u_y, u_r, u_g, u_b;
vec3 generate(vec2 q) {
    vec2 c = q - vec2(u_x * aspect, u_y);
    float lum = 0.0, r0 = 0.015 + 0.06 * u_size;            // a star's radius in world cells
    float px = fwidth(c.x);                                  // one pixel (taken before any branch)
    for (int i = 0; i < 6; i++) {
        float z = fract(float(i) / 6.0 - phase * 0.25);        // 1 far, 0 at the viewer
        float zz = max(z, 0.03);
        vec2 g = c * zz * 12.0 + float(i) * vec2(7.31, 3.77);  // screen -> world: the cells (and stars) grow as they near
        vec2 cell = floor(g), f = fract(g) - 0.5;
        vec2 h = hash22(cell);
        if (h.x > u_density) continue;
        vec2 off = (hash22(cell + 11.0) - 0.5) * 0.6;
        float rad = max(r0, 0.7 * px * zz * 12.0);                // never under a pixel; a sub-pixel star is dimmed instead
        float d = length(f - off) / rad;
        float tw = 1.0 - u_twinkle * (0.5 + 0.5 * sin(TAU * (h.y * 7.0 + phase * 4.0)));
        float fade = (1.0 - smoothstep(0.6, 1.0, z)) * smoothstep(0.0, 0.1, z);   // (edges in order: GLSL 3.30)
        lum += exp(-d * d * 2.0) * (r0 / rad) * (r0 / rad) * tw * fade;
    }
    return vec3(u_r, u_g, u_b) * min(lum * 1.5, 4.0);
}""",
    # the analyser's eight bands as bars (mode 0) or a smooth line (mode 1), low bands left (or, mirrored, in the
    # centre), coloured from the base colour round the hue wheel by hue_spread
    "spectrum": """
uniform float u_mode, u_gain, u_width, u_mirror, u_hue_spread, u_r, u_g, u_b;
float band(float i) { return clamp(bands[int(clamp(i, 0.0, 7.0))] * u_gain, 0.0, 1.0); }
vec3 generate(vec2 q) {
    vec2 k = vec2(q.x / aspect, q.y) * 0.5 + 0.5;
    float x = u_mirror > 0.5 ? abs(k.x * 2.0 - 1.0) : k.x;
    float fi = x * 8.0, i = min(floor(fi), 7.0);
    vec3 base = rgb2hsv(vec3(u_r, u_g, u_b));
    vec3 col = hsv2rgb(vec3(fract(base.x + u_hue_spread * x), base.y, base.z));
    if (u_mode < 0.5) {
        float f = fi - i;
        float bar = step(0.5 - 0.5 * u_width, f) * step(f, 0.5 + 0.5 * u_width);
        return col * bar * step(k.y, band(i)) * (0.6 + 0.4 * level);
    }
    float t = clamp(fi - 0.5, 0.0, 7.0), j = floor(t), f = t - j;
    float y = mix(band(j), band(j + 1.0), f * f * (3.0 - 2.0 * f));
    return col * aa_line(k.y - y, 0.012 + 0.03 * level) * step(1.0e-3, y);
}""",
    # Ascend Portal: layered crystalline/fractal kaleidoscope portal receding into a glowing core
    "ascend_portal": """
uniform float u_zoom, u_tilt, u_spin, u_twist, u_detail, u_layers, u_color, u_kaleido, u_mirror, u_echo, u_shockwave, u_prism;
vec3 ascend_sample(vec2 q, float ph, float hue_off) {
    vec2 p = scene_warp(q, u_zoom, u_tilt, u_spin, u_kaleido, u_mirror, u_shockwave, ph);
    float r = max(length(p), 1.0e-3);
    float ang = atan(p.y, p.x);
    vec3 col = vec3(0.0);
    int n_lay = int(clamp(u_layers, 1.0, 8.0));
    float freq = 2.2 + 3.8 * u_detail;
    // Converging crystalline portal tunnel walls + layered stained-glass facets
    float lr = log(r + 0.04);
    for (int i = 0; i < 8; i++) {
        if (i >= n_lay) break;
        float fi = float(i) / max(float(n_lay), 1.0);
        float z = fract(fi - ph * 0.35);
        float depth = mix(0.35, 3.2, z * z);
        vec2 u = rot(u_twist * (1.0 - z) * 1.4 + fi * 1.0472) * (p * depth);
        vec2 kf = scene_kfold(u, 3.0);
        vec2 g = kf * freq;
        vec2 id = floor(g);
        vec2 f = fract(g) - 0.5;
        float tri = max(abs(f.x) * 0.866025 + f.y * 0.5, -f.y);
        float cell = abs(tri - 0.23 - 0.10 * sin(length(id) * 1.7 - ph * TAU));
        float rib = exp(-cell * (12.0 + 10.0 * u_detail));
        float facet = 0.5 + 0.5 * sin((kf.x * 5.0 - kf.y * 4.0) * (1.0 + u_detail) + z * 8.0 - ph * TAU);
        float gem = (1.0 - smoothstep(0.02, 0.42, tri)) * (0.28 + 0.72 * facet);
        // Radial portal framing ring per depth slice
        float ring_d = abs(r * depth - 0.95);
        float portal_ring = exp(-ring_d * 9.0) * 0.75;
        float fade = smoothstep(0.0, 0.2, z) * (1.0 - smoothstep(0.65, 1.0, z));
        float h = fract(u_color + hue_off + z * 0.55 + lr * 0.12 + facet * 0.2);
        vec3 pal = scene_pal(h, u_color + hue_off);
        col += pal * (rib * 0.72 + gem * 0.42 + portal_ring) * fade;
    }
    // Deep warm-violet portal interior glow
    float tunnel_wall = smoothstep(0.08, 0.95, r);
    float core = exp(-r * 4.5) * (0.75 + 0.25 * sin(ph * TAU * 2.0 + ang * 3.0));
    col = col * (0.35 + 0.65 * tunnel_wall) + scene_pal(u_color + hue_off + 0.12, u_color) * core * 1.25;
    return col / (1.0 + 0.55 * col);
}
vec3 generate(vec2 q) {
    vec3 c = ascend_sample(q, phase, 0.0);
    if (u_echo > 0.01) {
        c = mix(c, 0.6 * c + 0.25 * ascend_sample(q * 0.94, phase - 0.05, 0.04)
                   + 0.15 * ascend_sample(q * 0.88, phase - 0.10, 0.08), u_echo);
    }
    if (u_prism > 0.01) {
        vec2 off = normalize(q + vec2(1.0e-5)) * (0.018 * u_prism * length(q));
        float r_ch = ascend_sample(q + off, phase, 0.02).r;
        float b_ch = ascend_sample(q - off, phase, -0.02).b;
        c = mix(c, vec3(r_ch, c.g, b_ch), clamp(u_prism * 1.1, 0.0, 1.0));
    }
    return c;
}""",
    # Glass Torus: 3D toroidal lattice of iridescent glass spheres spiraling into symmetric vortices
    "glass_torus": """
uniform float u_zoom, u_tilt, u_spin, u_twist, u_detail, u_layers, u_color, u_kaleido, u_mirror, u_echo, u_shockwave, u_prism;
vec3 glass_sample(vec2 q, float ph, float hue_off) {
    vec2 p = scene_warp(q, u_zoom, u_tilt, u_spin, u_kaleido, u_mirror, u_shockwave, ph);
    vec2 center = u_mirror > 0.5 ? vec2(0.46, 0.0) : vec2(0.0, 0.0);
    vec2 d = p - center;
    float r = max(length(d), 1.0e-3);
    float ang = atan(d.y, d.x);
    int n_lay = int(clamp(u_layers, 1.0, 8.0));
    float spokes = floor(14.0 + 18.0 * u_detail);
    float rings_k = 2.6 + 2.4 * u_detail;
    vec3 col = vec3(0.0);
    float occ = 1.0;
    for (int i = 0; i < 8; i++) {
        if (i >= n_lay) break;
        float fi = float(i) / max(float(n_lay), 1.0);
        float z = log(r + 0.025) * rings_k - ph * 1.8 + fi * 1.15;
        float a = (ang / TAU) * spokes + u_twist * log(r + 0.05) * 1.4 + fi * 0.5;
        vec2 cell = vec2(fract(a) - 0.5, fract(z) - 0.5);
        vec2 cid = vec2(floor(a), floor(z));
        float rad = length(cell);
        float bead_r = 0.44 - 0.06 * fi;
        float inside = 1.0 - smoothstep(bead_r - 0.06, bead_r + 0.04, rad);
        if (inside > 0.001) {
            float nz = sqrt(max(0.0, 1.0 - min(1.0, (rad / bead_r) * (rad / bead_r))));
            vec3 nrm = normalize(vec3(cell / bead_r, nz));
            vec3 ldir = normalize(vec3(0.45, 0.55, 0.72));
            float diff = max(dot(nrm, ldir), 0.0);
            float spec = pow(max(dot(reflect(-ldir, nrm), vec3(0.0, 0.0, 1.0)), 0.0), 18.0);
            float fresnel = pow(1.0 - nz, 2.4);
            float depth_fade = smoothstep(0.03, 0.35, r) * (1.0 - 0.25 * fi);
            float h = fract(u_color + hue_off + 0.14 * log(r + 0.05) + 0.035 * cid.x + 0.12 * fi + fresnel * 0.22);
            vec3 glass_c = scene_pal(h, u_color + hue_off);
            vec3 bead = glass_c * (0.28 + 0.75 * diff + 0.85 * fresnel) + vec3(1.0, 0.98, 0.95) * spec * 0.95;
            float w = inside * depth_fade * occ;
            col += bead * w * 0.65;
            occ *= (1.0 - 0.28 * inside);
        }
    }
    float core = exp(-r * 5.5);
    col += scene_pal(u_color + hue_off + 0.35 - ph * 0.2, u_color) * core * 0.7;
    return col;
}
vec3 generate(vec2 q) {
    vec3 c = glass_sample(q, phase, 0.0);
    if (u_echo > 0.01) {
        c = mix(c, 0.65 * c + 0.22 * glass_sample(q * 0.95, phase - 0.04, 0.05)
                   + 0.13 * glass_sample(q * 0.90, phase - 0.08, 0.10), u_echo);
    }
    if (u_prism > 0.01) {
        vec2 off = normalize(q + vec2(1.0e-5)) * (0.016 * u_prism * length(q));
        float r_ch = glass_sample(q + off, phase, 0.03).r;
        float b_ch = glass_sample(q - off, phase, -0.03).b;
        c = mix(c, vec3(r_ch, c.g, b_ch), clamp(u_prism, 0.0, 1.0));
    }
    return c;
}""",
    # Hilbert Torus: 3D torus interior sculpted with recursive space-filling Hilbert ribbons & glossy neon bands
    "hilbert_torus": """
uniform float u_zoom, u_tilt, u_spin, u_twist, u_detail, u_layers, u_color, u_kaleido, u_mirror, u_echo, u_shockwave, u_prism;
vec2 hilbert_fold(vec2 uv, int iters) {
    vec2 p = fract(uv) * 2.0 - 1.0;
    float acc = 0.0;
    for (int i = 0; i < 5; i++) {
        if (i >= iters) break;
        vec2 q = step(0.0, p);
        acc = acc * 4.0 + (q.x + 2.0 * q.y);
        p = abs(p) * 2.0 - 1.0;
        if (q.y < 0.5) {
            p = (q.x < 0.5) ? p.yx : -p.yx;
        }
    }
    float d = min(abs(p.x), abs(p.y));
    return vec2(d, fract(acc * 0.045));
}
vec3 hilbert_sample(vec2 q, float ph, float hue_off) {
    vec2 p = scene_warp(q, u_zoom, u_tilt, u_spin, u_kaleido, u_mirror, u_shockwave, ph);
    float r = max(length(p), 1.0e-3);
    float ang = atan(p.y, p.x);
    float lr = log(r + 0.05);
    float u = (ang / TAU) * 4.0 + u_twist * lr * 0.75 + 0.14 * sin(lr * 2.8 - ph * TAU);
    float v = lr * 1.15 - ph * 0.75;
    int iters = int(clamp(2.0 + u_detail * 3.0, 2.0, 4.0));
    int n_lay = int(clamp(u_layers, 1.0, 8.0));
    vec3 col = vec3(0.0);
    float occ = 1.0;
    for (int i = 0; i < 8; i++) {
        if (i >= n_lay) break;
        float fi = float(i) / max(float(n_lay), 1.0);
        float sc = (0.75 + fi * 0.55) * (0.7 + 0.65 * u_detail);
        vec2 uv = vec2(u + fi * 0.5, v + fi * 0.35) * sc;
        vec2 hf = hilbert_fold(uv, iters);
        // Glossy metallic tubes separated by deep dark grooves (UON Hilbert Torus look)
        float tube = 1.0 - smoothstep(0.05, 0.42, hf.x);
        float spec = pow(max(0.0, 1.0 - hf.x * 2.6), 4.0);
        float stripe = 0.55 + 0.45 * sin(hf.x * 22.0 + ph * TAU);
        float h = fract(u_color + hue_off + hf.y * 0.7 + lr * 0.18 + fi * 0.22 - ph * 0.12);
        vec3 base_c = scene_pal(h, u_color + hue_off);
        vec3 rib = base_c * (0.12 + 0.95 * tube * stripe) + vec3(0.95, 0.98, 1.0) * spec * 0.55;
        float mask = tube * occ * (1.0 - 0.18 * fi);
        col += rib * mask * 0.85;
        occ *= (1.0 - 0.48 * tube);
    }
    float fog = smoothstep(0.02, 0.28, r);
    vec3 core = scene_pal(u_color + hue_off + 0.45, u_color) * exp(-r * 6.0) * 0.45;
    return col * fog + core;
}
vec3 generate(vec2 q) {
    vec3 c = hilbert_sample(q, phase, 0.0);
    if (u_echo > 0.01) {
        c = mix(c, 0.65 * c + 0.22 * hilbert_sample(rot(0.04) * q * 0.95, phase - 0.04, 0.04)
                   + 0.13 * hilbert_sample(rot(0.08) * q * 0.90, phase - 0.08, 0.08), u_echo);
    }
    if (u_prism > 0.01) {
        vec2 off = normalize(q + vec2(1.0e-5)) * (0.018 * u_prism * length(q));
        float r_ch = hilbert_sample(q + off, phase, 0.03).r;
        float b_ch = hilbert_sample(q - off, phase, -0.03).b;
        c = mix(c, vec3(r_ch, c.g, b_ch), clamp(u_prism, 0.0, 1.0));
    }
    return c;
}""",
    # Twirl Tunnel: spiraling 3D vortex of luminous neon filaments and swirling energy trails
    "twirl_tunnel": """
uniform float u_zoom, u_tilt, u_spin, u_twist, u_detail, u_layers, u_color, u_kaleido, u_mirror, u_echo, u_shockwave, u_prism;
vec3 twirl_sample(vec2 q, float ph, float hue_off) {
    vec2 p = scene_warp(q, u_zoom, u_tilt, u_spin, u_kaleido, u_mirror, u_shockwave, ph);
    float r = max(length(p), 1.0e-3);
    float ang = atan(p.y, p.x);
    float lr = log(r + 0.025);
    int n_lay = int(clamp(u_layers, 1.0, 8.0));
    float arms = floor(8.0 + 16.0 * u_detail);
    vec3 col = vec3(0.0);
    for (int i = 0; i < 8; i++) {
        if (i >= n_lay) break;
        float fi = float(i) / max(float(n_lay), 1.0);
        float z = lr * (2.6 + 1.4 * fi) - ph * (1.6 + 0.4 * fi);
        // Seamless 360-degree spiral phase (integer arms * ang / TAU has zero branch-cut seam)
        float spiral = ang * arms / TAU + u_twist * lr * (1.8 + 0.45 * fi) - ph * 0.5 * (1.0 + fi);
        float wave = 0.5 + 0.5 * cos(spiral * TAU + 0.65 * sin(z * 2.2 + fi * 3.1));
        float filament = pow(wave, 3.0 + 4.0 * u_detail);
        float dash = 0.5 + 0.5 * cos(z * TAU * (1.2 + 0.8 * u_detail) + spiral * TAU);
        float spark = pow(wave, 10.0) * pow(dash, 3.0);
        float h = fract(u_color + hue_off + lr * 0.16 + fi * 0.14 + 0.08 * sin(spiral * TAU));
        vec3 sc = scene_pal(h, u_color + hue_off);
        float fade = smoothstep(0.03, 0.25, r) * (1.0 - 0.28 * fi);
        col += (sc * filament * (0.45 + 0.55 * dash) + vec3(0.95, 1.0, 1.0) * spark * 0.7) * fade * 0.62;
    }
    float rim = exp(-abs(r - 0.15) * 14.0) * 0.45;
    col += scene_pal(u_color + hue_off + 0.25, u_color) * rim;
    return col / (1.0 + 0.3 * col);
}
vec3 generate(vec2 q) {
    vec3 c = twirl_sample(q, phase, 0.0);
    if (u_echo > 0.01) {
        c = mix(c, 0.58 * c + 0.26 * twirl_sample(rot(0.05) * q * 0.94, phase - 0.05, 0.04)
                   + 0.16 * twirl_sample(rot(0.10) * q * 0.88, phase - 0.10, 0.08), u_echo);
    }
    if (u_prism > 0.01) {
        vec2 off = normalize(q + vec2(1.0e-5)) * (0.02 * u_prism * length(q));
        float r_ch = twirl_sample(q + off, phase, 0.03).r;
        float b_ch = twirl_sample(q - off, phase, -0.03).b;
        c = mix(c, vec3(r_ch, c.g, b_ch), clamp(u_prism, 0.0, 1.0));
    }
    return c;
}""",
    "sacred_lotus": """uniform float u_zoom, u_tilt, u_spin, u_twist, u_detail, u_layers, u_color, u_kaleido, u_mirror, u_echo, u_shockwave, u_prism;
vec3 lotus_sample(vec2 q, float ph, float hue_off) {
    vec2 p = scene_warp(q, u_zoom, u_tilt, u_spin, u_kaleido, u_mirror, u_shockwave, ph);
    float r = length(p);
    float ang = atan(p.y, p.x);
    int n_lay = int(clamp(u_layers, 1.0, 8.0));
    float petals = floor(6.0 + 10.0 * u_detail);
    vec3 col = vec3(0.0);
    for (int i = 0; i < 8; i++) {
        if (i >= n_lay) break;
        float fi = float(i) / max(float(n_lay), 1.0);
        float z = fract(fi - ph * 0.28);
        float sc = 0.25 + 2.4 * z * z;
        float rot_a = (mod(float(i), 2.0) < 0.5 ? 1.0 : -1.0) * ph * 0.35 + u_twist * z * 1.4;
        vec2 u = rot(rot_a) * (p / max(sc, 0.05));
        float ur = length(u);
        float ua = atan(u.y, u.x);
        // Overlapping lotus petal contour + sacred flower-of-life ring intersections
        float petal_r = 0.42 + 0.22 * cos(ua * petals + 0.5 * sin(ur * 6.0 - ph * 2.0));
        float d_petal = abs(ur - petal_r);
        float rim = exp(-d_petal * (18.0 + 16.0 * u_detail));
        float vein = exp(-abs(sin(ua * petals * 0.5)) * (9.0 + 10.0 * u_detail)) * (1.0 - smoothstep(0.15, petal_r + 0.12, ur));
        // Flower-of-life sacred circle lattice
        vec2 g = fract(u * (2.0 + 2.0 * u_detail) + 0.5) - 0.5;
        float fol = exp(-abs(length(g) - 0.36) * 26.0) * (1.0 - smoothstep(0.2, 0.9, ur));
        float fade = smoothstep(0.0, 0.22, z) * (1.0 - smoothstep(0.7, 1.0, z));
        float h = fract(u_color + hue_off + z * 0.45 + 0.12 * cos(ua * petals));
        vec3 pal = scene_pal(h, u_color + hue_off);
        col += (pal * (rim * 1.15 + vein * 0.45) + scene_pal(h + 0.18, u_color) * fol * 0.55) * fade;
    }
    // Luminous lotus heart
    float core = exp(-r * (5.5 + 3.0 * u_detail)) * (0.7 + 0.3 * sin(ph * TAU + ang * 3.0));
    col += scene_pal(u_color + hue_off + 0.08, u_color) * core * 1.1;
    return col / (1.0 + 0.35 * col);
}
vec3 generate(vec2 q) {
    vec3 c = lotus_sample(q, phase, 0.0);
    if (u_echo > 0.01) {
        c = mix(c, 0.6 * c + 0.25 * lotus_sample(rot(0.04) * q * 0.95, phase - 0.04, 0.04)
                   + 0.15 * lotus_sample(rot(-0.04) * q * 0.90, phase - 0.08, 0.08), u_echo);
    }
    if (u_prism > 0.01) {
        vec2 off = normalize(q + vec2(1.0e-5)) * (0.018 * u_prism * length(q));
        float r_ch = lotus_sample(q + off, phase, 0.03).r;
        float b_ch = lotus_sample(q - off, phase, -0.03).b;
        c = mix(c, vec3(r_ch, c.g, b_ch), clamp(u_prism, 0.0, 1.0));
    }
    return c;
}""",
    "hyper_cube": """uniform float u_zoom, u_tilt, u_spin, u_twist, u_detail, u_layers, u_color, u_kaleido, u_mirror, u_echo, u_shockwave, u_prism;
float hc_box_frame(vec3 p, vec3 b, float e) {
    p = abs(p) - b;
    vec3 q = abs(p + e) - e;
    return min(min(
        length(max(vec3(p.x, q.y, q.z), 0.0)) + min(max(p.x, max(q.y, q.z)), 0.0),
        length(max(vec3(q.x, p.y, q.z), 0.0)) + min(max(q.x, max(p.y, q.z)), 0.0)),
        length(max(vec3(q.x, q.y, p.z), 0.0)) + min(max(q.x, max(q.y, p.z)), 0.0));
}
vec3 hyper_sample(vec2 q, float ph, float hue_off) {
    vec2 p = scene_warp(q, u_zoom, u_tilt, u_spin, u_kaleido, u_mirror, u_shockwave, ph);
    vec3 ro = vec3(0.0, 0.0, ph * 2.4);
    vec3 rd = normalize(vec3(p, 1.15));
    rd.xy = rot(u_twist * 0.35 + ph * 0.18) * rd.xy;
    rd.yz = rot(u_tilt * 0.65) * rd.yz;
    int steps = 22 + int(clamp(u_layers, 1.0, 8.0)) * 3;
    float t = 0.0;
    vec3 col = vec3(0.0);
    float edge_w = mix(0.055, 0.022, u_detail);
    for (int i = 0; i < 46; i++) {
        if (i >= steps) break;
        vec3 pos = ro + rd * t;
        // 4D-inspired nested folding + infinite cubic lattice
        vec3 cell = mod(pos + 1.5, 3.0) - 1.5;
        cell.xy = rot(ph * 0.45 + floor(pos.z / 3.0) * 0.35) * cell.xy;
        cell.xz = rot(ph * 0.32 + u_twist * 0.4) * cell.xz;
        float d1 = hc_box_frame(cell, vec3(0.78), edge_w);
        vec3 inner = cell;
        inner.yz = rot(-ph * 0.65) * inner.yz;
        float d2 = hc_box_frame(inner, vec3(0.42), edge_w * 0.75);
        float d = min(d1, d2);
        // Volumetric neon wireframe glow accumulation
        float glow = exp(-abs(d) * (16.0 + 18.0 * u_detail));
        float fog = exp(-t * 0.11);
        float h = fract(u_color + hue_off + t * 0.06 + (d2 < d1 ? 0.25 : 0.0));
        col += scene_pal(h, u_color + hue_off) * glow * fog * 0.24;
        t += max(abs(d) * 0.65, 0.06);
        if (t > 18.0) break;
    }
    return col / (1.0 + 0.35 * col);
}
vec3 generate(vec2 q) {
    vec3 c = hyper_sample(q, phase, 0.0);
    if (u_echo > 0.01) {
        c = mix(c, 0.62 * c + 0.24 * hyper_sample(rot(0.03) * q * 0.96, phase - 0.04, 0.04)
                   + 0.14 * hyper_sample(rot(-0.03) * q * 0.92, phase - 0.08, 0.08), u_echo);
    }
    if (u_prism > 0.01) {
        vec2 off = normalize(q + vec2(1.0e-5)) * (0.018 * u_prism * length(q));
        float r_ch = hyper_sample(q + off, phase, 0.03).r;
        float b_ch = hyper_sample(q - off, phase, -0.03).b;
        c = mix(c, vec3(r_ch, c.g, b_ch), clamp(u_prism, 0.0, 1.0));
    }
    return c;
}""",
    "plasma_nebula": """uniform float u_zoom, u_tilt, u_spin, u_twist, u_detail, u_layers, u_color, u_kaleido, u_mirror, u_echo, u_shockwave, u_prism;
float pn_hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float pn_noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(pn_hash(i), pn_hash(i + vec2(1.0, 0.0)), f.x),
               mix(pn_hash(i + vec2(0.0, 1.0)), pn_hash(i + vec2(1.0, 1.0)), f.x), f.y);
}
float pn_fbm(vec2 p, int oct) {
    float v = 0.0, a = 0.5;
    for (int i = 0; i < 6; i++) {
        if (i >= oct) break;
        v += a * pn_noise(p);
        p = rot(0.55) * p * 2.04 + vec2(1.7, 9.2);
        a *= 0.5;
    }
    return v;
}
vec3 plasma_sample(vec2 q, float ph, float hue_off) {
    vec2 p = scene_warp(q, u_zoom, u_tilt, u_spin, u_kaleido, u_mirror, u_shockwave, ph);
    int oct = 3 + int(clamp(u_layers * 0.4, 0.0, 3.0));
    vec2 flow = vec2(cos(ph * 0.5), sin(ph * 0.42)) * 1.2;
    vec2 w1 = vec2(pn_fbm(p * 1.6 + flow, oct), pn_fbm(p * 1.6 - flow + vec2(4.3, 2.1), oct));
    vec2 w2 = vec2(pn_fbm(p * 2.1 + (1.2 + u_twist * 0.6) * w1 + ph * 0.35, oct),
                   pn_fbm(p * 2.1 + (1.2 + u_twist * 0.6) * w1 - ph * 0.3 + vec2(7.1, 3.4), oct));
    float f = pn_fbm(p * (1.8 + u_detail) + 1.5 * w2, oct);
    float ridge = pow(1.0 - abs(2.0 * f - 1.0), 2.5 + 2.5 * u_detail);
    vec3 c1 = scene_pal(u_color + hue_off + f * 0.55 + w2.x * 0.25, u_color + hue_off);
    vec3 c2 = scene_pal(u_color + hue_off + 0.35 + w1.y * 0.4, u_color + hue_off);
    vec3 col = mix(c1 * (0.25 + 0.9 * f * f), c2 * 1.25, ridge * 0.75);
    // Crisp pinpoint stars with soft circular halo (zero blocky pixels)
    vec2 sp = p * (9.0 + 10.0 * u_detail);
    vec2 si = floor(sp), sf = fract(sp) - 0.5;
    vec2 jitter = vec2(pn_hash(si + 1.3), pn_hash(si + 7.9)) - 0.5;
    float sd = length(sf - jitter * 0.65);
    float star_mask = step(0.84, pn_hash(si + 4.2));
    float twinkle = 0.55 + 0.45 * sin(ph * TAU * 1.5 + pn_hash(si + 9.1) * TAU);
    float star = star_mask * exp(-sd * 28.0) * twinkle;
    // Deepen dark space contrast & pop luminous plasma filaments
    col = pow(max(col, 0.0), vec3(1.25)) * 1.35 + vec3(0.95, 0.98, 1.0) * star * 1.6;
    return col / (1.0 + 0.3 * col);
}
vec3 generate(vec2 q) {
    vec3 c = plasma_sample(q, phase, 0.0);
    if (u_echo > 0.01) {
        c = mix(c, 0.62 * c + 0.24 * plasma_sample(q * 0.96 + vec2(0.02, 0.0), phase - 0.05, 0.04)
                   + 0.14 * plasma_sample(q * 0.92 - vec2(0.02, 0.0), phase - 0.10, 0.08), u_echo);
    }
    if (u_prism > 0.01) {
        vec2 off = normalize(q + vec2(1.0e-5)) * (0.016 * u_prism * length(q));
        float r_ch = plasma_sample(q + off, phase, 0.03).r;
        float b_ch = plasma_sample(q - off, phase, -0.03).b;
        c = mix(c, vec3(r_ch, c.g, b_ch), clamp(u_prism, 0.0, 1.0));
    }
    return c;
}""",
    "fractal_temple": """uniform float u_zoom, u_tilt, u_spin, u_twist, u_detail, u_layers, u_color, u_kaleido, u_mirror, u_echo, u_shockwave, u_prism;
float ft_map(vec3 p, float det) {
    // Open sacred cathedral corridor carved through a repeating Apollonian/Menger fractal vault
    float tunnel = -(length(p.xy) - 0.78);
    vec3 q = p;
    q.z = mod(q.z + 1.5, 3.0) - 1.5;
    // Ribbed gothic arch rings + fluted side pillars
    float arch = abs(length(q.xy) - 1.12) - 0.12;
    float rib = max(arch, abs(q.z) - 0.14);
    // Recursive folded fractal stonework along the walls & ceiling
    vec3 f = q;
    float s = 1.0;
    int folds = 3 + int(det * 2.0);
    for (int i = 0; i < 5; i++) {
        if (i >= folds) break;
        f = abs(f) - vec3(0.55, 0.55, 0.48);
        if (f.x < f.y) f.xy = f.yx;
        if (f.y < f.z) f.yz = f.zy;
        f = f * 1.65 - vec3(0.52, 0.42, 0.38);
        s *= 1.65;
    }
    float stone = (length(max(abs(f) - vec3(0.36), 0.0)) - 0.03) / s;
    float geom = min(stone, rib);
    return max(geom, tunnel);
}
vec3 temple_sample(vec2 q, float ph, float hue_off) {
    vec2 p = scene_warp(q, u_zoom, u_tilt, u_spin, u_kaleido, u_mirror, u_shockwave, ph);
    vec3 ro = vec3(0.0, -0.05 + 0.08 * sin(ph * 0.8), ph * 2.6);
    vec3 rd = normalize(vec3(p, 1.3));
    rd.xy = rot(u_twist * 0.25 * sin(ph * 0.5)) * rd.xy;
    rd.yz = rot(u_tilt * 0.45) * rd.yz;
    int steps = 32 + int(clamp(u_layers, 1.0, 8.0)) * 3;
    float t = 0.0, glow = 0.0, min_d = 10.0;
    bool hit = false;
    for (int i = 0; i < 56; i++) {
        if (i >= steps) break;
        vec3 pos = ro + rd * t;
        float d = ft_map(pos, u_detail);
        min_d = min(min_d, abs(d));
        glow += exp(-abs(d) * 24.0) * 0.045 * exp(-t * 0.08);
        if (d < 0.003) { hit = true; break; }
        t += clamp(d * 0.8, 0.015, 0.45);
        if (t > 18.0) break;
    }
    vec3 col = vec3(0.0);
    if (hit) {
        vec3 pos = ro + rd * t;
        vec2 e = vec2(0.004, 0.0);
        vec3 n = normalize(vec3(
            ft_map(pos + e.xyy, u_detail) - ft_map(pos - e.xyy, u_detail),
            ft_map(pos + e.yxy, u_detail) - ft_map(pos - e.yxy, u_detail),
            ft_map(pos + e.yyx, u_detail) - ft_map(pos - e.yyx, u_detail)
        ));
        float ao = clamp(ft_map(pos + n * 0.14, u_detail) / 0.14, 0.15, 1.0);
        float fres = pow(1.0 - max(dot(n, -rd), 0.0), 2.8);
        float diff = 0.22 + 0.78 * max(dot(n, normalize(vec3(0.3, 0.8, -0.6))), 0.0);
        float h = fract(u_color + hue_off + t * 0.06 + 0.2 * abs(n.x) + 0.12 * sin(pos.z * 1.5));
        col = scene_pal(h, u_color + hue_off) * (diff * 0.72 + fres * 1.35) * ao;
        // Glowing gold/cyan trim along fractal ridges
        float trim = smoothstep(0.65, 0.98, abs(sin(pos.z * 3.14159)));
        col += scene_pal(h + 0.25, u_color + hue_off) * trim * fres * 0.7;
        col *= exp(-t * 0.10);
    }
    // Luminous distant altar portal + stained-glass volumetric glow
    float altar = exp(-length(p) * 3.2) * 0.65;
    col += scene_pal(u_color + hue_off + 0.18 + t * 0.03, u_color + hue_off) * (glow * 0.95 + altar);
    return col / (1.0 + 0.32 * col);
}
vec3 generate(vec2 q) {
    vec3 c = temple_sample(q, phase, 0.0);
    if (u_echo > 0.01) {
        c = mix(c, 0.65 * c + 0.22 * temple_sample(q * 0.96, phase - 0.04, 0.04)
                   + 0.13 * temple_sample(q * 0.92, phase - 0.08, 0.08), u_echo);
    }
    if (u_prism > 0.01) {
        vec2 off = normalize(q + vec2(1.0e-5)) * (0.018 * u_prism * length(q));
        float r_ch = temple_sample(q + off, phase, 0.03).r;
        float b_ch = temple_sample(q - off, phase, -0.03).b;
        c = mix(c, vec3(r_ch, c.g, b_ch), clamp(u_prism, 0.0, 1.0));
    }
    return c;
}""",
}

# Helper passes (not effects): every one starts from COMMON.
# GLOW_DOWN: one level of the glow's bright pyramid at half the size of its source: per destination texel, the 2 x 2
# source texels (after the threshold on the first level, where the selection also limits what emits) combined by a
# POWER MEAN (exponent GLOW_P). A plain average halves a thin line's peak at every level, so a 1 or 2 pixel line (line
# art: the content a glow should flatter) had almost nothing left at the wide levels; the power mean keeps most of a
# thin peak, and of a uniform area it is exactly the average (a full-frame picture glows as before).
GLOW_DOWN = """
const float GLOW_KNEE = 0.15;
const float GLOW_P = 6.0;
uniform sampler2D src;
uniform float u_threshold, bright_pass;
vec3 bright(vec4 s4, vec2 t) {               // the light above the threshold, soft knee (threshold: encoded luma)
    vec4 e = to_enc(s4);
    float l = luma(e.rgb);
    float k = clamp(l - u_threshold + GLOW_KNEE, 0.0, 2.0 * GLOW_KNEE);
    return s4.rgb * max(k * k / (4.0 * GLOW_KNEE), l - u_threshold) / max(l, 1.0e-4) * sel_mask(e, t);
}
void main() {
    ivec2 sz = textureSize(src, 0);
    ivec2 b = ivec2(gl_FragCoord.xy) * 2;
    vec3 acc = vec3(0.0);
    float m = 0.0;
    vec3 s[4];
    for (int k = 0; k < 4; k++) {
        ivec2 p = min(b + ivec2(k & 1, k >> 1), sz - 1);
        vec4 s4 = texelFetch(src, p, 0);
        s[k] = max(bright_pass > 0.5 ? bright(s4, (vec2(p) + 0.5) / vec2(sz)) : s4.rgb, 0.0);
        m = max(m, max(s[k].r, max(s[k].g, s[k].b)));
    }
    if (m <= 0.0) { frag = vec4(0.0, 0.0, 0.0, 1.0); return; }
    for (int k = 0; k < 4; k++) acc += pow(s[k] / m, vec3(GLOW_P));           // scaled by the peak: no overflow
    frag = vec4(m * pow(acc * 0.25, vec3(1.0 / GLOW_P)), 1.0);
}
"""

GLOW_BLUR = """
const float GLOW_KNEE = 0.15;
uniform sampler2D src;
uniform float u_threshold, bright_pass;
uniform vec2 dir;                 // (1, 0) or (0, 1): one destination texel per tap, never a gap between taps
void main() {
    float w[7] = float[](0.1976, 0.1749, 0.1211, 0.0657, 0.0278, 0.0092, 0.0024);   // sums to 1: every level
                                                                                  // keeps the same energy
    vec2 st = dir / res;
    vec3 acc = vec3(0.0);
    for (int i = -6; i <= 6; i++) {
        vec2 t = uv + st * float(i);
        vec4 s4 = texture(src, t);
        vec3 s = s4.rgb;
        if (bright_pass > 0.5) {                 // keep only the light above the threshold, with a soft knee, and
            vec4 e = to_enc(s4);                 // only where the effect's selection emits (threshold: encoded luma)
            float l = luma(e.rgb);
            float k = clamp(l - u_threshold + GLOW_KNEE, 0.0, 2.0 * GLOW_KNEE);
            s *= max(k * k / (4.0 * GLOW_KNEE), l - u_threshold) / max(l, 1.0e-4) * sel_mask(e, t);
        }
        acc += s * w[abs(i)];
    }
    frag = vec4(acc, 1.0);
}
"""

DRAW = """
uniform sampler2DArray clip;
uniform float frame, frame2, fblend;  // fblend > 0: mix frame2 in by that much (frame blending between two frames)
uniform float straight;               // 1: the clip has straight (not premultiplied) alpha: filter premultiplied
uniform float taps;                   // n > 1: the picture is minified; average n x n samples over the pixel
uniform int fmt;
uniform float clip_aspect, scale, turn, zf, bright, luma_alpha, fit;
uniform vec2 tr, zc;
vec4 pmul(vec4 c) {
    c = clamp(c, 0.0, 1.0);
    if (lin_mode > 0.5) c.rgb = dec_x(c.rgb);
    c.rgb *= c.a;
    return c;
}
vec4 one(vec2 t, float f) {
    if (straight < 0.5) return pmul(stage_sample(clip, t, f, fmt));
    // bilinear by hand over premultiplied texels: hardware filtering of straight alpha drags the colour of fully
    // transparent texels (usually black) into the edge and leaves a dark fringe around every scaled sprite
    vec2 sz = vec2(textureSize(clip, 0).xy);
    vec2 x = t * sz - 0.5;
    vec2 i = floor(x), w = x - i;
    vec4 a = pmul(stage_sample(clip, (i + vec2(0.5, 0.5)) / sz, f, fmt));
    vec4 b = pmul(stage_sample(clip, (i + vec2(1.5, 0.5)) / sz, f, fmt));
    vec4 c = pmul(stage_sample(clip, (i + vec2(0.5, 1.5)) / sz, f, fmt));
    vec4 d = pmul(stage_sample(clip, (i + vec2(1.5, 1.5)) / sz, f, fmt));
    return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}
vec4 frames(vec2 t) {
    vec4 c = one(t, frame);
    if (fblend > 0.0) c = mix(c, one(t, frame2), fblend);
    return c;
}
void main() {
    vec2 p = to_p(uv);
    p = zc + (p - zc) / zf;                                   // a transition's zoom about its centre
    vec2 q = rot(-turn * TAU) * vec2((p.x - tr.x) * aspect, p.y - tr.y) / scale;
    vec2 hs = clip_aspect >= aspect ? vec2(clip_aspect, 1.0) : vec2(aspect, aspect / clip_aspect);   // cover
    if (fit > 0.5)                                            // contain: the whole picture (a motion's source)
        hs = clip_aspect >= aspect ? vec2(aspect, aspect / clip_aspect) : vec2(clip_aspect, 1.0);
    vec2 k = q / hs;
    vec2 t = vec2(k.x * 0.5 + 0.5, 0.5 - k.y * 0.5);
    vec2 tx = dFdx(t), ty = dFdy(t);                          // the pixel's footprint (before any branch)
    if (abs(k.x) > 1.0 || abs(k.y) > 1.0) { frag = vec4(0.0); return; }
    vec4 c;
    if (taps > 1.5) {
        int n = int(taps + 0.5);
        c = vec4(0.0);
        for (int j = 0; j < 4; j++) {
            if (j >= n) break;
            for (int i = 0; i < 4; i++) {
                if (i >= n) break;
                vec2 o = (vec2(float(i), float(j)) + 0.5) / float(n) - 0.5;
                c += frames(t + o.x * tx + o.y * ty);
            }
        }
        c /= float(n * n);
    } else {
        c = frames(t);
    }
    if (luma_alpha > 0.5) {                                   // an opaque clip on an alpha layer: black is clear
        float m = max(c.r, max(c.g, c.b));
        c.a = lin_mode > 0.5 ? enc_x(vec3(m)).x : m;          // the key follows the ENCODED brightness
    }
    frag = c * bright;
}
"""

# Motion instances: one instanced draw of up to 32 textured quads, each a copy of the clip picture (drawn once,
# contained, into a clip buffer). Per instance: inst_a = (centre x, centre y in q units, half-height in q units,
# rotation in radians, counter-clockwise), inst_b = (alpha, brightness, 0, 0). Blended "over" (premultiplied) in
# array order, which the compositor sorts back to front. Not a full-screen pass: it has its own vertex shader.
MOTION_VERTEX = """
#version 330
uniform vec4 inst_a[32];
uniform vec4 inst_b[32];
uniform float aspect, pic_aspect;
uniform vec2 pic_half;            // half extent of the picture inside the clip buffer, in texture units
uniform float px;                 // one output pixel in q units: the quad grows by it for an antialiased edge
out vec2 tuv;
out vec2 kq;                      // the quad's own coordinates: +/-1 on the picture's edge
flat out vec2 ab;
const vec2 CORNERS[6] = vec2[](vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0),
                               vec2(-1.0, 1.0), vec2(1.0, -1.0), vec2(1.0, 1.0));
void main() {
    vec4 a = inst_a[gl_InstanceID];
    vec2 k = CORNERS[gl_VertexID] * (1.0 + px / (max(a.z, 1.0e-6) * vec2(pic_aspect, 1.0)));
    kq = k;
    vec2 l = k * vec2(pic_aspect, 1.0) * a.z;
    float c = cos(a.w), s = sin(a.w);
    vec2 q = a.xy + vec2(c * l.x - s * l.y, s * l.x + c * l.y);
    gl_Position = vec4(q.x / aspect, q.y, 0.0, 1.0);
    tuv = 0.5 + k * pic_half;
    ab = inst_b[gl_InstanceID].xy;
}
"""

MOTION_FRAGMENT = """
#version 330
uniform sampler2D src;
in vec2 tuv;
in vec2 kq;
flat in vec2 ab;
out vec4 frag;
void main() {
    vec4 c = texture(src, tuv);
    if (any(isnan(c)) || any(isinf(c))) c = vec4(0.0);
    c = clamp(c, vec4(0.0), vec4(16.0));
    c.a = min(c.a, 1.0);                                      // "over" needs alpha in 0..1
    vec2 cv = clamp((1.0 - abs(kq)) / max(fwidth(kq), vec2(1.0e-6)) + 0.5, 0.0, 1.0);   // pixel coverage at the edge
    frag = vec4(c.rgb * ab.y, c.a) * (ab.x * cv.x * cv.y);
}
"""

BLEND_ADD = """
uniform sampler2D src;
uniform sampler2D lay;
uniform float op;
void main() { frag = texture(lay, uv) + texture(src, uv) * op; }
"""

BLEND_IRIS = """
uniform sampler2D src;
uniform sampler2D lay;
uniform float op, radius, width;
uniform float fade;               // the reveal's own fade (aperture): inside the circle, mix in by this much
uniform vec2 ctr;
void main() {
    float d = length(to_q(uv) - vec2(ctr.x * aspect, ctr.y));
    float m = 1.0 - smoothstep(radius - 0.5 * width, radius + 0.5 * width, d);
    frag = mix(texture(lay, uv), texture(src, uv) * op, m * fade);
}
"""

BLEND_MORPH = """
uniform sampler2D src;
uniform sampler2D lay;
uniform float op, prog, amp;
float D(vec2 t) { return luma(texture(src, t).rgb) - luma(texture(lay, t).rgb); }
void main() {
    vec2 ex = vec2(0.015 / aspect, 0.0), ey = vec2(0.0, 0.015);
    vec2 g = vec2(D(uv + ex) - D(uv - ex), D(uv + ey) - D(uv - ey));
    vec2 off = g / (length(g) + 0.1) * amp * vec2(1.0 / aspect, 1.0);
    vec4 o = texture(lay, uv + off);
    vec4 n = texture(src, uv - off);
    float f = clamp(0.5 * abs(luma(n.rgb) - luma(o.rgb)) + 0.5 * vnoise(to_q(uv) * 1.5 + 3.7), 0.0, 1.0);
    const float k = 0.15;
    float w = prog <= 0.0 ? 0.0 : (prog >= 1.0 ? 1.0 : smoothstep(f - k, f + k, prog * (1.0 + 2.0 * k) - k));
    frag = mix(o, n * op, w);
}
"""

# soup: the long dissolve. Every pixel has its own moment `f` in the transition: early where the picture on screen is
# dark, late where it is bright, a little earlier where the incoming picture is bright (light floats up out of the
# dark first), all bent by slow noise that drifts as the transition runs so the boundary moves like liquid, never like
# a wipe. The incoming picture arrives around `f`; the old one lets go `LAG` later, so for a while both are there and
# the mix never dips into a grey trough. Exact at progress 0 and 1.
BLEND_SOUP = """
uniform sampler2D src;
uniform sampler2D lay;
uniform float op, prog, soft;
const float LAG = 0.18;
void main() {
    vec4 o = texture(lay, uv);
    vec4 n = texture(src, uv) * op;
    if (prog <= 0.0) { frag = o; return; }
    if (prog >= 1.0) { frag = n; return; }
    vec2 q = to_q(uv);
    vec2 drift = vec2(0.9, 0.5) * prog;
    float flow = 0.65 * vnoise(q * 1.3 + drift + 11.3) + 0.35 * vnoise(q * 3.1 - drift * 1.7 + 4.1);
    float lo = clamp(luma(o.rgb), 0.0, 1.0), ln = clamp(luma(n.rgb), 0.0, 1.0);
    float f = clamp(0.45 * lo + 0.08 * (1.0 - ln) + 0.40 * flow, 0.0, 1.0);
    float k = 0.5 * soft;
    float P = prog * (1.0 + 2.0 * k + LAG) - k;              // -k at the start, 1 + k + LAG at the end
    float w_in = smoothstep(f - k, f + k, P);
    float w_out = smoothstep(f - k + LAG, f + k + LAG, P);
    frag = o * (1.0 - w_out) + n * w_in;
}
"""

COMPOSITE = {
    "add":"vec4 b = O + L * op; frag = vec4(b.rgb, 1.0);",
    "screen": "vec3 o = clamp(O.rgb, 0.0, 1.0), l = clamp(L.rgb, 0.0, 1.0);"
              " frag = vec4(mix(O.rgb, o + l - o * l, op), 1.0);",
    "alpha": "float a = clamp(L.a, 0.0, 1.0); frag = vec4(O.rgb * (1.0 - a * op) + L.rgb * op, 1.0);",
    "multiply": "vec3 b = O.rgb * (L.rgb + (1.0 - clamp(L.a, 0.0, 1.0))); frag = vec4(mix(O.rgb, b, op), 1.0);",
    "lighten": "frag = vec4(mix(O.rgb, max(O.rgb, L.rgb), op), 1.0);",
    "difference": "frag = vec4(mix(O.rgb, abs(clamp(O.rgb, 0.0, 1.0) - clamp(L.rgb, 0.0, 1.0)), op), 1.0);",
}
# The separable modes of W3C Compositing and Blending Level 1 (section 10.2), plus subtract and linear burn: B(cb, cs)
# of the backdrop cb (the composite below, 0..1) and the layer's own colour cs (un-premultiplied, 0..1). The layer is
# then composited source-over with its coverage a (W3C 10.1: (1 - a) * cb + a * B) and mixed in by its opacity.
SEPARABLE = {
    "darken": "min(cb, cs)",
    "subtract": "max(cb - cs, 0.0)",
    "overlay": "hard_light(cs, cb)",
    "soft_light": "soft_light(cb, cs)",
    "hard_light": "hard_light(cb, cs)",
    "color_dodge": "color_dodge(cb, cs)",
    "color_burn": "color_burn(cb, cs)",
    "exclusion": "cb + cs - 2.0 * cb * cs",
    "linear_burn": "max(cb + cs - 1.0, 0.0)",
}
for _k, _f in SEPARABLE.items():
    COMPOSITE[_k] = "frag = vec4(mix(O.rgb, O.rgb * (1.0 - la) + la * (%s), op), 1.0);" % _f
# luma keys: the layer's coverage times a soft step of its (encoded) Rec. 709 luma around key_th; the inverse keys the
# bright parts out instead. Then "over", like alpha.
COMPOSITE["luma_key"] = "float k = la * luma_key(cs); frag = vec4(O.rgb * (1.0 - k * op) + L.rgb * (k / max(la, 1.0e-4)) * op, 1.0);"
COMPOSITE["luma_key_inv"] = ("float k = la * (1.0 - luma_key(cs)); "
                             "frag = vec4(O.rgb * (1.0 - k * op) + L.rgb * (k / max(la, 1.0e-4)) * op, 1.0);")
del _k, _f

COMPOSITE_MAIN = """
uniform sampler2D src;
uniform sampler2D lay;
uniform float op;
uniform float key_th, key_soft;   // luma keys: the layer's key_threshold and key_soft controls
vec3 hard_light(vec3 b, vec3 s) {
    return mix(b * 2.0 * s, b + (2.0 * s - 1.0) - b * (2.0 * s - 1.0), step(0.5, s) * (1.0 - step(s, vec3(0.5))));
}
vec3 soft_light(vec3 b, vec3 s) {
    vec3 d = mix(((16.0 * b - 12.0) * b + 4.0) * b, sqrt(b), step(0.25, b) * (1.0 - step(b, vec3(0.25))));
    return mix(b - (1.0 - 2.0 * s) * b * (1.0 - b), b + (2.0 * s - 1.0) * (d - b), step(0.5, s) * (1.0 - step(s, vec3(0.5))));
}
vec3 color_dodge(vec3 b, vec3 s) {
    vec3 r = min(vec3(1.0), b / max(1.0 - s, 1.0e-6));
    r = mix(r, vec3(1.0), step(1.0, s));
    return mix(r, vec3(0.0), 1.0 - step(1.0e-7, b));
}
vec3 color_burn(vec3 b, vec3 s) {
    vec3 r = 1.0 - min(vec3(1.0), (1.0 - b) / max(s, 1.0e-6));
    r = mix(r, vec3(0.0), 1.0 - step(1.0e-7, s));
    return mix(r, vec3(1.0), step(1.0, b));
}
float luma_key(vec3 s) {
    vec3 e = lin_mode > 0.5 ? enc_x(s) : s;
    float w = max(key_soft, 1.0e-5);
    return smoothstep(key_th - 0.5 * w, key_th + 0.5 * w, luma(e));
}
void main() {
    vec4 L = texture(src, uv);
    vec4 O = texture(lay, uv);
    float la = clamp(L.a, 0.0, 1.0);                          // the layer's coverage (premultiplied light)
    vec3 cs = la > 1.0e-4 ? clamp(L.rgb / la, 0.0, 1.0) : vec3(0.0);
    vec3 cb = clamp(O.rgb, 0.0, 1.0);
    %s
    if (any(isnan(frag)) || any(isinf(frag))) frag = vec4(clamp(O.rgb, 0.0, 256.0), 1.0);   // nothing bad goes on
    frag = clamp(frag, vec4(0.0), vec4(256.0));
}
"""

# An opaque clip (or a generator) on an alpha layer is keyed by its brightness, "black is clear". With effects on the
# draw this runs AFTER them (the draw itself stays opaque), so the key follows the picture the effects make.
LUMAKEY = """
uniform sampler2D src;
void main() {
    vec4 c = texture(src, uv);
    float m = max(c.r, max(c.g, c.b));
    m = lin_mode > 0.5 ? enc_x(vec3(m)).x : m;                // the key follows the ENCODED brightness
    frag = vec4(c.rgb, clamp(min(m, c.a), 0.0, 1.0));
}
"""

KEY = """
uniform sampler2D src;
void main() { vec4 c = texture(src, uv); frag = c * sel_mask(to_enc(c), uv); }
"""

# An effect layer: mix the effected composite back into the composite, by opacity and the layer's selection
# (mask computed from the composite before the effects).
FXLAYER = """
uniform sampler2D src;
uniform sampler2D lay;
uniform float op;
void main() {
    vec4 o = texture(lay, uv);
    vec4 r = texture(src, uv);
    frag = vec4(mix(o.rgb, r.rgb, op * sel_mask(to_enc(o), uv)), 1.0);
    if (any(isnan(frag)) || any(isinf(frag))) frag = vec4(clamp(o.rgb, 0.0, 256.0), 1.0);
    frag = clamp(frag, vec4(0.0), vec4(256.0));
}
"""

# The shown picture from the composite: shared by FINAL and by the limiter passes (which must measure and hold
# exactly what is shown). HL_WHITE: how much white an extreme overload may take on (never more than this share).
OUTPUT = """
const float HL_WHITE = 0.25;
uniform float soft_hl, knee;
vec3 tone(vec3 c) {
    c = max(c, 0.0);
    if (soft_hl < 0.5) return min(c, 1.0);                    // the old hard clip
    float m = max(c.r, max(c.g, c.b));
    if (m <= knee) return c;                                  // calm content: untouched
    float s = 1.0 - knee;
    float mt = knee + s * (1.0 - exp(-(m - knee) / s));       // the shoulder: slope 1 at the knee, never reaches 1
    float o = max(m - 1.0, 0.0);
    // the channels are scaled together (hue and saturation kept); mixing toward a grey of the same peak keeps the
    // hue too, and only an overload beyond 1 takes on a little of it
    return min(mix(c * (mt / m), vec3(mt), HL_WHITE * o / (o + 1.0)), 1.0);
}
vec3 out_enc(vec3 c, float m) {
    if (any(isnan(c)) || any(isinf(c))) c = vec3(0.0);
    if (lin_mode > 0.5) c = enc_x(c);
    return m <= 0.0 ? vec3(0.0) : tone(c * m);
}
"""

FINAL = """
uniform sampler2D src;
uniform sampler2D aux;            // the flash limiter's held picture (sampled only while hold > 0)
uniform float master, hold;
uniform float dither, frame_idx;  // dither: 1 LSB triangular noise, a new pattern every frame (64 patterns)
void main() {
    vec3 c = out_enc(texture(src, uv).rgb, master);
    if (hold > 0.0) c = mix(c, texture(aux, uv).rgb, hold);
    if (dither > 0.5) {
        float fi = mod(frame_idx, 64.0);
        vec2 px = floor(uv * res);                            // the picture's own pixel (any viewport offset)
        float n = hash12(px + vec2(13.17, 71.31) * fi) + hash12(px * 1.37 + vec2(-41.3, 29.9) * fi + 0.5) - 1.0;
        vec3 amp = clamp(min(c, 1.0 - c) * 255.0, 0.0, 1.0);   // exact black and white stay exact
        c += n * amp / 255.0;
    }
    frag = vec4(c, 1.0);
}
"""

# Output flash limiter (see stage.render.flashlimit).
# FLASH_PX: a flash counter per output PIXEL (the cell means below miss a fine pattern that inverts: a checker or
# stripes hold as much light as dark in every cell, so no cell mean moves while every pixel flashes). The state
# (one RGBA16F texel per pixel, ping-ponged; frag) is, for luminance in .xy and saturated-red energy in .zw: the
# running extreme since the last transition, and dir * (1 + rate), where dir is the direction of the last transition
# and rate a leaky count of transitions (multiplied by `decay` each frame). 0 = no state yet: it starts as if the last
# move was a rise (at most the first transition is missed). A transition is the standards' step away from the running
# extreme, the same rule as flashlimit.FlashCounter (a rise counts when the darker state is below `dark`, a fall when
# the new value is). The pixel's linear luminance, saturated-red energy and "hot" flag (its own rate at or above
# px_hot, for either) go to a second target (frag2), which MEASURE_A averages: the per-pixel maths runs once.
FLASH_PX_OUT = "layout(location = 0) out vec4 frag;\nlayout(location = 1) out vec4 frag2;"
FLASH_PX = """
uniform sampler2D src;
uniform sampler2D aux;            // the previous state
uniform float master, red_ratio, decay, px_hot, th_y, th_r, dark;
vec2 step_px(vec2 s, float v, float th, float dk) {
    if (s.y == 0.0) return vec2(v, 1.0);
    float dir = sign(s.y), rate = (abs(s.y) - 1.0) * decay, ext = s.x;
    if (dir > 0.0) {
        ext = max(ext, v);
        if (ext - v >= th && v < dk) { dir = -1.0; ext = v; rate += 1.0; }
    } else {
        ext = min(ext, v);
        if (v - ext >= th && ext < dk) { dir = 1.0; ext = v; rate += 1.0; }
    }
    return vec2(ext, dir * (1.0 + min(rate, 1000.0)));
}
void main() {
    vec3 l = srgb_lin(out_enc(texture(src, uv).rgb, master));
    float s = l.r + l.g + l.b;
    float y = rel_lum(l), r = (s > 1.0e-6 && l.r / s >= red_ratio) ? red_energy(l) : 0.0;
    vec4 st = texture(aux, uv);
    if (any(isnan(st)) || any(isinf(st))) st = vec4(0.0);
    vec2 a = step_px(st.xy, y, th_y, dark), b = step_px(st.zw, r, th_r, 1.0e30);
    frag = vec4(a, b);
    frag2 = vec4(y, r, (abs(a.y) - 1.0 >= px_hot || abs(b.y) - 1.0 >= px_hot) ? 1.0 : 0.0, 1.0);
}
"""

# MEASURE_A: the pixel measurements (FLASH_PX's second target) -> quarter size, averaged over 4 x 4 blocks (every pixel
# counts; .a = covered share): mean linear luminance, saturated-red energy and share of hot pixels.
MEASURE_A = """
uniform sampler2D src;
void main() {
    ivec2 sz = textureSize(src, 0);
    ivec2 b = ivec2(gl_FragCoord.xy) * 4;
    vec3 acc = vec3(0.0);
    float n = 0.0;
    for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) {
        ivec2 p = b + ivec2(i, j);
        if (p.x >= sz.x || p.y >= sz.y) continue;
        acc += texelFetch(src, p, 0).rgb;
        n += 1.0;
    }
    frag = n > 0.0 ? vec4(acc / n, n / 16.0) : vec4(0.0);
}
"""

# MEASURE_B: quarter size -> the coarse grid (one texel per cell), weighted by covered share, written into one
# frame's slot of an atlas that is read back once every few frames.
MEASURE_B = """
uniform sampler2D src;
uniform vec2 grid;
uniform int row0;                 // this frame's grid sits at rows row0.. of an atlas of several frames
void main() {
    ivec2 sz = textureSize(src, 0);
    ivec2 c = ivec2(gl_FragCoord.xy) - ivec2(0, row0);
    ivec2 a = ivec2(floor(vec2(c) * vec2(sz) / grid));
    ivec2 e = max(a + 1, ivec2(floor(vec2(c + 1) * vec2(sz) / grid)));
    vec4 acc = vec4(0.0);
    for (int j = 0; j < 64; j++) {
        if (a.y + j >= e.y) break;
        for (int i = 0; i < 64; i++) {
            if (a.x + i >= e.x) break;
            vec4 m = texelFetch(src, min(a + ivec2(i, j), sz - 1), 0);
            acc += vec4(m.r * m.a, m.g * m.a, m.b * m.a, m.a);
        }
    }
    frag = acc.w > 0.0 ? vec4(acc.xyz / acc.w, 1.0) : vec4(0.0);     // .b: the share of hot pixels
}
"""

# LIMIT (see stage.render.flashlimit.Envelope): the held picture keeps the shown picture's colours and its detail,
# but its luminance (linear light) is pinned to env + detail, where env is the slow, slew-limited envelope of the
# cell means (aux2, one texel per cell, interpolated smoothly) and detail is the pixel's own difference from the
# current cell mean (the measuring grid of this frame, row0.. of the atlas aux3), clamped to +/- dmax. The
# luminance is reached by scaling the colour down or mixing it toward white (both keep the hue). Saturated-red
# energy may still rise by at most cap_r a frame against the previous held picture (aux); falls are free.
# Black stays black (review 2026-12-10, F-2): env + detail gave a pixel that is black in every frame the cell's
# envelope minus dmax, a visible grey on a black ground for as long as the hold lasted. The held state's alpha now
# says what is known about each pixel in this hold: 1 = it has shown light (held as above, for the rest of the hold,
# so it can never fall back to black and flash); 0.5 = ground: it was black while its cell was lit, and keeps its
# own black until it first shows light (one rise); 0 = not known yet: black so far, but its cell was dark as well
# (the dark phase of what flashes there), held as above until the cell is next lit. So this adds at most one fall
# and one rise per pixel and hold.
LIMIT = """
uniform sampler2D src;
uniform sampler2D aux;
uniform sampler2D aux2;
uniform sampler2D aux3;
uniform float master, cap_r, init, dmax;
uniform int row0;
uniform vec2 grid;
float cell_mean(vec2 t) {                    // bilinear over cell centres, as the LINEAR envelope texture samples
    vec2 x = clamp(t * grid - 0.5, vec2(0.0), grid - 1.0);
    ivec2 i0 = ivec2(floor(x));
    ivec2 i1 = min(i0 + 1, ivec2(grid) - 1);
    vec2 w = x - vec2(i0);
    float a = texelFetch(aux3, ivec2(i0.x, row0 + i0.y), 0).r, b = texelFetch(aux3, ivec2(i1.x, row0 + i0.y), 0).r;
    float c = texelFetch(aux3, ivec2(i0.x, row0 + i1.y), 0).r, d = texelFetch(aux3, ivec2(i1.x, row0 + i1.y), 0).r;
    return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}
const float BLACK_Y = 2.0e-4;                // below the first 8-bit step: black
void main() {
    vec3 fl = srgb_lin(out_enc(texture(src, uv).rgb, master));
    float y = rel_lum(fl);
    float env = texture(aux2, uv).r, cm = cell_mean(uv);
    float yt = clamp(env + clamp(y - cm, -dmax, dmax), 0.0, 1.0);
    vec3 el = yt <= y ? fl * (yt / max(y, 1.0e-6)) : fl + (1.0 - fl) * ((yt - y) / max(1.0 - y, 1.0e-6));
    vec4 prev = texture(aux, uv);
    float seen = init < 0.5 ? prev.a : 0.0;
    if (y > BLACK_Y) seen = 1.0;
    else if (seen < 0.75 && cm > BLACK_Y && cm >= 0.5 * env) seen = 0.5;
    if (seen > 0.25 && seen < 0.75) el = fl;                    // ground: its own black
    if (init < 0.5) {
        vec3 sl = srgb_lin(prev.rgb);
        float dr = red_energy(el) - red_energy(sl);
        if (dr > cap_r) el = sl + (el - sl) * (cap_r / dr);     // max(0, .) is convex: scaling keeps the cap
    }
    frag = vec4(lin_srgb(el), seen);
}
"""


# 3D model clips (stage/meshes.py, stage.effects.MODEL). MODEL_VERTEX + MODEL_FRAGMENT draw the triangles with a depth
# buffer into two pictures the size of the target: the lit surface (rgb, a = 1 where the model is) and, per pixel, the
# view-space normal (xyz) and distance (w, 0 where nothing is). MODEL_MAIN (a generator-style pass, so the draw's
# transform, transition zoom and brightness apply) turns those into the clip: the surface times `fill`, outlines where
# the normal or the distance jumps (silhouette and creases; flat faces cut into triangles show no lines) times `edges`,
# and a glow where the surface turns away (`rim`). Around the model it is transparent; the result is premultiplied.
#
# The looks added after the first twelve controls (all off by default; with them off every line below computes what it
# did before them):
# - MODEL_VERTEX moves the triangles: `shrink` and `explode` per face (each vertex carries its face's middle, in_ctr),
#   `ripple`, `twist`, and `copies` round the upright axis (instances). With shell0 >= 0 (the see-through pass) the
#   instances are also the `xray` shell (the model itself) and the `echo` shells travelling outwards.
# - MODEL_FRAGMENT wraps a clip onto the surface (the skin) in the model's own space at rest, so it turns with the
#   model and stays on a face that flies off. The cache's stage_sample is put in at //SKIN_SAMPLE.
# - MODEL_AURA_FRAGMENT draws the see-through shells, added on top of each other with no depth test.
# - MODEL_LOOK is the model's pixel from those pictures, shared by MODEL_MAIN and MODEL_NEON (the light that blooms:
#   lines, rim, shells, bands and a little of the surface, drawn at half size). MODEL_DOWN / MODEL_UP blur that light
#   over four halvings ("dual filter" blur: Bjorge, "Bandwidth-efficient rendering", SIGGRAPH 2015) into the picture
#   MODEL_MAIN adds as `glow`.
MODEL_DIST = 1.0 / math.sin(math.radians(35.0) / 2.0)      # stage.render.models.DIST (checked equal there)
MODEL_SHELLS = 4                                            # echo shells in flight at once (one leaves each beat)

MODEL_VERTEX = """
#version 330
in vec3 in_pos;
in vec3 in_nrm;
in vec3 in_col;
in vec3 in_ctr;                                // the middle of this vertex's triangle
in vec2 in_uv;
in vec3 in_glow;                               // the material's emissive colour (0: it does not glow)
in float in_tx;                                // 1: the model's own picture shows here (when it has one), 0: the flat colour
uniform mat4 mv;
uniform mat4 proj;
uniform float u_explode, u_shrink, u_twist, u_ripple, u_spread, u_xray, u_echo, mbeat;
uniform int copies;                            // how many stand round the upright axis (1: just the model)
uniform int shell0;                            // -1: the surface. 0: shells from the xray shell on. 1: echo shells only
uniform int fly;                               // 1: the fly-through (below): the camera is inside the model
uniform mat3 fly_b;                            // the model's axes into the travel frame, where +Y is the way it flies
uniform float fly_len, fly_off;                // the length of one repeat; the part of a length flown so far
uniform int fly_k0;                            // the number of the first repeat (0 or less: those behind the camera)
out vec3 v_objt;
out vec3 v_glow;
out float v_tx;
out vec3 v_nrm;
out vec3 v_col;
out vec3 v_wn;
out vec3 v_obj;
out vec2 v_uv;
out float v_dist;
out float v_w;
out float v_t;
const float PI = 3.14159265358979;
const float TAU = 6.28318530717959;
vec3 hash33(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx) * p.zyx);
}
vec3 turn_about(vec3 v, vec3 k, float a) {     // Rodrigues' rotation of v about the unit axis k
    float c = cos(a), s = sin(a);
    return v * c + cross(k, v) * s + k * dot(k, v) * (1.0 - c);
}
vec2 turn2(vec2 v, float a) { float c = cos(a), s = sin(a); return vec2(c * v.x - s * v.y, s * v.x + c * v.y); }
void main() {
    vec3 p = in_pos, n = in_nrm, c0 = in_ctr;
    v_objt = in_pos;
    if (fly != 0) {                            // work in the travel frame: the way it flies is the upright axis
        p = fly_b * p;
        n = fly_b * n;
        c0 = fly_b * c0;
        v_objt = p;
    }
    if (u_shrink > 0.0 || u_explode > 0.0) {
        vec3 c = c0;
        vec3 h = hash33(c * 7.31 + 0.5);
        vec3 r = (p - c) * (1.0 - 0.85 * u_shrink);
        float lc = length(c);
        vec3 dir = lc > 1.0e-4 ? c / lc : vec3(0.0, 1.0, 0.0);
        if (u_explode > 0.0) {                 // each face flies out along its own direction, tumbling as it goes
            vec3 k = normalize(h * 2.0 - 1.0 + vec3(1.0e-3, 0.0, 0.0));
            float a = u_explode * (h.z * 2.0 - 1.0) * 4.0;
            r = turn_about(r, k, a);
            n = turn_about(n, k, a);
        }
        p = c + r + dir * (u_explode * (0.35 + 0.9 * h.x) * 1.2);
    }
    if (fly != 0) {                            // this repeat's place along the way; one behind the camera comes first
        p.y += (float(gl_InstanceID / max(copies, 1) + fly_k0) - fly_off) * fly_len;
    }
    if (u_ripple > 0.0) {                      // a bulge travelling up the model, one wave every two beats
        float w = fly != 0 ? TAU * (p.y / fly_len - 0.5 * mbeat) : TAU * (1.25 * p.y - 0.5 * mbeat);
        p.xz *= 1.0 + 0.28 * u_ripple * sin(w);
        if (fly == 0) p.y += 0.05 * u_ripple * cos(w);
    }
    if (u_twist != 0.0) {                      // by the distance along the way from the camera, so the flight loops
        float a = u_twist * PI * (fly != 0 ? p.y / (4.0 * fly_len) : p.y);
        p.xz = turn2(p.xz, a);
        n.xz = turn2(n.xz, a);
    }
    int ci = gl_InstanceID % max(copies, 1);
    float fit = 1.0;
    if (copies > 1) {                          // round the upright axis, or in a fly-through round the way it flies
        float a = TAU * float(ci) / float(copies);
        p.x += u_spread;
        p.xz = turn2(p.xz, a);
        n.xz = turn2(n.xz, a);
        fit = fly != 0 ? 1.0 : 1.0 / (1.0 + u_spread);   // the ring still fits the frame
    }
    v_w = 1.0;
    v_t = 0.0;
    if (shell0 >= 0) {
        int k = shell0 + gl_InstanceID / max(copies, 1);
        if (k == 0) {
            v_w = u_xray;
        } else {                               // shell k is (k - 1 + the part of the beat gone) / SHELLS of its way out
            v_t = (float(k - 1) + fract(mbeat)) / float(MODEL_SHELLS);
            v_w = u_echo * smoothstep(0.0, 0.15, v_t) * pow(1.0 - v_t, 1.5);
            fit *= 1.0 + 0.9 * v_t;
        }
    }
    vec4 q = mv * vec4(p * fit, 1.0);
    v_nrm = mat3(mv) * n;                      // mv is a rotation times a uniform scale: no inverse transpose needed
    v_wn = in_nrm;
    v_obj = in_pos;
    v_uv = in_uv;
    v_col = in_col;
    v_glow = in_glow;
    v_tx = in_tx;
    v_dist = -q.z;
    gl_Position = proj * q;
}
""".replace("MODEL_SHELLS", str(MODEL_SHELLS))

MODEL_FRAGMENT = """
#version 330
//SKIN_SAMPLE
in vec3 v_nrm;
in vec3 v_col;
in vec3 v_wn;
in vec3 v_obj;
in vec3 v_objt;                               // v_obj in the travel frame (a fly-through), else the same
in vec3 v_glow;                               // emissive colour of the material (own colours on: drawn unlit)
in vec2 v_uv;
in float v_tx;
in float v_dist;
layout(location = 0) out vec4 surf;
layout(location = 1) out vec4 geo;
uniform float u_hue, u_saturation, u_rainbow, u_own_colors, phase;
uniform sampler2DArray skin_tex;              // the skin clip (stage.render.models.SKIN_UNIT)
uniform sampler2D tex_pic;                    // the model's own base colour picture (stage.render.models.TEX_UNIT)
uniform int has_tex;                          // 1 when the model has one (it replaces the flat colour where v_tx is 1)
uniform float skin_amt;                       // the `skin` control, 0 when there is no skin to show
uniform float skin_frame, skin_shift, u_skin_scale;
uniform float u_skin_floor;                   // the `skin_floor` control: never darker than this share of its own colour
uniform float u_skin_gain;                    // the `skin_gain` control: the skin's brightness (1 as it is)
uniform int skin_fmt, skin_map, skin_alpha;   // skin_alpha 0: opaque, 1: straight alpha, 2: premultiplied
uniform int fly;                              // 1: a fly-through: the sphere and cylinder wrap about the way it flies
uniform float fly_y0, fly_ylen;               // where a repeat starts along it, and its length
const float PI = 3.14159265358979;
const float TAU = 6.28318530717959;
vec3 hsv2rgb(vec3 c) {
    vec3 p = abs(fract(c.xxx + vec3(1.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0);
    return c.z * mix(vec3(1.0), clamp(p - 1.0, 0.0, 1.0), c.y);
}
// The clip repeated with every other copy mirrored, so its edges always meet themselves (a video is not a tile).
vec4 skin_at(vec2 u) {
    return stage_sample(skin_tex, 1.0 - abs(1.0 - 2.0 * fract(u * 0.5)), skin_frame, skin_fmt);
}
vec4 skin_colour(vec3 p, vec3 wn) {
    float k = u_skin_scale;
    if (skin_map == 3) return stage_sample(skin_tex, fract(v_uv * k + vec2(skin_shift, 0.0)), skin_frame, skin_fmt);
    if (skin_map == 1 || skin_map == 2) {      // round the upright axis: an even number of copies, so the ends meet
        vec3 a = fly != 0 ? v_objt : p;        // a fly-through: round the way it flies
        float u = (atan(a.z, a.x) / TAU + 0.5) * max(1.0, floor(k + 0.5)) * 2.0 + skin_shift;
        if (fly != 0 && skin_map == 2) {       // along the way: back and forth over one repeat, so the repeats join
            return skin_at(vec2(u, (a.y - fly_y0) / max(fly_ylen, 1.0e-6) * 2.0 * max(1.0, floor(k + 0.5))));
        }
        float v = skin_map == 1 ? acos(clamp(a.y / max(length(a), 1.0e-6), -1.0, 1.0)) / PI : 0.5 - 0.5 * a.y;
        return skin_at(vec2(u, (v - 0.5) * k + 0.5));
    }
    vec3 w = pow(abs(wn), vec3(4.0));          // the box: each face takes the projection it faces most, blended
    vec3 q = p * (0.5 * k);
    vec2 o = vec2(0.5 + skin_shift, 0.5);
    vec4 c = vec4(0.0);
    float ws = 0.0;
    if (w.x > 0.01) { c += w.x * skin_at(o + vec2(-sign(wn.x) * q.z, -q.y)); ws += w.x; }
    if (w.y > 0.01) { c += w.y * skin_at(o + vec2(q.x, sign(wn.y) * q.z)); ws += w.y; }
    if (w.z > 0.01 || ws == 0.0) { float z = max(w.z, 1.0e-4); c += z * skin_at(o + vec2(sign(wn.z) * q.x, -q.y)); ws += z; }
    return c / ws;
}
// A 3D scene member phasing out (`scene_phase`, stage.render.models._draw_scene): parts of its surface are cut away by a
// smooth noise fixed to the model, more as m_fade grows (1: gone). Cut, not see-through, so the depth buffer still
// decides what is in front and nothing depends on drawing order. 0 (every plain model) costs one comparison.
uniform float m_fade;
float dis_h(vec3 p) { p = fract(p * vec3(0.1031, 0.1030, 0.0973)); p += dot(p, p.yxz + 33.33); return fract((p.x + p.y) * p.z); }
float dis_noise(vec3 x) {
    vec3 i = floor(x), f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(dis_h(i), dis_h(i + vec3(1, 0, 0)), f.x), mix(dis_h(i + vec3(0, 1, 0)), dis_h(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(dis_h(i + vec3(0, 0, 1)), dis_h(i + vec3(1, 0, 1)), f.x), mix(dis_h(i + vec3(0, 1, 1)), dis_h(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
bool dissolved(vec3 p) {
    if (m_fade <= 0.0) return false;
    if (m_fade >= 0.999) return true;
    float v = 0.6 * dis_noise(p * 7.0) + 0.4 * dis_noise(p * 19.0 + 3.1);
    return smoothstep(0.25, 0.75, v) < m_fade;
}
void main() {
    if (dissolved(v_objt)) discard;
    vec3 n = normalize(v_nrm);
    if (!gl_FrontFacing) n = -n;               // an open shell's inside is lit like its outside
    vec3 wn = normalize(v_wn);
    float h = u_hue + u_rainbow * (atan(wn.z, wn.x) / TAU + 0.5 * wn.y);
    vec3 c = hsv2rgb(vec3(fract(h), u_saturation, 1.0));
    vec3 own = v_col;
    vec3 pictured = texture(tex_pic, v_uv).rgb;       // sampled for every fragment: mipmap levels need even flow
    if (has_tex != 0 && v_tx > 0.5) own = pictured;     // glTF and GL both start the picture at the top
    c = mix(c, own, u_own_colors);
    if (skin_amt > 0.0) {
        vec4 sk = skin_colour(v_obj, wn);
        sk.rgb *= u_skin_gain;
        vec3 under = c * u_skin_floor;
        if (skin_alpha == 2) c = c * (1.0 - skin_amt * sk.a) + sk.rgb * skin_amt;
        else c = mix(c, sk.rgb, skin_amt * (skin_alpha == 1 ? sk.a : 1.0));
        c = max(c, under);
    }
    vec3 l = normalize(vec3(-0.45, 0.6, 0.65));
    float lit = 0.22 + 0.78 * max(dot(n, l), 0.0) + 0.25 * pow(max(dot(reflect(-l, n), vec3(0.0, 0.0, 1.0)), 0.0), 24.0);
    float em = (u_own_colors > 0.5 && max(v_glow.r, max(v_glow.g, v_glow.b)) > 0.0) ? 1.0 : 0.0;
    surf = vec4(mix(c * lit, v_glow, em), em);   // alpha: how emissive this pixel is (0 plain); the look pass blooms it
    geo = vec4(n, v_dist);
}
"""

MODEL_AURA_FRAGMENT = """
#version 330
in vec3 v_objt;
in vec3 v_nrm;
in vec3 v_wn;
in float v_w;
in float v_t;
out vec4 frag;
uniform float u_hue, u_saturation, u_rainbow;
const float TAU = 6.28318530717959;
vec3 hsv2rgb(vec3 c) {
    vec3 p = abs(fract(c.xxx + vec3(1.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0);
    return c.z * mix(vec3(1.0), clamp(p - 1.0, 0.0, 1.0), c.y);
}
// A 3D scene member phasing out (`scene_phase`, stage.render.models._draw_scene): parts of its surface are cut away by a
// smooth noise fixed to the model, more as m_fade grows (1: gone). Cut, not see-through, so the depth buffer still
// decides what is in front and nothing depends on drawing order. 0 (every plain model) costs one comparison.
uniform float m_fade;
float dis_h(vec3 p) { p = fract(p * vec3(0.1031, 0.1030, 0.0973)); p += dot(p, p.yxz + 33.33); return fract((p.x + p.y) * p.z); }
float dis_noise(vec3 x) {
    vec3 i = floor(x), f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(dis_h(i), dis_h(i + vec3(1, 0, 0)), f.x), mix(dis_h(i + vec3(0, 1, 0)), dis_h(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(dis_h(i + vec3(0, 0, 1)), dis_h(i + vec3(1, 0, 1)), f.x), mix(dis_h(i + vec3(0, 1, 1)), dis_h(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
bool dissolved(vec3 p) {
    if (m_fade <= 0.0) return false;
    if (m_fade >= 0.999) return true;
    float v = 0.6 * dis_noise(p * 7.0) + 0.4 * dis_noise(p * 19.0 + 3.1);
    return smoothstep(0.25, 0.75, v) < m_fade;
}
void main() {
    if (dissolved(v_objt)) discard;
    vec3 n = normalize(v_nrm);
    vec3 wn = normalize(v_wn);
    float f = 1.0 - abs(n.z);                  // brightest where the surface turns away, like glass
    float w = v_w * (0.07 + 0.93 * f * f) * (v_t > 0.0 ? 0.6 : 0.8);
    float h = u_hue + u_rainbow * (atan(wn.z, wn.x) / TAU + 0.5 * wn.y) + 0.2 * v_t;
    frag = vec4(hsv2rgb(vec3(fract(h), u_saturation, 1.0)) * w, w);
}
"""

MODEL_LOOK = """
uniform sampler2D clip;                       // unit 2: the lit surface
uniform sampler2D aux3;                       // unit 3: normal and distance
uniform sampler2D aux4;                       // unit 4: the see-through shells (when has_aura)
uniform float u_fill, u_edges, u_width, u_rim, u_hue, u_saturation;
uniform float u_size, u_iridescence, u_scan, mbeat, has_aura;
uniform vec2 mres;                            // the size of the model's pictures in pixels
uniform float fly_far;                        // a fly-through: where the fog has taken everything (0: not flying)
uniform vec2 fly_tan;                         // and the tangent of half the view's angle across and up
uniform vec3 fly_ydir;                        // the way it flies, in camera space
uniform float m_dist = MODEL_DIST;            // how far away the model's middle is: its usual place, or (a calibrated
                                              // pose, models.pose_view) as far as the projector really stands
// Fog in a fly-through, by the distance along the way (ahead or behind) of the surface seen at t, at view depth z:
// fully visible near, gone at the far distance, smooth between. 1 when not flying.
float fog_vis(vec2 t, float z) {
    if (fly_far <= 0.0) return 1.0;
    float along = abs(z * dot(fly_ydir, vec3((2.0 * t - 1.0) * fly_tan, -1.0)));
    float s = 1.0 - smoothstep(0.08 * fly_far, fly_far, along);
    return s * s;
}
// Light that has been added up (shells, bloom) brought back under 1 without changing its colour: about the same
// while it is dim, then levelling off, so a pile of it never burns out to white.
vec4 soft_light(vec4 c) {
    float m = max(c.r, max(c.g, c.b));
    float k = m > 1.0e-5 ? (1.0 - exp(-m)) / m : 1.0;
    return vec4(c.rgb * k, 1.0 - exp(-max(c.a, 0.0)));
}
float edge_at(vec2 t, vec4 g0) {
    float e = 0.0;
    vec2 px = u_width / mres;
    vec3 n0 = normalize(g0.xyz + vec3(0.0, 0.0, 1.0e-6));
    vec3 r0 = vec3((2.0 * t - 1.0) * fly_tan, -1.0);              // the view ray through this pixel (a fly-through)
    float d0 = dot(n0, r0);
    for (int i = 0; i < 8; i++) {
        float a = float(i) * (TAU / 8.0);
        vec2 tt = t + vec2(cos(a), sin(a)) * px;
        vec4 g = texture(aux3, tt);
        bool h0 = g0.w > 0.0, h1 = g.w > 0.0;
        if (h0 != h1) {                                           // the silhouette
            if (fly_far <= 0.0) { e = 1.0; break; }
            e = max(e, h0 ? fog_vis(t, g0.w) : fog_vis(tt, g.w));
            continue;
        }
        if (!h0) continue;
        float crease = smoothstep(0.12, 0.3, 1.0 - dot(normalize(g0.xyz), normalize(g.xyz)));
        // a step in distance, as a share of the distance; counted as from the usual place, so a model seen from a
        // projector ten radii away keeps the inner edges it has on the screen
        float step_ = smoothstep(0.04, 0.1, abs(g.w - g0.w) / max(min(g.w, g0.w), 1.0e-3) * (m_dist / MODEL_DIST));
        if (fly_far > 0.0) {      // distances span a huge range and walls run away at a slant: where would this
            step_ = 0.0;          // pixel's own plane put the neighbour? Only a step off that is an edge.
            float dn = dot(n0, vec3((2.0 * tt - 1.0) * fly_tan, -1.0));
            if (d0 * dn > 0.0 && abs(d0) > 0.06 && abs(dn) > 0.06) {
                float pred = g0.w * d0 / dn;
                step_ = smoothstep(0.04, 0.12, abs(g.w - pred) / max(pred, 1.0e-3));
            }
        }
        e = max(e, max(crease, step_) * fog_vis(t, g0.w));
    }
    return e;
}
// The model's pixel at t in its pictures: premultiplied colour and alpha. `neon` is the part of it that blooms.
vec4 model_px(vec2 t, out vec3 neon) {
    vec4 s = texture(clip, t);
    vec4 g = texture(aux3, t);
    float inside = g.w > 0.0 ? 1.0 : 0.0;
    vec3 tint = hsv2rgb(vec3(u_hue, u_saturation, 1.0));
    float e = u_edges > 0.0 ? edge_at(t, g) * u_edges : 0.0;
    vec3 nv = normalize(g.xyz + vec3(0.0, 0.0, 1.0e-6));
    float vis = inside > 0.0 ? fog_vis(t, g.w) : 1.0;
    // Inside a street or a tunnel nearly every wall is grazing: no rim there (it would wash everything in the hue).
    float rim = fly_far > 0.0 ? 0.0 : inside * u_rim * pow(1.0 - clamp(abs(nv.z), 0.0, 1.0), 2.5) * vis;
    if (u_iridescence > 0.0 && inside > 0.0) {                    // thin-film colours: by the angle the surface is seen at
        float x = u_hue + 1.6 * (1.0 - abs(nv.z)) + 0.45 * nv.x + 0.3 * nv.y + 0.5 * (fly_far > 0.0 ? 3.0 * g.w / fly_far : g.w - m_dist);
        vec3 film = 0.5 + 0.5 * cos(TAU * (x + vec3(0.0, 0.33, 0.67)));
        s.rgb = mix(s.rgb, film * (0.2 + 0.95 * max(s.r, max(s.g, s.b))), u_iridescence);
    }
    float em = inside * s.a;                                      // emissive: unlit at full brightness, whatever `fill` says
    vec3 col = s.rgb * mix(u_fill, 1.0, em) * inside * vis;
    vec3 edge_col = mix(tint, vec3(1.0), 0.35) * 1.2;
    neon = edge_col * e + tint * rim + col * 0.12 + s.rgb * em * vis;
    col = col * (1.0 - e) + edge_col * e + tint * rim;
    float a = clamp(max(inside * mix(u_fill, 1.0, em) * vis, max(e, rim)), 0.0, 1.0);
    if (u_scan > 0.0 && inside > 0.0) {                           // bands of equal distance, coming towards the viewer
        float x = (fly_far > 0.0 ? g.w / (0.1 * fly_far) : (g.w - m_dist) / (2.0 * max(u_size, 0.05)) * 5.0) + 0.5 * mbeat;
        float b = u_scan * pow(0.5 + 0.5 * cos(TAU * x), 8.0) * vis;
        vec3 light = mix(tint, vec3(1.0), 0.5) * b;
        col += light;
        neon += light;
        a = max(a, b);
    }
    if (has_aura > 0.5) {                                         // many shells over each other: toward full, never past
        vec4 au = soft_light(texture(aux4, t));
        col += au.rgb;
        neon += au.rgb * 0.5;
        a = max(a, au.a);
    }
    return vec4(col, clamp(a, 0.0, 1.0));
}
""".replace("MODEL_DIST", repr(round(MODEL_DIST, 9)))

MODEL_NEON = """
void main() {
    vec3 neon;
    model_px(uv, neon);
    if (any(isnan(neon)) || any(isinf(neon))) neon = vec3(0.0);   // one bad pixel must not spread through the blur
    frag = vec4(clamp(neon, 0.0, 4.0), 1.0);
}
"""

MODEL_DOWN = """
uniform sampler2D src;
uniform vec2 px;                              // one texel of src
void main() {
    vec3 c = texture(src, uv).rgb * 4.0;
    c += texture(src, uv + px).rgb + texture(src, uv - px).rgb;
    c += texture(src, uv + vec2(px.x, -px.y)).rgb + texture(src, uv + vec2(-px.x, px.y)).rgb;
    frag = vec4(c / 8.0, 1.0);
}
"""

MODEL_UP = """
uniform sampler2D src;
uniform vec2 px;                              // one texel of src
uniform float gain;
void main() {
    vec3 c = texture(src, uv + vec2(px.x, 0.0)).rgb + texture(src, uv - vec2(px.x, 0.0)).rgb;
    c += texture(src, uv + vec2(0.0, px.y)).rgb + texture(src, uv - vec2(0.0, px.y)).rgb;
    vec2 h = px * 0.5;
    c += 2.0 * (texture(src, uv + h).rgb + texture(src, uv - h).rgb);
    c += 2.0 * (texture(src, uv + vec2(h.x, -h.y)).rgb + texture(src, uv + vec2(-h.x, h.y)).rgb);
    frag = vec4(c / 12.0 * gain, 1.0);
}
"""

MODEL_MAIN = MODEL_LOOK + """
uniform sampler2D bloom_tex;                  // stage.render.models.BLOOM_UNIT: the blurred light (when has_bloom)
uniform float u_glow, has_bloom;
vec3 generate(vec2 q) { return vec3(0.0); }
void main() {
    vec2 p = to_p(uv);
    p = zc + (p - zc) / zf;
    vec2 q = rot(-turn * TAU) * vec2((p.x - tr.x) * aspect, p.y - tr.y) / scale;
    vec2 t = vec2(q.x / aspect, q.y) * 0.5 + 0.5;
    if (t.x < 0.0 || t.y < 0.0 || t.x > 1.0 || t.y > 1.0) { frag = vec4(0.0); return; }
    vec3 neon;
    vec4 m = model_px(t, neon);
    vec3 col = m.rgb;
    float a = m.a;
    if (has_bloom > 0.5) {
        vec3 b = soft_light(vec4(texture(bloom_tex, t).rgb * u_glow, 0.0)).rgb * 0.85;
        col += b;
        a = clamp(max(a, max(b.r, max(b.g, b.b))), 0.0, 1.0);
    }
    col = clamp(col, 0.0, 16.0);
    if (any(isnan(col)) || any(isinf(col))) { col = vec3(0.0); a = 0.0; }
    if (lin_mode > 0.5) col = dec_x(col);
    frag = vec4(col, a) * bright;                             // premultiplied (col already carries its coverage)
}
"""


def model_fragment(sample_glsl):
    """MODEL_FRAGMENT with the clip cache's stage_sample in it (for the skin)."""
    return MODEL_FRAGMENT.replace("//SKIN_SAMPLE", sample_glsl, 1)


# 3D scenes' crossing glow (stage.render.models._scene_seam): each member's distance at half size (MODEL_VERTEX with this
# fragment, so explode, twist and the rest move the seam with the surface), then a full-frame pass that lights the pixels
# where two members' nearest surfaces are at nearly the same distance: the line where they cut through each other. It is
# added into the shells picture, which MODEL_LOOK levels off and adds (and the bloom takes).
MODEL_SEAM_DEPTH_FRAGMENT = """
#version 330
in float v_dist;
in vec3 v_objt;
out vec4 frag;
// A 3D scene member phasing out (`scene_phase`, stage.render.models._draw_scene): parts of its surface are cut away by a
// smooth noise fixed to the model, more as m_fade grows (1: gone). Cut, not see-through, so the depth buffer still
// decides what is in front and nothing depends on drawing order. 0 (every plain model) costs one comparison.
uniform float m_fade;
float dis_h(vec3 p) { p = fract(p * vec3(0.1031, 0.1030, 0.0973)); p += dot(p, p.yxz + 33.33); return fract((p.x + p.y) * p.z); }
float dis_noise(vec3 x) {
    vec3 i = floor(x), f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(dis_h(i), dis_h(i + vec3(1, 0, 0)), f.x), mix(dis_h(i + vec3(0, 1, 0)), dis_h(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(dis_h(i + vec3(0, 0, 1)), dis_h(i + vec3(1, 0, 1)), f.x), mix(dis_h(i + vec3(0, 1, 1)), dis_h(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
bool dissolved(vec3 p) {
    if (m_fade <= 0.0) return false;
    if (m_fade >= 0.999) return true;
    float v = 0.6 * dis_noise(p * 7.0) + 0.4 * dis_noise(p * 19.0 + 3.1);
    return smoothstep(0.25, 0.75, v) < m_fade;
}
void main() {
    if (dissolved(v_objt)) discard;                // a dissolved part does not cross anything
    frag = vec4(v_dist, 0.0, 0.0, 1.0);
}
"""

MODEL_SEAM_FRAGMENT = """
uniform sampler2D seam0, seam1, seam2, seam3;   // each member's nearest distance (1e9: none), half size
uniform int n_seam;
uniform float u_scene_glow, u_hue, u_saturation;
uniform vec2 mres;
void main() {
    vec2 t = gl_FragCoord.xy / mres;
    float d[4];
    d[0] = texture(seam0, t).r; d[1] = texture(seam1, t).r; d[2] = texture(seam2, t).r; d[3] = texture(seam3, t).r;
    float eps = 0.006 + 0.014 * u_scene_glow;           // view units (a member is about 0.4 across)
    float g = 0.0;
    for (int i = 0; i < 4; i++) {
        if (i >= n_seam || d[i] > 1.0e8) continue;
        for (int j = i + 1; j < 4; j++) {
            if (j >= n_seam || d[j] > 1.0e8) continue;
            g += exp(-abs(d[i] - d[j]) / eps);
        }
    }
    g = min(g, 2.0) * u_scene_glow;
    vec3 p = abs(fract(vec3(u_hue) + vec3(1.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0);
    vec3 tint = mix(vec3(1.0), clamp(p - 1.0, 0.0, 1.0), 0.6 * clamp(u_saturation, 0.0, 1.0));
    frag = vec4(tint * g, g);
}
"""


def model_passes():
    """{name: fragment source} for the full-frame passes stage.render.models runs itself (with VERTEX)."""
    return {"neon": fragment(MODEL_LOOK + MODEL_NEON), "down": fragment(MODEL_DOWN), "up": fragment(MODEL_UP),
            "seam": fragment(MODEL_SEAM_FRAGMENT)}


def fragment(body, sample_glsl=""):
    """A complete fragment shader: version line, shared helpers, optional clip sampling code, then the body."""
    return "#version 330\n" + COMMON + sample_glsl + "\n" + body


def all_fragments(sample_glsl):
    """{program name: fragment source} for every pass the compositor can run."""
    out = {"draw": fragment(DRAW, sample_glsl), "blend_add": fragment(BLEND_ADD), "blend_iris": fragment(BLEND_IRIS),
           "blur_1d": fragment(BLUR_1D),
           "blend_morph": fragment(BLEND_MORPH), "blend_soup": fragment(BLEND_SOUP), "glow_blur": fragment(SELECTION + GLOW_BLUR),
           "glow_down": fragment(SELECTION + GLOW_DOWN),
           "key": fragment(SELECTION + KEY), "lumakey": fragment(LUMAKEY), "fxlayer": fragment(SELECTION + FXLAYER),
           "final": fragment(OUTPUT + FINAL), "measure_a": fragment(MEASURE_A),
           "flash_px": fragment(OUTPUT + FLASH_PX).replace("out vec4 frag;", FLASH_PX_OUT, 1),
           "measure_b": fragment(MEASURE_B), "limit": fragment(OUTPUT + LIMIT)}
    for name, body in COMPOSITE.items():
        out["comp_" + name] = fragment(COMPOSITE_MAIN % body)
    for name, body in EFFECTS.items():
        main = EFFECT_MAIN_GLOW if name == "glow" else EFFECT_MAIN
        out["fx_" + name] = fragment(SELECTION + EFFECT_HEAD + body + main)
    for name, body in GENERATORS.items():
        out["gen_" + name] = fragment(GEN_HEAD + body + GEN_MAIN)
    out["gen_model"] = fragment(GEN_HEAD + MODEL_MAIN)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# 3D morphs (stage/render/morphs.py; DESIGN.md "3D morphs"): one model re-forming into another. Each model is a volume
# of signed distances (stage/sdf.py); `field` blends two of them in one of four ways and the two passes below march a
# ray through it: MORPH_COARSE at a third of the size finds how far the surface is (stopping as soon as it is within
# the pixel's cone), MORPH_FRAGMENT at full size goes on from there for a few steps and writes what MODEL_FRAGMENT
# writes (the lit surface; the view normal and distance), so the look pass, the bloom and the compositor work as for
# triangles. A third picture takes the glowing guide lines (it is read as the see-through shells are).
MORPH_COARSE_STEPS = 56
MORPH_FINE_STEPS = 24
MORPH_FIELD = """
uniform sampler3D fa;                         // the distances of the form it leaves
uniform sampler3D fb;                         // and of the form it becomes
uniform mat4 mv;                              // the model's space to the view's (a turn, one scale, a move)
uniform mat4 inv_mv;
uniform vec2 m_tan;                           // the tangent of half the view's angle, across and up
uniform float m_ext, m_edge;                  // the volumes reach m_ext each way; m_edge is their last voxel's middle
uniform float m_t;                            // how far the change is: 0 the old form, 1 the new (it may run a little past)
uniform float m_bump;                         // 0 on a form, 1 halfway
uniform float m_flow, m_wave, m_shiver;       // how liquid; the slow waves (the bass is in it); the tremble (the highs)
uniform float m_time, m_wph;                  // beats; the waves' own slow phase
uniform float m_spread, m_grow, m_rad;        // copies: how far off the axis, the scale that keeps them in frame; all of it fits m_rad
uniform int m_mode, m_copies;
uniform float m_fluid, m_chrome;              // mercury: how fluid; a mirror finish (any field mode)
uniform vec3 m_cam;                           // towards the camera, in the model's space
uniform mat4 m_bi;                            // anchors: this space (the old form's) to the new form's own (stage.anchors)
uniform float m_bs;                           // and how much bigger the new form is here than in its own space
const float M_TAU = 6.28318530717959;
const float M_PI = 3.14159265358979;

float vol(sampler3D f, vec3 p) {
    vec3 q = clamp(p, vec3(-m_edge), vec3(m_edge));
    return texture(f, q / (2.0 * m_ext) + 0.5).r + length(p - q);
}
vec3 tob(vec3 p) { return (m_bi * vec4(p, 1.0)).xyz; }
float volb(vec3 p) { return vol(fb, tob(p)) * m_bs; }
float smin(float a, float b, float k) {
    float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}
// Symmetry: `copies` of it round the upright axis, each the mirror of its neighbour, so they always meet and all of
// them change together (one march, whatever the count).
vec3 fold(vec3 p) {
    if (m_copies > 1) {
        float seg = M_TAU / float(m_copies);
        float a = abs(mod(atan(p.z, p.x) + 0.5 * seg, seg) - 0.5 * seg);
        p.xz = length(p.xz) * vec2(cos(a), sin(a));
        p.x -= 0.6 * m_spread;
    }
    return p;
}
// The distance to the changing form at p0 (the model's space). tl: how much of the new form this place is (for the
// colour); g: how far apart the two forms are here (the guide lines follow it); pa, pb: where it was read in each.
float field(vec3 p0, out float tl, out float g, out vec3 pa, out vec3 pb) {
    vec3 p = fold(p0 * m_grow);
    float amp = 0.10 * m_wave + 0.09 * m_flow * m_bump;
    if (amp > 0.0) {                          // slow large waves, and the sway of something liquid
        p += amp * vec3(sin(1.9 * p.y + m_wph + 1.2 * sin(1.3 * p.z + 0.7 * m_wph)),
                        sin(1.7 * p.z + 1.3 * m_wph + 1.2 * sin(1.5 * p.x - 0.5 * m_wph)),
                        sin(2.1 * p.x - 0.8 * m_wph + 1.2 * sin(1.1 * p.y + 0.9 * m_wph)));
    }
    pa = p;
    pb = p;
    float n1 = sin(2.3 * p.x + 1.1 * m_wph + 1.5 * sin(1.7 * p.y)) * cos(2.0 * p.z - 0.7 * m_wph + 1.5 * sin(1.3 * p.x));
    float k = 0.02 + 0.10 * m_flow * m_bump;
    float a, b, d;
    if (m_mode == 1) {                        // melt: a front comes down it; under the front it sags and drips, above it has set
        float yf = mix(1.35, -1.35, m_t);
        float band = exp(-pow((p.y - yf) / 0.32, 2.0)) * m_bump;
        pa.y += 0.22 * m_flow * band * (0.6 + 0.4 * sin(7.0 * p.x + 2.0 * sin(6.0 * p.z)));
        pb = pa;
        tl = smoothstep(yf - 0.3, yf + 0.3, p.y + 0.12 * n1 * m_flow * m_bump);
        a = vol(fa, pa);
        b = volb(pb);
        d = mix(a, b, tl) - 0.07 * m_flow * band;
        g = a - b;
    } else if (m_mode == 2) {                 // unfold: the change opens round the upright axis like a fan
        float s = abs(atan(p.z, p.x)) / M_PI;
        float w = 0.22;
        float front = m_t * (1.0 + 2.0 * w) - w;
        float band = exp(-pow((s - front) / 0.2, 2.0)) * m_bump;
        pa.xz *= 1.0 - 0.28 * m_flow * band;
        pb = pa;
        tl = 1.0 - smoothstep(front - w, front + w, s + 0.08 * n1 * m_flow * m_bump);
        a = vol(fa, pa);
        b = volb(pb);
        d = mix(a, b, tl);
        g = a - b;
    } else if (m_mode == 3) {                 // evert: the middle opens towards the viewer and the next form grows inside
        float te = clamp(m_t, 0.0, 1.2);
        vec3 c = 0.35 * m_cam;
        a = vol(fa, p);
        float ac = -smin(-a, length(p - c) - 1.95 * te, k);
        float s = mix(0.12, 1.0, smoothstep(0.0, 1.0, te));
        pb = p / s;
        b = volb(pb) * s + (1.0 - smoothstep(0.0, 0.15, te)) * 0.6;
        d = smin(ac, b, k);
        tl = smoothstep(-0.03, 0.03, ac - b);
        g = ac - b;
    } else if (m_mode == 4) {
        // mercury: one liquid with a skin. The old form draws in (thin parts first, as metal pulled off them runs to
        // the bulk), the new one swells out of the same pool; the join between them is wide, so necks stretch and
        // pinch; a few drops split off the old, fly an arc and are taken up by the new. m_t runs a little past the
        // new form and settles (stage.morph.ease), which is the momentum.
        float te = clamp(m_t, -0.12, 1.12);
        float fl = m_fluid;
        // (the new form is nearly whole before the old lets go: liquid keeps its amount, it does not thin to nothing)
        float sa_ = smoothstep(0.35, 1.0, te + 0.18 * fl * n1 * m_bump);
        float sb_ = smoothstep(0.0, 0.65, te - 0.18 * fl * n1 * m_bump);
        a = vol(fa, p);
        b = volb(p);
        float ib = 1.0 - sb_;
        float a2 = a + 0.2 * sa_ + 1.5 * sa_ * sa_ * sa_ * sa_, b2 = b + 0.2 * ib + 1.5 * ib * ib * ib * ib;
        float kk = 0.03 + (0.10 + 0.30 * fl) * m_bump;
        d = smin(a2, b2, kk);
        for (int i = 0; i < 5; i++) {
            float fi = float(i);
            vec3 da = normalize(vec3(sin(2.4 * fi + 0.3), cos(1.7 * fi + 1.0), sin(1.3 * fi + 2.0)));
            vec3 db = normalize(vec3(sin(1.9 * fi + 2.1), cos(2.6 * fi + 0.4), cos(1.1 * fi + 0.7)));
            float s = smoothstep(0.12 + 0.05 * fi, 0.62 + 0.07 * fi, te);
            vec3 c = mix(da * 0.55, db * 0.45, s) + (0.35 + 0.5 * fl) * sin(M_PI * s) * normalize(da + db + vec3(0.0, 0.6, 0.0));
            c += 0.05 * fl * vec3(sin(m_wph + fi), cos(1.3 * m_wph + 2.0 * fi), sin(0.7 * m_wph - fi));
            float r = (0.05 + 0.10 * fl) * sin(M_PI * s) * (0.7 + 0.3 * sin(3.0 * fi + 1.0));
            if (r > 0.004) d = smin(d, length(p - c) - r, kk * 0.8);
        }
        d -= 0.02 * fl * m_bump * n1;                             // the skin swells and sinks slowly
        tl = smoothstep(-0.06, 0.06, a2 - b2);
        g = a - b;
    } else {                                  // reform: every contour bends across, some places sooner than others
        tl = clamp(m_t + 0.38 * m_flow * m_bump * n1, -0.15, 1.15);
        a = vol(fa, p);
        b = volb(p);
        d = mix(a, b, tl) - 0.03 * m_flow * m_bump;
        g = a - b;
    }
    if (m_shiver > 0.0) {                     // a fine tremble of the surface
        d += m_shiver * 0.010 * sin(38.0 * p.x + 9.0 * m_time) * sin(41.0 * p.y - 7.0 * m_time) * sin(35.0 * p.z + 8.0 * m_time);
    }
    pb = tob(pb);                             // (the new form's colour and skin are read in its own space)
    return d / m_grow;
}
float field(vec3 p) {
    float tl, g;
    vec3 pa, pb;
    return field(p, tl, g, pa, pb);
}
// The ray through the picture at t (0..1), in the model's space, and where it is inside the ball that holds the form.
bool ray(vec2 t, out vec3 ro, out vec3 rd, out float t0, out float t1) {
    ro = (inv_mv * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
    rd = normalize(mat3(inv_mv) * vec3((2.0 * t - 1.0) * m_tan, -1.0));
    float b = dot(ro, rd);
    float h = b * b - dot(ro, ro) + m_rad * m_rad;
    if (h <= 0.0) return false;
    h = sqrt(h);
    t0 = max(-b - h, 0.0);
    t1 = -b + h;
    return t1 > t0;
}
"""

MORPH_COARSE = "#version 330\n" + MORPH_FIELD + """
in vec2 uv;
out vec4 frag;
uniform float m_pix;                          // the width of one of this pass's pixels, per unit of distance
void main() {
    vec3 ro, rd;
    float t0, t1;
    if (!ray(uv, ro, rd, t0, t1)) { frag = vec4(-1.0); return; }
    float t = t0;
    for (int i = 0; i < COARSE_STEPS; i++) {
        float d = field(ro + rd * t);
        if (d < max(0.002, m_pix * t)) { frag = vec4(t); return; }
        t += d * 0.8;
        if (t > t1) { frag = vec4(-1.0); return; }
    }
    frag = vec4(t);                           // out of steps beside something: the full pass looks closer
}
""".replace("COARSE_STEPS", str(MORPH_COARSE_STEPS))

MORPH_FRAGMENT = "#version 330\n//SKIN_SAMPLE\n" + MORPH_FIELD + """
in vec2 uv;
layout(location = 0) out vec4 surf;
layout(location = 1) out vec4 geo;
layout(location = 2) out vec4 aura;
uniform sampler2D m_coarse;                   // how far the surface is, from MORPH_COARSE (-1: nothing there)
uniform sampler3D ca;                         // the colours of the two forms
uniform sampler3D cb;
uniform float m_pix, m_eps;
uniform float m_lines, m_color;
uniform float u_hue, u_saturation, u_rainbow, u_own_colors;
uniform sampler2DArray skin_tex;
uniform float skin_amt, skin_frame, skin_shift, u_skin_scale;
uniform float u_skin_gain, u_skin_floor;      // as in MODEL_FRAGMENT: the skin's brightness; never darker than this share of its own colour
uniform int skin_fmt, skin_map, skin_alpha;
vec3 hsv2rgb(vec3 c) {
    vec3 p = abs(fract(c.xxx + vec3(1.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0);
    return c.z * mix(vec3(1.0), clamp(p - 1.0, 0.0, 1.0), c.y);
}
vec4 skin_at(vec2 u) {
    return stage_sample(skin_tex, 1.0 - abs(1.0 - 2.0 * fract(u * 0.5)), skin_frame, skin_fmt);
}
// The skin, as MODEL_FRAGMENT wraps it (a form has no texture coordinates of its own: mapping 3 is the box).
vec4 skin_colour(vec3 p, vec3 wn) {
    float k = u_skin_scale;
    if (skin_map == 1 || skin_map == 2) {
        float u = (atan(p.z, p.x) / M_TAU + 0.5) * max(1.0, floor(k + 0.5)) * 2.0 + skin_shift;
        float v = skin_map == 1 ? acos(clamp(p.y / max(length(p), 1.0e-6), -1.0, 1.0)) / M_PI : 0.5 - 0.5 * p.y;
        return skin_at(vec2(u, (v - 0.5) * k + 0.5));
    }
    vec3 w = pow(abs(wn), vec3(4.0));
    vec3 q = p * (0.5 * k);
    vec2 o = vec2(0.5 + skin_shift, 0.5);
    vec4 c = vec4(0.0);
    float ws = 0.0;
    if (w.x > 0.01) { c += w.x * skin_at(o + vec2(-sign(wn.x) * q.z, -q.y)); ws += w.x; }
    if (w.y > 0.01) { c += w.y * skin_at(o + vec2(q.x, sign(wn.y) * q.z)); ws += w.y; }
    if (w.z > 0.01 || ws == 0.0) { float z = max(w.z, 1.0e-4); c += z * skin_at(o + vec2(sign(wn.z) * q.x, -q.y)); ws += z; }
    return c / ws;
}
vec3 colour_of(sampler3D c, vec3 p) {
    return texture(c, clamp(p, vec3(-m_edge), vec3(m_edge)) / (2.0 * m_ext) + 0.5).rgb;
}
void nothing() { surf = vec4(0.0); geo = vec4(0.0); aura = vec4(0.0); }
void main() {
    vec2 cs = vec2(textureSize(m_coarse, 0));
    ivec2 i0 = ivec2(floor(uv * cs - 0.5));
    float tn = 1.0e9;
    for (int j = 0; j < 4; j++) {
        float v = texelFetch(m_coarse, clamp(i0 + ivec2(j & 1, j >> 1), ivec2(0), ivec2(cs) - 1), 0).r;
        if (v >= 0.0) tn = min(tn, v);
    }
    vec3 ro, rd;
    float t0, t1;
    if (tn > 1.0e8 || !ray(uv, ro, rd, t0, t1)) { nothing(); return; }
    float t = max(t0, tn - 3.0 * m_pix * tn - 0.02);
    float d = 1.0;
    bool hit = false;
    for (int i = 0; i < FINE_STEPS; i++) {
        d = field(ro + rd * t);
        if (d < 0.0012 * (1.0 + t)) { hit = true; break; }
        t += d * 0.8;
        if (t > t1) break;
    }
    if (!hit && (t > t1 || d > 0.02)) { nothing(); return; }
    vec3 p = ro + rd * t;
    const vec2 e = vec2(1.0, -1.0);
    vec3 wn = normalize(e.xyy * field(p + e.xyy * m_eps) + e.yyx * field(p + e.yyx * m_eps)
                        + e.yxy * field(p + e.yxy * m_eps) + e.xxx * field(p + e.xxx * m_eps) + vec3(0.0, 0.0, 1.0e-9));
    float tl, g;
    vec3 pa, pb;
    field(p, tl, g, pa, pb);
    tl = clamp(tl, 0.0, 1.0);
    vec3 n = normalize(mat3(mv) * wn);
    if (n.z < 0.0) n = -n;                    // seen from behind (a thin shell's inside): lit like its outside
    // anchors: what is painted by direction or place (the rainbow, the skin, the drift) goes over to the new form's own
    // space as it becomes the new form, so the change ends on the plain model exactly (with no alignment: no change)
    vec3 on_ = normalize(mix(wn, normalize(mat3(m_bi) * wn), tl) + vec3(0.0, 0.0, 1.0e-6));
    float h = u_hue + u_rainbow * (atan(on_.z, on_.x) / M_TAU + 0.5 * on_.y);
    vec3 c = hsv2rgb(vec3(fract(h), u_saturation, 1.0));
    if (u_own_colors > 0.0) c = mix(c, mix(colour_of(ca, pa), colour_of(cb, pb), tl), u_own_colors);
    if (skin_amt > 0.0) {
        vec4 sk = skin_colour(mix(pa, pb, tl), on_);
        sk.rgb *= u_skin_gain;
        vec3 under = c * u_skin_floor;
        if (skin_alpha == 2) c = c * (1.0 - skin_amt * sk.a) + sk.rgb * skin_amt;
        else c = mix(c, sk.rgb, skin_amt * (skin_alpha == 1 ? sk.a : 1.0));
        c = max(c, under);
    }
    float drift = m_color * m_bump;
    if (drift > 0.0) {                        // the colour drifts while it changes: slow in time, smooth over the surface
        float x = h + 0.10 * m_time + 0.9 * (1.0 - abs(n.z)) + 0.35 * mix(pa, pb, tl).y + 1.5 * g;
        vec3 film = 0.5 + 0.5 * cos(M_TAU * (x + vec3(0.0, 0.33, 0.67)));
        c = mix(c, film * (0.25 + 0.75 * max(c.r, max(c.g, c.b))), 0.7 * drift);
    }
    vec3 l = normalize(vec3(-0.45, 0.6, 0.65));
    float lit = 0.22 + 0.78 * max(dot(n, l), 0.0) + 0.25 * pow(max(dot(reflect(-l, n), vec3(0.0, 0.0, 1.0)), 0.0), 24.0);
    vec3 shade = c * lit;
    if (m_chrome > 0.0) {                     // a mirror finish: a made-up room (a bright sky, a dark floor, two strip lights) in the metal
        vec3 r = reflect(vec3(0.0, 0.0, -1.0), n);
        float sky = smoothstep(-0.35, 0.75, r.y);
        float strips = smoothstep(0.6, 0.98, sin(3.0 * r.x + 1.2 * r.y + 0.6)) * smoothstep(-0.1, 0.5, r.y);
        float edge = pow(1.0 - n.z, 3.0);
        vec3 metal = mix(vec3(0.82, 0.88, 1.0), c, 0.4);
        shade = mix(shade, metal * (0.12 + 0.58 * sky + 0.25 * strips + 0.25 * edge), m_chrome);
    }
    surf = vec4(shade, 0.0);
    geo = vec4(n, max(-(mv * vec4(p, 1.0)).z, 1.0e-4));
    aura = vec4(0.0);
    float lw = m_lines * m_bump;
    if (lw > 0.0) {                           // the guide lines: where the two forms are equally far apart, flowing
        float x = g / 0.075 + 0.25 * m_time;
        float line = 1.0 - smoothstep(0.0, 0.16, abs(fract(x) - 0.5) * 2.0);
        line *= smoothstep(0.008, 0.05, abs(g)) * lw * 0.85;
        vec3 lc = hsv2rgb(vec3(fract(u_hue + 0.08 + 0.15 * floor(x) / 6.0), 0.55 * u_saturation + 0.2, 1.0));
        aura = vec4(lc * line, line);
    }
}
""".replace("FINE_STEPS", str(MORPH_FINE_STEPS))


def morph_fragment(sample_glsl):
    """MORPH_FRAGMENT with the clip cache's stage_sample in it (for the skin)."""
    return MORPH_FRAGMENT.replace("//SKIN_SAMPLE", sample_glsl, 1)


# Volumetric smoke and fog morph (mode 10; stage/render/morphs.py, DESIGN.md "Smoke and fog morph").
# Single-pass volumetric ray march through the two 3D distance fields and colour volumes.
# Two compile-time variants: Lean (venue11: 14 steps, 1 octave, 1 pass, no bloom) and Full (32 steps, 3 octaves,
# richer multi-octave curl wisps, soft backlit edge glow and skin inside the fog, plus bloom when glow > 0).
# Both use the same anchor alignment (m_bi, m_bs, volb, tob) so faces stay lined up while the smoke drifts.
MORPH_FOG_FRAGMENT = "#version 330\n//FOG_DEFS\n//SKIN_SAMPLE\n" + MORPH_FIELD + """
in vec2 uv;
layout(location = 0) out vec4 surf;
layout(location = 1) out vec4 geo;
layout(location = 2) out vec4 aura;
uniform sampler3D ca;                         // the colours of the two forms
uniform sampler3D cb;
uniform float m_eps;
uniform float m_lines, m_color;
uniform float u_hue, u_saturation, u_rainbow, u_own_colors;
uniform sampler2DArray skin_tex;
uniform float skin_amt, skin_frame, skin_shift, u_skin_scale;
uniform float u_skin_gain, u_skin_floor;
uniform int skin_fmt, skin_map, skin_alpha;
uniform float f_solid_a, f_solid_b, f_mix, f_density, f_wisp, f_drift, f_edge_glow, f_color_drift;

vec3 hsv2rgb(vec3 c) {
    vec3 p = abs(fract(c.xxx + vec3(1.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0);
    return c.z * mix(vec3(1.0), clamp(p - 1.0, 0.0, 1.0), c.y);
}
vec4 skin_at(vec2 u) {
    return stage_sample(skin_tex, 1.0 - abs(1.0 - 2.0 * fract(u * 0.5)), skin_frame, skin_fmt);
}
vec4 skin_colour(vec3 p, vec3 wn) {
    float k = u_skin_scale;
    if (skin_map == 1 || skin_map == 2) {
        float u = (atan(p.z, p.x) / M_TAU + 0.5) * max(1.0, floor(k + 0.5)) * 2.0 + skin_shift;
        float v = skin_map == 1 ? acos(clamp(p.y / max(length(p), 1.0e-6), -1.0, 1.0)) / M_PI : 0.5 - 0.5 * p.y;
        return skin_at(vec2(u, (v - 0.5) * k + 0.5));
    }
    vec3 w = pow(abs(wn), vec3(4.0));
    vec3 q = p * (0.5 * k);
    vec2 o = vec2(0.5 + skin_shift, 0.5);
    vec4 c = vec4(0.0);
    float ws = 0.0;
    if (w.x > 0.01) { c += w.x * skin_at(o + vec2(-sign(wn.x) * q.z, -q.y)); ws += w.x; }
    if (w.y > 0.01) { c += w.y * skin_at(o + vec2(q.x, sign(wn.y) * q.z)); ws += w.y; }
    if (w.z > 0.01 || ws == 0.0) { float z = max(w.z, 1.0e-4); c += z * skin_at(o + vec2(sign(wn.z) * q.x, -q.y)); ws += z; }
    return c / ws;
}
vec3 colour_of(sampler3D c, vec3 p) {
    return texture(c, clamp(p, vec3(-m_edge), vec3(m_edge)) / (2.0 * m_ext) + 0.5).rgb;
}
void nothing() { surf = vec4(0.0); geo = vec4(0.0); aura = vec4(0.0); }

// Static screen-space dither (never animated per frame, so it removes stepping bands without temporal flicker).
float fog_hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }

// Divergence-free 3D curl velocity (no sources or sinks: wisps swirl smoothly on air currents).
vec3 fog_curl(vec3 q, float w) {
    return vec3(
        1.25 * cos(2.7 * q.y + 1.3 * w) - 1.05 * cos(1.9 * q.z - 1.1 * w),
        1.15 * cos(2.5 * q.z - 0.9 * w) - 1.20 * cos(2.1 * q.x + 1.0 * w),
        1.10 * cos(2.3 * q.x + 1.2 * w) - 1.15 * cos(1.7 * q.y - 0.8 * w)
    );
}
vec3 fog_wind(vec3 pf, float ph) {
    vec3 v = fog_curl(1.25 * pf, 0.35 * ph);
#if FOG_OCTAVES >= 2
    v += 0.55 * fog_curl(2.75 * pf + vec3(2.3, -1.7, 3.1), 0.52 * ph + 1.4);
#endif
    // gentle rising thermal draft and soft swirl round the upright axis
    v += vec3(-0.45 * pf.z, 0.38, 0.45 * pf.x) * (0.4 + 0.6 * m_flow);
    return v * 0.42;
}
float fog_gyroid(vec3 p) { return dot(sin(p), cos(p.yzx)); }
float fog_wisp(vec3 q, float ph) {
    float g = fog_gyroid(2.6 * q + vec3(0.0, -0.55 * ph, 0.25 * ph));
#if FOG_OCTAVES >= 2
    vec3 q2 = vec3(0.8 * q.x - 0.6 * q.z, q.y, 0.6 * q.x + 0.8 * q.z);
    g += 0.50 * fog_gyroid(5.3 * q2 + vec3(1.7, -0.95 * ph, -0.4 * ph));
#endif
#if FOG_OCTAVES >= 3
    vec3 q3 = vec3(q.x, 0.8 * q.y - 0.6 * q.z, 0.6 * q.y + 0.8 * q.z);
    g += 0.25 * fog_gyroid(10.7 * q3 + vec3(-2.1, -1.4 * ph, 0.8 * ph));
#endif
    return clamp(0.5 + 0.28 * g, 0.0, 1.0);
}

// Eroding / condensing solid core: exact form A at t=0, exact form B at t=1, absent during peak volumetric drift.
float fog_solid(vec3 p0, out float tl, out vec3 pa, out vec3 pb) {
    vec3 pf = fold(p0 * m_grow);
    pa = pf;
    pb = tob(pf);
    if (f_solid_a <= 0.001 && f_solid_b <= 0.001) {
        tl = f_mix;
        return 10.0;
    }
    float w = fog_wisp(pf, m_wph);
    float da = f_solid_a > 0.001 ? vol(fa, pf) + (1.0 - f_solid_a) * (0.28 + 0.16 * w) : 10.0;
    float db = f_solid_b > 0.001 ? volb(pf) + (1.0 - f_solid_b) * (0.28 + 0.16 * w) : 10.0;
    tl = da <= db ? 0.0 : 1.0;
    return min(da, db) / m_grow;
}
float fog_solid(vec3 p0) {
    float tl;
    vec3 pa, pb;
    return fog_solid(p0, tl, pa, pb);
}

vec3 fog_albedo(vec3 pa, vec3 pb, float tl, vec3 on_, bool allow_skin) {
    float h = u_hue + u_rainbow * (atan(on_.z, on_.x) / M_TAU + 0.5 * on_.y);
    vec3 c = hsv2rgb(vec3(fract(h), u_saturation, 1.0));
    if (u_own_colors > 0.0) c = mix(c, mix(colour_of(ca, pa), colour_of(cb, pb), tl), u_own_colors);
    if (allow_skin && skin_amt > 0.0) {
        vec4 sk = skin_colour(mix(pa, pb, tl), on_);
        sk.rgb *= u_skin_gain;
        vec3 under = c * u_skin_floor;
        if (skin_alpha == 2) c = c * (1.0 - skin_amt * sk.a) + sk.rgb * skin_amt;
        else c = mix(c, sk.rgb, skin_amt * (skin_alpha == 1 ? sk.a : 1.0));
        c = max(c, under);
    }
    return c;
}

void main() {
    vec3 ro, rd;
    float t0, t1;
    if (!ray(uv, ro, rd, t0, t1)) { nothing(); return; }
    float dt = (t1 - t0) / float(FOG_STEPS);
    float t = t0 + dt * (0.25 + 0.5 * fog_hash(gl_FragCoord.xy));
    float trans = 1.0;
    vec3 accum_rgb = vec3(0.0);
    float accum_a = 0.0;
    bool has_solid = (f_solid_a > 0.001 || f_solid_b > 0.001);
    bool hit_solid = false;
    float t_hit = t1;
    float t_prev = t0;
    float shell = 0.06 + 0.28 * f_wisp;
    float edge_w = 0.055 + 0.065 * f_wisp;
    float da_amp = f_drift * (0.35 + 0.65 * f_mix);
    float db_amp = f_drift * (1.0 - 0.65 * f_mix);
    float wave_boost = 1.0 + 0.55 * m_wave;
    bool do_fog = (f_density > 0.0005 || f_edge_glow > 0.0005);

    for (int i = 0; i < FOG_STEPS; i++) {
        if (t > t1) break;
        vec3 p = ro + rd * t;
        if (has_solid) {
            float ds = fog_solid(p);
            if (ds < 0.0) {
                float lo = t_prev, hi = t;
#if FOG_LEAN
                for (int k = 0; k < 3; k++) {
#else
                for (int k = 0; k < 5; k++) {
#endif
                    float mid = 0.5 * (lo + hi);
                    if (fog_solid(ro + rd * mid) < 0.0) hi = mid; else lo = mid;
                }
                hit_solid = true;
                t_hit = hi;
                break;
            }
        }
        if (do_fog) {
            vec3 pf = fold(p * m_grow);
            vec3 wind = fog_wind(pf, m_wph) * wave_boost;
            vec3 pa = pf - da_amp * wind;
            vec3 pb = pf + db_amp * wind;
            if (m_shiver > 0.0) {
                vec3 flt = m_shiver * 0.025 * f_wisp * vec3(
                    sin(19.0 * pf.y + 6.0 * m_time),
                    sin(17.0 * pf.z - 5.0 * m_time),
                    sin(21.0 * pf.x + 5.5 * m_time)
                );
                pa += flt;
                pb -= flt;
            }
            float da = vol(fa, pa);
            float db = volb(pb);
            float loc_mix = clamp(f_mix + 0.14 * pf.y * f_wisp, 0.0, 1.0);
            float d_lin = mix(da, db, loc_mix);
            float d_bridge = smin(da + 0.25 * loc_mix, db + 0.25 * (1.0 - loc_mix), 0.20 + 0.26 * f_wisp);
            float d_cloud = mix(d_lin, d_bridge, 0.45 * f_wisp);
            if (d_cloud < shell) {
                float wisp = fog_wisp(pf - 0.45 * f_drift * wind, m_wph);
                float env = smoothstep(shell, -0.22, d_cloud);
                float filament = mix(0.32, 1.0, smoothstep(0.18, 0.82, wisp));
                float sigma = env * filament * f_density * 3.4;
                float band = exp(-abs(d_cloud) / edge_w) * smoothstep(-0.35, 0.02, d_cloud);
                float rim_e = band * f_edge_glow * (0.45 + 0.85 * wisp * wisp);
                vec3 pbb = tob(pb);
                vec3 dir_n = normalize(pf + vec3(0.0, 0.0, 1.0e-5));
#if FOG_LEAN
                vec3 c_fog = fog_albedo(pa, pbb, loc_mix, dir_n, false);
#else
                vec3 c_fog = fog_albedo(pa, pbb, loc_mix, dir_n, true);
#endif
                if (f_color_drift > 0.0) {
                    float cx = u_hue + 0.08 * m_time + 0.45 * wisp + 0.25 * pf.y;
                    vec3 film = 0.5 + 0.5 * cos(M_TAU * (cx + vec3(0.0, 0.33, 0.67)));
                    c_fog = mix(c_fog, film * (0.3 + 0.7 * max(c_fog.r, max(c_fog.g, c_fog.b))), 0.55 * f_color_drift);
                }
                float soft_lit = 0.55 + 0.45 * clamp(0.5 + 0.5 * pf.y, 0.0, 1.0);
                vec3 edge_tint = hsv2rgb(vec3(fract(u_hue + 0.06 + 0.14 * wisp), 0.45 * u_saturation + 0.15, 1.0));
                vec3 edge_col = mix(c_fog, edge_tint, 0.55);
#if !FOG_LEAN
                // subtle backlit sheen on the wisps
                float back_lit = 0.85 + 0.30 * pow(clamp(1.0 - abs(dot(rd, dir_n)), 0.0, 1.0), 2.0);
                edge_col *= back_lit;
#endif
                float ext = sigma + 0.25 * rim_e;
                float alpha_s = 1.0 - exp(-ext * dt);
                vec3 emit = c_fog * soft_lit * sigma * 0.92 + edge_col * rim_e * 1.15;
                accum_rgb += trans * emit * dt;
                accum_a += trans * ext * dt;
                trans *= (1.0 - alpha_s);
                if (trans < 0.025) break;
            }
        }
        t_prev = t;
        t += dt;
    }

    if (hit_solid) {
        vec3 p_hit = ro + rd * t_hit;
        const vec2 e = vec2(1.0, -1.0);
        vec3 wn = normalize(e.xyy * fog_solid(p_hit + e.xyy * m_eps) + e.yyx * fog_solid(p_hit + e.yyx * m_eps)
                            + e.yxy * fog_solid(p_hit + e.yxy * m_eps) + e.xxx * fog_solid(p_hit + e.xxx * m_eps) + vec3(0.0, 0.0, 1.0e-9));
        float tl;
        vec3 pa, pb;
        fog_solid(p_hit, tl, pa, pb);
        vec3 n = normalize(mat3(mv) * wn);
        if (n.z < 0.0) n = -n;
        vec3 on_ = normalize(mix(wn, normalize(mat3(m_bi) * wn), tl) + vec3(0.0, 0.0, 1.0e-6));
        vec3 c = fog_albedo(pa, pb, tl, on_, true);
        if (f_color_drift > 0.0) {
            float x = u_hue + 0.10 * m_time + 0.9 * (1.0 - abs(n.z)) + 0.35 * mix(pa, pb, tl).y;
            vec3 film = 0.5 + 0.5 * cos(M_TAU * (x + vec3(0.0, 0.33, 0.67)));
            c = mix(c, film * (0.25 + 0.75 * max(c.r, max(c.g, c.b))), 0.6 * f_color_drift);
        }
        vec3 l = normalize(vec3(-0.45, 0.6, 0.65));
        float lit = 0.22 + 0.78 * max(dot(n, l), 0.0) + 0.25 * pow(max(dot(reflect(-l, n), vec3(0.0, 0.0, 1.0)), 0.0), 24.0);
        vec3 shade = c * lit;
        if (m_chrome > 0.0) {
            vec3 r = reflect(vec3(0.0, 0.0, -1.0), n);
            float sky = smoothstep(-0.35, 0.75, r.y);
            float strips = smoothstep(0.6, 0.98, sin(3.0 * r.x + 1.2 * r.y + 0.6)) * smoothstep(-0.1, 0.5, r.y);
            float edge = pow(1.0 - n.z, 3.0);
            vec3 metal = mix(vec3(0.82, 0.88, 1.0), c, 0.4);
            shade = mix(shade, metal * (0.12 + 0.58 * sky + 0.25 * strips + 0.25 * edge), m_chrome);
        }
        // soft glowing condensation edge on the dissolving / re-forming solid core
        if (f_edge_glow > 0.001) {
            float core_rim = pow(1.0 - clamp(n.z, 0.0, 1.0), 2.2) * f_edge_glow * 0.85;
            vec3 rc = mix(c, hsv2rgb(vec3(fract(u_hue + 0.08), 0.5 * u_saturation + 0.15, 1.0)), 0.5);
            accum_rgb += trans * rc * core_rim;
            accum_a += trans * core_rim * 0.6;
        }
        surf = vec4(shade * trans, 0.0);
        geo = vec4(n, max(-(mv * vec4(p_hit, 1.0)).z, 1.0e-4));
        aura = vec4(clamp(accum_rgb, 0.0, 8.0), clamp(accum_a, 0.0, 8.0));
    } else if (accum_a > 1.0e-4) {
        surf = vec4(0.0);
        geo = vec4(0.0);
        aura = vec4(clamp(accum_rgb, 0.0, 8.0), clamp(accum_a, 0.0, 8.0));
    } else {
        nothing();
    }
}
"""


def morph_fog_fragment(sample_glsl, lean=False):
    """MORPH_FOG_FRAGMENT compiled for the Lean (venue11) or Full profile, with stage_sample injected."""
    from .. import morph as _morph
    steps = _morph.LEAN_FOG_STEPS if lean else _morph.FULL_FOG_STEPS
    octaves = _morph.LEAN_FOG_OCTAVES if lean else _morph.FULL_FOG_OCTAVES
    defs = f"#define FOG_STEPS {steps}\n#define FOG_OCTAVES {octaves}\n#define FOG_LEAN {1 if lean else 0}"
    return MORPH_FOG_FRAGMENT.replace("//FOG_DEFS", defs, 1).replace("//SKIN_SAMPLE", sample_glsl, 1)
