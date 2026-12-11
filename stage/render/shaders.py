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
    return out
