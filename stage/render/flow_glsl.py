"""GLSL for the liquid, smoke, ripple and apart scenes (stage.render.flow runs it). Text only.

Written for this program from published methods:
  the flow      Stam, "Stable Fluids" (SIGGRAPH 1999): carry, add forces, take the divergence out with a pressure. Swirls that the coarse
                grid would lose are given back by vorticity confinement (Fedkiw, Stam, Jensen, "Visual Simulation of Smoke",
                SIGGRAPH 2001; Steinhoff and Underhill 1994). As passes over textures: Harris, "Fast Fluid Dynamics Simulation on the
                GPU" (GPU Gems, 2004).
  stirring      a flow without sinks from the curl of a smooth function: Bridson, Houriham, Nordenstam, "Curl-Noise for Procedural
                Fluid Flow" (SIGGRAPH 2007).
  sharp lookup  the Catmull-Rom cubic (1974), its sixteen reads folded into bilinear ones (Sigg and Hadwiger, "Fast Third-Order Texture
                Filtering", GPU Gems 2, 2005), held between the neighbours' smallest and largest value.
  ripples       the wave equation in Verlet form, as in every textbook; light bent by Snell's law for small angles.

Units: q is the picture with one unit = half its height, y up; a velocity is in q a second. Velocity: rg. The working texture of the
pressure: r pressure, g the divergence to take out, b the curl (one frame old when it is used). Ink of `liquid`: r, g two phases of the
marbling (a position in the palette, so colours never mix to mud), b how thick it stands, a fresh light. `smoke`: rgb light it carries
(premultiplied by the density), a density."""

FLOW = """
uniform float asp;                                   // the picture's width / height
uniform float sym;                                   // 0 or 1: free; n: an n-fold mirrored mandala
vec2 Q(vec2 t) { return vec2((t.x * 2.0 - 1.0) * asp, t.y * 2.0 - 1.0); }
vec2 T(vec2 q) { return vec2(q.x / asp, q.y) * 0.5 + 0.5; }
vec2 dT(vec2 d) { return d * vec2(0.5 / asp, 0.5); }
// the place in the first mirrored slice; `back` turns a direction found there back to where q really is
vec2 slice(vec2 q, out mat2 back) {
    back = mat2(1.0);
    if (sym < 1.5) return q;
    float w = TAU / sym;
    mat2 r = rot(-w * floor(atan(q.y, q.x) / w + 0.5));
    q = r * q;
    mat2 m = mat2(1.0, 0.0, 0.0, q.y < 0.0 ? -1.0 : 1.0);
    back = transpose(m * r);
    return m * q;
}
"""

# a smooth function of the place whose curl stirs: three sizes of waves bent by each other. It costs no texture read.
STIR = """
float psi(vec2 p, float t) {
    float a = sin(1.3 * p.x + 0.9 * sin(1.1 * p.y + 0.23 * t) + 0.17 * t) * cos(1.5 * p.y - 0.8 * sin(0.9 * p.x - 0.19 * t));
    float b = sin(3.1 * p.x - 1.7 * p.y + 1.2 * sin(2.3 * p.y - 0.31 * t)) * sin(2.7 * p.y + 1.1 * sin(2.1 * p.x + 0.27 * t));
    float c = sin(6.3 * p.x + 1.5 * sin(4.1 * p.y + 0.53 * t)) * sin(5.9 * p.y - 1.3 * sin(4.7 * p.x - 0.47 * t));
    return 0.55 * a + 0.24 * b + 0.07 * c;
}
vec2 swirl(vec2 p, float t) {
    const float e = 0.02;
    return vec2(psi(p + vec2(0.0, e), t) - psi(p - vec2(0.0, e), t), psi(p - vec2(e, 0.0), t) - psi(p + vec2(e, 0.0), t)) / (2.0 * e);
}
"""

EVENTS = """
uniform int n_ev;
uniform vec4 ev[6];                                  // place (in the first slice), this step's push, radius
uniform vec4 evp[6];                                 // its angle, how many jets, its colour, this step's swelling
uniform vec4 jet;                                    // the stream: place, direction times amount
uniform float jet_hue, jet_width;
"""

VEL = FLOW + STIR + EVENTS + """
uniform sampler2D src;                               // velocity
uniform sampler2D aux;                               // pressure texture (its curl)
uniform sampler2D aux2;                              // the small light picture: a = how much ink or smoke is there
uniform vec2 grid;
uniform float dt, drag, confine, stir, time, buoy;
void main() {
    vec2 q = Q(uv), v = texture(src, uv).xy;
    v = texture(src, uv - dT(v * dt)).xy * exp(-drag * dt);
    vec2 h = 1.0 / grid;
    float wl = texture(aux, uv - vec2(h.x, 0.0)).b, wr = texture(aux, uv + vec2(h.x, 0.0)).b;
    float wb = texture(aux, uv - vec2(0.0, h.y)).b, wt = texture(aux, uv + vec2(0.0, h.y)).b;
    vec2 g = vec2(abs(wr) - abs(wl), abs(wt) - abs(wb));
    float len = length(g);
    if (len > 1.0e-3) v += dt * confine * (2.0 / grid.y) * vec2(g.y, -g.x) / len * texture(aux, uv).b;
    mat2 back;
    vec2 p = slice(q, back), f = vec2(0.0);
    if (stir > 0.0) f += dt * stir * swirl(p, time);
    for (int i = 0; i < 6; i++) {
        if (i >= n_ev) break;
        vec2 d = p - ev[i].xy;
        float r = length(d) / ev[i].w;
        if (r > 3.0) continue;
        float a = atan(d.y, d.x) - evp[i].x;
        float petal = 0.5 + 0.5 * cos(a * evp[i].y);
        vec2 u = d / max(length(d), 1.0e-4);
        f += (u * (3.2 * petal * petal - 0.6) + vec2(-u.y, u.x) * 0.9 * (fract(evp[i].x) - 0.5)) * r * exp(-r * r) * ev[i].z;
    }
    vec2 d = p - jet.xy;
    f += dt * jet.zw * exp(-dot(d, d) / 0.016);
    v += back * f;
    if (buoy != 0.0) {
        float m = texture(aux2, uv).a;
        v += dt * buoy * m * (sym < 1.5 ? vec2(0.0, 1.0) : q / max(length(q), 0.05));
    }
    float s = length(v);
    v *= min(1.0, 1.4 / max(s, 1.0e-4));
    if (any(isnan(v)) || any(isinf(v))) v = vec2(0.0);
    frag = vec4(v, 0.0, 1.0);
}
"""

# the divergence to take out (less what a hit adds as it swells) and the curl. The pressure of the frame before is a good first guess.
DIV = FLOW + EVENTS + """
uniform sampler2D src;                               // velocity
uniform sampler2D aux;                               // pressure texture
uniform vec2 grid;
uniform float dt;
void main() {
    vec2 h = 1.0 / grid;
    float k = 0.25 * grid.y;                         // 1 / (2 cells) in q units
    vec2 l = texture(src, uv - vec2(h.x, 0.0)).xy, r = texture(src, uv + vec2(h.x, 0.0)).xy;
    vec2 b = texture(src, uv - vec2(0.0, h.y)).xy, t = texture(src, uv + vec2(0.0, h.y)).xy;
    float div = k * (r.x - l.x + t.y - b.y), curl = k * (r.y - l.y - t.x + b.x);
    mat2 back;
    vec2 p = slice(Q(uv), back);
    for (int i = 0; i < 6; i++) {
        if (i >= n_ev) break;
        float d = length(p - ev[i].xy) / ev[i].w;
        div -= evp[i].w / max(dt, 1.0e-4) * 0.9 * exp(-d * d * 1.6);
    }
    frag = vec4(texture(aux, uv).r, div, curl, 1.0);
}
"""

# one round of the pressure (Jacobi). Outside the picture the pressure is 0: the flow may leave and come in freely.
PRESSURE = """
uniform sampler2D src;
uniform vec2 grid;
void main() {
    vec2 h = 1.0 / grid;
    vec4 c = texture(src, uv);
    float l = uv.x - h.x < 0.0 ? 0.0 : texture(src, uv - vec2(h.x, 0.0)).r;
    float r = uv.x + h.x > 1.0 ? 0.0 : texture(src, uv + vec2(h.x, 0.0)).r;
    float b = uv.y - h.y < 0.0 ? 0.0 : texture(src, uv - vec2(0.0, h.y)).r;
    float t = uv.y + h.y > 1.0 ? 0.0 : texture(src, uv + vec2(0.0, h.y)).r;
    float cell = 2.0 / grid.y;
    frag = vec4(0.25 * (l + r + b + t - cell * cell * c.g), c.gb, 1.0);
}
"""

FREE = """
uniform sampler2D src;                               // velocity
uniform sampler2D aux;                               // pressure texture
uniform vec2 grid;
uniform float smooth_k;                              // a little of the neighbours: the divergence above cannot see rows that alternate
void main() {
    vec2 h = 1.0 / grid;
    float l = uv.x - h.x < 0.0 ? 0.0 : texture(aux, uv - vec2(h.x, 0.0)).r;
    float r = uv.x + h.x > 1.0 ? 0.0 : texture(aux, uv + vec2(h.x, 0.0)).r;
    float b = uv.y - h.y < 0.0 ? 0.0 : texture(aux, uv - vec2(0.0, h.y)).r;
    float t = uv.y + h.y > 1.0 ? 0.0 : texture(aux, uv + vec2(0.0, h.y)).r;
    vec2 v = texture(src, uv).xy;
    vec2 n = texture(src, uv - vec2(h.x, 0.0)).xy + texture(src, uv + vec2(h.x, 0.0)).xy
           + texture(src, uv - vec2(0.0, h.y)).xy + texture(src, uv + vec2(0.0, h.y)).xy;
    frag = vec4(mix(v, 0.25 * n, smooth_k) - 0.25 * grid.y * vec2(r - l, t - b), 0.0, 1.0);
}
"""

CUBIC = """
vec4 cubic(sampler2D s, vec2 t, vec2 size) {         // Catmull-Rom in five bilinear reads (the four corners weigh next to nothing)
    vec2 x = t * size, c = floor(x - 0.5) + 0.5, f = x - c;
    vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f)), w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f)), w3 = f * f * (-0.5 + 0.5 * f), wm = w1 + w2;
    vec2 m = (c + w2 / wm) / size, a = (c - 1.0) / size, b = (c + 2.0) / size;
    vec4 mid = texture(s, m);
    vec4 l = texture(s, vec2(a.x, m.y)), r = texture(s, vec2(b.x, m.y)), d = texture(s, vec2(m.x, a.y)), u = texture(s, vec2(m.x, b.y));
    float wmm = wm.x * wm.y, wl = w0.x * wm.y, wr = w3.x * wm.y, wd = wm.x * w0.y, wu = wm.x * w3.y;
    vec4 v = (mid * wmm + l * wl + r * wr + d * wd + u * wu) / (wmm + wl + wr + wd + wu);
    return clamp(v, min(mid, min(min(l, r), min(d, u))), max(mid, max(max(l, r), max(d, u))));
}
"""

# the lights of `smoke`: five neon colours in a ring (blue, violet, pink, amber, turquoise), with no way through dull green
NEON = """
vec3 spectrum(float h) {
    h = fract(h) * 5.0;
    vec3 c[6] = vec3[6](vec3(0.06, 0.22, 1.0), vec3(0.52, 0.08, 1.0), vec3(1.0, 0.08, 0.55), vec3(1.0, 0.50, 0.08), vec3(0.04, 0.90, 0.82), vec3(0.06, 0.22, 1.0));
    int i = int(h);
    return mix(c[i], c[i + 1], smoothstep(0.0, 1.0, fract(h)));
}
"""

# 2-D simplex noise (Perlin 2001; the skewed grid as Gustavson describes it, "Simplex noise demystified", 2005), about -1..1
SIMPLEX = """
vec2 grad2(vec2 p) {
    float a = hash12(p) * TAU;
    return vec2(cos(a), sin(a));
}
float snoise2(vec2 v) {
    const float F = 0.366025403784, G = 0.211324865405;
    vec2 i = floor(v + (v.x + v.y) * F), x0 = v - i + (i.x + i.y) * G;
    vec2 o = x0.x > x0.y ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
    vec2 x1 = x0 - o + G, x2 = x0 - 1.0 + 2.0 * G;
    vec3 w = max(0.5 - vec3(dot(x0, x0), dot(x1, x1), dot(x2, x2)), 0.0);
    w *= w; w *= w;
    return 99.2 * dot(w, vec3(dot(grad2(i), x0), dot(grad2(i + o), x1), dot(grad2(i + 1.0), x2)));
}
"""

# the resting picture: slow folds of noise, the same for everyone with the same seed. Made once. The flow drifts back to it, so a quiet
# scene is never empty.
BASE = FLOW + SIMPLEX + NEON + """
uniform float seed, kind, low;                       // low: less than 1 when the picture can hold nothing above 1
float fbm(vec2 p, int n) {
    float s = 0.0, a = 0.55;
    for (int i = 0; i < n; i++) { s += a * (0.5 + 0.5 * snoise2(p)); p = rot(0.7) * p * 1.9 + 11.3; a *= 0.42; }
    return s;
}
void main() {
    mat2 back;
    vec2 q = slice(Q(uv), back);
    float n = sym < 1.5 ? 0.0 : 1.0, r = length(q);                                   // a mandala rests as rings of petals
    vec2 p = q * mix(0.45, 0.85, n) + seed * vec2(7.1, 3.7);
    vec2 w = vec2(fbm(p + 1.7, 2), fbm(p + 9.2, 2)) * 2.0 - 1.0;
    vec2 w2 = vec2(fbm(p + 0.6 * w + 4.1, 2), fbm(p + 0.6 * w + 17.0, 2)) * 2.0 - 1.0;
    float a = fbm(p * 1.2 + 0.9 * w2, 2), b = fbm(p * 0.8 - 0.8 * w2 + 30.0, 2);
    if (kind < 0.5) {
        frag = vec4(low * (a * 1.9 + n * 0.85 * r), low * (b * 1.5 + 0.3 + n * (0.5 - 0.6 * r)), 0.30 + 0.5 * smoothstep(0.3, 0.7, b), 0.0);
    } else {
        float d = 0.10 + 1.05 * pow(smoothstep(0.22, 0.90, 0.75 * a + 0.32 * fbm(p * 2.6 + 1.6 * w2, 4) + 0.30 * length(w2) - 0.12 + n * 0.16 * cos(9.0 * r + 5.0 * a)), 1.6);
        vec3 c = spectrum(0.85 + 0.75 * b + 0.30 * w2.x + n * 0.45 * r);
        frag = vec4(c * d, d);
    }
}
"""

_CARRY = """
uniform sampler2D src;                               // the ink
uniform sampler2D aux;                               // velocity
uniform sampler2D aux2;                              // the resting picture
uniform vec2 size, grid;
uniform float dt, rest, sharp, stream_ink, time;
vec2 speed(vec2 t) {                                             // the velocity through a cubic B-spline: no kinks at its big cells
    if (sharp < 1.5) return texture(aux, t).xy;
    vec2 x = t * grid - 0.5, f = fract(x), c = floor(x) + 0.5;
    vec2 g = 1.0 - f, w0 = g * g * g / 6.0, w3 = f * f * f / 6.0;
    vec2 w1 = 2.0 / 3.0 - 0.5 * f * f * (2.0 - f), a = w0 + w1, b = 1.0 - a;
    vec2 p = (c - 1.0 + w1 / a) / grid, r = (c + 1.0 + w3 / b) / grid;
    return a.y * (a.x * texture(aux, p).xy + b.x * texture(aux, vec2(r.x, p.y)).xy)
         + b.y * (a.x * texture(aux, vec2(p.x, r.y)).xy + b.x * texture(aux, r).xy);
}
vec4 carried(out vec2 q) {
    vec2 v = texture(aux, uv).xy;
    v = speed(uv - dT(v * 0.5 * dt));                            // from the middle of the way: curves stay curves
    vec2 b = uv - dT(v * dt);
    vec4 d = sharp > 0.5 ? cubic(src, b, size) : texture(src, b);
    vec2 o = max(abs(b - 0.5) - 0.5, 0.0);
    if (o.x + o.y > 0.0) {                                          // what flows in is fresh, and never the same for long: no streaks
        vec2 far = b + 0.25 * vec2(sin(0.83 * time + 5.0 * uv.y), cos(0.71 * time + 5.0 * uv.x));
        d = mix(d, texture(aux2, mirror_uv(far)), clamp((o.x + o.y) * 200.0, 0.0, 1.0));
    }
    q = Q(uv);
    return d;
}
"""

INK_LIQUID = FLOW + EVENTS + CUBIC + _CARRY + """
void main() {
    vec2 q;
    vec4 d = carried(q);
    vec4 s = texture(aux2, uv);
    float k = 1.0 - exp(-rest * dt);
    d.rgb = mix(d.rgb, s.rgb, vec3(k, k, min(4.0 * k, 1.0)));
    d.a *= exp(-1.1 * dt);
    mat2 back;
    vec2 p = slice(q, back);
    for (int i = 0; i < 6; i++) {
        if (i >= n_ev) break;
        float r = length(p - ev[i].xy) / (ev[i].w * 1.15);
        if (r > 1.0) continue;
        float m = smoothstep(1.0, 0.72, r) * (1.0 - exp(-3.2 * ev[i].z));
        d.r = mix(d.r, evp[i].z * 2.4 + 1.0 * r, m);                                 // rings, as a drop of ink on water makes them
        d.g = mix(d.g, evp[i].z * 2.4 + 0.9 + 0.8 * (1.0 - r), m);
        d.b = mix(d.b, 1.0, m);
        d.a = mix(d.a, 1.0, m * (1.0 - r * r));
    }
    if (stream_ink > 0.0) {
        vec2 e = p - jet.xy;
        float r = length(e) / jet_width;
        float m = smoothstep(1.0, 0.5, r) * (1.0 - exp(-7.0 * stream_ink * dt));
        d.r = mix(d.r, jet_hue * 2.4 + 1.1 * r, m);
        d.g = mix(d.g, jet_hue * 2.4 + 1.2, m);
        d.b = mix(d.b, 1.0, m);
        d.a = mix(d.a, 0.8, m);
    }
    frag = any(isnan(d)) || any(isinf(d)) ? s : clamp(d, vec4(0.0), vec4(8.0));
}
"""

INK_SMOKE = FLOW + EVENTS + CUBIC + NEON + _CARRY + """
void main() {
    vec2 q;
    vec4 d = carried(q);
    vec4 s = texture(aux2, uv);
    d = mix(d, s, 1.0 - exp(-rest * dt));
    mat2 back;
    vec2 p = slice(q, back);
    for (int i = 0; i < 6; i++) {
        if (i >= n_ev) break;
        float r = length(p - ev[i].xy) / ev[i].w;
        if (r > 2.0) continue;
        float m = exp(-3.0 * r * r) * 2.6 * ev[i].z;
        d += vec4(spectrum(evp[i].z + 0.16 * r) * 1.15, 1.0) * m;
    }
    if (stream_ink > 0.0) {
        vec2 e = p - jet.xy;
        float m = exp(-dot(e, e) / (0.35 * jet_width * jet_width)) * 5.0 * stream_ink * dt;
        d += vec4(spectrum(jet_hue + 6.0 * length(e)) * 1.1, 1.0) * m;
    }
    d *= min(1.0, mix(1.0, 1.7 / max(d.a, 1.0e-3), smoothstep(1.7, 2.6, d.a)));
    frag = any(isnan(d)) || any(isinf(d)) ? s : clamp(d, vec4(0.0), vec4(8.0));
}
"""

# the inks of `liquid`, eight in a ring: two dark ones opposite each other, a warm and a cold family between them
INKS = """
vec3 ink(float x) {
    x = fract(x) * 8.0;
    vec3 c[9] = vec3[9](vec3(0.012, 0.006, 0.055), vec3(0.34, 0.01, 0.72), vec3(1.0, 0.03, 0.50), vec3(1.0, 0.56, 0.10),
                        vec3(0.05, 0.004, 0.06), vec3(0.01, 0.20, 0.78), vec3(0.03, 0.92, 0.78), vec3(0.10, 0.22, 0.95), vec3(0.012, 0.006, 0.055));
    int i = int(x);
    return mix(c[i], c[i + 1], smoothstep(0.1, 0.9, fract(x)));
}
"""

# the small light picture. liquid: rgb the inks' light, a the thickness. smoke: rgb the smoke's own light, a how much of the
# lamp's light still arrives through the smoke on its way (eight steps towards it).
LIGHT_LIQUID = INKS + """
uniform sampler2D src;
void main() {
    vec4 d = texture(src, uv);
    frag = vec4(ink(d.r) * (0.4 + 0.6 * d.a), d.b);
}
"""
LIGHT_SMOKE = FLOW + """
uniform sampler2D src;
void main() {
    vec4 d = texture(src, uv);
    vec2 to = dT(normalize(vec2(-0.55, 0.85))) * 0.075;
    float s = 0.0;
    for (int i = 1; i <= 8; i++) s += texture(src, uv + to * (float(i) + 0.1 * float(i * i))).a * (1.0 + 0.2 * float(i));
    frag = vec4(d.rgb, exp(-0.34 * s));
}
"""
BLUR = """
uniform sampler2D src;
uniform vec2 dir;
void main() {                                         // a gaussian of nine texels in five bilinear reads
    vec4 c = texture(src, uv) * 0.2270270270;
    c += (texture(src, uv + dir * 1.3846153846) + texture(src, uv - dir * 1.3846153846)) * 0.3162162162;
    c += (texture(src, uv + dir * 3.2307692308) + texture(src, uv - dir * 3.2307692308)) * 0.0702702703;
    frag = c;
}
"""
# a longer exposure for wild playing: part of the last picture stays, as moving light smears on a long exposed photograph. What rushes and
# flickers melts into trails; `hold` is 0 (nothing read, nothing changed) while it is played calmly.
HOLD = """
uniform sampler2D aux3;                              // the last picture, as it was shown
uniform float hold;
vec4 exposed(vec4 now, vec2 t) {
    if (hold <= 0.0) return now;
    float light = dot(to_enc(textureLod(aux3, t, 6.0)).rgb, vec3(0.3333));                          // how bright it is round here: fine lines on black stay crisp
    return mix(now, to_enc(textureLod(aux3, t, 0.0)), hold * smoothstep(0.10, 0.26, light));
}
"""

COPY = """
uniform sampler2D src;
void main() { frag = texture(src, uv); }
"""

HUE = """
vec3 turn_hue(vec3 c, float h) {                      // round the grey axis: every colour moves together, the brightness hardly
    float a = h * TAU, s = sin(a), k = cos(a);
    const vec3 g = vec3(0.57735);
    return max(c * k + cross(g, c) * s + g * dot(g, c) * (1.0 - k), 0.0);
}
"""

# the mandala: the picture is looked up in the first mirrored slice; `back` turns what was found there back
_FOLD = """
    mat2 back = mat2(1.0);
    if (u_symmetry > 1.5) {
        float w = TAU / u_symmetry;
        mat2 r = rot(-w * floor(atan(q.y, q.x) / w + 0.5));
        q = r * q;
        mat2 m = mat2(1.0, 0.0, 0.0, q.y < 0.0 ? -1.0 : 1.0);
        q = m * q;
        back = transpose(m * r);
    }
"""

SHOW_LIQUID = """
uniform sampler2D src;                               // the ink
uniform sampler2D aux;                               // the small light picture
uniform sampler2D aux2;                              // the velocity
uniform float u_thickness, u_color, u_symmetry;
uniform vec2 ink_size;
uniform float cheap;                                 // 1: two reads fewer (the lowest sizes)
""" + INKS + HUE + HOLD + """
float stand(vec4 d) {                                 // how high the surface stands: the ink's body, and a bead along every bright band
    return 0.50 * d.b + 0.15 * (0.5 - 0.5 * cos(d.r * 2.0 * TAU));
}
vec3 room(vec3 r) {                                   // what the gloss mirrors: a long soft window above, a low one to the side
    float a = smoothstep(0.42, 0.60, r.y) * (1.0 - smoothstep(0.74, 0.92, r.y)) * smoothstep(-0.70, -0.30, r.x) * (1.0 - smoothstep(0.15, 0.55, r.x));
    float b = smoothstep(0.55, 0.75, r.x) * smoothstep(-0.65, -0.25, r.y) * (1.0 - smoothstep(0.10, 0.45, r.y));
    return vec3(1.0, 0.97, 0.92) * a * 1.5 + vec3(0.30, 0.70, 1.0) * b * 0.8;
}
vec3 generate(vec2 q) {
""" + _FOLD + """
    float wide = ink_size.y > 700.0 ? 2.6 : 1.25;                                    // over a fine ink the slope is taken wider: no grain in the gloss
    vec2 t = from_q(q), e = wide / ink_size;
    float per = 1.25 / wide;
    vec4 d = texture(src, t);
    vec4 l = texture(src, t - vec2(e.x, 0.0)), r = texture(src, t + vec2(e.x, 0.0));
    vec4 b = texture(src, t - vec2(0.0, e.y)), u = texture(src, t + vec2(0.0, e.y));
    vec2 es = vec2(1.0 / aspect, 1.0) * 0.0062;
    vec4 g = texture(aux, t);
    vec2 ahead = vec2(texture(aux, t + vec2(es.x, 0.0)).a, texture(aux, t + vec2(0.0, es.y)).a), big = 2.0 * (ahead - g.a);
    if (cheap < 0.5) big = ahead - vec2(texture(aux, t - vec2(es.x, 0.0)).a, texture(aux, t - vec2(0.0, es.y)).a);
    float thin = length(vec2(r.r - l.r, u.r - b.r)) * per;                                 // how much colour changes within two cells
    float fine = clamp(1.5 - 9.0 * thin, 0.0, 1.0);                                   // bands thinner than the grid give no relief ...
    float melt = 0.8 * smoothstep(0.06, 0.32, thin);                                  // ... and run together into one colour.
    // bands that rush past a place blur there, as they would for an eye or a camera: without this a wild flow flickers
    float rush = abs(dot(texture(aux2, t).xy, vec2(r.r - l.r, u.r - b.r))) * ink_size.y * 0.4 * per; // bands a second
    float blur = smoothstep(0.3, 1.6, rush);
    fine *= 1.0 - 0.8 * blur;
    float k = ink_size.y * 0.055 * u_thickness * per;
    vec2 s = vec2(stand(r) - stand(l), stand(u) - stand(b)) * k * fine + big * 17.0 * u_thickness;
    s = back * s;
    s /= 1.0 + 0.35 * length(s);
    vec3 n = normalize(vec3(-s, 1.0));
    // through the surface: the layer below, bent
    vec2 bend = transpose(back) * n.xy;
    vec4 below = texture(src, t - vec2(bend.x / aspect, bend.y) * 0.045 * u_thickness);
    vec3 deep = mix(ink(below.g + 0.15), g.rgb, 0.8 * blur);
    vec3 top = mix(ink(d.r), vec3(0.16, 0.05, 0.42) + 0.25 * g.rgb, melt);
    top = mix(top, g.rgb * 1.25 + vec3(0.03, 0.01, 0.07), 0.9 * blur);
    float body = smoothstep(0.15, 0.85, d.b);
    vec3 col = mix(deep * 0.85, top, 0.35 + 0.6 * body);
    float lamp = clamp(dot(n, normalize(vec3(-0.45, 0.65, 0.62))), 0.0, 1.0);
    col *= 0.22 + 1.10 * lamp;
    col += top * d.a * 0.55 + g.rgb * 0.16;                                             // fresh ink glows, and lights what is near
    vec3 ray = reflect(vec3(0.0, 0.0, -1.0), n);
    float edge = pow(1.0 - n.z, 3.0);
    col = turn_hue(col, u_color);
    col += room(ray) * (0.45 + 0.55 * edge) * (1.0 - 0.6 * blur) + turn_hue(ink(d.r + 0.35 + n.x * 0.3), u_color) * edge * 0.8;
    return exposed(vec4(col, 1.0), uv).rgb;
}
"""

SHOW_SMOKE = """
uniform sampler2D src;                               // the smoke
uniform sampler2D aux;                               // the small light picture
uniform float u_thickness, u_color, u_symmetry;
uniform vec2 ink_size;
uniform float cheap;                                 // 1: two reads fewer (the lowest sizes)
""" + HUE + """
vec3 generate(vec2 q) {
    vec2 q0 = q;
""" + _FOLD + """
    vec2 t = from_q(q), e = 2.5 / ink_size, es = vec2(1.0 / aspect, 1.0) * 0.013;
    vec4 d = texture(src, t), g = texture(aux, t);
    vec2 fine = vec2(texture(src, t + vec2(e.x, 0.0)).a - texture(src, t - vec2(e.x, 0.0)).a,
                     texture(src, t + vec2(0.0, e.y)).a - texture(src, t - vec2(0.0, e.y)).a);
    const vec3 one = vec3(0.6);
    float body = dot(g.rgb, one);
    vec2 ahead = vec2(dot(texture(aux, t + vec2(es.x, 0.0)).rgb, one), dot(texture(aux, t + vec2(0.0, es.y)).rgb, one)), big = 2.0 * (ahead - body);
    if (cheap < 0.5) big = ahead - vec2(dot(texture(aux, t - vec2(es.x, 0.0)).rgb, one), dot(texture(aux, t - vec2(0.0, es.y)).rgb, one));
    vec2 s = back * (big * 11.9 + fine * ink_size.y * 0.0040);
    s /= 1.0 + 0.5 * length(s);
    vec3 n = normalize(vec3(-s, 0.7));
    vec3 c = d.rgb / max(max(d.r, max(d.g, d.b)), 0.02);                                 // the pure colour, however thick it is
    c = mix(c, c * c, 0.55);
    float cover = 1.0 - exp(-4.5 * u_thickness * d.a);
    float key = 0.5 + 0.5 * dot(n, normalize(vec3(-0.5, 0.75, 0.30)));                   // wrapped: smoke has no hard shadow side
    float fill = 0.5 + 0.5 * dot(n, normalize(vec3(0.75, -0.6, 0.2)));
    float open = g.a;
    vec3 lit = c * (0.10 + 2.9 * key * key * open) + (0.5 * turn_hue(c, 0.12) + vec3(0.05, 0.02, 0.22)) * fill * fill * 0.5 * (1.0 - 0.6 * open);
    lit *= 0.16 + 1.25 * smoothstep(0.0, 1.1, d.a);                                      // thin smoke is faint, a thick billow is bright
    float fresh = smoothstep(0.7, 1.6, d.a);
    lit += (c * 1.1 + 0.04) * fresh * (0.25 + 0.75 * key * open);
    vec3 far = mix(vec3(0.010, 0.004, 0.040), vec3(0.030, 0.006, 0.075), 0.5 + 0.5 * q0.y);
    vec3 col = far * (1.0 - cover) + lit * cover + g.rgb * 0.38;
    col = turn_hue(col, u_color);
    float m = max(col.r, max(col.g, col.b));                                            // brightness levels off, the colour stays
    return col * (1.0 - exp(-1.7 * m)) / max(m, 1.0e-4) + 0.10 * smoothstep(1.2, 3.0, m);
}
"""

# ---------------------------------------------------------------------------------------------------- ripples
# the water's height now (r) and a step ago (g). Steps have a fixed length, so the rings run the same at any frame rate.
WAVE = FLOW + EVENTS + """
uniform sampler2D src;
uniform vec2 grid;
uniform float shore;                                 // what a step keeps right at the edge: rings run out of the picture, they do not come back
uniform float k2, keep, dip;                         // (speed * step / cell) squared; what a step keeps; the stream's dipping
void main() {
    vec2 h = 1.0 / grid;
    vec2 c = texture(src, uv).xy;
    vec2 n = texture(src, uv - vec2(h.x, 0.0)).xy + texture(src, uv + vec2(h.x, 0.0)).xy
           + texture(src, uv - vec2(0.0, h.y)).xy + texture(src, uv + vec2(0.0, h.y)).xy - 4.0 * c;
    float v = (c.x - c.y) + 0.06 * (n.x - n.y);      // the smallest wrinkles die first
    float y = c.x + v * keep + k2 * n.x - 0.00012 * c.x;
    vec2 q = Q(uv);
    for (int i = 0; i < 6; i++) {
        if (i >= n_ev) break;
        float r = length(q - ev[i].xy) / ev[i].w;
        if (r < 3.0) y += ev[i].z * (1.0 - r * r) * exp(-r * r);                     // the middle down, up around it: no water is lost
    }
    if (dip != 0.0) {
        float r = length(q - jet.xy) / 0.06;
        y += dip * (1.0 - r * r) * exp(-r * r);
    }
    float rim = 2.0 * min(min(uv.x, 1.0 - uv.x) * asp, min(uv.y, 1.0 - uv.y));
    y = clamp(y * mix(shore, 1.0, smoothstep(0.0, 0.25, rim)), -1.5, 1.5);
    frag = vec4(isnan(y) ? 0.0 : y, c.x, 0.0, 1.0);
}
"""

# the slope (rg) and the curvature (b) of the water, between the last two steps
SLOPE = """
uniform sampler2D src;
uniform vec2 grid;
uniform float between;
float H(vec2 t) { vec2 h = texture(src, t).xy; return mix(h.y, h.x, between); }
void main() {
    vec2 h = 1.0 / grid;
    float l = H(uv - vec2(h.x, 0.0)), r = H(uv + vec2(h.x, 0.0)), b = H(uv - vec2(0.0, h.y)), t = H(uv + vec2(0.0, h.y));
    frag = vec4(vec2(r - l, t - b) * 0.25 * grid.y, (l + r + b + t - 4.0 * H(uv)) * 0.25 * grid.y * grid.y, 1.0);
}
"""

FX_RIPPLES = HOLD + """
uniform float u_thickness, u_shine;
uniform vec2 grid;                                   // the water's cells
uniform float calm;                                  // much at once: each ring bends a little less, or the picture would flicker
uniform float rich;                                  // 1: the colours bend by different amounts, as in real water
vec4 water(vec2 t) {                                 // through a cubic B-spline: smooth rings from a small picture
    vec2 x = t * grid - 0.5, f = fract(x), c = floor(x) + 0.5;
    vec2 g = 1.0 - f, w0 = g * g * g / 6.0, w3 = f * f * f / 6.0;
    vec2 w1 = 2.0 / 3.0 - 0.5 * f * f * (2.0 - f), a = w0 + w1, b = 1.0 - a;
    vec2 p = (c - 1.0 + w1 / a) / grid, r = (c + 1.0 + w3 / b) / grid;
    return a.y * (a.x * texture(aux, p) + b.x * texture(aux, vec2(r.x, p.y))) + b.y * (a.x * texture(aux, vec2(p.x, r.y)) + b.x * texture(aux, r));
}
vec4 effect(vec4 c, vec2 t) {
    vec4 w = water(t);
    w *= calm;
    vec2 s = w.xy * 1.9 / (1.0 + 0.75 * length(w.xy));                                  // near the drop it levels off: the ring still bends far out
    vec2 d = -s * vec2(0.5 / aspect, 0.5) * 0.17 * u_thickness;
    vec4 o = SRC(mirror_uv(t + d));
    if (rich > 0.5) {
        vec2 a = d * 0.88, b = d * 1.12;
        o.r = SRC(mirror_uv(t + a)).r;
        o.b = SRC(mirror_uv(t + b)).b;
    }
    float on = smoothstep(0.0, 0.05, length(s));
    vec3 n = normalize(vec3(-s * 0.9, 1.0));
    o.rgb *= 1.0 + (clamp(-w.z * 0.016, -0.45, 0.8) + 0.30 * dot(s, vec2(-0.5, 0.8))) * u_thickness * on;                // crests gather the light, hollows spread it
    float up = pow(max(dot(n, normalize(vec3(-0.34, 0.50, 0.80))), 0.0), 60.0);
    float side = pow(max(dot(n, normalize(vec3(0.52, -0.22, 0.82))), 0.0), 40.0);
    o.rgb += (vec3(1.0, 0.97, 0.92) * up * 0.9 + vec3(0.25, 0.65, 1.0) * side * 0.45) * u_shine * on * min(1.0, 0.12 * o.a + 1.4 * max(o.r, max(o.g, o.b)));      // (a gloss on black would be a grey smear)
    return exposed(o, t);
}
"""

# ---------------------------------------------------------------------------------------------------- apart and together
# melting: how far the picture at each place has been carried from home (rg, in q). It goes with the flow and pulls itself back.
CARRIED = FLOW + """
uniform sampler2D src;
uniform sampler2D aux;                               // velocity
uniform float dt, home;
void main() {
    vec2 v = texture(aux, uv).xy;
    v = texture(aux, uv - dT(v * 0.5 * dt)).xy;
    vec2 d = (texture(src, uv - dT(v * dt)).xy + v * dt) * exp(-home * dt);
    if (any(isnan(d)) || any(isinf(d))) d = vec2(0.0);
    frag = vec4(clamp(d, vec2(-4.0), vec2(4.0)), 0.0, 1.0);
}
"""

# pieces: one texel a piece: how far it is from home (rg) and how fast it goes (ba). A spring takes it home, exactly.
PIECES = FLOW + EVENTS + """
uniform sampler2D src;
uniform sampler2D aux;                               // velocity
uniform vec2 cells;                                  // pieces across (two triangles to a cell) and up
uniform float dt, pull;                              // the spring's own speed, turns of 1 / s
void main() {
    vec2 id = floor(uv * cells);
    vec2 q = Q((id + 0.5) / cells);
    vec4 s = texture(src, uv);
    float light = hash12(id + 7.7);
    light = 0.18 + 1.1 * light * light;              // some pieces are lighter and fly further, many only stir
    vec2 at = q + s.xy, v = texture(aux, T(at)).xy;
    s.zw += (v * light * 1.3 - s.zw) * (1.0 - exp(-3.0 * length(v) * dt));
    for (int i = 0; i < 6; i++) {
        if (i >= n_ev) break;
        vec2 d = at - ev[i].xy;
        float r = length(d);
        float a = 6.2831853 * hash12(id + 3.1);
        s.zw += (d / max(r, 0.05) * 1.4 + 0.5 * vec2(cos(a), sin(a))) * light * ev[i].z * 1.25 * exp(-r * r / (ev[i].w * ev[i].w * 2.2));
    }
    float w = pull * dt;                             // critically damped, solved for the whole step: no step is too long
    vec2 b = s.zw + s.xy * pull;
    float e = exp(-w);
    vec2 o = (s.xy + b * dt) * e;
    s.zw = (s.zw - b * w) * e;
    s.xy = o;
    if (any(isnan(s)) || any(isinf(s))) s = vec4(0.0);
    frag = clamp(s, vec4(-4.0), vec4(4.0));
}
"""

# each piece is a splinter of the picture: a triangle of a crooked grid. The corners belong to the grid, so at home they close without a gap.
PIECES_VERTEX = """
#version 330
uniform sampler2D aux;
uniform vec2 cells;
uniform float aspect, depth;
out vec2 at;
out vec3 edge;
flat out vec2 turned;                                // how much it is lit by the way it leans; how far it is from home
float h12(vec2 p) { vec3 a = fract(vec3(p.xyx) * 0.1031); a += dot(a, a.yzx + 33.33); return fract((a.x + a.y) * a.z); }
vec2 corner(vec2 c) {
    vec2 j = (vec2(h12(c + 1.3), h12(c + 8.9)) - 0.5) * 0.72;
    j *= step(vec2(0.5), c) * step(c, cells * vec2(1.0) - 0.5);
    return ((c + j) / cells * 2.0 - 1.0) * vec2(aspect, 1.0);
}
void main() {
    int n = gl_InstanceID / 2, side = gl_InstanceID - 2 * n, w = int(cells.x);
    vec2 id = vec2(n - (n / w) * w, n / w);
    bool lean = h12(id + 5.5) > 0.5;                 // which way the cell is cut
    vec2 a = corner(id + (lean ? vec2(0, 0) : vec2(1, 0))), b = corner(id + (lean ? vec2(1, 1) : vec2(0, 1)));
    vec2 c = corner(id + (lean ? (side == 0 ? vec2(1, 0) : vec2(0, 1)) : (side == 0 ? vec2(0, 0) : vec2(1, 1))));
    vec2 p = gl_VertexID == 0 ? a : gl_VertexID == 1 ? b : c;
    edge = vec3(gl_VertexID == 0, gl_VertexID == 1, gl_VertexID == 2);
    vec2 mid = (a + b + c) / 3.0;
    vec2 off = texelFetch(aux, ivec2(id), 0).xy;
    float far = length(off), r = h12(id + 40.0 * float(side) + 2.2), r2 = h12(id + 40.0 * float(side) + 6.1);
    off *= 0.85 + 0.3 * r2;                          // the two halves of a cell part too
    float swing = 1.0 - exp(-far * 1.4);                                                         // they tumble slowly, and never spin
    float turn = swing * (1.0 + 2.2 * r) * depth, roll = swing * (r2 - 0.5) * 2.4;
    float x = 6.2831853 * r2;
    vec3 k = vec3(cos(x), sin(x), 0.0), l = vec3(p - mid, 0.0);
    vec3 m = l * cos(turn) + cross(k, l) * sin(turn) + k * dot(k, l) * (1.0 - cos(turn));       // turned about an axis in its plane
    m.xy = mat2(cos(roll), sin(roll), -sin(roll), cos(roll)) * m.xy;
    vec3 nrm = vec3(k.y, -k.x, 0.0) * sin(turn) + vec3(0.0, 0.0, cos(turn));
    float z = m.z + depth * 0.7 * far * (0.3 + r);
    vec2 q = p + off + (m.xy - l.xy);
    q += (q * z * 0.45) / max(1.0 - 0.45 * z, 0.35);                                             // nearer is bigger
    turned = vec2(dot(nrm * sign(nrm.z + 1.0e-6), vec3(-0.45, 0.60, 0.66)) - 0.66, far);
    at = vec2(p.x / aspect, p.y) * 0.5 + 0.5;
    gl_Position = vec4(q.x / aspect, q.y, 0.0, 1.0);
}
"""
PIECES_FRAGMENT = """
#version 330
in vec2 at;
in vec3 edge;
flat in vec2 turned;
out vec4 frag;
uniform sampler2D src;
uniform vec3 rim;
void main() {
    vec4 c = texture(src, at);
    float e = min(edge.x, min(edge.y, edge.z)), fw = max(fwidth(e), 1.0e-5);
    float away = smoothstep(0.0, 0.25, turned.y), parted = smoothstep(0.0, 0.03, turned.y);
    float a = min(1.0, 1.6 * max(c.r, max(c.g, c.b)) + 0.03 * c.a);                            // glass shines where there is picture on it
    c.rgb *= 1.0 + turned.x * 0.8 * away;
    c.rgb += pow(max(turned.x + 0.70, 0.0), 14.0) * 0.8 * away * a;                             // a glint when it faces the lamp
    c.rgb += rim * (1.0 - smoothstep(0.0, 1.0, e / max(fw * 1.8, 0.02))) * parted * a;
    float cut = mix(1.0, smoothstep(0.0, 1.0, e / fw), parted);                                    // soft edges once they part
    frag = vec4(c.rgb, c.a) * cut;
}
"""

FX_APART = HOLD + """
uniform float melting;                               // 1: carried like ink; 0: pieces, drawn already
uniform vec2 grid;
vec2 off_at(vec2 t) {
    vec2 x = t * grid - 0.5, f = fract(x), c = floor(x) + 0.5;
    vec2 g = 1.0 - f, w0 = g * g * g / 6.0, w3 = f * f * f / 6.0;
    vec2 w1 = 2.0 / 3.0 - 0.5 * f * f * (2.0 - f), a = w0 + w1, b = 1.0 - a;
    vec2 p = (c - 1.0 + w1 / a) / grid, r = (c + 1.0 + w3 / b) / grid;
    return a.y * (a.x * texture(aux, p).xy + b.x * texture(aux, vec2(r.x, p.y)).xy) + b.y * (a.x * texture(aux, vec2(p.x, r.y)).xy + b.x * texture(aux, r).xy);
}
vec4 effect(vec4 c, vec2 t) {
    if (melting < 0.5) {                             // the pieces, over a dim glow of the whole: the gaps are never holes
        vec4 p = to_enc(texture(aux, t));
        return exposed(p + c * 0.42 * (1.0 - clamp(max(p.a, max(p.r, max(p.g, p.b))), 0.0, 1.0)), t);
    }
    return exposed(SRC(mirror_uv(t - off_at(t) * vec2(0.5 / aspect, 0.5))), t);
}
"""
