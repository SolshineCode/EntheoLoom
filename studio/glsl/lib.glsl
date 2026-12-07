// Loop Studio shared GLSL library. Included after the prelude (uniforms u_res, u_phase, u_seed, u_palette, u_prev,
// u_step_beats and one p_<name> per look parameter) and before the look's own source.
//
// Everything here is standard published maths, written for this project:
//   hashes: "Hash without Sine" (Dave Hoskins, 2014, MIT), integer-free so they behave the same on every GPU;
//   noise: gradient noise with Perlin's quintic fade (Perlin 2002) in 4D, so a 2D field can move on a circle
//          through the extra two dimensions and return to itself (the looping noise trick);
//   distance functions: the 2D signed distances catalogued by Inigo Quilez (circle, segment, box, regular polygon,
//          equilateral triangle, hexagon);
//   anti-aliasing: coverage from a distance over one pixel; filtered grid lines that fade to their mean coverage once
//          a line gets thinner than a pixel (as in mip-mapped or box-filtered grids);
//   mappings: polar, kaleidoscope (mirror fold), tunnel (angle, 1/r), ground plane (perspective divide).
//
// Loop rules for anything time-like: use u_phase multiplied by a WHOLE number of cycles (the p_ rate parameters
// already are whole cycles per loop). Never use a fractional multiple of u_phase.

#define PI 3.14159265358979
#define TAU 6.28318530717959

// ------------------------------------------------------------------ pixel and phase helpers
#define PX720 (2.0 / 720.0)                             // one pixel of a 720p frame: sizes stay the same at any resolution
float px() { return 2.0 / u_res.y; }                       // one pixel in look units (p spans -1..1 vertically)
float ang(float cycles) { return TAU * u_phase * cycles; } // angle after `cycles` whole turns per loop
float cyc(float cycles) { return u_phase * cycles; }       // 0 .. cycles over the loop (use with fract / mod)
float wave(float cycles, float offset) { return 0.5 + 0.5 * cos(TAU * (u_phase * cycles + offset)); }
float swave(float cycles, float offset) { return sin(TAU * (u_phase * cycles + offset)); }

mat2 rot(float a) { float c = cos(a), s = sin(a); return mat2(c, s, -s, c); }   // counter-clockwise by a

// ------------------------------------------------------------------ hashes (Hoskins), seeded variants add u_seed
float hash11(float p) { p = fract(p * 0.1031); p *= p + 33.33; p *= p + p; return fract(p); }
float hash12(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
float hash13(vec3 p3) { p3 = fract(p3 * 0.1031); p3 += dot(p3, p3.zyx + 31.32); return fract((p3.x + p3.y) * p3.z); }
vec2 hash22(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973)); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.xx + p3.yz) * p3.zy); }
vec3 hash32(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973)); p3 += dot(p3, p3.yxz + 33.33); return fract((p3.xxy + p3.yzz) * p3.zyx); }
vec4 hash44(vec4 p4) { p4 = fract(p4 * vec4(0.1031, 0.1030, 0.0973, 0.1099)); p4 += dot(p4, p4.wzxy + 33.33); return fract((p4.xxyz + p4.yzzw) * p4.zywx); }
float shash12(vec2 p) { return hash12(p + u_seed.xy); }
vec2 shash22(vec2 p) { return hash22(p + u_seed.zw); }
vec3 shash32(vec2 p) { return hash32(p + u_seed.yz); }
float shash11(float p) { return hash11(p + u_seed.x); }

// ------------------------------------------------------------------ noise
// 4D gradient noise, roughly -1..1.
float gnoise4(vec4 p) {
    vec4 i = floor(p);
    vec4 f = p - i;
    vec4 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float n = 0.0;
    for (int c = 0; c < 16; c++) {
        vec4 o = vec4(float(c & 1), float((c >> 1) & 1), float((c >> 2) & 1), float((c >> 3) & 1));
        vec4 g = hash44(i + o) * 2.0 - 1.0;
        vec4 w = mix(1.0 - u, u, o);
        n += w.x * w.y * w.z * w.w * dot(g, f - o);
    }
    return n * 1.9;
}

// A 2D field that loops: the extra two coordinates go round a circle `cycles` whole times per loop.
float lnoise(vec2 p, float cycles, float radius) {
    float a = ang(cycles);
    return gnoise4(vec4(p + u_seed.xy, radius * cos(a) + u_seed.z, radius * sin(a) + u_seed.w));
}

// Fractal sum of looping noise; every octave loops with the same whole number of cycles.
float lfbm(vec2 p, float cycles, float radius, int octaves) {
    float s = 0.0, a = 0.5, norm = 0.0;
    mat2 m = mat2(1.6, 1.2, -1.2, 1.6);
    for (int k = 0; k < 8; k++) {
        if (k >= octaves) break;
        s += a * lnoise(p + float(k) * 7.31, cycles, radius);
        norm += a;
        p = m * p;
        a *= 0.5;
    }
    return s / norm;
}

// Noise on a torus: periodic in both a and z (period 1 each), for tunnel walls (angle x depth). Ra and Rz set the
// feature count around and along. Moving z by whole numbers per loop closes the loop.
float tnoise(float a, float z, float Ra, float Rz) {
    vec2 ca = Ra * vec2(cos(TAU * a), sin(TAU * a)) / TAU;
    vec2 cz = Rz * vec2(cos(TAU * z), sin(TAU * z)) / TAU;
    return gnoise4(vec4(ca + u_seed.xy, cz + u_seed.zw));
}

// ------------------------------------------------------------------ palettes
// Palette lookup: a cyclic gradient in a repeat-wrapped texture, so pal(t + k) == pal(t) for whole k.
vec3 pal(float t) { return texture(u_palette, vec2(fract(t), 0.5)).rgb; }
// The palette as the loop sees it: shifted by p_pal_rate whole cycles over the loop.
vec3 palc(float t) { return pal(t + u_phase * p_pal_rate); }

// ------------------------------------------------------------------ polar, folds, mappings
vec2 polar(vec2 p) { return vec2(length(p), atan(p.y, p.x)); }

// Mirror fold into one wedge of a kaleidoscope with n mirrored pairs (2n wedges in all). Distances are preserved.
vec2 kfold(vec2 p, float n) {
    float w = PI / n;
    float a = atan(p.y, p.x);
    a = mod(a + w, 2.0 * w) - w;
    a = abs(a);
    return length(p) * vec2(cos(a), sin(a));
}

// Rotational repeat: n copies around the centre, no mirror. Distances are preserved.
vec2 krep(vec2 p, float n) {
    float w = TAU / n;
    float a = atan(p.y, p.x);
    a = mod(a + 0.5 * w, w) - 0.5 * w;
    return length(p) * vec2(cos(a), sin(a));
}

// Index of the rotational copy krep would map p into (0 .. n-1).
float krep_id(vec2 p, float n) {
    float w = TAU / n;
    return mod(floor((atan(p.y, p.x) + 0.5 * w) / w), n);
}

// Tunnel mapping: x = angle as 0..1 around, y = depth 1/r (grows toward the centre).
vec2 tunnel(vec2 p) { return vec2(atan(p.y, p.x) / TAU + 0.5, 1.0 / max(length(p), 1e-4)); }

// Ground plane seen from height h with the horizon at screen height hy: (world x, world z, 1 below the horizon).
vec3 ground(vec2 p, float hy, float h) {
    float dy = hy - p.y;
    float z = h / max(dy, 1e-4);
    return vec3(p.x * z, z, step(1e-4, dy));
}

// A flat figure on a plane tilted by ax (about the screen x axis) then ay (about y), seen by a pinhole camera at
// distance cam: returns (plane x, plane y, 1 where the plane is in front of the camera). Untilted it is the identity.
vec3 plane_tilt(vec2 p, float ax, float ay, float cam) {
    float cx = cos(ax), sx = sin(ax), cy = cos(ay), sy = sin(ay);
    mat3 R = mat3(1.0, 0.0, 0.0, 0.0, cx, sx, 0.0, -sx, cx) * mat3(cy, 0.0, -sy, 0.0, 1.0, 0.0, sy, 0.0, cy);
    vec3 n = R * vec3(0.0, 0.0, 1.0), e1 = R * vec3(1.0, 0.0, 0.0), e2 = R * vec3(0.0, 1.0, 0.0);
    vec3 ro = vec3(0.0, 0.0, -cam), rd = vec3(p, cam);
    float den = dot(rd, n);
    float t = -dot(ro, n) / (abs(den) < 1e-5 ? 1e-5 : den);
    vec3 h = ro + t * rd;
    return vec3(dot(h, e1), dot(h, e2), step(0.0, t));
}

// ------------------------------------------------------------------ signed distances (Quilez)
float sd_circle(vec2 p, float r) { return length(p) - r; }
float sd_ring(vec2 p, float r) { return abs(length(p) - r); }
float sd_segment(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h);
}
float sd_box(vec2 p, vec2 b) { vec2 d = abs(p) - b; return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0); }
float sd_tri(vec2 p, float r) {           // equilateral triangle, point up, circumradius about r
    const float k = 1.7320508;
    p.x = abs(p.x) - r;
    p.y = p.y + r / k;
    if (p.x + k * p.y > 0.0) p = vec2(p.x - k * p.y, -k * p.x - p.y) / 2.0;
    p.x -= clamp(p.x, -2.0 * r, 0.0);
    return -length(p) * sign(p.y);
}
float sd_ngon(vec2 p, float r, float n) { // regular n-gon with circumradius r, a vertex pointing up
    float an = PI / n;
    float a = atan(p.x, p.y);
    float bn = mod(a + an, 2.0 * an) - an;
    vec2 q = length(p) * vec2(cos(bn), abs(sin(bn)));
    q -= r * vec2(cos(an), sin(an));
    q.y += clamp(-q.y, 0.0, r * sin(an));
    return length(q) * sign(q.x);
}
float sd_hex(vec2 p, float r) {           // hexagon with inradius r, flat top
    const vec3 k = vec3(-0.866025404, 0.5, 0.577350269);
    p = abs(p);
    p -= 2.0 * min(dot(k.xy, p), 0.0) * k.xy;
    p -= vec2(clamp(p.x, -k.z * r, k.z * r), r);
    return length(p) * sign(p.y);
}

// ------------------------------------------------------------------ anti-aliasing
// Coverage of the inside (d < 0) of a shape whose distance d is in look units (1 pixel = px()).
float fill(float d) { float w = 0.75 * px(); return 1.0 - smoothstep(-w, w, d); }
// A line of half width hw along the zero set of d (d in look units).
float aa_line(float d, float hw) { return fill(abs(d) - hw); }
// Same, for distances in a warped space: the pixel footprint comes from the screen derivative of d.
float fillw(float d) { float w = max(fwidth(d), 1e-6) * 0.75; return 1.0 - smoothstep(-w, w, d); }
float aa_linew(float d, float hw) { return fillw(abs(d) - hw); }
// Soft glow that falls off with distance (k is the glow radius).
float glow(float d, float k) { return k * k / (k * k + d * d); }

// Filtered periodic line: lines of half width hw (fraction of the period) at every whole x. x must be a smooth
// (unwrapped) coordinate so its derivative is meaningful. Fades to the mean coverage 2*hw when the period gets
// smaller than a few pixels, so receding grids and tunnel centres do not shimmer.
float gridline(float x, float hw) {
    float w = max(fwidth(x), 1e-6);
    float d = abs(fract(x + 0.5) - 0.5);
    float l = 1.0 - smoothstep(hw - 0.75 * w, hw + 0.75 * w, d);
    return mix(l, 2.0 * hw, smoothstep(0.15, 0.6, w));
}

// Same, with the footprint w (change of x across one pixel) given by the caller. Use it when x contains an angle:
// atan jumps by a whole turn on one ray and fwidth would spike there.
float gridline_fw(float x, float hw, float w) {
    w = max(w, 1e-6);
    float d = abs(fract(x + 0.5) - 0.5);
    float l = 1.0 - smoothstep(hw - 0.75 * w, hw + 0.75 * w, d);
    return mix(l, 2.0 * hw, smoothstep(0.15, 0.6, w));
}

// Footprint of the angle atan(q.y, q.x) / TAU (turns per pixel) without the jump on the wrap ray.
float fw_turns(vec2 q) {
    vec2 dx = dFdx(q), dy = dFdy(q);
    vec2 t = vec2(-q.y, q.x) / max(dot(q, q), 1e-8);       // gradient of the angle
    return (abs(dot(t, dx)) + abs(dot(t, dy))) / TAU;
}

// How much detail survives at a coordinate scale: 1 while one period covers many pixels, 0 when under ~2 pixels.
float detail(float x) { return 1.0 - smoothstep(0.2, 0.6, fwidth(x)); }

// ------------------------------------------------------------------ feedback
// The previous frame (feedback looks only). Outside the picture is black.
vec3 prev(vec2 uv) {
    if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) return vec3(0.0);
    return texture(u_prev, uv).rgb;
}
// Look coordinates to texture coordinates (inverse of the p mapping in main).
vec2 p_to_uv(vec2 p) { return vec2(p.x * u_res.y / u_res.x, p.y) * 0.5 + 0.5; }
