"""Light body and Crystal: the light of a body that seems to be made of light. GLSL text and the palette; no meshes, no passes, no uniforms.

Put GLSL into a fragment shader (after its #version line), fill a LightBody for the spot and add up what comes back:

    LightBody b = lb_spot(P, N, V);            // everything unknown at its quiet default
    b.way = direction_of_the_form;             // its LENGTH, 0..1, says how sure it is: veins fade into the round body where it drops
    b.along = a; b.inner = i;                  // 0..1 along a line of the mesh's own (root to tip), 0..1 how near the spot is to it
    b.heart = h;                               // 0..1, how near it is to the light in its heart (a flower's throat, a skull's hollow)
    b.span = 1.;                               // how far through the colours it goes from root to tip; .3 stays with gold and crimson
    b.px = size_of_a_pixel;                    // in the thing's own coordinates: what is finer than two of them fades out and does not flicker
    vec3 light = lb_body(b, age) + lb_veins(b, age);

or in one call, lightbody(P, N, V, along, inner, age).

The rules, which hold for every function here:
  * linear light, 0..1 each, no gamma and no bend: the caller glows, bends and dithers (lb_dither);
  * `age` is a PHASE from outside, 1.0 = once round (tied to a breath or a bar). Nothing here knows the time, so a freeze, a pause or a new tempo never jumps;
  * exactly 0 where there is nothing: a spot with N = 0 is black.
P is the place in the thing's own coordinates, about 1 in size; V points from the spot to the eye."""

GOLD, BLUE, ROSE = (1.0, 0.82, 0.45), (0.55, 0.80, 1.0), (0.75, 0.35, 0.90)      # structure; the finest lines; depth


def _v(c):
    return "vec3({:.4f}, {:.4f}, {:.4f})".format(*c)


GLSL = """
const vec3 LB_GOLD = """ + _v(GOLD) + """, LB_BLUE = """ + _v(BLUE) + """, LB_ROSE = """ + _v(ROSE) + """;
struct LightBody { vec3 at, n, v, way; float along, inner, heart, thick, bend, shade, px, span; };

LightBody lb_spot(vec3 P, vec3 N, vec3 V) { return LightBody(P, N, V, vec3(0.), 0., 0., 0., .5, 0., 1., .002, 1.); }
float lb_hash(vec3 p) { p = fract(p * vec3(.1031, .1030, .0973)); p += dot(p, p.yxz + 33.33); return fract((p.x + p.y) * p.z); }
float lb_wave(float x) { float s = .5 + .5 * cos(6.2831853 * x); return s * s * s; }
float lb_surge(float x) { x = fract(x); return exp(-26. * x * x) + exp(-90. * (1. - x) * (1. - x)); }  // comes quickly, goes slowly                 // one soft swell a round

// from the root of a thing (0) to its tips (1)
vec3 lb_hue(float a) {
    a = clamp(a, 0., 1.);
    vec3 r = mix(vec3(1., .40, .16), vec3(.95, .16, .42), smoothstep(0., .28, a));
    r = mix(r, vec3(.46, .13, .92), smoothstep(.2, .58, a));
    return mix(r, vec3(.10, .42, 1.), smoothstep(.55, 1., a));
}

// a line x away (same unit as px and wide): a clear core and two widths of glow; thinner than a pixel it grows dimmer, not thinner
float lb_line(float x, float px, float wide) {
    float w = max(wide, px), d = abs(x);
    float core = (1. - smoothstep(w - .75 * px, w + .75 * px, d)) * min(wide / px, 1.);
    return core * .72 + .2 * exp(-d * d / (9. * w * w)) * min(wide / px, 1.) + .08 * exp(-d / (7. * w)) * min(wide / px, 1.);
}

// the body itself: glass with light in it. Thin places let light through, thick ones keep it deep inside; shells follow the form; the rim is bright and narrow
vec3 lb_body(LightBody b, float age) {
    float l = dot(b.n, b.n);
    if (l < .01) return vec3(0.);
    vec3 n = b.n / sqrt(l), v = normalize(b.v);
    float f = clamp(abs(dot(n, v)), 0., 1.), e = 1. - f;
    float through = exp(-7. * max(b.thick, 0.)), ridge = clamp(b.bend * .04, 0., 1.);
    float shell = 0.;
    for (int i = 1; i <= 3; i++) {                                    // three shells below the skin, seen where the eye grazes them
        float at = 1. - .26 * float(i) + .035 * sin(6.2831853 * age + 2.1 * float(i));
        float w = .05 + 1.5 * fwidth(e);
        shell += exp(-pow((e - at) / w, 2.)) * (.55 - .13 * float(i));
    }
    vec3 K = normalize(vec3(-.45, .75, .5)), S = normalize(vec3(.9, -.1, .15)), B = normalize(vec3(.35, .45, -.8));
    float key = pow(max(dot(n, K), 0.), 3.5), side = pow(max(dot(n, S), 0.), 3.);
    float sheen = 0., way = length(b.way);                            // light on silk: stretched along the form, never a spot. Without a direction there is none
    if (way > .02) { float t = dot(b.way / way, normalize(K + v)); sheen = pow(max(1. - t * t, 0.), 9.) * smoothstep(-.1, .9, dot(n, K)) * min(way, 1.); }
    float back = pow(max(dot(-n, B) * .5 + .5, 0.), 3.) * through;      // a lamp behind it: thin places glow where they face away from it
    float sh = b.shade * b.shade * b.shade, h = b.heart * b.heart;
    vec3 skin = lb_hue(b.along * b.span);                                      // warm at the root, violet in the middle, blue at the tips
    vec3 c = skin * (.0012 + .0035 * sh + .003 * through);                                   // the deep of it, nearly night
    c += skin * (.030 * back + .075 * key * sh) * (.4 + .6 * through);
    c += mix(vec3(1., .34, .10), LB_GOLD, h) * h * h * (.10 + .55 * through) * (.35 + .65 * b.shade);  // the light in its heart
    c += LB_BLUE * side * .012 * sh + skin * sheen * .05 * sh;
    c += mix(skin, LB_BLUE, .4) * shell * .022 * (.3 + .7 * b.shade);
    c += mix(LB_BLUE, skin, 1. - .75 * clamp(b.span, 0., 1.)) * (pow(e, 7.) * .70 + pow(e, 3.5) * .035) * (.25 + .75 * b.shade);
    c += LB_GOLD * ridge * .03 * sh;
    c *= 1. - .6 * b.inner;                                           // a line lies in a dark furrow of its own
    return min(c, vec3(1.));
}

// three scales of lines across the round of the form, for a thing that has no lines of its own
vec3 lb_veins(LightBody b, float age) {
    float sure = clamp(length(b.way), 0., 1.);
    if (sure < .02 || dot(b.n, b.n) < .01) return vec3(0.);
    vec3 n = normalize(b.n), w = b.way / length(b.way), s = normalize(cross(n, w) + vec3(1e-6));
    float u = dot(b.at, s), a = dot(b.at, w), px = max(b.px, 1e-5);
    u += .012 * sin(a * 9. + 2. * sin(a * 4.1));
    vec3 c = vec3(0.);
    float gap = .085, wide = .0034;
    for (int i = 0; i < 3; i++) {
        float k = u / gap, id = floor(k + .5), x = (k - id) * gap, r = lb_hash(vec3(id, float(i) * 7., 3.));
        float seen = smoothstep(2., 5., gap / px);
        float flow = .45 + .55 * lb_wave(a * (.7 + .5 * r) + r - age);
        c += (i == 0 ? LB_GOLD : i == 1 ? mix(LB_ROSE, LB_GOLD, .35) : LB_BLUE) * lb_line(x, px, wide) * seen * flow * (i == 0 ? .8 : i == 1 ? .5 : .32);
        gap *= .31; wide *= .42;
    }
    return min(c * sure * sure * (.35 + .65 * b.shade), vec3(1.));
}

// fine rings across the way from root to tip, close together, which only the passing light shows: with the lines along the form they make a lattice
vec3 lb_rings(LightBody b, float count, float age) {
    if (dot(b.n, b.n) < .01 || count < .5) return vec3(0.);
    float r = b.along * count, w = fwidth(r), x = abs(fract(r) - .5), many = abs(fract(r / 8.) - .5) * 8.;
    float fine = (1. - smoothstep(.0, 1.3 * w, .5 - x)) * (1. - smoothstep(.12, .34, w));
    float big = (1. - smoothstep(.0, 1.6 * w, 4. - many)) * (1. - smoothstep(.3, .8, w));
    float run = lb_surge(age - b.along * 1.25);
    float e = 1. - abs(dot(normalize(b.n), normalize(b.v))), where = clamp(smoothstep(.35, .85, e) + .8 * b.heart + smoothstep(.9, 1., b.along) + .8 * clamp(-b.bend * .05, 0., 1.), 0., 1.) * (1. - smoothstep(.97, .995, b.along));  // at rims, at the root and in the folds; not over open places
    return where * min((mix(lb_hue(b.along * b.span), LB_BLUE, .4) * fine * (.004 + .20 * run) + LB_GOLD * big * (.012 + .42 * run)) * (.25 + .75 * b.shade), vec3(1.));
}

// light that runs along the mesh's own baked lines and gathers at the tip
vec3 lb_flow(float line, float flow, float phase, vec3 a, vec3 c) {
    float run = lb_wave(flow - phase), tip = smoothstep(.75, 1., flow);
    return min(mix(a, c, tip) * line * line * (.25 + .6 * run + .15 * tip), vec3(1.));
}

// cut stone: cells of about `cell` in size, each a flat facet with a normal and a light of its own. edge: 1 on the seam between two
vec3 lb_facet(vec3 at, vec3 n, float cell, out float edge, out float own) {
    vec3 q = at / cell, i = floor(q), best = vec3(0.), nb = vec3(0.); float d1 = 9., d2 = 9.;
    for (int k = 0; k < 27; k++) {
        vec3 g = i + vec3(k % 3 - 1, (k / 3) % 3 - 1, k / 9 - 1);
        vec3 o = g + .15 + .7 * vec3(lb_hash(g), lb_hash(g + 17.3), lb_hash(g + 41.7));
        float d = distance(q, o);
        if (d < d1) { d2 = d1; d1 = d; best = g; } else d2 = min(d2, d);
    }
    edge = (d2 - d1) * cell; own = lb_hash(best + 5.5);
    vec3 r = vec3(lb_hash(best + 2.2), lb_hash(best + 9.1), lb_hash(best + 27.4)) - .5;
    return normalize(n + r * .75);
}
vec3 lb_crystal(LightBody b, float cell, float age) {
    if (dot(b.n, b.n) < .01) return vec3(0.);
    float edge, own; vec3 v = normalize(b.v), n = lb_facet(b.at, normalize(b.n), cell, edge, own);
    float f = abs(dot(n, v)), e = 1. - f, px = max(b.px, 1e-5);
    vec3 r = reflect(-v, n);
    float glint = pow(max(dot(r, normalize(vec3(-.4, .75, .55))), 0.), 18.) + .6 * pow(max(dot(r, normalize(vec3(.8, .1, .5))), 0.), 26.) + .35 * pow(max(dot(r, normalize(vec3(.1, -.9, .4))), 0.), 12.);
    vec3 hue = mix(LB_ROSE, LB_BLUE, smoothstep(.2, .8, fract(own + e * .6)));
    float wake = lb_wave(age + own);
    vec3 c = hue * (.035 + .10 * own + .10 * wake) * (.3 + .7 * b.shade) * (.5 + exp(-5. * b.thick));
    c += mix(LB_BLUE, vec3(1.), .4) * glint * .55 + hue * pow(e, 3.) * .3;
    c += LB_GOLD * lb_line(edge, px, .0016) * .42 * smoothstep(2., 6., cell / px);
    return min(c, vec3(1.));
}

vec3 lightbody(vec3 P, vec3 N, vec3 V, float along, float inner, float age) {
    if (dot(N, N) < .01) return vec3(0.);
    LightBody b = lb_spot(P, N, V); b.along = along; b.inner = inner;
    return min(lb_body(b, age) + lb_flow(inner, along, age, LB_GOLD, LB_BLUE), vec3(1.));
}

// an ornament of fine light behind a body: nested rings that weave through each other, and rays. p: from the axis, 1 = as far as it goes; grow: 0..1
vec3 lb_halo(vec2 p, float grow, float age) {
    float r = length(p), a = atan(p.y, p.x), px = fwidth(r) + 1e-6; vec3 c = vec3(0.);
    if (r > 1. || r < .02) return c;
    for (int k = 0; k < 9; k++) {
        float R = .20 + .088 * float(k), n = float(12 + 6 * (k % 3) + 12 * (k / 3)), sw = .016 + .004 * float(k % 3), on = smoothstep(R, R + .12, grow * 1.15);
        for (int s = 0; s < 4; s++) {
            float ph = 6.2831853 * (float(s) * .25 + (k % 2 == 0 ? 1. : -1.) * age);
            float d = abs(r - R - sw * cos(n * a + ph)) / sqrt(1. + pow(sw * n * sin(n * a + ph) / max(r, .05), 2.));
            c += mix(LB_ROSE, k % 3 == 0 ? LB_GOLD : LB_BLUE, .45) * exp(-d * d / (px * px * 1.1)) * on * .5;
        }
    }
    float m = 72., t = abs(fract(a / 6.2831853 * m) - .5) / m * 6.2831853 * r, w = abs(fract(a / 6.2831853 * 12.) - .5);
    float ray = exp(-pow((3.14159 / m * r - t) / (px * .8), 2.)) * smoothstep(.22, .34, r) * smoothstep(0., .25, grow - r * .8);
    c += LB_GOLD * ray * (.18 + .5 * smoothstep(.42, .5, w));
    return min(c * smoothstep(1., .55, r) * smoothstep(.02, .3, r), vec3(1.));
}

// for the caller's last step: half a step of an 8 bit picture, so that slow gradients show no bands; black stays black
vec3 lb_dither(vec3 c, vec2 pixel) {
    float r = fract(52.9829189 * fract(dot(pixel, vec2(.06711056, .00583715)))) - .5;
    return max(c + r / 255. * step(vec3(1e-4), c), vec3(0.));
}
"""
