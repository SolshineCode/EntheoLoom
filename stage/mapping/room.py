"""Room looks: light that Stage draws by itself on the mapped surfaces, made from the mapping's own shapes.

`lines`: bands of colour that flow round the outlines of the things in the picture. `eyes`: eyes that open wherever one fits, whole and upright,
between them threads of light, and all of them watch the same moving point. Others join in LOOKS, KINDS and a branch of GLSL; they share the
controls below and the choice each surface has:

    surface["look"]    auto (the default)   walls show the room look (`room_kind`), things that lie on them keep the show's film
                       film                 always the show
                       lines, eyes          that look instead of the show
                       both                 the show, with lines round the outlines

The controls belong to the show (comp/room_...: saved, undone, on MIDI, followed by sound sources like any other); the choice per surface
belongs to the mapping. With `room_on` at 0, its default, nothing of this is computed, compiled or drawn.

It is drawn after the show's picture, so what guards that picture is applied here again: master and blackout (level), freeze (the clock
stands still) and, while the flash limiter is on, a ceiling on how fast any spot may change. `State` is the one place for that."""
import math

LOOKS = ("auto", "film", "lines", "eyes", "both")
KINDS = ("lines", "eyes")
MOST_EYES = 12                 # on one surface
EYE_WIDE = 3.4                 # the widest eye, in `room_size`

#        name        lo   hi   default  label              meaning
CONTROLS = (
    ("room_on",       0.0, 1.0, 0.0, "Room look", "fades the look that flows round the mapped shapes in (1) and out (0)"),
    ("room_kind",     0.0, 1.0, 0.0, "Lines or eyes", "0 flowing lines, 1 eyes"),
    ("room_strength", 0.0, 2.0, 1.0, "Brightness", "how bright it is"),
    ("room_speed",   -1.0, 1.0, 0.24, "Speed", "bands a second that pass a spot; below 0 they flow towards the outlines"),
    ("room_size",    10.0, 300.0, 57.0, "Spacing", "projector pixels from band to band; an eye is up to 3.4 times as wide"),
    ("room_width",    0.05, 1.0, 0.42, "Line width", "share of the spacing a band takes"),
    ("room_fine",     0.0, 1.0, 0.65, "Fine lines", "thin lines between the bands"),
    ("room_wave",     0.0, 1.0, 0.5, "Waviness", "how far the bands leave the exact shape of the outlines"),
    ("room_hue",      0.0, 1.0, 0.0, "Colour", "where in the rainbow the colours begin"),
    ("room_range",    0.0, 1.0, 0.6, "Colour range", "0 one colour, 1 the whole rainbow"),
    ("room_film",     0.0, 1.0, 0.0, "Colours from the film", "0 its own colours, 1 those of the show's picture at that spot"),
    ("room_edge",     0.0, 1.0, 0.7, "Edge glow", "light along the outlines themselves"),
    ("room_music",    0.0, 1.0, 0.3, "Follow the music", "how much louder music makes it brighter and wider"),
    ("room_from",     0.0, 1.0, 0.5, "Flow from", "0 only the things, 0.5 every outline, 1 only the borders of the walls"),
    ("room_count",    1.0, 12.0, 9.0, "How many eyes", "at most, on each surface"),
    ("room_blink",    0.0, 1.0, 0.4, "Blinking", "how often the eyes blink; 0 never"),
    ("room_watch",    0.0, 1.0, 0.0, "What they watch", "0 a wandering point, 0.5 a point that jumps with the music, 1 the point set by the next two"),
    ("room_x",        0.0, 1.0, 0.5, "Watch left to right", "where the eyes look across the picture"),
    ("room_y",        0.0, 1.0, 0.5, "Watch bottom to top", "where the eyes look up the picture"),
    ("room_mix",      0.0, 1.0, 1.0, "Over the show", "0 the show shines through, 1 the look alone where it is shown"),
)
NAMES = tuple(c[0] for c in CONTROLS)
DEFAULTS = {c[0]: c[3] for c in CONTROLS}
CALM_HZ = 2.0                  # with the flash limiter on no spot passes more bands than this a second, fine lines included
FINE = 3                       # fine lines to a band
RISE_S, FALL_S, CALM_S = 0.15, 0.6, 1.2


def shown(surface, kind, room_kind=0.0):
    """1 lines, 2 lines round the show, 3 eyes, 0 the show alone, for a surface that is a "wall" or a "thing"."""
    look = surface.get("look", "auto")
    if look == "auto":
        return (3 if room_kind > 0.5 else 1) if kind == "wall" and surface["content"] == "main" else 0
    return dict(film=0, lines=1, both=2, eyes=3)[look]


class State:
    """What every window draws this frame, set once a frame by the engine. One clock, so that several projectors agree."""

    def __init__(self):
        self.values = dict(DEFAULTS)
        self.level = 1.0                                              # master, and 0 in a blackout
        self.phase, self.t, self.loud = 0.0, 0.0, 0.0
        self.watch, self._goal, self._hit, self._since = [0.5, 0.5], [0.5, 0.5], 0.0, 9.0      # where the eyes look, 0..1 of the picture, y up
        self.lean = ""                                                # "simple": no waves, no fine lines; "off": never drawn (stage.lean.gate)

    @property
    def on(self):
        return self.values["room_on"] > 0.002 and self.lean != "off"

    def frame(self, values, dt, level=1.0, dark=False, frozen=False, limiter=False, loud=0.0):
        """values: comp values by name (missing ones keep their default); loud: 0..1, the music's level."""
        for k in NAMES:
            v = values.get(k)
            if isinstance(v, (int, float)) and math.isfinite(v):
                self.values[k] = float(v)
        self.level = 0.0 if dark else min(max(float(level), 0.0), 1.0)
        if frozen:
            return
        dt = min(max(float(dt), 0.0), 0.25)
        loud = min(max(float(loud), 0.0), 1.0)
        slow = (CALM_S if limiter else RISE_S) if loud > self.loud else (CALM_S if limiter else FALL_S)
        self.loud += (loud - self.loud) * (1.0 - math.exp(-dt / slow))
        self._look(dt, loud)
        speed = self.values["room_speed"]
        if limiter:
            most = CALM_HZ / (FINE if self.values["room_fine"] > 0.02 else 1)
            speed = min(max(speed, -most), most)
        self.phase = (self.phase + dt * speed) % 65536.0
        self.t = (self.t + dt * min(1.0, 0.25 + 3.0 * abs(speed))) % 65536.0


    def _look(self, dt, loud):
        """The one point every eye follows: it glides, and after a jump it arrives in about a third of a second."""
        v, t = self.values, self.t
        self._since += dt
        if v["room_watch"] > 0.75:
            self._goal = [v["room_x"], v["room_y"]]
        elif v["room_watch"] > 0.25:
            self._hit += (loud - self._hit) * (1 - math.exp(-dt / 0.5))
            if loud > self._hit + 0.12 and self._since > 0.45 or self._since > 6.0:
                self._since = 0.0
                a = (self._goal[0] * 7.13 + self._goal[1] * 3.77 + t * 0.61803) % 1.0
                self._goal = [0.08 + 0.84 * a, 0.12 + 0.76 * ((a * 5.31 + t * 0.31) % 1.0)]
        else:
            self._goal = [0.5 + 0.44 * math.sin(t * 0.43) * math.cos(t * 0.11), 0.5 + 0.40 * math.sin(t * 0.31 + 1.3)]
        k = 1 - math.exp(-dt / 0.14)
        self.watch = [a + (b - a) * k for a, b in zip(self.watch, self._goal)]


UNIFORMS = """
uniform sampler2D near;                   // stage.mapping.nearfield: output px to the things' outlines, to the walls' borders
uniform vec2 nearK;                       // window pixel -> 0..1 of that picture
uniform float outK;                       // output px per window px
uniform int look;                         // 1 lines, 2 lines round the show, 3 eyes
uniform vec4 eyes[12]; uniform int eyeN;  // places on the surface's own square: u, v (up), half width in its heights, a number
uniform vec4 re;                          // its width / height, its height in window pixels, blinking, threads
uniform vec2 watch;                       // the point they look at, on that square
uniform vec4 ra, rb, rc, rd;              // (on, strength, level, loud) (phase, t, size, width) (fine, wave, hue, range) (film, edge, from, mix)
"""

GLSL = """
float r_hash(vec2 p){ vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float r_noise(vec2 p){
  vec2 i = floor(p), f = fract(p), u = f * f * (3.0 - 2.0 * f);
  return mix(mix(r_hash(i), r_hash(i + vec2(1, 0)), u.x), mix(r_hash(i + vec2(0, 1)), r_hash(i + vec2(1, 1)), u.x), u.y);
}
float r_soft(vec2 p){ return 0.55 * r_noise(p) + 0.29 * r_noise(p * 2.03 + 7.1) + 0.16 * r_noise(p * 4.1 + 3.7); }
vec3 r_hue(float h){ return 0.5 + 0.5 * cos(6.28318531 * (h + vec3(0.0, 0.33, 0.67))); }
// bands with soft edges; w: share of a band that is lit; px: how much of a band one pixel covers, so that it never flickers
float r_band(float x, float w, float px){ float d = abs(fract(x + 0.5) - 0.5); float s = max(0.10, 1.2 * px); return smoothstep(w * 0.5 + s, w * 0.5 - s * 0.5, d) * clamp(1.3 - 1.6 * px, 0.0, 1.0); }
// ---- eyes
float r_line(float d, float w, float aa){ return smoothstep(w + aa, w - aa, d); }
// e: 1 is half the eye's width, y up; to: where it looks; open: 0..1; n: its number; aa: one pixel; pic: the show, for its iris
vec4 r_eye(vec2 e, vec2 to, float open, float n, float aa, vec3 tint, vec3 tint2, vec4 pic){
  float x = e.x, bend = max(1.0 - x * x, 0.0);
  float top = 0.53 * open * pow(bend, 0.72) * (1.0 + 0.10 * x), low = 0.39 * open * pow(bend, 0.95) * (1.0 - 0.12 * x);
  float in_ = min(top - e.y, e.y + low);                                       // inside between the lids
  float ball = smoothstep(-aa, aa, in_) * step(abs(x), 1.0);
  vec2 at = to * vec2(0.27, 0.13);
  vec2 d = (e - at) / vec2(1.0 - 0.10 * abs(to.x), 1.0 - 0.06 * abs(to.y));     // turned away, a disc looks narrower
  float r = length(d), R = 0.345, pu = R * (0.34 + 0.05 * sin(rb.y * 0.7 + n * 40.0) + 0.16 * ra.w);
  vec2 dir = d / max(r, 1e-4);
  // the white: a ball, darker towards its rim and under the upper lid, a little warm in the corners
  float round_ = sqrt(max(1.0 - 0.72 * dot(e, e), 0.0));
  float shade = smoothstep(0.0, 0.24, top - e.y) * 0.66 + 0.34;
  vec3 white = mix(vec3(0.60, 0.30, 0.30), vec3(0.50, 0.56, 0.70), smoothstep(1.0, 0.62, abs(x))) * (0.30 + 0.75 * round_);
  float vein = r_soft(vec2(atan(e.y, abs(x) - 1.35) * 9.0 + n * 9.0, length(e) * 3.0));
  white *= 1.0 - 0.22 * smoothstep(0.40, 0.95, abs(x)) * smoothstep(0.52, 0.60, vein);
  // the iris: threads from the pupil outwards in two layers, a bright ruff round the pupil, a dark ring outside
  float q = clamp((r - pu) / max(R - pu, 1e-3), 0.0, 1.0);
  float f1 = r_noise(dir * 15.0 + vec2(q * 1.3 + n * 31.0, 0.0)), f2 = r_noise(dir * 34.0 + vec2(n * 17.0, q * 2.6)), f3 = r_noise(dir * 7.0 + q * 2.2 + n * 5.0);
  float ruff = exp(-pow((q - 0.24 - 0.07 * (f3 - 0.5)) / 0.10, 2.0));
  float fib = 0.40 + 0.75 * smoothstep(0.30, 0.80, f1) + 0.40 * smoothstep(0.42, 0.85, f2);
  vec3 iris = mix(tint2, tint, smoothstep(0.10, 0.62, q + 0.25 * (f3 - 0.5))) * fib + (0.55 * tint2 + 0.35) * ruff * (0.55 + 0.9 * f2);
  iris *= mix(1.0, 0.16, smoothstep(0.74, 1.0, q)) * (0.75 + 0.55 * smoothstep(0.35, -0.35, dot(dir, normalize(vec2(-0.5, 0.8))) * r / R));   // lit from the other side, as a cup
  iris *= 1.7;                                                                 // on a wall the iris must outshine the white
  iris = mix(iris, pic.rgb * (0.55 + 0.75 * fib) * mix(1.15, 0.25, smoothstep(0.80, 1.0, q)), pic.a);
  float px = aa * 1.2;
  vec3 c = mix(iris, white, smoothstep(R - 0.012 - px, R + 0.012 + px, r));
  c *= 1.0 - 0.30 * exp(-max(r - R, 0.0) * 22.0) * step(R, r);                   // a soft shadow beside the ring
  c *= smoothstep(pu - px, pu + px + 0.012, r) * 0.985 + 0.015;
  c *= shade;
  // light on the wet surface: one window, one small answer to it
  float g1 = length((d - vec2(-0.115, 0.125)) * vec2(1.0, 1.25)), g2 = length(d - vec2(0.105, -0.115));
  c += vec3(1.15) * smoothstep(0.064 + px, 0.040 - px, g1) + vec3(0.55, 0.62, 0.75) * smoothstep(0.034 + px, 0.012, g2);
  c += 0.5 * smoothstep(0.045, 0.0, abs(e.y + low - 0.022)) * vec3(0.9, 0.95, 1.0) * bend * open;     // a wet line on the lower lid
  // the lids: a bright rim, and fine lines that repeat it further out and fade
  float rim = min(abs(in_), 9.0), out_ = -in_;
  float ends = smoothstep(1.0, 0.90, abs(x));
  vec3 gold = mix(vec3(1.45, 0.80, 0.26), vec3(1.5, 1.25, 0.85), 0.5 + 0.5 * sin(x * 4.0 + rb.y * 0.8 + n * 30.0)) * (0.80 + 0.35 * bend);     // light runs along it
  float line = r_line(rim, 0.016 + 0.5 * aa, aa) * 1.25;
  float crease = e.y > 0.0 ? top + 0.075 + 0.05 * bend : -low - 0.055;
  float two = r_line(abs(e.y - crease), 0.006 + 0.5 * aa, aa) * smoothstep(0.88, 0.60, abs(x)) * 0.75;
  float lash = 0.0;
  if (e.y > top) {                                                            // lashes: strokes that lean outwards
    float h_ = (e.y - top) / 0.15, s = (x - 0.10 * h_ * sign(x) * abs(x)) * 21.0;
    lash = smoothstep(0.30, 0.0, abs(fract(s) - 0.5) / max(1.0 - h_, 0.05) - 0.10) * smoothstep(1.0, 0.55, h_ + 0.35 * r_hash(vec2(floor(s), n * 100.0))) * smoothstep(0.92, 0.72, abs(x)) * 0.55 * open;
  }
  float glow = exp(-max(out_, 0.0) * 9.0) * step(0.0, out_) * 0.32;
  vec3 lids = gold * ((line + two + lash) * ends + glow);
  float cover = max(ball, clamp(line * ends, 0.0, 1.0));
  return vec4(c * ball * (1.0 - clamp(line * ends, 0.0, 1.0)) + lids, max(cover, clamp((two + lash) * ends + glow, 0.0, 1.0)));
}
vec3 r_threads(vec2 q, float amount){                                          // fine threads that cross and wave, light running along them
  vec3 c = vec3(0.0);
  for (int i = 0; i < 4; i++) {
    float k = float(i), a = k * 0.7854 + 0.10 * sin(rb.y * 0.07 + k);
    vec2 d = vec2(cos(a), sin(a));
    float x = dot(q, d), y = dot(q, vec2(-d.y, d.x));
    float w = x + 0.33 * sin(y * 1.3 + rb.y * 0.40 + k * 2.0) + 0.16 * sin(y * 3.1 - rb.y * 0.60 + k);
    float px = max(fwidth(w), 1e-4), l = abs(fract(w) - 0.5);
    float fine = r_line(l, 0.010 + 0.6 * px, px) * min(1.0, 0.028 / px + 0.35) + 0.13 * exp(-l * 10.0);
    float run = 0.30 + 0.95 * pow(0.5 + 0.5 * sin(y * 1.7 - rb.y * 1.6 + k * 1.9 + floor(w) * 2.4), 5.0);
    vec3 one = mod(k, 2.0) < 0.5 ? vec3(1.35, 0.70, 0.20) : 1.25 * r_hue(rc.z + 0.20 + 0.16 * (k - 1.0) * rc.w + 0.05 * sin(rb.y * 0.05));      // gold, and violet to blue
    c += fine * run * one;
  }
  return c * 0.60 * amount;
}
vec3 room_eyes(vec2 lc, vec2 p, vec3 film){
  vec2 q = vec2(lc.x * re.x, lc.y);                                            // upright, in heights of the surface
  float n0 = r_soft(q * 3.0 + rb.y * 0.02), loud = ra.w;
  vec3 back = (r_hue(rc.z + 0.24 + 0.16 * rc.w * (n0 - 0.5)) * vec3(0.13, 0.09, 0.16) + vec3(0.006, 0.004, 0.022)) * (0.25 + 1.5 * n0 * n0);
  back += r_threads(q * re.y / (1.9 * rb.z), re.w);
  float shut = 1.0;                                                           // nothing of the threads runs through an eye
  vec3 c = vec3(0.0);
  for (int i = 0; i < eyeN; i++) {
    vec4 s = eyes[i];
    vec2 e = vec2((lc.x - s.x) * re.x, lc.y - s.y) / s.z;
    if (abs(e.x) > 1.08 || abs(e.y) > 0.80) continue;
    float aa = 1.0 / max(s.z * re.y, 1.0);                                     // one window pixel in the eye's units
    vec2 to = vec2((watch.x - s.x) * re.x, watch.y - s.y);
    to = to / (length(to) + 0.55);
    float wake = smoothstep(0.10 + 0.55 * s.w, 0.45 + 0.55 * s.w, ra.x);          // they open one after the other as the look comes in
    float beat = fract(rb.y * 0.055 * (0.6 + s.w) + s.w * 7.0);
    float blink = re.z <= 0.0 ? 1.0 : smoothstep(0.0, 1.0, abs(beat - 0.5) * 2.0 * 26.0 / (0.6 + re.z) - 0.10) ;
    if (r_hash(vec2(floor(rb.y * 0.055 * (0.6 + s.w) + s.w * 7.0), s.w * 91.0)) > re.z * 1.25) blink = 1.0;
    float open = wake * mix(0.03, 1.0, blink) * (0.90 + 0.10 * loud);
    float h = rc.z + rc.w * (s.w * 0.9 + 0.02 * rb.y);
    vec3 t1 = r_hue(h), t2 = r_hue(h + 0.16 + 0.22 * s.w);
    vec2 ir = (e - to * vec2(0.27, 0.13)) / 0.345;
    vec4 pic = vec4(texture(scene, clamp(0.5 + 0.5 * ir * vec2(0.5625, 1.0), 0.0, 1.0)).rgb, i == 0 ? rd.x : 0.0);
    vec4 k = r_eye(e, to, open, s.w, aa, t1, t2, pic);
    c = mix(c, k.rgb, k.a); shut *= 1.0 - k.a * smoothstep(0.0, 0.3, wake);
    shut *= 1.0 - 0.55 * exp(-max(length(e * vec2(0.9, 1.5)) - 0.75, 0.0) * 9.0) * wake;
  }
  c = c + back * shut;
  vec2 d2 = texture(near, p * nearK).rg;
  c += rd.y * 0.45 * exp(-min(d2.r, d2.g) / 4.0) * vec3(1.3, 0.72, 0.24) * shut;
  c *= ra.y * (0.92 + 0.35 * loud);
  c = 1.0 - exp(-c * 1.45);
  c += (r_hash(p + fract(rb.y) * 61.0) - 0.5) / 255.0;                           // a grain of one step keeps soft shades from banding
  c = max(c, 0.0) * ra.z;
  vec3 with = mix(1.0 - (1.0 - clamp(film, 0.0, 1.0)) * (1.0 - c), c, rd.w);
  return mix(film, with, ra.x);
}
vec3 room_look(vec2 p, vec3 film){
  vec2 d2 = texture(near, p * nearK).rg;
  float things = d2.r, walls = d2.g;
  float d = min(things + 4000.0 * smoothstep(0.5, 1.0, rd.z), walls * 1.15 + 4000.0 * smoothstep(0.5, 0.0, rd.z));
  vec2 q = p * outK;
  float loud = ra.w, n = rc.y <= 0.0 ? 0.5 : r_soft(q / 170.0 + vec2(0.03, -0.02) * rb.y);
  float x = d / rb.z + (n - 0.5) * 2.0 * rc.y - rb.x;
  float px = outK / rb.z;                                                    // bands a pixel covers, but for the waves
  float wide = min(rb.w * (1.0 + 0.5 * loud), 0.95);
  float big = r_band(x, wide, px), thin = r_band(x * 3.0, 0.22, px * 3.0) * rc.x * (1.0 - big);
  float h = rc.z + rc.w * (d * 0.0011 - rb.y * 0.035 + n * 0.7);
  vec3 a = r_hue(h), b = r_hue(h + 0.45 * rc.w);
  vec3 f = film / max(max(film.r, max(film.g, film.b)), 0.25);
  a = mix(a, f, rd.x); b = mix(b, f.gbr * 0.5 + f * 0.5, rd.x);
  vec3 c = a * big * 1.15 + b * thin * 0.75 + a * 0.10;
  c += rd.y * (exp(-max(things - 1.0, 0.0) / 7.0) * mix(vec3(1.0, 0.85, 0.5), a, 0.35) * 1.25 + exp(-walls / 5.0) * mix(vec3(0.4, 0.9, 1.0), a, 0.35));
  c *= ra.y * (0.85 + 0.55 * loud);
  c = (1.0 - exp(-c * 1.55)) * ra.z;
  float on = ra.x * (look == 2 ? exp(-min(d, walls) / (2.5 * rb.z)) : 1.0);
  vec3 with = look == 2 ? 1.0 - (1.0 - clamp(film, 0.0, 1.0)) * (1.0 - c) : mix(1.0 - (1.0 - clamp(film, 0.0, 1.0)) * (1.0 - c), c, rd.w);
  return mix(film, with, on);
}
"""


def eye_uniforms(state, surface_size, spots, watch_uv, scale=1.0):
    """What the eyes on one surface need: its (width, height) in output px, its places, and the watched point on its own square."""
    v = state.values
    n = min(int(round(v["room_count"])), len(spots), MOST_EYES)
    flat = [x for s in spots[:n] for x in s] + [0.0] * (4 * (MOST_EYES - n))
    w, h = surface_size
    return dict(eyes=flat, eyeN=n, re=(w / max(h, 1e-6), h * scale, v["room_blink"], 0.0 if state.lean == "simple" else v["room_fine"]), watch=watch_uv)


def uniforms(state, counts):
    """The four vectors. Without things (or without walls) the lines flow from what there is."""
    v = dict(state.values, **(dict(room_wave=0.0, room_fine=0.0) if state.lean == "simple" else {}))
    way = v["room_from"]
    if not counts[0]:
        way = max(way, 0.5)
    if not counts[1] and counts[0]:
        way = min(way, 0.5)
    return dict(ra=(v["room_on"], v["room_strength"], state.level, state.loud * v["room_music"]),
                rb=(state.phase, state.t, max(v["room_size"], 1.0), v["room_width"]),
                rc=(v["room_fine"], v["room_wave"], v["room_hue"], v["room_range"]), rd=(v["room_film"], v["room_edge"], way, v["room_mix"]))
