"""Room looks: light that Stage draws by itself on the mapped surfaces, made from the mapping's own shapes.

The first is `lines`: bands of colour that flow round the outlines of the things in the picture. Others join by a number in LOOKS and a branch
in GLSL; they share the controls below and the choice each surface has:

    surface["look"]    auto (the default)   walls show the room look, things that lie on them keep the show's film
                       film                 always the show
                       lines                the room look instead of the show
                       both                 the show, with the room look round the outlines

The controls belong to the show (comp/room_...: saved, undone, on MIDI, followed by sound sources like any other); the choice per surface
belongs to the mapping. With `room_on` at 0, its default, nothing of this is computed, compiled or drawn.

It is drawn after the show's picture, so what guards that picture is applied here again: master and blackout (level), freeze (the clock
stands still) and, while the flash limiter is on, a ceiling on how fast any spot may change. `State` is the one place for that."""
import math

LOOKS = ("auto", "film", "lines", "both")

#        name        lo   hi   default  label              meaning
CONTROLS = (
    ("room_on",       0.0, 1.0, 0.0, "Room look", "fades the look that flows round the mapped shapes in (1) and out (0)"),
    ("room_strength", 0.0, 2.0, 1.0, "Brightness", "how bright it is"),
    ("room_speed",   -1.0, 1.0, 0.24, "Speed", "bands a second that pass a spot; below 0 they flow towards the outlines"),
    ("room_size",    10.0, 300.0, 57.0, "Spacing", "projector pixels from band to band"),
    ("room_width",    0.05, 1.0, 0.42, "Line width", "share of the spacing a band takes"),
    ("room_fine",     0.0, 1.0, 0.65, "Fine lines", "thin lines between the bands"),
    ("room_wave",     0.0, 1.0, 0.5, "Waviness", "how far the bands leave the exact shape of the outlines"),
    ("room_hue",      0.0, 1.0, 0.0, "Colour", "where in the rainbow the colours begin"),
    ("room_range",    0.0, 1.0, 0.6, "Colour range", "0 one colour, 1 the whole rainbow"),
    ("room_film",     0.0, 1.0, 0.0, "Colours from the film", "0 its own colours, 1 those of the show's picture at that spot"),
    ("room_edge",     0.0, 1.0, 0.7, "Edge glow", "light along the outlines themselves"),
    ("room_music",    0.0, 1.0, 0.3, "Follow the music", "how much louder music makes it brighter and wider"),
    ("room_from",     0.0, 1.0, 0.5, "Flow from", "0 only the things, 0.5 every outline, 1 only the borders of the walls"),
    ("room_mix",      0.0, 1.0, 1.0, "Over the show", "0 the show shines through, 1 the look alone where it is shown"),
)
NAMES = tuple(c[0] for c in CONTROLS)
DEFAULTS = {c[0]: c[3] for c in CONTROLS}
CALM_HZ = 2.0                  # with the flash limiter on no spot passes more bands than this a second, fine lines included
FINE = 3                       # fine lines to a band
RISE_S, FALL_S, CALM_S = 0.15, 0.6, 1.2


def shown(surface, kind):
    """(1 the look, 2 the look round the show, 0 the show alone) for a surface that is a "wall" or a "thing"."""
    look = surface.get("look", "auto")
    if look == "auto":
        return 1 if kind == "wall" and surface["content"] == "main" else 0
    return dict(film=0, lines=1, both=2)[look]


class State:
    """What every window draws this frame, set once a frame by the engine. One clock, so that several projectors agree."""

    def __init__(self):
        self.values = dict(DEFAULTS)
        self.level = 0.0                                              # master, and 0 in a blackout
        self.phase, self.t, self.loud = 0.0, 0.0, 0.0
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
        speed = self.values["room_speed"]
        if limiter:
            most = CALM_HZ / (FINE if self.values["room_fine"] > 0.02 else 1)
            speed = min(max(speed, -most), most)
        self.phase = (self.phase + dt * speed) % 65536.0
        self.t = (self.t + dt * min(1.0, 0.25 + 3.0 * abs(speed))) % 65536.0


UNIFORMS = """
uniform sampler2D near;                   // stage.mapping.nearfield: output px to the things' outlines, to the walls' borders
uniform vec2 nearK;                       // window pixel -> 0..1 of that picture
uniform float outK;                       // output px per window px
uniform int look;                         // 1 the look, 2 round the show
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
