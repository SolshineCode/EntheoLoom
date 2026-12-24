"""Room looks on the true form of what the projector lights: a trunk, a bush, rocks. For somebody who stands near the projector.

    lamp       a lamp wanders round the thing; the measured form catches its light and throws shadows on itself, and its bark swells and sinks
    waves      thick bands of light that run through the space the thing stands in, bent by its true form, and thin lines of equal depth
    crystals   crystals that sit on the measured surface, stand out from it the way it faces, and grow when the music swells; warm light between them

The form is one distance a projector pixel (stage.rig.form, `<state>/form.npz`, put there by `entheoloom rig form --use`). Without one it is guessed from the drawn
outlines: each shape is taken to be round, as a trunk is.

It is drawn in up to three steps: `shape`, the form of this very frame at the form's own size (its relief made stronger, swollen); for crystals `seeds`, one texel a
crystal: where it sits, the way it points, how tall it is; and the light, a texture for the whole output that stage.mapping.room shows, black where nothing is.

FOR OTHER LOOKS ON THE SAME FORM (version 1; this layout is kept)

    World      the projector's lens at the origin, x right, y down, z forward. Lengths: 1 is the thing's middle distance. No metres.
    File       `<state>/form.npz`, rows from the top, one cell is `step` x `step` projector px (2 to 6):
                 version 1 | z, broad float32 (rows, cols) | here uint8 (rows, cols), 255 = 1 | focal, centre (2), size (width, height), all in projector px | step
                 pieces int16 (rows, cols), number of the piece, 0 none, also of pieces that are not shown | report, a JSON text with `words` for a person
    Form       what `load` and `guess` give: `data` float32 (rows, cols, 4), and the lens. `Source.get(path, sset)` gives the newest one and never waits (None: not ready).
    Texture    `Forms.texture(form)`: RGBA32F, cols x rows, linear, clamped. THE FIRST ROW OF THE TEXTURE IS THE TOP of the projector's picture.
                 r depth z along the projector's axis    g the same without the fine relief (bark)    b here, 0..1    a 0, reserved
               uv = px / (step * vec2(cols, rows)), px = projector px, y down; cols * step may be a little more than the picture's width.
    Missing    `here` is the only thing that says so: below 0.5 nothing is there, light must not go there (multiply by it). Its ramp lies inside the thing, one cell wide,
               wider where wind moved it. r and g are always finite and above 0: beside the thing they carry on smoothly from its edge, so filtering across it is safe.
    A place    P = vec3((px - centre) / focal, 1) * r
    Direction  not stored: it follows from the depth. GLSL `facing(px, h)` in _SHAPED, towards the projector, unit length; it does not smooth across steps in depth.
    Edges      an outline is where `here` crosses 0.5; an inner edge where r jumps by more than about 0.025 of itself between neighbouring cells.
"""
import json
import math
import threading
from typing import NamedTuple

import numpy as np

from . import looptime as _time
from .blocks import _FULL, _bound, _colour

KINDS = ("lamp", "waves", "crystals")
SEEDS = (96, 60)               # crystals across and down, at most
GUESS = (160, 90)              # cells of a form guessed from outlines
CALM = 0.35                    # of the music's swelling that is left with the flash limiter on


class Form(NamedTuple):
    data: object               # float32 (rows, cols, 4): depth, depth without the fine relief, here 0..1, 0; rows from the top
    focal: float
    centre: tuple
    size: tuple                # the projector's picture
    step: float                # its px a cell
    middle: tuple              # the middle of the thing (x, y), its half width and half height, and how near its front is
    measured: bool


def _form(z, broad, here, focal, centre, size, step, measured):
    m = here > 0.5
    if not m.any():
        raise ValueError("this form is empty")
    ys, xs = np.nonzero(m)
    d = z[m]
    x, y = (((xs + 0.5) * step - centre[0]) / focal * d, ((ys + 0.5) * step - centre[1]) / focal * d)
    (x0, x1), (y0, y1) = np.percentile(x, [4, 96]), np.percentile(y, [4, 96])
    data = np.stack([z, broad, here, np.zeros_like(z)], -1).astype(np.float32)
    return Form(data, float(focal), tuple(float(c) for c in centre), tuple(int(s) for s in size), float(step),
                (float(x0 + x1) / 2, float(y0 + y1) / 2, float(max(x1 - x0, 0.05)) / 2, float(max(y1 - y0, 0.05)) / 2, float(np.percentile(d, 8))), measured)


def load(path):
    """ValueError when it is not one of ours."""
    with np.load(path, allow_pickle=False) as d:
        if int(d["version"]) != 1:
            raise ValueError("this form was measured by another version: measure it again")
        z, broad, here = d["z"], d["broad"], d["here"].astype(np.float32) / 255
        if not (z.ndim == 2 and z.shape == broad.shape == here.shape and np.isfinite(z).all() and np.isfinite(broad).all() and (z > 0).all() and (broad > 0).all()):
            raise ValueError("this form is broken")
        return _form(z, broad, here, float(d["focal"]), tuple(d["centre"]), tuple(d["size"]), int(d["step"]), True)


def words(path):
    """What the measurement said about itself, for a person; [] when there is none."""
    try:
        with np.load(path, allow_pickle=False) as d:
            return [str(w) for w in json.loads(str(d["report"]))["words"]]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def _sheet(mask, rounds=80):
    """A sheet held at the shape's rim and pushed up evenly. Found on half as fine a grid first, or it would take very long to rise. The picture's own border is not a rim:
    a trunk goes on beyond it."""
    m = np.pad(mask, 1, mode="edge").astype(np.float32)
    h = np.zeros_like(m)
    if min(mask.shape) > 8:
        c = np.pad(mask, ((0, mask.shape[0] % 2), (0, mask.shape[1] % 2)), mode="edge").astype(np.float32)
        half = (c[::2, ::2] + c[1::2, ::2] + c[::2, 1::2] + c[1::2, 1::2]) >= 2
        h[1:-1, 1:-1] = 4 * np.repeat(np.repeat(_sheet(half, rounds), 2, 0), 2, 1)[:mask.shape[0], :mask.shape[1]]
    for _ in range(rounds if mask.any() and not mask.all() else 0):
        h[0], h[-1], h[:, 0], h[:, -1] = h[1], h[-2], h[:, 1], h[:, -2]
        h[1:-1, 1:-1] = m[1:-1, 1:-1] * (0.25 * (h[:-2, 1:-1] + h[2:, 1:-1] + h[1:-1, :-2] + h[1:-1, 2:]) + 0.5)
    return h[1:-1, 1:-1]


def round_(mask):
    """Heights over a flat shape, in cells, as if it had been blown up: a strip becomes half a pipe, a disc a dome."""
    return np.sqrt(np.minimum(_sheet(np.asarray(mask, bool)), 0.25 * max(mask.shape) ** 2))


def guess(size, rings):
    """A form from drawn outlines: rings is a list of shapes, each a list of closed curves in the projector's px (holes included)."""
    from . import cutout as K
    w, h = size
    step = w / GUESS[0]
    cols, rows = GUESS[0], int(math.ceil(h / step))
    focal, high, here = 1.35 * w, np.zeros((rows, cols), np.float32), np.zeros((rows, cols), np.float32)
    for curves in rings:
        cover = np.asarray(K.raster(dict(rings=[[(x / step, y / step) for x, y in c] for c in curves]), (cols, rows), (cols, rows)), np.float32)[::-1] / 255
        high, here = np.maximum(high, round_(cover > 0.5)), np.maximum(here, cover)
    z = np.clip(1 - high * step / focal, 0.5, 1).astype(np.float32)
    return _form(z, z, here, focal, (w / 2, h / 2), size, step, False)


class Source:
    """Which form to draw: the measured one, or one guessed from the outlines, worked out beside the show. `get` never waits."""

    def __init__(self, threaded=True):
        self.threaded, self.lock = threaded, threading.Lock()
        self.key, self.form, self._next, self._busy, self.error = None, None, None, False, ""

    def get(self, path, sset):
        stamp = None
        try:
            if path is not None:
                st = path.stat()
                stamp = st.st_mtime_ns, st.st_size                         # (two files written one after the other may have the same time)
        except OSError:
            pass
        key = (str(path), stamp, tuple(sset.output)) if stamp is not None else (id(sset), sset.rev, tuple(sset.output))
        if key != self.key:
            self.key = key
            from .nearfield import key_of
            job = (path if stamp is not None else None, tuple(sset.output), key_of(sset))
            with self.lock:
                self._next = job
                start, self._busy = not self._busy, True
            if start and self.threaded:
                threading.Thread(target=self._work, name="form", daemon=True).start()
            elif start:
                self._work()
        with self.lock:
            return self.form

    def _work(self):
        while True:
            with self.lock:
                job, self._next = self._next, None
                if job is None:
                    self._busy = False
                    return
            path, size, shapes = job
            f, why = None, ""
            try:
                if path is not None:
                    f = load(path)
                    if f.size[0] * size[1] != f.size[1] * size[0]:
                        f, why = None, f"the form was measured for {f.size[0]} x {f.size[1]}, not {size[0]} x {size[1]}"
            except Exception as ex:                                    # noqa: BLE001  a broken file: as without one
                why = f"{type(ex).__name__}: {ex}"[:200]
            try:
                if f is None:
                    from .nearfield import from_key, outline
                    sset = from_key(shapes)
                    f = guess(size, [r for r in (outline(sset, s) for s in sset.enabled()) if r] or [[[(0, 0), (size[0], 0), size, (0, size[1])]]])
            except Exception as ex:                                    # noqa: BLE001  a look must never take the show down
                why = f"{type(ex).__name__}: {ex}"[:200]
            with self.lock:
                self.form, self.error = f, why


# ------------------------------------------------------------------ drawing

_COMMON = """#version 330
uniform vec4 lens;             // focal, centre, output px per cell
uniform vec2 cells;            // cells across and down
uniform float T;
""" + _time.GLSL + """float hash(vec2 p){ vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float hash3(vec3 p){ p = fract(p * 0.1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }
float noise(vec3 p){ vec3 i = floor(p), f = fract(p), u = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash3(i), hash3(i + vec3(1,0,0)), u.x), mix(hash3(i + vec3(0,1,0)), hash3(i + vec3(1,1,0)), u.x), u.y),
             mix(mix(hash3(i + vec3(0,0,1)), hash3(i + vec3(1,0,1)), u.x), mix(hash3(i + vec3(0,1,1)), hash3(i + vec3(1,1,1)), u.x), u.y), u.z); }
vec3 ray(vec2 px){ return vec3((px - lens.yz) / lens.x, 1.0); }
vec2 at(vec2 px){ return px / (lens.w * cells); }                             // output px, y down -> the form's picture, whose first row is the top
"""

SHAPE_FS = _COMMON + """
out vec4 o; uniform sampler2D form;
uniform vec3 swell;            // how much stronger the relief is, how far bark and bulges move
void main(){
  vec2 px = gl_FragCoord.xy * lens.w; vec4 f = texture(form, gl_FragCoord.xy / cells);
  vec3 P = ray(px) * f.g;
  // bulges as wide as a hand that wander slowly, and long ridges that heave a little against each other
  float big = noise(P * vec3(7.0, 4.0, 7.0) + drift(vec3(0.0, 0.16, 0.11), T)) * noise(P * vec3(3.0, 1.7, 3.0) - drift(vec3(0.07, 0.10, 0.0), T)) * 2.2;
  float bark = 1.0 - abs(2.0 * noise(P * vec3(26.0, 6.5, 26.0) + drift(vec3(0.0, 0.0, 0.05), T)) - 1.0);
  float fine = f.r - f.g; fine *= 1.0 + swell.x * fine * fine / (fine * fine + 4e-6);        // what is no more than the scan's own noise is not made stronger
  float z = f.g + fine - swell.z * big - swell.y * bark * (0.55 + 0.45 * sin(T * turns(0.5) + 9.0 * P.x + 4.0 * P.y));
  o = vec4(z, f.b, big, 0.0);
}"""

_SHAPED = """
uniform sampler2D shape; uniform float rows;
vec3 spot(vec2 px){ return ray(px) * texture(shape, at(px)).r; }
vec3 facing(vec2 px, float h){                                                // the way the surface looks; nothing is carried across a step in depth
  vec3 p = spot(px), a = spot(px + vec2(h, 0)) - p, b = p - spot(px - vec2(h, 0)), c = spot(px + vec2(0, h)) - p, d = p - spot(px - vec2(0, h));
  float k = 12.0 * h / lens.x;
  vec4 w = exp(-pow(vec4(a.z, b.z, c.z, d.z) / k, vec4(2.0))) + 1e-4;
  vec3 n = normalize(cross((c * w.z + d * w.w) / (w.z + w.w), (a * w.x + b * w.y) / (w.x + w.y)));
  return dot(n, p) > 0.0 ? -n : n;
}
vec3 tamed(vec3 c){ c = 1.0 - exp(-max(c, 0.0) * 1.7); c = pow(c, vec3(1.0 / 2.2)); return mix(c, c * c * (3.0 - 2.0 * c), 0.65); }      // a projector cannot make black: the dark must be dark
"""

LAMP_FS = _COMMON + _SHAPED + """
out vec4 o;
uniform vec3 lamp[2], light[2]; uniform vec3 rim; uniform float reach;
float open_(vec3 p, vec3 to, vec2 px){                                        // 1 lit, 0 in a shadow: the way to the lamp, looked at in the projector's own picture
  vec3 way = to - p; float far = length(way), clear = 1.0, j = hash(px) * 0.5 + 0.5;
  way /= far;
  float s = 0.0, most = min(far, 0.55);
  for (int i = 0; i < 22; i++) {
    s = most * pow((float(i) + j) / 22.0, 1.7);
    vec3 q = p + way * (s + 0.004); if (q.z < 0.06) break;
    vec2 u = at(q.xy / q.z * lens.x + lens.yz);
    if (any(lessThan(u, vec2(0.0))) || any(greaterThan(u, vec2(1.0)))) break;
    vec2 g = texture(shape, u).rg; float d = q.z - g.r;                         // how far behind the surface there
    if (g.g > 0.4 && d > 0.0 && d < 0.14) clear = min(clear, 1.0 - smoothstep(0.05, 0.22, (d - 0.0012) / (s + 0.004)) * smoothstep(0.55, 0.25, s) * smoothstep(0.14, 0.09, d));
    if (clear < 0.02) break;
  }
  return clear;
}
void main(){
  vec2 px = vec2(gl_FragCoord.x, rows - gl_FragCoord.y) * reach; float here = texture(shape, at(px)).g;
  if (here < 0.004) { o = vec4(0.0); return; }
  vec3 p = spot(px), n = facing(px, lens.w), v = normalize(-p);
  float grain = noise(p * vec3(90.0, 30.0, 90.0));
  vec3 paint = vec3(1.0, 0.94, 0.86) * (0.80 + 0.30 * grain), sum = paint * rim * (0.012 + 0.10 * pow(1.0 - max(dot(n, v), 0.0), 3.0));
  for (int i = 0; i < 2; i++) {
    vec3 to = lamp[i] - p; float far = length(to); to /= far;
    float face = dot(n, to); if (face <= 0.0) continue;
    float shine = pow(max(dot(n, normalize(to + v)), 0.0), 26.0) * 0.18;
    sum += light[i] * (paint * pow(face, 1.25) + shine) * open_(p, lamp[i], px) / (0.07 + 3.2 * far * far);      // a pool of light, and night beyond it
  }
  o = vec4(tamed(sum) * here, 1.0);
}"""

WAVES_FS = _COMMON + _SHAPED + """
out vec4 o;
uniform vec3 middle, axis; uniform vec4 band;      // the length of a wave, their clock, their width, fine lines
uniform vec4 hue; uniform vec4 rings[2]; uniform float reach;      // where the colours begin, their range, brightness, loudness
vec3 pure(float h){ vec3 c = 0.5 + 0.5 * cos(6.28318531 * (h + vec3(0.0, 0.33, 0.67))); float lo = min(c.r, min(c.g, c.b)), hi = max(c.r, max(c.g, c.b)); return (c - lo) / max(hi - lo, 1e-3); }
void main(){
  vec2 px = vec2(gl_FragCoord.x, rows - gl_FragCoord.y) * reach; float here = texture(shape, at(px)).g;
  if (here < 0.004) { o = vec4(0.0); return; }
  vec3 p = spot(px), n = facing(px, 1.5 * lens.w), v = normalize(-p), q = p - middle;
  float bend = (noise(p * 3.0 + drift(vec3(0.0, 0.06, 0.0), T)) - 0.5) * 0.8;
  float x = dot(q, axis) / band.x + bend - band.y, w = clamp(fwidth(x), 0.0, 1.0);
  if (w > 0.45) w = 0.45;
  float d = abs(fract(x) - 0.5) * 2.0, on = smoothstep(1.0 - band.z - 0.03 - w, 1.0 - band.z + 0.03 + w, d);      // crisp, and more than half of it dark
  float y = (q.z * 1.0) / (band.x * 0.42), wy = clamp(fwidth(y), 1e-4, 0.5), line = smoothstep(0.09 + wy, 0.05, abs(fract(y) - 0.5)) * (1.0 - smoothstep(0.25, 0.5, wy)) * band.w;
  float round_ = 0.20 + 0.80 * pow(max(dot(n, v), 0.0), 1.4), side = 0.50 + 0.50 * dot(n, normalize(vec3(0.9 * sin(T * turns(0.23)), -0.6, -0.4)));
  float h = hue.x + hue.y * (0.05 * sin(2.4 * floor(x + band.y + 0.5)) + 0.10 * q.y);
  vec3 a = mix(pure(h), vec3(1.0, 0.85, 0.6), 0.06);
  vec3 c = a * on * (0.60 + 0.40 * smoothstep(1.0 - band.z, 1.0, d)) * 1.35 + a * line * (1.0 - on) * 0.16;
  c *= round_ * (0.25 + 1.15 * side * side) * (0.85 + 0.45 * hue.w);
  for (int i = 0; i < 2; i++) c += rings[i].y * exp(-pow((length(q) - rings[i].x) / 0.05, 2.0)) * mix(a, vec3(1.0), 0.3) * on * 0.9;      // a snare sends a shell of light out through the space
  o = vec4(tamed(c * hue.z) * here, 1.0);
}"""

SEEDS_FS = _COMMON + _SHAPED + """
layout(location = 0) out vec4 base;            // where it sits, and whether there is one
layout(location = 1) out vec4 stand;           // the way it points, how tall
uniform vec4 grow;             // cell in output px, height by width, clock, how loud
uniform vec3 middle; uniform vec4 rings[2];
void main(){
  vec2 c = gl_FragCoord.xy * grow.x, sum = vec2(0.0); float n = 0.0; vec2 own = floor(gl_FragCoord.xy);
  c += grow.x * vec2(0.5 * mod(own.y, 2.0) - 0.25, 0.0) + grow.x * 0.55 * (vec2(hash(own), hash(own + 71.3)) - 0.5);      // rows like bricks, and each off its place
  for (int j = -3; j <= 3; j++) for (int i = -3; i <= 3; i++) {                 // on the thing's own middle within the cell: a thin leaf gets one too
    vec2 q = c + vec2(i, j) * grow.x * 0.155; float h = step(0.5, texture(shape, at(q)).g);
    sum += q * h; n += h; }
  if (n < 4.0) { base = stand = vec4(0.0); return; }
  c = sum / n;
  if (texture(shape, at(c)).g < 0.5) { base = stand = vec4(0.0); return; }
  vec3 p = spot(c), up = facing(c, max(0.22 * grow.x, lens.w));
  up = normalize(up + 0.45 * (vec3(hash(own + 3.1), hash(own + 5.7), hash(own + 9.2)) - 0.5));
  float wide = 0.58 * grow.x * p.z / lens.x * mix(0.7, 1.0, min(n / 30.0, 1.0)) * (0.66 + 0.55 * hash(own + 33.0));
  float swell = 0.5 + 0.5 * sin(9.0 * p.x + 6.0 * p.y - grow.z * turns(0.9) + 6.28 * 0.25 * hash(own + 1.7));
  float own_ = hash(own + 13.0), tall = 0.40 + 1.55 * own_ * own_ + 0.65 * swell + 0.55 * grow.w;
  for (int i = 0; i < 2; i++) tall += 0.10 * rings[i].y * exp(-pow((length(p - middle) - rings[i].x) / 0.08, 2.0));
  base = vec4(p, wide); stand = vec4(up, wide * tall * grow.y);
}"""

GROUND_FS = _COMMON + _SHAPED + """
out vec4 o; uniform vec3 ember; uniform float reach;
void main(){                                                                  // between the crystals the surface itself glows a little
  vec2 px = vec2(gl_FragCoord.x, rows - gl_FragCoord.y) * reach; float here = texture(shape, at(px)).g;
  if (here < 0.004) { o = vec4(0.0); return; }
  float f = noise(spot(px) * vec3(40.0, 22.0, 40.0) + drift(vec3(0.0, 0.25, 0.0), T));
  o = vec4(tamed(ember * (0.08 + 0.70 * f * f)) * here, 1.0);
}"""

# A six-sided crystal: sides that lean in a little, a point of six faces. Drawn as triangles, one instance a texel of `seeds`.
_CRYSTAL = """
const vec2 SIDE[6] = vec2[6](vec2(1, 0), vec2(0.5, 0.8660254), vec2(-0.5, 0.8660254), vec2(-1, 0), vec2(-0.5, -0.8660254), vec2(0.5, -0.8660254));
void frame(vec3 n, float turn, out vec3 u, out vec3 w){ vec3 a = normalize(cross(n, abs(n.y) < 0.8 ? vec3(0, 1, 0) : vec3(1, 0, 0))), b = cross(n, a); u = a * cos(turn) + b * sin(turn); w = b * cos(turn) - a * sin(turn); }
float slope_(float r, float tall){ return (tall - max(tall - 0.95 * r, 0.25 * tall)) / r; }
"""
CRYSTALS_VS = _COMMON + _CRYSTAL + """
uniform sampler2D base, stand; uniform ivec2 most; uniform vec2 out_;       // seeds across and down; the output's size
flat out vec4 B; flat out vec4 S; flat out vec3 U, W, N; flat out ivec2 who; out vec3 q; flat out int face_;
void main(){
  who = ivec2(gl_InstanceID % most.x, gl_InstanceID / most.x); B = texelFetch(base, who, 0); S = texelFetch(stand, who, 0);
  if (B.w <= 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  frame(S.xyz, 6.28 * hash(vec2(who) + 21.0), U, W);
  int k = gl_VertexID / 9, v = gl_VertexID % 9;                                // nine corners a side: two triangles of its face, one of its tip
  float r = B.w, tall = S.w, slope = slope_(r, tall), waist = (tall - r * slope) / (1.0 - 0.10 * slope), low = -1.2 * r;
  bool up = v == 2 || v == 4 || v == 5 || v == 6 || v == 7, right = v == 1 || v == 2 || v == 4 || v == 7;
  float z = up ? waist : low, wide = (r - 0.10 * z) / 0.8660254, an = 1.04719755 * (float(k) + (right ? 0.5 : -0.5));
  q = v == 8 ? vec3(0.0, 0.0, tall) : vec3(wide * cos(an), wide * sin(an), z);
  vec3 m = v < 6 ? vec3(SIDE[k], 0.10) : vec3(SIDE[k] * slope, 1.0); N = normalize(U * m.x + W * m.y + S.xyz * m.z); face_ = k;
  vec3 P = B.xyz + U * q.x + W * q.y + S.xyz * q.z; vec2 px = P.xy / P.z * lens.x + lens.yz;
  gl_Position = vec4((px / out_ * 2.0 - 1.0) * vec2(1.0, -1.0) * P.z, 1.01 * P.z - 0.101, P.z);
}"""
CRYSTALS_FS = _COMMON + _SHAPED + _CRYSTAL + """
out vec4 o; flat in vec4 B; flat in vec4 S; flat in vec3 U, W, N; flat in ivec2 who; in vec3 q; flat in int face_;
uniform sampler2D base, stand; uniform ivec2 most;
uniform vec3 lamp[2], light[2]; uniform vec4 hue; uniform vec3 ember; uniform float reach;
vec3 pure(float h){ vec3 c = 0.5 + 0.5 * cos(6.28318531 * (h + vec3(0.0, 0.33, 0.67))); float lo = min(c.r, min(c.g, c.b)), hi = max(c.r, max(c.g, c.b)); return (c - lo) / max(hi - lo, 1e-3); }
bool hides(vec3 p, vec3 d, ivec2 c, float far){                              // does the crystal of that place stand between here and the lamp?
  vec4 b = texelFetch(base, c, 0); if (b.w <= 0.0) return false;
  vec4 s = texelFetch(stand, c, 0); vec3 r = p - b.xyz, x = cross(d, s.xyz); float l = length(x);
  if (l > 0.05 && abs(dot(r, x)) > 1.2 * b.w * l) return false;
  vec3 u, w; frame(s.xyz, 6.28 * hash(vec2(c) + 21.0), u, w); vec3 o_ = vec3(dot(r, u), dot(r, w), dot(r, s.xyz)), e = vec3(dot(d, u), dot(d, w), dot(d, s.xyz));
  float slope = slope_(b.w, s.w), a = 0.002, z = far;
  for (int i = 0; i < 12; i++) {
    vec3 m = i < 6 ? vec3(SIDE[i], 0.10) : vec3(SIDE[i - 6] * slope, 1.0); float den = dot(m, e), num = (i < 6 ? b.w : s.w) - dot(m, o_);
    if (abs(den) < 1e-7) { if (num < 0.0) return false; } else if (den < 0.0) a = max(a, num / den); else z = min(z, num / den);
    if (a > z) return false; }
  return true;
}
void main(){
  vec2 px = vec2(gl_FragCoord.x, rows - gl_FragCoord.y) * reach, g = texture(shape, at(px)).rg;
  vec3 p = B.xyz + U * q.x + W * q.y + S.xyz * q.z;
  if (g.g < 0.004 || abs(B.z - g.r) > 0.18 || p.z > g.r + 0.03) discard;      // light that would land on something else, or on nothing
  vec3 v = normalize(-p); float up = q.z / S.w, own = hash(vec2(who) + 40.0), slope = slope_(B.w, S.w), one = -1e9, two = -1e9;
  for (int i = 0; i < 6; i++) {                                                // how near the next face is: the edges catch the light
    float k = dot(q.xy, SIDE[i]), m = (k + 0.10 * q.z - B.w) / 1.005; if (m > one) { two = one; one = m; } else two = max(two, m);
    m = (k * slope + q.z - S.w) / sqrt(1.0 + slope * slope); if (m > one) { two = one; one = m; } else two = max(two, m); }
  float fine = B.z / lens.x * reach, edge = smoothstep(0.035 * B.w + fine, 0.3 * fine, one - two), low = smoothstep(-0.10, 0.80, up);
  vec3 tint = pure(hue.x + 0.09 + hue.y * (0.30 * (own - 0.5) + 0.22 * B.y)); tint = mix(tint, vec3(1.0, 0.9, 0.8), 0.10);
  vec3 sum = tint * 0.03 * low + ember * 0.55 * exp(-max(up, 0.0) * 6.0) * (0.4 + 0.6 * own);      // deep between its neighbours it is dark, and lit from below
  for (int i = 0; i < 2; i++) {
    vec3 to = lamp[i] - p; float far = length(to); to /= far; float face = dot(N, to); if (face <= 0.0) continue;
    float clear = 1.0;
    if (i == 0) for (int k = 0; k < 9; k++) { ivec2 c = who + ivec2(k % 3, k / 3) - 1; if (k == 4 || any(lessThan(c, ivec2(0))) || any(greaterThanEqual(c, most))) continue; if (hides(p, to, c, far)) { clear = 0.08; break; } }
    sum += light[i] * clear * (tint * face * face + vec3(1.0, 0.95, 0.85) * pow(max(dot(N, normalize(to + v)), 0.0), 40.0) * 0.8) * (0.22 + 0.78 * low) / (0.16 + 2.6 * far * far);
  }
  sum += edge * low * mix(tint, vec3(1.0), 0.35) * hue.z * 0.28;
  o = vec4(tamed(sum) * g.g, 1.0);
}"""


class Forms:
    """The drawing part, one for a window's context. `draw` gives the texture with one look as light."""

    def __init__(self, ctx, threaded=True):
        import moderngl
        self.ctx, self.mgl, self.source = ctx, moderngl, Source(threaded)
        self.progs, self.targets, self.form, self._tex = {}, {}, None, None

    def release(self):
        for p, vao in self.progs.values():
            vao.release()
            p.release()
        for t in self.targets.values():
            for o in t[1:]:
                o.release()
        if self._tex is not None:
            self._tex.release()
        self.progs, self.targets, self._tex, self.form = {}, {}, None, None

    def _prog(self, name):
        if name not in self.progs:                                      # made when it is first shown
            p = self.ctx.program(vertex_shader=CRYSTALS_VS if name == "crystals" else _FULL, fragment_shader=dict(shape=SHAPE_FS, lamp=LAMP_FS, waves=WAVES_FS, seeds=SEEDS_FS, ground=GROUND_FS, crystals=CRYSTALS_FS)[name])
            self.progs[name] = (p, self.ctx.vertex_array(p, []))
        return self.progs[name]

    def _target(self, name, size, kinds=(("f1", 4),), smooth=True):
        t = self.targets.get(name)
        if t is None or t[0] != size:
            for o in (t or ())[1:]:
                o.release()
            texs = [self.ctx.texture(size, n, dtype=d) for d, n in kinds]
            for x in texs:
                x.repeat_x = x.repeat_y = False
                x.filter = (self.mgl.LINEAR,) * 2 if smooth else (self.mgl.NEAREST,) * 2
            t = self.targets[name] = (size, self.ctx.framebuffer(texs), *texs)
        return t

    def _many(self, size):
        """Where the crystals are drawn: with depth, and four samples a pixel for smooth edges when the graphics card has them."""
        t = self.targets.get("many")
        if t is None or t[0] != size:
            for o in (t or ())[1:]:
                o.release()
            n = min(4, self.ctx.max_samples)
            colour, depth = self.ctx.renderbuffer(size, 4, samples=n), self.ctx.depth_renderbuffer(size, samples=n)
            t = self.targets["many"] = (size, self.ctx.framebuffer([colour], depth), colour, depth)
        return t[1]

    def _run(self, name, target, size, vertices=3, instances=1, **values):
        p, vao = self._prog(name)
        for k, v in values.items():
            if k in p:
                if isinstance(v, np.ndarray):
                    p[k].write(v.astype("f4").tobytes())
                else:
                    p[k].value = v
        target.use()
        self.ctx.viewport = (0, 0, *size)
        vao.render(self.mgl.TRIANGLES, vertices=vertices, instances=instances)

    def texture(self, f):
        """The form for a shader: see the top of this file."""
        if self.form is not f:
            if self._tex is not None:
                self._tex.release()
            rows, cols = f.data.shape[:2]
            self._tex = self.ctx.texture((cols, rows), 4, f.data.tobytes(), dtype="f4")
            self._tex.filter, self._tex.repeat_x, self._tex.repeat_y = (self.mgl.LINEAR,) * 2, False, False
            self.form = f
        return self._tex

    def draw(self, f, size, kind, s):
        """f: Form. size: of the window. kind: one of KINDS. s: what `settings` gives."""
        ctx, back = self.ctx, _bound(self.ctx)
        ctx.disable(self.mgl.BLEND)
        rows, cols = f.data.shape[:2]
        common = dict(lens=(f.focal, *f.centre, f.step), cells=(float(cols), float(rows)), T=s["T"], loop_=getattr(s["T"], "loop", 0.0), middle=s["middle"], rings=np.array(s["rings"], float), reach=f.size[0] / size[0], rows=float(size[1]))
        shape = self._target("shape", (cols, rows), (("f4", 4),))
        self.texture(f).use(0)
        self._run("shape", shape[1], (cols, rows), form=0, swell=s["swell"][kind], **common)
        shape[2].use(0)
        light = dict(shape=0, lamp=np.array(s["lamps"]), light=np.array(s["lights"][kind]), hue=s["hue"], ember=s["ember"], grow=s["grow"], **common)
        if kind == "crystals":
            n = tuple(min(int(math.ceil(a / s["grow"][0])) + 1, m) for a, m in zip(f.size, SEEDS))
            seeds = self._target("seeds", n, (("f4", 4), ("f4", 4)), smooth=False)
            self._run("seeds", seeds[1], n, **light)
            shape[2].use(0)
            seeds[2].use(1)
            seeds[3].use(2)
            many, out = self._many(size), self._target(kind, size)
            many.clear(depth=1.0)
            self._run("ground", many, size, **light)
            ctx.enable(self.mgl.DEPTH_TEST)
            try:
                self._run(kind, many, size, vertices=54, instances=n[0] * n[1], base=1, stand=2, most=n, out_=tuple(float(x) for x in f.size), **light)
            finally:
                ctx.disable(self.mgl.DEPTH_TEST)
            ctx.copy_framebuffer(out[1], many)
        else:
            out = self._target(kind, size)
            self._run(kind, out[1], size, rim=s["rim"], axis=s["axis"], band=s["band"], **light)
        if back is not None:
            back.use()
        return out[2]


def settings(v, f, t, phase, beat, calm=False):
    """The numbers of one frame from the controls (`room.State.values`), the clocks and what the music does. Nothing here jumps: `beat` follows slowly."""
    x, y, wide, high, front = f.middle
    k = CALM if calm else 1.0
    bass, level = k * beat["bass"], k * beat["level"]
    push = v["room_depth"] / 0.09
    a = t * _time.rate(t, 0.33)
    # the lamp goes round the thing, just before it: always from the side, so that it grazes the surface and never flattens it
    side, up, near = wide * 0.75 + 0.17, high * 0.65 + 0.17, 0.10 + 0.03 * math.sin(t * _time.rate(t, 0.33 * 0.53))
    lamp = np.array([x + side * math.sin(a), y - up * math.cos(a), front - near])
    other = np.array([x - 1.1 * side * math.sin(a + 0.4), y + up * math.cos(a + 0.4), front - 0.20])
    h = v["room_hue"]
    warm, cold, ember = np.array([1.0, 0.66, 0.34]), np.array([0.20, 0.50, 1.0]), np.array([1.0, 0.30, 0.06])
    if h > 0.004:
        warm, cold, ember = 0.22 + 0.78 * _colour(h), 0.12 + 0.88 * _colour(h + 0.5 * v["room_range"]), 0.05 + 0.95 * _colour(h + 0.12)
    power = 0.95 * v["room_strength"] * (0.85 + 0.40 * level)
    breath = 0.5 + 0.5 * math.sin(t * _time.rate(t, 0.55))
    cell = min(max(1.95 * v["room_size"], f.size[0] / (SEEDS[0] - 2), f.size[1] / (SEEDS[1] - 2)), 420.0)
    axis = np.array([0.35 * math.sin(t * _time.rate(t, 0.09)), -0.45, -0.85])
    rings = sorted(((r * 0.45, k * s * math.exp(-1.8 * r)) for r, s in beat["rings"] if s > 0), key=lambda q: -q[1])[:2]
    rings = [(*q, 0.0, 0.0) for q in rings + [(9.0, 0.0)] * (2 - len(rings))]
    return dict(T=t, middle=(x, y, 1.0), rings=rings, lamps=[lamp, other], lights=dict(lamp=[warm * power * 0.60, cold * power * v["room_light2"] * 0.06], waves=[warm, cold], crystals=[warm * power, cold * power * v["room_light2"] * 0.9]),
                rim=tuple(cold * 0.45 * v["room_strength"]), ember=tuple(ember * v["room_strength"] * (0.16 + 0.22 * bass + 0.08 * level)),
                swell=dict(lamp=(push * (1.6 + 1.2 * breath + 0.8 * bass), 0.010 * push * (0.7 + 0.5 * bass), 0.115 * push * (0.60 + 0.40 * breath + 0.20 * bass)), waves=(0.6 * push, 0.0, 0.0), crystals=(0.0, 0.0, 0.0)),
                axis=tuple(axis / np.linalg.norm(axis)), band=(2.2 * v["room_size"] / f.focal, phase, min(0.95 * v["room_width"] * (1 + 0.20 * bass), 0.9), v["room_fine"]),
                hue=((0.95 if h <= 0.004 else h), v["room_range"], v["room_strength"], level), grow=(cell, 1.25 * push, t, 0.85 * level + 0.15 * bass))      # tall crystals that jumped with each kick would make their edges flicker
