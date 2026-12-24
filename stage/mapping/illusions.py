"""Optical illusions on a measured room: light that seems to belong to the real things in it.

WHAT THE EYE SHALL BELIEVE
    lamp       The shadows of the plants come loose from the plants and wander: somebody carries two lamps slowly through this room, a golden and a blue one, and I cannot see them.

WHAT GOOD MEANS HERE, as things that can be checked (stage.mapping.looking measures them, tests/stage/test_stage_illusions.py asks for them)
    dark ground       at least 45 % of the picture is darker than 4 % of full light: a projector cannot make black, so what is not lit must be left alone
    bright rims       a rim is at least 4 times as bright as the ground beside it, and no more than 2 % of the picture is blown out
    three scales      fine (2 to 6 px), middle (8 to 24 px) and large (40 to 160 px) detail each hold at least 8 % of the picture's variation. For looks with ornament; plain light has the
                      detail of the real things
    little at once    in a sixtieth of a second no more than 12 % of the picture changes by more than 2 % of full light: nothing jumps, nothing swims
    in its place      light ends where the real thing ends: within 2 px; shadows lie where geometry puts them: within 3 px,
                      or within the size to which the shadow enlarges one cell of the scan

HOW THE LAMP WORKS
A projector pixel lights exactly one real spot, and the measurement says where that spot is and which way it faces. So the light that a lamp at any place would throw on it can be worked out, and
the projector gives it that light. What the projector's own light does by itself is taken out first: it falls off with distance and on slanted surfaces, and would give the trick away.

    shadow     the measured surface as a mesh, seen from the lamp: how far each way is free. Leaves are sheets, as they are in life.
    light      for each pixel: is the lamp in view of its spot (a lamp has a size, so shadows get softer the further they fall), how does the spot face it, how far is it

World and lengths as in stage.mapping.forms: the projector's lens is the origin, x right, y down, z forward, 1 is the room's middle distance."""
import math
from typing import NamedTuple

import numpy as np

from .blocks import _FULL, _bound

KINDS = ("lamp",)
JUMP = 0.025                   # share of the distance: neighbours further apart are two surfaces
CAST = 2048                    # the shadow picture's side
WIDE = 3.2                     # the most it sees: tan of half its angle. As a rule it is cut to what there is


class Space(NamedTuple):
    """A measured room for the graphics card: rows from the top, one cell is `step` projector px."""
    form: object               # stage.mapping.forms.Form
    way: object                # float32 (rows, cols, 4): the way each spot faces (towards the lens), and how much light comes through it from behind (a leaf)
    light: object              # float32 (rows, cols, 3): how strongly each spot gives light back, 0..1, or None
    rim: object                # float32 (rows, cols of its own): projector px to the nearest known outline, above 0 inside; or None
    leaves: object             # float32 (h, w, 4): stage.mapping.ways, the way along and across each leaf, rows from the top; or None
    heart: tuple               # where the light has most to play with: the middle of what stands before the walls, and of what hangs or stands behind it
    some: object               # a few hundred to a few thousand of the spots, for sums on the processor


def places(f):
    """(rows, cols, 3): where every cell's spot is."""
    rows, cols = f.data.shape[:2]
    x = (np.arange(cols) + 0.5) * f.step
    y = (np.arange(rows) + 0.5) * f.step
    ray = np.stack([np.broadcast_to((x - f.centre[0]) / f.focal, (rows, cols)), np.broadcast_to(((y - f.centre[1]) / f.focal)[:, None], (rows, cols)), np.ones((rows, cols))], -1)
    return ray * f.data[..., :1]


def calmed(n, z, rounds=10, walls=(), P=None):
    """Directions without the scan's own noise: spread out on each surface, never over an edge; a flat wall is flat. What is larger than about 20 px stays, like the folds of a cloth."""
    z = z.astype(np.float32)
    ways = ((0, 1), (0, -1), (1, 0), (-1, 0))
    k = [np.exp(-(np.abs(np.roll(z, w, (0, 1)) - z) / (0.35 * JUMP * z)) ** 2).astype(np.float32) * (np.clip(4 * ((np.roll(n, w, (0, 1)) * n).sum(-1) - 0.55), 0, 1)) for w in ways]
    total = 1 + sum(k)
    for _ in range(rounds):
        s = n.copy()
        for w, a in zip(ways, k):
            s += np.roll(n, w, (0, 1)) * a[..., None]
        n = s / total[..., None]
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    for normal, at in walls:                                                       # (its normal, a point of it): what lies on it and faces its way is the wall itself
        normal = np.asarray(normal, np.float32)
        off = np.abs((P - np.asarray(at, np.float32)) @ normal)
        on = np.clip(2.0 - off / 0.006, 0, 1) * np.clip(12 * ((n @ normal) - 0.90), 0, 1)
        n = n + (normal - n) * on[..., None]
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    return n.astype(np.float32)


def facing(f, rounds=3):
    """The way each spot faces: from neighbours on the same surface only, then smoothed on it. Never across an edge."""
    P, z = places(f).astype(np.float32), f.data[..., 0]

    def side(ax):
        a, b = np.roll(P, -1, ax) - P, P - np.roll(P, 1, ax)
        da, db = np.abs(np.roll(z, -1, ax) - z), np.abs(z - np.roll(z, 1, ax))
        lim = JUMP * z
        wa, wb = (da < lim).astype(np.float32), (db < lim).astype(np.float32)
        n = np.maximum(wa + wb, 1e-6)
        both = (a * wa[..., None] + b * wb[..., None]) / n[..., None]
        return np.where((wa + wb > 0)[..., None], both, np.where((da < db)[..., None], a, b))
    n = np.cross(side(0), side(1))
    n *= np.where((n * P).sum(-1) > 0, -1.0, 1.0)[..., None]                 # towards the lens
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    for _ in range(rounds):
        s, w = n * 1.0, np.ones_like(z)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            m = np.roll(n, (dy, dx), (0, 1))
            k = np.exp(-(np.abs(np.roll(z, (dy, dx), (0, 1)) - z) / (0.4 * JUMP * z)) ** 2) * np.clip(4 * ((m * n).sum(-1) - 0.6), 0, 1)
            s += m * k[..., None]
            w += k
        n = s / np.maximum(np.linalg.norm(s, axis=-1, keepdims=True), 1e-12)
    return n.astype(np.float32)


def standing_out(f, walls=None):
    """How far each spot stands before the wall behind it."""
    P, z, m = places(f), f.data[..., 0], f.data[..., 2] > 0.5
    if walls:
        return np.where(m, np.min([np.maximum((P - np.asarray(at)) @ np.asarray(n), 0) for n, at in walls], axis=0), 0).astype(np.float32)
    try:
        import cv2
    except ImportError:
        return np.zeros_like(z)
    small = cv2.resize(np.where(m, z, 0).astype(np.float32), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST)
    n = max(min(small.shape) // 3, 3) | 1
    behind = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((n, n), np.uint8))              # narrower than a third of the picture: a thing; what is round it: the wall
    return np.where(m, np.maximum(cv2.resize(behind, z.shape[::-1], interpolation=cv2.INTER_LINEAR) - z, 0), 0).astype(np.float32)


def plants(things, light, size, most=2):
    """Which of the mapped things are plants with their whole outline known: green for the most part, and not cut off by the picture's border. things: for each its rings in projector px. The largest first."""
    import cv2
    rows, cols = light.shape[:2]
    g = np.sqrt(np.clip(light, 0, 1))
    green = np.clip(11 * (g[..., 1] - 0.5 * (g[..., 0] + g[..., 2])), 0, 1) > 0.25
    each = []
    for rings in things:
        m = np.zeros((rows, cols), np.uint8)
        k = np.array([cols / size[0], rows / size[1]])
        cv2.fillPoly(m, [np.round(np.asarray(r, float) * k * 16).astype(np.int32) for r in rings], 1, cv2.LINE_8, 4)
        ys, xs = np.nonzero(m)
        if len(xs) and green[m > 0].mean() > 0.60 and min(xs.min(), ys.min()) >= 6 and xs.max() <= cols - 7 and ys.max() <= rows - 7:
            each.append((len(xs), [rings], m))
    each.sort(key=lambda q: -q[0])
    out = []
    while each:                                                                  # what touches belongs together: a map may cut one leaf into three
        n, rings, m = each.pop(0)
        k = 0
        while k < len(each):
            if (cv2.dilate(m, np.ones((9, 9), np.uint8)) & each[k][2]).any():
                q = each.pop(k)
                n, rings, m, k = n + q[0], rings + q[1], m | q[2], 0
            else:
                k += 1
        if n >= 0.002 * m.size:
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            out.append((n, _outline(m, size) if len(rings) > 1 else rings[0], m > 0))
    return [(r, m) for _, r, m in sorted(out, key=lambda q: -q[0])[:most]]


def _outline(m, size):
    """The rings of a shape made of cells, in projector px."""
    import cv2
    got, _ = cv2.findContours(cv2.resize(m, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    k = np.array([size[0] / m.shape[1], size[1] / m.shape[0]]) / 2
    return [(c[:, 0] + 0.5) * k for c in got if len(c) > 12]


def rim_of(f, height):
    """`rim` when no outlines were drawn: from the scan's own steps in depth."""
    try:
        import cv2
    except ImportError:
        return np.zeros((2, 2), np.float32) - 64
    m = np.repeat(np.repeat((height > 0.02).astype(np.uint8), int(f.step), 0), int(f.step), 1)
    if not m.any() or m.all():
        return np.zeros((2, 2), np.float32) - 64
    return np.clip(cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5), -64, 64).astype(np.float32)


def _heart(f, height, leaf):
    P, on = places(f), f.data[..., 2] > 0.5
    a = leaf > 0.4
    if a.sum() < 200:                                                             # no plants: whatever stands out
        a = on & (height > 0.04)
    all_ = P[on] if on.any() else P.reshape(-1, 3)
    mid = np.median(all_, axis=0)
    a = np.median(P[a], axis=0) if a.sum() >= 200 else mid
    far = all_[np.abs(all_[:, 0] - a[0]) > 0.15]                                   # the larger side beside it
    b = np.median(far[far[:, 0] > a[0]] if (far[:, 0] > a[0]).sum() > (far[:, 0] < a[0]).sum() else far[far[:, 0] < a[0]], axis=0) if len(far) > 200 else mid
    return tuple(float(v) for v in a), tuple(float(v) for v in b)


def space(f, light=None, walls=None, noisy=False, rim=None, leaves=None, plant=None):
    """What the looks need besides the form itself. walls: [(normal, a point), ...] of the measured flat walls. noisy: from a real scan."""
    height = standing_out(f, walls)
    n = facing(f)
    if noisy:
        n = calmed(n, f.data[..., 0], walls=walls or (), P=places(f).astype(np.float32))
    leaf = np.zeros(n.shape[:2], np.float32)
    if light is not None:                                                                     # what stands before the wall and is green lets light through
        g = np.sqrt(np.clip(light, 0, 1))
        leaf = np.clip(height / 0.03, 0, 1) * np.clip(11 * (g[..., 1] - 0.5 * (g[..., 0] + g[..., 2])), 0, 1)
    if plant is not None:                                                                 # a plant is one as a whole, its brown edges too; glass and sticks beside it are not
        leaf = plant.astype(np.float32)
    return Space(f, np.concatenate([n, leaf.astype(np.float32)[..., None]], -1), light, rim if rim is not None else rim_of(f, height), leaves, _heart(f, height, leaf), places(f)[::12, ::12][f.data[::12, ::12, 2] > 0.5])


# ------------------------------------------------------------------ drawing

_ROOM = """
uniform sampler2D form, way_, rim_; uniform vec4 lens; uniform vec2 cells;            // lens: focal, centre, px a cell
vec3 spot(vec2 px, float z){ return vec3((px - lens.yz) / lens.x, 1.0) * z; }
vec2 uv_(vec2 px){ return px / (lens.w * cells); }
#define JUMP %(J)f
// What a pixel lights: the depth, the way it faces, whether light comes through, and whether anything is there. The scan knows an outline to a cell; here the outline is the smooth line through
// those cells, so that no stairs show.
vec4 facing_; float leaf_, here_;
float surface(vec2 px){
  vec2 at = px / lens.w - 0.5; ivec2 c = ivec2(round(at)); float lo = 1e9, hi = 0.0; vec4 g[9]; float w[9]; int k = 0;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++, k++) { ivec2 q = clamp(c + ivec2(x, y), ivec2(0), ivec2(cells) - 1); g[k] = texelFetch(form, q, 0); vec2 d = at - vec2(c + ivec2(x, y)); w[k] = exp(-1.1 * dot(d, d));
    if (g[k].b > 0.5) { lo = min(lo, g[k].r); hi = max(hi, g[k].r); } }
  float mid = hi > lo * (1.0 + JUMP) ? 0.5 * (lo + hi) : 1e9, front = 0.0, all = 0.0, some = 0.0;
  for (int i = 0; i < 9; i++) { all += w[i]; if (g[i].b > 0.5) { some += w[i]; if (g[i].r < mid) front += w[i]; } }
  here_ = smoothstep(0.35, 0.60, some / all); if (some <= 0.0) { facing_ = vec4(0.0, 0.0, -1.0, 0.0); return 1.0; }
  float line = textureLod(rim_, uv_(px), 0.0).r; bool near = front > 0.5 * some; if (abs(line) < 5.0 && front > 0.0 && front < some) near = line > 0.0;      // the map knows the outline better
  float z = 0.0, n = 0.0; vec4 f = vec4(0.0); k = 0;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++, k++) if (g[k].b > 0.5 && (g[k].r < mid) == near) { z += g[k].r * w[k]; n += w[k]; f += texelFetch(way_, clamp(c + ivec2(x, y), ivec2(0), ivec2(cells) - 1), 0) * w[k]; }
  facing_ = vec4(normalize(f.xyz), f.w / n); return z / n;
}
""" % dict(J=JUMP)
SHADOW_VS = "#version 330\n" + _ROOM + """
uniform mat4 thrown; uniform vec3 lamp; out float far_; out float plant; flat out float torn;
void main(){                                                                    // two triangles a cell; one at an edge belongs to what is nearer, up to its middle
  int n = int(cells.x) - 1, k = gl_VertexID / 6, q = gl_VertexID %% 6; ivec2 c = ivec2(k %% n, k / n);
  ivec2 o = q == 0 ? ivec2(0, 0) : q == 1 || q == 4 ? ivec2(1, 0) : q == 2 || q == 3 ? ivec2(0, 1) : ivec2(1, 1);
  vec4 z = vec4(texelFetch(form, c, 0).r, texelFetch(form, c + ivec2(1, 0), 0).r, texelFetch(form, c + ivec2(0, 1), 0).r, texelFetch(form, c + ivec2(1, 1), 0).r);
  vec4 here = vec4(texelFetch(form, c, 0).b, texelFetch(form, c + ivec2(1, 0), 0).b, texelFetch(form, c + ivec2(0, 1), 0).b, texelFetch(form, c + ivec2(1, 1), 0).b);
  float lo = min(min(z.x, z.y), min(z.z, z.w)), hi = max(max(z.x, z.y), max(z.z, z.w));
  torn = min(min(here.x, here.y), min(here.z, here.w)) < 0.5 ? 1.0 : 0.0;
  float mine = o.y == 0 ? (o.x == 0 ? z.x : z.y) : (o.x == 0 ? z.z : z.w); vec2 at = vec2(c + o) + 0.5;
  if (hi - lo > %(J)f * lo && mine > lo * (1.0 + 0.5 * %(J)f)) {
    vec2 near_ = vec2(0.0); float n = 0.0; for (int i = 0; i < 4; i++) if (z[i] <= lo * (1.0 + 0.5 * %(J)f)) { near_ += vec2(c) + vec2(i %% 2, i / 2) + 0.5; n += 1.0; }
    near_ /= n; at = n > 1.5 && n < 2.5 && abs(near_.x - float(c.x) - 1.0) > 0.1 ? vec2(float(c.x) + 1.0, at.y) : n > 1.5 && n < 2.5 && abs(near_.y - float(c.y) - 1.0) > 0.1 ? vec2(at.x, float(c.y) + 1.0) : mix(near_, at, 0.5); mine = lo; }
  vec3 P = spot(at * lens.w, mine);
  plant = texelFetch(way_, ivec2(at), 0).a; far_ = length(P - lamp); gl_Position = torn > 0.5 ? vec4(2.0, 2.0, 2.0, 1.0) : thrown * vec4(P, 1.0);
}""" % dict(J=JUMP)
SHADOW_FS = "#version 330\nin float far_; in float plant; flat in float torn; out vec2 o; void main(){ if (torn > 0.5) discard; o = vec2(far_, plant); }"

LAMP_FS = "#version 330\n" + _ROOM + """
out vec4 o;
uniform sampler2D shadow0, shadow1, leaves_; uniform mat4 thrown[2]; uniform vec3 lamp[2], tint[2], beam[2]; uniform vec2 open_[2]; uniform vec2 power, size;
uniform float reach, rows, rim, low, seed, shade, wide_, lantern, fall, turned, pulse, between; uniform vec2 least, power_; uniform vec3 both, bulb[2];
float bent(float x){ return pow(1.0 + pow(x / 0.92, 3.0), -1.0 / 3.0); }        // straight up to about half of full light, then it bends and never burns out
float map_(int k, vec2 uv){ return k == 0 ? textureLod(shadow0, uv, 0.0).r : textureLod(shadow1, uv, 0.0).r; }
float free_(int k, vec3 P, vec3 N, vec2 at){                                     // how much of a lamp P sees
  vec3 to = lamp[k] - P; float far = length(to), slant = clamp(dot(N, to / far), 0.0, 1.0);
  vec4 q = thrown[k] * vec4(P, 1.0); if (q.w <= 0.0) return 1.0;
  vec2 uv = q.xy / q.w * 0.5 + 0.5; if (any(lessThan(uv, vec2(0.002))) || any(greaterThan(uv, vec2(0.998)))) return 1.0;
  float turn = 6.2832 * fract(52.9829189 * fract(dot(at, vec2(0.06711056, 0.00583715))) + 0.5 * float(k));
  float bias = 0.0016 + 0.0030 * (1.0 - slant) + min(0.45 / (%(C)f * min(open_[k].x, open_[k].y)) * q.w * sqrt(1.0 - slant * slant) / max(slant, 0.04), 0.05);
  mat2 R = mat2(cos(turn), sin(turn), -sin(turn), cos(turn)); vec2 open = open_[k] / max(q.w, 0.05) * size[k];
  float n = 0.0, sum = 0.0;
  for (int i = 0; i < 10; i++) { float r = sqrt((float(i) + 0.5) / 10.0), a = 2.39996 * float(i); float d = map_(k, uv + R * vec2(cos(a), sin(a)) * r * 1.2 * open); if (d < far - bias) { n += 1.0; sum += d; } }
  if (n < 0.5) return 1.0;
  float d = sum / n; vec2 blur = max(clamp((far - d) / d, 0.02, 3.0) * 1.4 * open, vec2(0.7 / %(C)f));        // the further the shadow falls behind the thing, the softer
  float s = 0.0; for (int i = 0; i < 16; i++) { float r = sqrt((float(i) + 0.5) / 16.0), a = 2.39996 * float(i) + 1.0; s += smoothstep(-bias, 0.0, map_(k, uv + R * vec2(cos(a), sin(a)) * r * blur) - far + 0.5 * bias); }
  return s / 16.0;
}
float veins(vec4 w, float px);
// The other way round: how much of a lamp the PLANT keeps from P (x), how bright the veins are of the spot of the leaf that does (y), how far that is from the plant's foot (z), and the light that falls from its outline inwards (w).
vec4 plant_(int k, vec3 P, vec3 N, vec2 at){
  vec3 to = lamp[k] - P; float far = length(to), slant = dot(N, to / far); if (slant <= 0.02) return vec4(0.0);
  vec4 q = thrown[k] * vec4(P, 1.0); if (q.w <= 0.0) return vec4(0.0);
  vec2 uv = q.xy / q.w * 0.5 + 0.5; if (any(lessThan(uv, vec2(0.002))) || any(greaterThan(uv, vec2(0.998)))) return vec4(0.0);
  float turn = 1.5708 * (mod(floor(at.x), 2.0) + 2.0 * mod(floor(at.y), 2.0)) + 0.4 * float(k), bias = 0.012;      // four neighbours look in four directions; SOFT_FS puts them together
  mat2 R = mat2(cos(turn), sin(turn), -sin(turn), cos(turn)); vec2 open = open_[k] / max(q.w, 0.05) * size[k];
  float n = 0.0, sum = 0.0;
  for (int i = 0; i < 10; i++) { float r = sqrt((float(i) + 0.5) / 10.0), a = 2.39996 * float(i); float d = map_(k, uv + R * vec2(cos(a), sin(a)) * r * 1.2 * open); if (d < far - bias) { n += 1.0; sum += d; } }
  if (n < 0.5) return vec4(0.0);
  float d = sum / n; vec2 blur = max(clamp((far - d) / d, 0.02, 4.0) * 1.4 * open, vec2(0.8 / %(C)f));
  float v = 0.0, f = 0.0, m = 0.0, e = 0.0, b = 0.0;
  for (int i = 0; i < 16; i++) {
    float r = sqrt((float(i) + 0.5) / 16.0), a = 2.39996 * float(i) + 1.0; vec2 o = R * vec2(cos(a), sin(a)) * r;
    vec2 g = k == 0 ? textureLod(shadow0, uv + o * blur, 0.0).rg : textureLod(shadow1, uv + o * blur, 0.0).rg;
    float in_ = g.x < far - bias ? smoothstep(0.35, 0.65, g.y) : 0.0;
    if (in_ > 0.0) { vec3 X = lamp[k] - to / far * g.x; vec2 p = X.xy / X.z * lens.x + lens.yz; vec4 w = textureLod(leaves_, uv_(p + o * 1.2), 0.0);
      float r_ = max(textureLod(rim_, uv_(p + o * 1.2), 0.0).r, 0.0), steep = abs(dot(textureLod(way_, uv_(p), 0.0).xyz, to / far)), flat_ = w.a < 0.5 ? 1.0 : smoothstep(0.24, 0.52, steep);      // a leaf the light only grazes is a smear without veins: it goes
      v += in_ * flat_ * veins(w, 0.003); f += in_ * w.x / 900.0; m += in_; b += in_ * flat_; e += in_ * flat_ * (0.85 * exp(-r_ / 2.2) + 0.42 * exp(-r_ / 9.0)); }
  }
  return vec4(b / 16.0, v / 16.0, f / max(m, 1e-3), e / 16.0) * smoothstep(0.02, 0.22, slant);
}
float foot_(vec2 uv){ return textureLod(leaves_, uv, 0.0).x / 900.0; }
// A leaf's veins: the middle one, and those that leave it to both sides and curve towards the tip; thinner the further out.
float veins(vec4 w, float px){
  if (w.a < 0.5) return 0.0;
  float c = abs(w.z), a = clamp(w.y, 0.0, 1.0), mid = smoothstep(0.020 + px, 0.004, c * (1.0 + 1.5 * a));
  float k = (a - 0.95 * c - 0.55 * c * c) * 7.5 + 0.35 * step(0.0, w.z), f = abs(fract(k) - 0.5), side = smoothstep(0.5 - 0.10 * (1.0 - 1.3 * c) - 6.0 * px, 0.5 - 0.02, f) * smoothstep(0.75, 0.25, c);
  float net = 0.35 * smoothstep(0.42, 0.5, abs(fract((c + 0.12 * sin(k * 6.2832)) * 26.0) - 0.5)) * smoothstep(0.6, 0.1, c);
  return max(mid, max(0.75 * side, net));
}
void main(){
  vec2 px = vec2(gl_FragCoord.x, rows - gl_FragCoord.y) * reach; float mine = surface(px); if (here_ < 0.02) { o = vec4(0.0, 0.0, 0.0, 1.0); return; }
  vec3 P = spot(px, mine), N = facing_.xyz; float leaf = facing_.w, line = textureLod(rim_, uv_(px), 0.0).r;
  // the projector's own light: weaker with distance and on slanted surfaces; ours makes up for it, as far as it can
  float d2 = dot(P, P), own_ = max(dot(N, -P) / sqrt(d2), 0.0) / d2, make = 1.0 / max(own_, 0.22);
  // where the projector itself throws a shadow no light of ours can go. A soft shade round it makes it part of the scene instead of a hole in it
  float beside = line < 0.0 && leaf < 0.5 ? 1.0 - shade * pow(clamp(1.0 + line / wide_, 0.0, 1.0), 2.0) : 1.0;
  vec2 out_ = vec2(textureLod(rim_, uv_(px + vec2(2, 0)), 0.0).r - textureLod(rim_, uv_(px - vec2(2, 0)), 0.0).r, textureLod(rim_, uv_(px + vec2(0, 2)), 0.0).r - textureLod(rim_, uv_(px - vec2(0, 2)), 0.0).r);
  out_ = -out_ / max(length(out_), 1e-3); float thin = line > 0.0 && line < 12.0 ? exp(-max(line - 0.6, 0.0) / 1.9) : 0.0;
  float vein = leaf > 0.05 ? veins(textureLod(leaves_, uv_(px), 0.0), 0.002) : 0.0;
  vec3 sum = vec3(0.13, 0.24, 0.55) * low;
  if (turned > 0.5) {                                                             // only what the plant keeps in the dark is lit: a dark room in which plants of light wander
    vec2 a = vec2(0.0);
    for (int k = 0; k < 2; k++) if (power[k] > 0.0 && leaf < 0.5) {
      vec4 g = plant_(k, P, N, gl_FragCoord.xy); vec3 to = normalize(lamp[k] - P);
      float run = 0.5 + 0.5 * cos(6.2832 * (g.z * 1.1 - pulse + 0.5 * float(k))); run *= run * run;                      // light that climbs slowly from the foot into the leaves
      a[k] = power[k] * (g.x * (0.006 + 0.022 * run) + g.w * (0.55 + 0.60 * run) + g.y * (0.80 + 1.60 * run)) * (0.45 + 0.55 * max(dot(N, to), 0.0));
    }
    float m = min(a.x, a.y); sum = tint[0] * (a.x - m) + tint[1] * (a.y - m) + both * 1.25 * m;                   // where they pass through each other they make a third colour, not white
    // the real plant itself stays dark
    sum *= make * here_; sum *= bent(max(sum.r, max(sum.g, sum.b)));
  } else {
  vec2 lit = vec2(0.0);
  for (int k = 0; k < 2; k++) {
    if (power[k] <= 0.0) continue;
    vec3 to = lamp[k] - P; float far = length(to); to /= far;
    float face = dot(N, to), near_ = pow(0.5 + 0.5 * dot(-to, beam[k]), lantern) * power[k] * exp(-fall * max(far, least[k])) / (max(far, least[k]) * max(far, least[k]) + 0.004);
    if (near_ < 0.0006) continue;
    float see = face > 0.0 || thin > 0.0 ? free_(k, P, N, gl_FragCoord.xy) : 0.0;
    lit[k] = near_ * max(face, 0.0) * see * (1.0 - 0.25 * vein * leaf);
    sum += leaf * near_ * (0.60 * max(-face, 0.0) + 0.06) * mix(vec3(0.30, 0.85, 0.06), vec3(0.75, 1.0, 0.25), vein) * (0.55 + 1.5 * vein) * (0.35 + 0.65 * dot(tint[k], vec3(0.4, 0.5, 0.1)));      // behind the leaf: it glows through, the veins brighter
    vec3 ahead = P + to * 0.02; vec2 way2 = ahead.xy / max(ahead.z, 0.05) * lens.x + lens.yz - px;
    if (thin > 0.0) sum += tint[k] * near_ * rim * thin * pow(max(dot(out_, way2 / max(length(way2), 1e-3)), 0.0), 1.5) * mix(0.3, 1.0, see);                      // a rim on the lamp's side
  }
  vec2 w3 = lit * lit; w3 *= lit; w3 /= max(w3.x + w3.y, 1e-12); sum += mix(tint[0] * w3.x + tint[1] * w3.y, both, between > 0.0 ? 0.0 : 0.85 * smoothstep(0.3, 1.0, 4.0 * w3.x * w3.y)) * (max(lit.x, lit.y) - between * min(lit.x, lit.y));      // each spot belongs to the stronger lamp, and where they are equal it is violet: gold and blue would make grey
  sum *= make * here_ * beside;
  for (int k = 0; k < 2; k++) if (bulb[k].z > 0.0 && dot(P, P) > dot(lamp[k], lamp[k])) {      // the little lamp itself, hanging in the air before what is behind it: a white heart, its colour round it
    float e = length(px - bulb[k].xy) / bulb[k].z;
    sum += here_ * power_[k] * (mix(tint[k], vec3(1.0), 0.25) * 0.85 * exp(-e / 1.9) + tint[k] * 0.30 * exp(-e / 6.0));
    sum = mix(sum, here_ * power_[k] * mix(tint[k], vec3(1.0, 0.96, 0.90), 0.92) * 1.7, exp(-e * e * 0.7));                 // it is brighter than its own pool
  }
  sum *= bent(max(sum.r, max(sum.g, sum.b)));
  }
  vec3 e = pow(max(sum, 0.0), vec3(1.0 / 2.2));
  float d = fract(52.9829189 * fract(dot(gl_FragCoord.xy + 5.588238 * seed, vec2(0.06711056, 0.00583715)))) - 0.5;
  o = vec4(max(e + d / 255.0 * step(0.002, max(e.r, max(e.g, e.b))), 0.0), 1.0);
}""" % dict(C=CAST)


SOFT_FS = """#version 330
uniform sampler2D pic; out vec4 o;
void main(){ vec2 t = 1.0 / vec2(textureSize(pic, 0)), uv = gl_FragCoord.xy * t; o = 0.25 * (texture(pic, uv + 0.5 * t) + texture(pic, uv - 0.5 * t) + texture(pic, uv + vec2(0.5, -0.5) * t) + texture(pic, uv + vec2(-0.5, 0.5) * t)); }"""      # each of four neighbours counts the same


class Illusions:
    """The drawing part, one for a window's context."""

    def __init__(self, ctx):
        import moderngl
        self.ctx, self.mgl = ctx, moderngl
        self.cast = ctx.program(vertex_shader=SHADOW_VS, fragment_shader=SHADOW_FS)
        self.lamp = ctx.program(vertex_shader=_FULL, fragment_shader=LAMP_FS)
        self.cast_vao, self.lamp_vao = ctx.vertex_array(self.cast, []), ctx.vertex_array(self.lamp, [])
        self.soft = ctx.program(vertex_shader=_FULL, fragment_shader=SOFT_FS)
        self.soft_vao, self.smooth = ctx.vertex_array(self.soft, []), None
        self.shadows, self.cast_fbos = [], []
        depth = ctx.depth_renderbuffer((CAST, CAST))
        for _ in (0, 1):
            t = ctx.texture((CAST, CAST), 2, dtype="f4")
            t.filter, t.repeat_x, t.repeat_y = (moderngl.NEAREST, moderngl.NEAREST), False, False      # distances of two things must not be mixed
            self.shadows.append(t)
            self.cast_fbos.append(ctx.framebuffer([t], depth))
        self.space, self.texs, self.target, self.plant = None, (), None, None

    def release(self):
        for o in (*(self.plant or ())[:2], self.soft_vao, self.soft, *(self.smooth or ())[1:], self.cast_vao, self.lamp_vao, self.cast, self.lamp, *self.cast_fbos, *self.shadows, *self.texs, *(self.target or ())[1:]):
            o.release()

    def _use(self, sp):
        if self.space is not sp:
            for t in self.texs:
                t.release()
            tex = lambda a, n: self.ctx.texture((a.shape[1], a.shape[0]), n, np.ascontiguousarray(a, "f4").tobytes(), dtype="f4")
            leaves = sp.leaves if sp.leaves is not None else np.zeros((2, 2, 4), np.float32)
            self.texs = (tex(sp.form.data, 4), tex(sp.way, 4), tex(sp.rim, 1), tex(leaves, 4))
            for t in self.texs:
                t.filter, t.repeat_x, t.repeat_y = (self.mgl.LINEAR, self.mgl.LINEAR), False, False
            self.space = sp
            if self.plant is not None:                                              # the plant's own triangles: where only its shadow counts, nothing else has to be drawn
                for o in self.plant[:2]:
                    o.release()
                self.plant = None
            m = sp.way[..., 3] > 0.05
            m = m | np.roll(m, -1, 0) | np.roll(m, -1, 1) | np.roll(np.roll(m, -1, 0), -1, 1)
            cells = np.flatnonzero(m[:-1, :-1])
            if len(cells):
                self.leaves = places(sp.form)[:-1, :-1].reshape(-1, 3)[cells[::max(len(cells) // 4000, 1)]]
                b = self.ctx.buffer((cells[:, None] * 6 + np.arange(6)).astype("i4").tobytes())
                self.plant = (self.ctx.vertex_array(self.cast, [], index_buffer=b), b, len(cells) * 6)
        for k, t in enumerate(self.texs):
            t.use(k)

    @staticmethod
    def _set(prog, **values):
        for k, v in values.items():
            if k in prog:
                if isinstance(v, np.ndarray):
                    prog[k].write(v.astype("f4").tobytes())
                else:
                    prog[k].value = v

    def draw(self, sp, size, s):
        """s: what `settings` gives. The light as a texture for the whole output, black where nothing was measured."""
        ctx, back = self.ctx, _bound(self.ctx)
        self._use(sp)
        f = sp.form
        rows, cols = f.data.shape[:2]
        same = dict(form=0, way_=1, rim_=2, leaves_=3, lens=(f.focal, *f.centre, f.step), cells=(float(cols), float(rows)))
        ctx.disable(self.mgl.BLEND | self.mgl.CULL_FACE)
        ctx.enable(self.mgl.DEPTH_TEST)
        casts, opens = [], []
        for k in (0, 1):
            M, half = lamp_matrix(s["lamp"][k], s["aim"][k], self.leaves, 0.12) if s["turned"] and self.plant is not None else lamp_matrix(s["lamp"][k], s["aim"][k], sp.some)      # fitted to the plant: finer, and most of the wall is done at once
            casts.append(M.T)
            opens.append(0.5 / half)
            if s["power"][k] <= 0:
                continue
            self._set(self.cast, thrown=M.T, lamp=tuple(float(x) for x in s["lamp"][k]), **same)
            self.cast_fbos[k].use()
            ctx.viewport = (0, 0, CAST, CAST)
            self.cast_fbos[k].clear(1e3, 1e3, 1e3, 1e3, depth=1.0)
            if not s["turned"]:
                self.cast_vao.render(self.mgl.TRIANGLES, vertices=(cols - 1) * (rows - 1) * 6)
            elif self.plant is not None:
                self.plant[0].render(self.mgl.TRIANGLES, vertices=self.plant[2])
        ctx.disable(self.mgl.DEPTH_TEST)
        if s["turned"] and size[0] >= 1600:                                       # soft light on black: half as fine is enough, and whoever lays it on the wall smooths it
            size = (size[0] // 2, size[1] // 2)
        if self.target is None or self.target[0] != size:
            for o in (self.target or ())[1:]:
                o.release()
            t = ctx.texture(size, 4)
            t.repeat_x = t.repeat_y = False
            self.target = (size, ctx.framebuffer([t]), t)
        for k in (0, 1):
            self.shadows[k].use(4 + k)
        self._set(self.lamp, shadow0=4, shadow1=5, thrown=np.array(casts), open_=np.array(opens), reach=f.size[0] / size[0], rows=float(size[1]),
                  **{k: np.array(s[k], float) for k in ("lamp", "tint", "beam", "bulb")}, **{k: s[k] for k in ("power", "size", "rim", "low", "seed", "shade", "wide_", "lantern", "fall", "turned", "both", "pulse", "between", "least", "power_")}, **same)
        self.target[1].use()
        ctx.viewport = (0, 0, *size)
        self.lamp_vao.render(self.mgl.TRIANGLES, vertices=3)
        got = self.target[2]
        if s["turned"]:
            if self.smooth is None or self.smooth[0] != size:
                for o in (self.smooth or ())[1:]:
                    o.release()
                t = ctx.texture(size, 4)
                t.repeat_x = t.repeat_y = False
                self.smooth = (size, ctx.framebuffer([t]), t)
            self.target[2].use(6)
            self.soft["pic"].value = 6
            self.smooth[1].use()
            self.soft_vao.render(self.mgl.TRIANGLES, vertices=3)
            got = self.smooth[2]
        if back is not None:
            back.use()
        return got


def lamp_matrix(at, to, points=None, pad=0.03):
    """(clip space of what the lamp sees, half its width and height as tangents), cut to `points` and `pad` round them. w is the distance along its view."""
    at, to = np.asarray(at, float), np.asarray(to, float)
    f = to - at
    f /= np.linalg.norm(f)
    r = np.cross(f, [0.0, 1.0, 0.0] if abs(f[1]) < 0.9 else [1.0, 0.0, 0.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    near, far = 0.03, 6.0
    lo, hi = np.full(2, -WIDE), np.full(2, WIDE)
    if points is not None and len(points):
        q = np.asarray(points) - at
        w = q @ f
        q = np.stack([q @ r, q @ u], 1)[w > 0.02] / w[w > 0.02][:, None]
        if len(q):
            lo, hi = np.clip(q.min(0) - pad, -WIDE, WIDE - 0.2), np.clip(q.max(0) + pad, -WIDE + 0.2, WIDE)
    half, mid = np.maximum((hi - lo) / 2, 0.1), (hi + lo) / 2
    row = lambda v, k, m: np.append((v - f * m) * k, -((v - f * m) @ at) * k)
    depth = np.append(f, -(f @ at)) * (far + near) / (far - near) - np.array([0, 0, 0, 2 * far * near / (far - near)])
    return np.stack([row(r, 1 / half[0], mid[0]), row(u, 1 / half[1], mid[1]), depth, np.append(f, -(f @ at))]), half


ROUND = 48.0                   # seconds the two lamps take to come round
APART = 0.17                   # half their least distance, in distances to the back wall


def settings(sp, t, strength=0.7, speed=0.5, level=0.0, bass=0.0, hue=0.0, calm=False, lamp=None):
    """The numbers of one frame. t: seconds of this look's own clock (it runs with `speed`). level, bass: what the music does, already slow. lamp: one bare bulb there, for sums and tests.

    Two small lamps, a warm and a cool one, are carried round in front of the plant and the wall beside it, always on opposite sides of their way. Each lights a pool round itself that falls off to black,
    and what stands in it throws a crisp shadow that sweeps as the lamp goes by. They are never together: seen on a real wall, two lamps in one place were an even wash in a colour that was neither, and
    every shadow hid behind its own thing."""
    k = 0.35 if calm else 1.0
    here, there = np.array(sp.heart[0]), np.array(sp.heart[1])
    gold, blue = np.array([1.0, 0.42, 0.05]), np.array([0.05, 0.36, 1.0])
    if hue > 0.004:
        from .blocks import _colour
        gold, blue = 0.18 + 0.82 * _colour(hue), 0.06 + 0.94 * _colour(hue + 0.5)
    same = dict(tint=[gold, blue], rim=1.1 * strength, low=0.0, turned=0.0, pulse=0.0, both=(0.48, 0.07, 0.50), seed=float(int(t * 60) % 64))
    if lamp is not None:
        p = np.asarray(lamp, float)
        w = here - p
        d = np.sort(np.linalg.norm(sp.some - p, axis=1))
        near = float(d[len(d) // 50]) if len(d) else 0.3
        return dict(same, lamp=[p, p], aim=[here, here], beam=[w / max(np.linalg.norm(w), 1e-6)] * 2, power=((near * near + 0.004) * (0.29 + 1.06 * strength), 0.0), size=(0.030, 0.036), shade=0.72, wide_=46.0,
                    lantern=0.0, fall=0.0, between=0.0, least=(0.0, 0.0), power_=(0.0, 0.0), bulb=[(0.0, 0.0, 0.0)] * 2)
    wall, f = there[2], sp.form
    wide = min(max(0.5 * abs(there[0] - here[0]) + 0.12, 0.26), 0.42)                      # their way: an oval over the plant and the side where there is most wall
    mid = 0.5 * (here + there)
    lamps, power, bulbs, least = [], [], [], []
    for q in (0.0, math.pi):
        a = 2 * math.pi * (t / ROUND) + q
        x, y = mid[0] + wide * math.cos(a), mid[1] + (APART + 0.02) * math.sin(a) + 0.02 * math.sin(3 * a)
        by = min(abs(x - here[0]) / 0.30, 1.0)                                               # at the plant they pass in front of it, over the wall they hang close to it
        z = (here[2] - 0.13) + (wall - 0.24 - here[2] + 0.13) * by * by * (3 - 2 * by)
        p = np.array([x, y, min(z, wall - 0.20)])
        w = np.exp(-((sp.some[:, 0] - x) ** 2 + (sp.some[:, 1] - y) ** 2) / (2 * 0.12 ** 2)) * np.clip((sp.some[:, 2] - p[2] - 0.12) / 0.06, 0, 1)
        h = min(max(((w * sp.some[:, 2]).sum() + 0.05 * wall) / (w.sum() + 0.05) - p[2], 0.15), 0.6)          # to the wall behind it: its pool is as bright everywhere, however far that is
        least.append(0.92 * h)                                                                  # what is nearer to a lamp than its wall is not lit more: a leaf beside it would burn out
        lamps.append(p)
        power.append((h * h + 0.004) * math.exp(FALL * h) * 1.0 * strength * (1 + 0.30 * k * level))
        bulbs.append((p[0] / p[2] * f.focal + f.centre[0], p[1] / p[2] * f.focal + f.centre[1], 0.0085 * f.focal * (1 + 0.35 * k * bass)))
    return dict(same, lamp=lamps, aim=[p + np.array([0.0, 0.0, 1.0]) for p in lamps], beam=[(0.0, 0.0, 1.0)] * 2, power=tuple(power), size=(0.006, 0.006), shade=0.25, wide_=30.0, lantern=0.0, fall=FALL, between=1.0, least=tuple(least), power_=(min(strength / 0.7, 1.2),) * 2, bulb=bulbs)


FALL = 19.0                     # how fast a pool ends, beyond what distance does by itself


WAY = 96.0                     # seconds until the plants of light are back behind the real ones


def turned(sp, t, strength=0.7, level=0.0, bass=0.0, hue=0.0, calm=False, lamp=None):
    """The numbers of one frame of Shadows of light: the same lamps, shadows and geometry, but what a lamp cannot reach because the plant stands before it is what shines, and all else is dark.

    The lamps begin at the projector's place: every plant of light hides behind the real one. Then a golden and a blue one step out to both sides, grow as their lamps come nearer to the plant, pass
    through each other and go back. On a dark wall the projector's own shadows are not to be seen: there is no light for them to stop."""
    s = settings(sp, t, strength, level=level, bass=bass, hue=hue, calm=calm, lamp=lamp)
    k = 0.35 if calm else 1.0
    here, there = np.array(sp.heart[0]), np.array(sp.heart[1])
    ease = lambda x: (lambda y: y * y * y * (y * (6 * y - 15) + 10))(min(max(x, 0.0), 1.0))
    u = t % WAY
    go = ease(u / 14.0) * ease((WAY - u) / 14.0)
    if lamp is None:
        lamps = []
        for q, side in ((0.0, 1.0), (2.2, -1.0)):
            b = 0.10 * t + q                                                          # where on the walls the middle of the plant falls, and how large it is there
            goal = here + (there - here) * (0.50 + 0.30 * side * math.cos(b)) + np.array([0.0, 0.10 * math.sin(0.7 * b + q), 0.0])
            ray = goal - here
            far = np.linalg.norm(ray)
            grown = 1.75 + 0.45 * math.sin(0.61 * b + 1.3 * q)
            out = 0.47 + 0.15 * math.sin(0.83 * b + 0.8 * side)                             # how far on the way from the lens: further round, the light only grazes the wall and every leaf becomes a smear
            lamps.append(go * out * (here - ray / max(far, 1e-6) * max(far / (grown - 1.0), 0.30 + 0.06 * side * math.sin(0.43 * b))))
        s.update(lamp=lamps, aim=[here, here], beam=[(here - p) / max(np.linalg.norm(here - p), 1e-6) for p in lamps])
    glow = 1.0 * strength * (1 + 0.25 * k * level)
    s.update(power=(glow, 1.25 * glow if lamp is None else 0.0), size=(0.012 + 0.005 * k * bass, 0.013), low=0.0, turned=1.0, both=(0.75, 0.30, 0.85), pulse=t * 0.045 % 1.0)
    return s
