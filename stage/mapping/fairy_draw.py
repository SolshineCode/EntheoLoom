"""The fairies' bodies and how they are drawn. Nothing here knows why a fairy is where it is: that is stage.mapping.fairies.

A fairy is a jointed figure of our own in three dimensions, one unit tall: round limbs, a dress or tunic of petals or leaves, tights and slippers, two pairs of wings. The
graphics card bends the joints of all of them in one tiny pass (`BONES`: a row of pixels for each) and draws each in one small rectangle from its round pieces, so it is sharp
at any size and costs only the pixels it covers.

    POSES                      how the joints stand, by name; `pose(name)` gives the row of numbers, rows can be mixed
    Painter(ctx).draw(...)     light on the wall, sparks, figures: over whatever is there, hidden by stage.mapping.hiding.Veil

Another small creature (a butterfly, a firefly) needs a pass like `BONES` and a piece of GLSL like `figure`; the light, the sparks, the hiding and the life are shared."""
import math
import re
from typing import NamedTuple

import numpy as np

from .blocks import _bound
from .hiding import GLSL as VEIL, MARGIN

JOINTS = ("yaw", "pitch", "roll", "hyaw", "hpitch", "hroll", "curl", "fold",
          "lup", "lfwd", "lup2", "lfwd2", "rup", "rfwd", "rup2", "rfwd2",          # arms (l: at the picture's left when it faces us): how far up at the side, how far to the front; lower arm the same
          "lleg", "lknee", "rleg", "rknee", "apart", "blink", "smile")
AT = {k: i for i, k in enumerate(JOINTS)}
_REST = dict(lup=0.35, lfwd=0.15, lup2=0.30, lfwd2=0.45, rup=0.35, rfwd=0.15, rup2=0.30, rfwd2=0.45, lleg=0.05, lknee=0.15, rleg=0.05, rknee=0.15, apart=0.05, smile=0.6)
POSES = {
    "stand": {},
    "hover": dict(lup=0.95, lfwd=0.15, lup2=1.25, lfwd2=0.35, rup=0.85, rfwd=0.2, rup2=1.15, rfwd2=0.4, lleg=0.45, lknee=1.15, rleg=0.10, rknee=0.35, curl=-0.06),
    "fly": dict(pitch=0.50, curl=-0.22, hpitch=-0.45, lup=0.55, lfwd=1.15, lup2=0.45, lfwd2=1.45, rup=0.75, rfwd=-0.45, rup2=0.80, rfwd2=-0.60, lleg=-0.10, lknee=0.30, rleg=0.20, rknee=0.75, apart=0.03),
    "dart": dict(pitch=0.95, curl=-0.35, hpitch=-0.75, lup=0.35, lfwd=2.3, lup2=0.30, lfwd2=2.6, rup=0.35, rfwd=2.1, rup2=0.30, rfwd2=2.4, lleg=-0.20, lknee=0.10, rleg=-0.10, rknee=0.35, fold=0.15),
    "peek": dict(curl=0.10, hroll=0.12, lup=0.9, lfwd=1.1, lup2=1.5, lfwd2=1.3, rup=0.9, rfwd=1.1, rup2=1.5, rfwd2=1.3, lleg=0.55, lknee=1.2, rleg=0.35, rknee=0.9, fold=0.80, smile=1.0),
    "wave": dict(lup=0.45, lfwd=0.25, lup2=0.75, lfwd2=0.7, rup=2.0, rfwd=0.1, rup2=2.75, rfwd2=0.1, lleg=0.35, lknee=0.95, rleg=0.10, rknee=0.35, hroll=0.14, smile=1.0),
    "sit": dict(curl=0.05, lup=0.50, lfwd=-0.10, lup2=0.25, lfwd2=0.05, rup=0.50, rfwd=-0.10, rup2=0.25, rfwd2=0.05, lleg=1.25, lknee=1.15, rleg=1.25, rknee=1.05, apart=0.08, fold=0.35, smile=0.9),
    "perch": dict(curl=0.22, hpitch=-0.10, lup=0.45, lfwd=1.05, lup2=0.15, lfwd2=1.75, rup=0.45, rfwd=1.05, rup2=0.15, rfwd2=1.75, lleg=1.75, lknee=2.35, rleg=1.62, rknee=2.15, apart=0.06, fold=0.30, smile=0.9),
    "duck": dict(curl=0.10, hroll=-0.05, lup=0.8, lfwd=1.3, lup2=1.9, lfwd2=1.5, rup=0.8, rfwd=1.3, rup2=1.9, rfwd2=1.5, lleg=0.55, lknee=1.2, rleg=0.35, rknee=0.9, fold=0.9, smile=0.0),
    "handl": dict(lup=1.42, lfwd=0.05, lup2=1.50, lfwd2=0.05, rup=1.05, rfwd=0.1, rup2=1.75, rfwd2=0.2, lleg=0.10, lknee=0.45, rleg=0.45, rknee=1.15, hroll=0.10, smile=1.0),
    "handr": dict(rup=1.42, rfwd=0.05, rup2=1.50, rfwd2=0.05, lup=1.05, lfwd=0.1, lup2=1.75, lfwd2=0.2, rleg=0.10, rknee=0.45, lleg=0.45, lknee=1.15, hroll=-0.10, smile=1.0),
    "whisper": dict(pitch=0.16, curl=0.12, lup=0.55, lfwd=1.0, lup2=1.9, lfwd2=1.2, rup=0.45, rfwd=0.9, rup2=2.1, rfwd2=1.3, lleg=0.35, lknee=0.95, rleg=0.10, rknee=0.35, smile=0.7),
    "listen": dict(hroll=0.24, lup=0.35, lfwd=0.5, lup2=0.8, lfwd2=1.4, rup=0.35, rfwd=0.5, rup2=0.8, rfwd2=1.4, lleg=0.10, lknee=0.35, rleg=0.40, rknee=1.05, smile=1.0),
    "sleep": dict(yaw=1.05, curl=0.55, hpitch=0.55, hroll=0.10, lup=0.15, lfwd=1.05, lup2=0.10, lfwd2=1.55, rup=0.15, rfwd=1.05, rup2=0.10, rfwd2=1.55, lleg=2.00, lknee=2.55, rleg=1.90, rknee=2.45, fold=0.80, blink=1.0, smile=0.4),
    "hide": dict(curl=0.45, hpitch=0.15, lup=0.5, lfwd=1.1, lup2=1.0, lfwd2=1.5, rup=0.5, rfwd=1.1, rup2=1.0, rfwd2=1.5, lleg=1.45, lknee=2.2, rleg=1.45, rknee=2.2, fold=1.0),
}


def pose(name, much=1.0):
    """The row of joints for a pose, mixed with standing at ease."""
    rest = np.zeros(len(JOINTS), np.float32)
    for k, v in _REST.items():
        rest[AT[k]] = v
    row = rest.copy()
    for k, v in POSES[name].items():
        row[AT[k]] = v
    return rest + (row - rest) * much


# what they wear: number of petals, how wide and how low the hem is, a petal's half width, then hair, colours (dress, its tips, tights, hair, wings)
LOOKS = (
    dict(name="petal dress", petals=8, hem=0.150, low=0.365, wide=0.062, hair="bun", colours=((1.0, 0.42, 0.62), (1.0, 0.80, 0.72), (0.95, 0.62, 0.62), (0.62, 0.27, 0.10), (1.0, 0.80, 0.62))),
    dict(name="fern tunic", petals=6, hem=0.108, low=0.410, wide=0.060, hair="short", colours=((0.10, 0.80, 0.66), (0.72, 1.0, 0.62), (0.62, 0.50, 0.30), (0.30, 0.16, 0.12), (0.66, 1.0, 0.86))),
    dict(name="bluebell gown", petals=7, hem=0.140, low=0.225, wide=0.066, hair="braid", colours=((0.38, 0.48, 1.0), (0.72, 0.86, 1.0), (0.45, 0.50, 0.90), (1.0, 0.80, 0.42), (0.66, 0.84, 1.0))),
    dict(name="autumn coat", petals=9, hem=0.120, low=0.335, wide=0.050, hair="long", colours=((1.0, 0.50, 0.12), (1.0, 0.82, 0.30), (0.70, 0.36, 0.16), (0.36, 0.17, 0.08), (1.0, 0.86, 0.52))),
)
CAPS, PETALS, WINGS, GHOSTS = 20, 14, 4, 5
SKIRT = 10
TEXELS = 2 * CAPS + 2 * PETALS + WINGS * (1 + GHOSTS) + 4 + 5            # pieces, petals, wings, the head's three directions and the face, five colours
SKIN, DRESS, TIGHTS, HAIR, SHOE = range(5)
KIND = (DRESS, DRESS, SKIN, DRESS, DRESS, SKIN, SKIN, TIGHTS, TIGHTS, TIGHTS, TIGHTS, SHOE, SHOE, SKIN, DRESS, HAIR, HAIR, HAIR, SKIN, SKIN)
GROUP = (0, 0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 4, 5, 1, 0, 6, 6, 6, 2, 3)      # which pieces share an outline: body, head, each arm, each leg, hair
MIDDLE = 0.56                  # the height of the point a figure is placed by


# hair and crown of each look: (a place on the head, how far it hangs from there, how much it flies behind, thickness), three locks of two ends; then two petals or leaves of two ends
_HAIR = {
    "bun": ([((0, 0.080, -0.030), None, 0, 0.036), ((0, 0.098, -0.034), None, 0, 0.030), ((-0.052, 0.0, -0.022), None, 0, 0.028), ((-0.064, -0.055, -0.004), None, 0.3, 0.010), ((0.052, 0.0, -0.022), None, 0, 0.028), ((0.064, -0.055, -0.004), None, 0.3, 0.010)],
            [((-0.020, 0.066, 0.030), 0), ((-0.085, 0.092, 0.010), 0), ((0.020, 0.066, 0.030), 0), ((0.085, 0.092, 0.010), 0)], 0.026),
    "short": ([((0, 0.026, -0.020), None, 0, 0.074), ((0, 0.046, -0.030), None, 0, 0.060), ((-0.050, -0.010, -0.014), None, 0, 0.027), ((-0.056, -0.034, -0.006), None, 0.1, 0.014), ((0.050, -0.010, -0.014), None, 0, 0.027), ((0.056, -0.034, -0.006), None, 0.1, 0.014)],
              [((-0.030, 0.056, 0.030), 0), ((-0.112, 0.112, -0.010), 0.4), ((0.004, 0.074, 0.020), 0), ((0.084, 0.142, -0.010), 0.4)], 0.030),
    "braid": ([((0, 0.010, -0.030), None, 0, 0.070), ((0.020, -0.040, -0.055), None, 0, 0.036), ((0.020, -0.040, -0.055), None, 0, 0.031), ((0.020, -0.040, -0.055), (0.050, -0.105, -0.010), 0.7, 0.024),
               ((0.020, -0.040, -0.055), (0.050, -0.105, -0.010), 0.7, 0.024), ((0.020, -0.040, -0.055), (0.068, -0.210, -0.010), 1.7, 0.009)],
              [((-0.050, 0.050, 0.034), 0), ((-0.014, 0.084, 0.040), 0), ((0.012, 0.074, 0.040), 0), ((0.066, 0.052, 0.030), 0)], 0.026),
    "long": ([((0, 0.020, -0.026), None, 0, 0.076), ((0, -0.060, -0.045), None, 0.5, 0.046), ((-0.040, -0.020, -0.030), None, 0, 0.034), ((-0.040, -0.020, -0.030), (-0.024, -0.135, -0.01), 1, 0.012), ((0.040, -0.020, -0.030), None, 0, 0.034),
              ((0.040, -0.020, -0.030), (0.024, -0.135, -0.01), 1, 0.012)], [((0.0, 0.070, 0.026), 0), ((-0.060, 0.116, 0.0), 0), ((0.0, 0.070, 0.026), 0), ((0.052, 0.120, 0.0), 0)], 0.026),
}
_SHOULDER = np.float32([(0.028, 0.022, 0.012), (-0.028, 0.022, 0.012)])


SETS = 36                      # numbers of a look, four by four: the petals, the skirt, the head's places, how those hang and how thick they are, colours


def wear():
    """The looks as a picture for the graphics card, a row for each."""
    out = np.zeros((len(LOOKS), SETS, 4), np.float32)
    for l, a in zip(LOOKS, out):
        m, (locks, crown, wide) = l["petals"], _HAIR[l["hair"]]
        a[:m, 0], a[:m, 1] = (np.arange(m) + 0.5) / m * 2 * math.pi, 1.0
        a[10] = (l["hem"], l["low"], l["wide"], wide)
        for k, (at, off, fly, r) in enumerate(locks):
            a[11 + k], a[21 + k] = (*at, fly), (*(off or (0, 0, 0)), r)
        for k, (at, fly) in enumerate(crown):
            a[17 + k] = (*at, fly)
        a[31:36, :3] = l["colours"]
    return out


SPARKS = 900                   # alight at once, at most
BREAST = 0.12                  # the light sits there, above the hip, in heights
ROW = (len(JOINTS) + 3) // 4 + 2                                       # what the processor sends for a figure, four by four: its joints, (clock, wings, cloth across, up), (look, its own number, 0, 0)

BONES = """#version 330
uniform sampler2D rows, sets; out vec4 o;
int row = int(gl_FragCoord.y); float J(int k){ return texelFetch(rows, ivec2(k / 4, row), 0)[k % 4]; }
mat3 X(float a){ float c = cos(a), s = sin(a); return mat3(1, 0, 0, 0, c, s, 0, -s, c); }
mat3 Y(float a){ float c = cos(a), s = sin(a); return mat3(c, 0, -s, 0, 1, 0, s, 0, c); }
mat3 Z(float a){ float c = cos(a), s = sin(a); return mat3(c, s, 0, -s, c, 0, 0, 0, 1); }
vec3 limb(float up, float fwd, float side){ return vec3(sin(up) * side, -cos(up) * cos(fwd), cos(up) * sin(fwd)); }      // 0, 0 hangs down; up: out to its side and over the head; fwd: to the front
void main(){
  int k = int(gl_FragCoord.x), look = int(texelFetch(rows, ivec2(ROW_ - 1, row), 0).x + 0.5); vec4 now = texelFetch(rows, ivec2(ROW_ - 2, row), 0); float t = now.x, own = texelFetch(rows, ivec2(ROW_ - 1, row), 0).y;
  mat3 R = Z(J(ROLL)) * Y(J(YAW)) * X(J(PITCH)), B = R * X(J(CURL)), H = B * Y(J(HYAW)) * X(J(HPITCH)) * Z(J(HROLL));
  vec3 waist = R * vec3(0, 0.075, 0), chest = waist + B * vec3(0, 0.135, 0.004), neck = chest + B * vec3(0, 0.085, -0.004), head = neck + H * vec3(0, 0.078, 0.010), drag = vec3(now.zw, 0.0);
  vec3 flow = drag * 0.8 + vec3(0.012 * sin(t * 1.9 + own), 0, 0); float legs = 0.5 * (J(LLEG) + J(RLEG)), fold = J(FOLD);
  o = vec4(0.0);
  if (k < 2 * CAPS) {
    int c = k / 2; vec4 a = vec4(0.0), b = vec4(0.0);
    if (c == 0) { a = vec4(vec3(0.0), 0.056); b = vec4(waist, 0.040); }
    else if (c == 1) { a = vec4(waist, 0.040); b = vec4(chest, 0.054); }
    else if (c == 2) { a = vec4(chest, 0.024); b = vec4(neck, 0.021); }
    else if (c < 13 || c > 17) {
      int s_ = c > 17 ? c - 18 : (c - 3) % 2, part = c > 17 ? 1 : (c - 3) / 2; float s = s_ == 0 ? -1.0 : 1.0; int A = s_ == 0 ? LUP : RUP, G = s_ == 0 ? LLEG : RLEG;
      vec3 sh = chest + B * vec3(0.066 * s, 0.032, 0), el = sh + B * limb(J(A), J(A + 1), s) * 0.140, ha = el + B * limb(J(A + 2), J(A + 3), s) * 0.135;
      float f = J(G), kn = J(G + 1), q = J(APART) * s;
      vec3 jo = R * vec3(0.030 * s, -0.018, 0), kp = jo + R * vec3(sin(q), -cos(q) * cos(f), cos(q) * sin(f)) * 0.235, an = kp + R * vec3(sin(q) * 0.4, -cos(f - kn), sin(f - kn)) * 0.225;
      if (c > 17) { a = vec4(ha, 0.0145); b = vec4(ha + (ha - el) * 0.16, 0.010); }
      else if (part == 0) { a = vec4(sh, 0.0225); b = vec4(el, 0.0165); }
      else if (part == 1) { a = vec4(el, 0.0155); b = vec4(ha, 0.0115); }
      else if (part == 2) { a = vec4(jo, 0.040); b = vec4(kp, 0.0245); }
      else if (part == 3) { a = vec4(kp, 0.0235); b = vec4(an, 0.0135); }
      else { a = vec4(an, 0.0160); b = vec4(an + R * vec3(0, -cos(f - kn + 0.55), sin(f - kn + 0.55)) * 0.062, 0.0085); }
    } else if (c == 13) { a = vec4(head + H * vec3(0, 0.012, 0), 0.071); b = vec4(head + H * vec3(0, -0.026, 0.014), 0.050); }
    else if (c == 14) { a = vec4(waist, 0.041); b = vec4(R * vec3(0, -cos(legs * 0.8), sin(legs * 0.8)) * 0.075, 0.074); }      // what is under the petals: nothing is ever bare
    else { int i = 2 * (c - 15) + k % 2; vec4 at = texelFetch(sets, ivec2(11 + i, look), 0), off = texelFetch(sets, ivec2(21 + i, look), 0); a = b = vec4(head + H * at.xyz + off.xyz + at.w * flow, off.w); }
    o = k % 2 == 0 ? a : b;
  } else if (k < 2 * CAPS + 2 * PETALS) {
    int c = (k - 2 * CAPS) / 2; bool end = k % 2 == 1; vec4 cut = texelFetch(sets, ivec2(10, look), 0);
    if (c < SKIRT) {
      vec2 p = texelFetch(sets, ivec2(c, look), 0).xy; float ca = cos(p.x), sa = sin(p.x), tilt = legs * (0.5 + 0.5 * ca) * 0.92 + 0.15 * legs, L = 0.555 - cut.y;      // the front of a skirt lies over the thighs
      o = end ? vec4(R * vec3(sa * cut.x * (1.0 + 0.07 * sin(t * 2.3 + p.x * 2.0 + float(look))), -L * cos(tilt), ca * cut.x * 0.8 + L * sin(tilt)) + drag * (0.55 + 0.45 * sin(p.x + t * 1.7)), p.y)
              : vec4(R * vec3(sa * 0.045, 0.035, ca * 0.036), cut.z * (0.35 + 0.65 * abs((R * vec3(ca, 0, -sa)).x)));                                          // a petal seen from its side is narrow
    } else if (c < SKIRT + 2) {                                             // a small petal over each shoulder
      float s = c == SKIRT ? -1.0 : 1.0; int A = c == SKIRT ? LUP : RUP; vec3 sh = chest + B * vec3(0.066 * s, 0.032, 0), el = sh + B * limb(J(A), J(A + 1), s) * 0.140;
      o = end ? vec4(sh * 0.35 + el * 0.65, 1.0) : vec4(sh + B * vec3(-0.028 * s, 0.022, 0.012), 0.036);
    } else { vec4 at = texelFetch(sets, ivec2(17 + k - 2 * CAPS - 2 * SKIRT - 4, look), 0); o = vec4(head + H * at.xyz + at.w * flow, end ? 2.0 : cut.w); }
  } else if (k < 2 * CAPS + 2 * PETALS + WINGS * (1 + GHOSTS)) {             // wings: a place, and for some moments of their beat the two directions they are spread by
    int i = k - 2 * CAPS - 2 * PETALS, w = i / (1 + GHOSTS), j = i % (1 + GHOSTS); float s = w % 2 == 0 ? -1.0 : 1.0, low = w > 1 ? 1.0 : 0.0;
    if (j == 0) { o = vec4(chest + B * vec3(0.014 * s, 0.012 - 0.030 * low, -0.050), low); return; }
    float lift = mix(0.62, -0.62, low) - fold * mix(1.25, 0.25, low), a = 0.54 + (0.36 + 0.06 * low) * now.y * sin(t * BEAT_ + own * 1.9 - 0.5 * low + (float(j) - 0.5 * float(GHOSTS + 1)) * SPREAD_);
    a = mix(a, 1.36, fold); vec3 side = vec3(cos(a) * s, 0, -sin(a)), e1 = B * (side * cos(lift) + vec3(0, sin(lift), 0)), e2 = B * (vec3(0, cos(lift), 0) - side * sin(lift));
    o = vec4(e1.xy, e2.xy) * mix(0.62, 0.46, low);
  } else {
    int i = k - (LAST - 8);
    if (i < 3) o = vec4(H[i], 0.0); else if (i == 3) o = vec4(J(BLINK), J(SMILE), head.xy); else o = texelFetch(sets, ivec2(31 + i - 4, look), 0);
  }
}
"""
for _k, _v in dict(ROW_=ROW, CAPS=CAPS, PETALS=PETALS, WINGS=WINGS, GHOSTS=GHOSTS, SKIRT=SKIRT, LAST=TEXELS - 1, BEAT_=2 * math.pi * 6.2, SPREAD_=1.2566, **{k.upper(): v for k, v in AT.items()}).items():
    BONES = re.sub(r"\b%s\b" % _k, str(_v), BONES)


# ------------------------------------------------------------------ drawing

EASE = "float ease(float a, float b, float x){ float t = clamp((x - a) / (b - a), 0.0, 1.0); return t * t * (3.0 - 2.0 * t); }\n"      # smoothstep, but either end may be the larger one

FIGURE = """
uniform sampler2D body;                // a row for each figure, see BONES
const int CAPS = %d, PETALS = %d, WINGS = %d, GHOSTS = %d, SKIRT = %d, LAST = %d;
const int KIND[CAPS] = int[CAPS](%s);
const int GROUP[CAPS] = int[CAPS](%s);
vec4 bit(int k, int row){ return texelFetch(body, ivec2(k, row), 0); }
// one wing: q along it 0..1 and across. How far inside its rim, and the light of its veins
float wing(vec2 q, float low, out float vein){
  float u = clamp(q.x, 0.0, 1.0), c = mix(0.20 * u * u, -0.10 * u * u, low), w = mix(0.33, 0.40, low) * pow(u, 0.62) * pow(max(1.0 - u, 0.0), 0.42);
  float e = w - abs(q.y - c), v = (q.y - c) / max(w, 1e-3);
  float a = abs(v - 0.55 * sin(u * 2.6)), b = abs(v + 0.30 + 0.35 * u), d = abs(v + 0.02 - 0.2 * u);
  vein = max(max(exp(-a * a * 90.0), exp(-b * b * 90.0)), exp(-d * d * 120.0)) * ease(0.02, 0.2, u) * ease(1.0, 0.8, u);
  return q.x < 0.0 ? -length(q) : e;
}
// p: in heights from the hip, y up. aa: one pixel in heights. style: 0 soft light, 1 neon lines. Light with how much it hides, premultiplied
vec4 figure(vec2 p, float aa, int row, float style, vec3 glow){
  vec3 C[5]; for (int i = 0; i < 5; i++) C[i] = bit(LAST - 4 + i, row).rgb;
  vec4 face = bit(LAST - 5, row);
  float lw = max(0.0085, 1.05 * aa);
  // ---- wings, some moments of a beat laid over each other: a soft blur and no flicker
  vec3 wc = vec3(0.0); float wa = 0.0;
  int k0 = 2 * CAPS + 2 * PETALS;
  for (int w = 0; w < WINGS; w++) {
    vec4 root = bit(k0 + w * (1 + GHOSTS), row);
    for (int j = 0; j < GHOSTS; j++) {
      vec4 e = bit(k0 + w * (1 + GHOSTS) + 1 + j, row);
      float det = e.x * e.w - e.y * e.z, thin = ease(0.012, 0.085, abs(det));
      if (abs(det) < 1e-4) continue;
      vec2 r = p - root.xy, q = vec2(r.x * e.w - r.y * e.z, e.x * r.y - e.y * r.x) / det;
      if (q.x < -0.05 || q.x > 0.995 || abs(q.y) > 0.75) continue;
      float vein, in_ = wing(q, root.w, vein), unit = aa / max(sqrt(abs(det)), 0.05), on = ease(-unit, unit, in_) * thin / float(GHOSTS);      // spread evenly over a beat, five of them flicker least
      float rim = exp(-max(in_, 0.0) / (0.030 + unit)) , u = clamp(q.x, 0.0, 1.0);
      vec3 tint = mix(C[4], mix(vec3(1.0, 0.94, 0.80), C[4].gbr, 0.55), ease(0.25, 1.0, u + 0.25 * q.y));
      vec3 soft = tint * (0.30 + (0.42 * rim + 0.34 * vein) * ease(0.10, 0.45, u)), line = glow * (1.25 * ease(lw / max(length(e.xy), 0.05) + unit, lw * 0.3, abs(in_)) + 0.45 * vein + 0.05);
      wc += mix(soft, line, style) * on; wa += mix(0.34 + 0.40 * rim, 0.30, style) * on;
    }
  }
  wa = min(wa, 0.9);
  // ---- the body: what lies in front at this place
  vec3 col = vec3(0.0); float z = -9.0, all_ = -9.0; float g[7], gz[7]; for (int i = 0; i < 7; i++) { g[i] = -9.0; gz[i] = -9.0; }
  float lines = 0.0;
  vec3 L = normalize(vec3(-0.45, 0.75, 0.75));
  for (int k = 0; k < CAPS; k++) {
    vec4 a = bit(2 * k, row), b = bit(2 * k + 1, row);
    vec2 ba = b.xy - a.xy, pa = p - a.xy;
    float t = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-7), 0.0, 1.0), r = mix(a.w, b.w, t);
    vec2 d = pa - ba * t; float e = r - length(d); all_ = max(all_, e);
    if (e < -aa) continue;
    float h = sqrt(max(r * r - dot(d, d), 0.0)), zz = mix(a.z, b.z, t) + h;
    vec3 n = vec3(d / max(r, 1e-4), h / max(r, 1e-4));
    int kind = KIND[k]; vec3 c = kind == 0 ? vec3(1.0, 0.80, 0.62) : kind == 1 ? C[0] : kind == 2 ? C[2] : kind == 3 ? C[3] : C[0] * 0.75 + 0.15;
    if (k == 14) c *= 0.55;
    if (k == 13) {                     // the head: hair down to the brow, a face that looks where the head is turned
      vec2 f2 = (p - face.zw) / 0.074; vec3 m = vec3(f2, sqrt(max(1.0 - dot(f2, f2), 0.0))); m = m.z > 0.0 ? m : vec3(normalize(f2), 0.0);
      vec3 q = vec3(dot(bit(LAST - 8, row).xyz, m), dot(bit(LAST - 7, row).xyz, m), dot(bit(LAST - 6, row).xyz, m));
      float ea = aa / 0.07, hair = ease(-ea, ea, max(q.y - 0.52 + 0.55 * q.x * q.x - 0.10 * q.x, -q.z - 0.02 + 0.3 * q.y));
      vec2 eye = vec2(abs(q.x) - 0.36, q.y + 0.06);
      float lid = mix(1.0, 0.18, face.x), dark = ease(1.0 + 2.0 * ea, 1.0 - 2.0 * ea, length(eye / vec2(0.145, 0.215 * lid))) * step(0.0, q.z);
      float glint = ease(0.075 + ea, 0.0, length(eye - vec2(-0.03, 0.09))) * (1.0 - face.x);
      float mouth = ease(0.055 + ea, 0.0, abs(q.y + 0.50 - 0.75 * face.y * q.x * q.x)) * ease(0.30, 0.18, abs(q.x)) * step(0.0, q.z);
      float cheek = exp(-dot(vec2(abs(q.x) - 0.52, q.y + 0.27), vec2(abs(q.x) - 0.52, q.y + 0.27)) * 18.0);
      c = mix(c, vec3(1.0, 0.50, 0.42), 0.55 * cheek);
      c = mix(c, vec3(0.10, 0.04, 0.08), dark); c = mix(c, vec3(1.0), 0.9 * glint * dark); c = mix(c, vec3(0.80, 0.22, 0.24), 0.8 * mouth);
      c = mix(c, C[3], hair);
    }
    if (kind == 3 || k == 13) c *= 0.92 + 0.16 * sin((d.x + d.y * 0.4) * 160.0) * float(kind == 3);
    float lit = 0.66 + 0.42 * max(dot(n, L), 0.0) + 0.45 * pow(1.0 - n.z, 3.0);
    float on = clamp(e / aa + 0.5, 0.0, 1.0) * ease(-0.006, 0.006, zz - z);
    col = mix(col, c * lit, on); z = mix(z, zz, on);
    int G = GROUP[k]; if (e > g[G]) g[G] = e; gz[G] = max(gz[G], zz);
  }
  for (int k = 0; k < PETALS; k++) {
    vec4 a = bit(2 * CAPS + 2 * k, row), b = bit(2 * CAPS + 2 * k + 1, row);
    if (b.w < 0.5) continue;
    vec2 ba = b.xy - a.xy, pa = p - a.xy; float len = max(length(ba), 0.03); ba /= max(length(ba), 1e-4);
    float t = dot(pa, ba) / len, across = dot(pa, vec2(-ba.y, ba.x)), T = clamp(t, 0.0, 1.0);
    float w = a.w * (k < SKIRT ? (0.34 + 1.05 * T) * pow(max(1.0 - pow(T, 3.2), 0.0), 0.62) : 1.75 * pow(T, 0.45) * pow(max(1.0 - T, 0.0), 0.6));
    float e = t < 0.0 ? w - length(vec2(across, t * len)) : t > 1.0 ? -length(vec2(across, (t - 1.0) * len)) : w - abs(across); all_ = max(all_, e);
    if (e < -aa) continue;
    float s = clamp(across / max(w, 1e-3), -1.0, 1.0), zz = mix(a.z, b.z, T) + 0.016 * (1.0 - s * s) + (k < SKIRT ? 0.022 * T : 0.02);
    vec3 c = mix(C[0] * (0.70 + 0.35 * T), C[1], ease(0.45, 1.0, T)); c = b.w > 1.5 ? mix(C[1], C[0], T * 0.5) : c;
    float back = ease(-0.03, 0.05, zz);                                    // the far side of a skirt is in its own shade
    c *= (0.72 + 0.34 * (1.0 - s * s) - 0.16 * s) * mix(0.45, 1.0, back) + 0.30 * ease(0.012 + aa, 0.0, abs(across)) * ease(1.0, 0.6, T);
    float on = clamp(e / aa + 0.5, 0.0, 1.0) * ease(-0.006, 0.006, zz - z);
    col = mix(col, c, on); lines = mix(lines, ease(lw + 0.7 * aa, lw * 0.5, abs(e)), on); z = mix(z, zz, on);
  }
  float A = clamp(all_ / aa + 0.5, 0.0, 1.0);
  if (style > 0.001) {                                                           // neon: the outline of each part, dark inside, so that it stands before what is behind
    float l = lines;
    for (int i = 0; i < 7; i++) if (gz[i] > z - 0.012) l = max(l, ease(lw + 0.7 * aa, lw * 0.5, abs(g[i])));
    l = max(l, ease(lw + 0.7 * aa, lw * 0.5, abs(all_)) );
    float rim = clamp(1.0 - all_ / 0.02, 0.0, 1.0);
    vec3 nl = glow * (0.10 + 0.25 * rim) + mix(glow, vec3(1.0), 0.45) * l * 1.35;
    float dots = ease(0.35, 0.10, dot(col, vec3(0.33))) * step(gz[1], z + 0.004) * step(0.0, g[1]) * ease(0.06, 0.0, z - gz[1]);      // the eyes stay
    nl += dots * vec3(1.0) * 0.9 * (1.0 - face.x);
    col = mix(col, nl, style); A = max(A, clamp((all_ + lw) / aa + 0.5, 0.0, 1.0) * style * l);
  }
  col = col * 1.10 + glow * 0.05;
  // an outline of light hugs the figure: from across the room it is what tells them from the wall
  float hug = max(exp(min(all_, 0.0) / 0.020) - 0.075, 0.0) * 1.08 * (1.0 - A); vec3 rim_ = mix(glow, vec3(1.0), 0.10) * hug * mix(0.85, 0.55, style);
  wc = max(wc, rim_); wa = max(wa, 0.75 * hug);
  return vec4(mix(wc, col, A), A + wa * (1.0 - A));
}
""" % (CAPS, PETALS, WINGS, GHOSTS, SKIRT, TEXELS - 1, ", ".join(map(str, KIND)), ", ".join(map(str, GROUP)))

_QUAD = """#version 330
in vec2 at; in vec4 J; in vec4 more; in vec4 tint;      // px of the output; heights to px, both rows; (light, front, row, style); colour of its light
uniform vec2 out_; out vec2 p; flat out vec4 m; flat out vec4 c; flat out float unit;
void main(){ vec2 k = vec2(gl_VertexID & 1, gl_VertexID >> 1); p = k * 2.0 - 1.0; vec2 q = at + vec2(dot(J.xy, p), dot(J.zw, p));
  m = more; c = tint; unit = 1.0 / sqrt(max(abs(J.x * J.w - J.y * J.z), 1e-6)); gl_Position = vec4(q.x / out_.x * 2.0 - 1.0, 1.0 - q.y / out_.y * 2.0, 0.0, 1.0); }"""
_FIG_VS = """#version 330
in vec2 at; in vec4 J; in vec4 more; in vec4 tint; uniform sampler2D body;
uniform vec2 out_; out vec2 p; flat out vec4 m; flat out vec4 c; flat out float unit;
const int CAPS = %d, PETALS = %d, WINGS = %d, GHOSTS = %d;
void main(){ int row = int(more.z + 0.5); vec2 lo = vec2(9.0), hi = vec2(-9.0);                   // the smallest rectangle round the figure
  for (int i = 0; i < 2 * CAPS; i++) { vec4 b = texelFetch(body, ivec2(i, row), 0); lo = min(lo, b.xy - b.w); hi = max(hi, b.xy + b.w); }
  for (int i = 0; i < PETALS; i++) { vec4 a = texelFetch(body, ivec2(2 * CAPS + 2 * i, row), 0), b = texelFetch(body, ivec2(2 * CAPS + 2 * i + 1, row), 0); if (b.w > 0.5) { lo = min(lo, min(a.xy, b.xy) - a.w); hi = max(hi, max(a.xy, b.xy) + a.w); } }
  for (int w = 0; w < WINGS; w++) { vec2 r = texelFetch(body, ivec2(2 * CAPS + 2 * PETALS + w * (1 + GHOSTS), row), 0).xy;
    for (int j = 1; j <= GHOSTS; j++) { vec4 e = texelFetch(body, ivec2(2 * CAPS + 2 * PETALS + w * (1 + GHOSTS) + j, row), 0);
      for (int i = 0; i < 4; i++) { vec2 q = r + (i < 2 ? 1.0 : 0.45) * e.xy + (i == 0 ? 0.28 : i == 1 ? -0.16 : i == 2 ? 0.30 : -0.30) * e.zw; lo = min(lo, q); hi = max(hi, q); } } }
  p = mix(lo - 0.055, hi + 0.055, vec2(gl_VertexID & 1, gl_VertexID >> 1)); vec2 q = at + vec2(dot(J.xy, p), dot(J.zw, p));
  m = more; c = tint; unit = 1.0 / sqrt(max(abs(J.x * J.w - J.y * J.z), 1e-6)); gl_Position = vec4(q.x / out_.x * 2.0 - 1.0, 1.0 - q.y / out_.y * 2.0, 0.0, 1.0); }""" % (CAPS, PETALS, WINGS, GHOSTS)
_FIG_FS = "#version 330\nin vec2 p; flat in vec4 m; flat in vec4 c; flat in float unit; uniform float px_; out vec4 o;\n" + VEIL + EASE + FIGURE + """
void main(){ float v = veil(m.y); if (v <= 0.0) discard; vec4 f = figure(p, unit * px_, int(m.z + 0.5), m.w, c.rgb);
  vec3 l = f.rgb * 1.14; l = min(l, 0.8 + 0.2 * (1.0 - exp(-max(l - 0.8, 0.0) * 5.0)));          // bright, its colours kept
  o = vec4(l * m.x, f.a * min(m.x * 1.5, 1.0)) * v; }"""
_HALO_FS = "#version 330\nin vec2 p; flat in vec4 m; flat in vec4 c; flat in float unit; out vec4 o;\n" + VEIL + EASE + """
void main(){ // the light it throws on the wall round it; close by, the picture steps back so that it can be seen on any film
  float r = length(p), c_unit = 1.0 / max(unit, 1e-5); if (r > 1.0) discard; vec2 d = veil_at(); float fade = (1.0 - r) * (1.0 - r);
  float wall = veil(0.0), g = exp(-r * r * 11.0) * 0.62 + 0.42 * fade * fade;
  // a leaf's rim answers when the light stands free beside or before it (c.a), never while it comes from behind
  float rim = wall < 1.0 && d.y < 254.5 ? c.a * (0.75 * exp(-max(-d.x, 0.0) / 5.0) + 0.45 * exp(-max(-d.x, 0.0) / (0.10 * c_unit))) * ease(0.5, -1.5, d.x) * ease(0.0, 0.75, 1.0 - r) * 1.35 : 0.0;
  vec3 l = c.rgb * (g * wall * m.x * 0.66 + rim * min(m.x, 1.0));
  float grain = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5;
  o = vec4(max(l + grain / 255.0 * step(0.003, l.g), 0.0), m.w * m.x * wall * exp(-r * r * 20.0)); }"""
_DOT = """#version 330
in vec4 at; in vec4 tint; in vec4 go;                                 // px, half size in px, front; colour, light; px a second, when it was born, how long it lives
uniform vec2 out_; uniform vec2 now; out vec2 p; flat out float front; flat out vec4 c;
void main(){ float t = now.x - go.z, age = t / go.w; front = at.w; c = vec4(tint.rgb, 0.0); gl_Position = vec4(2.0, 2.0, 0.0, 1.0); if (age < 0.0 || age >= 1.0) return;
  c.a = tint.a * now.y * min(age * 9.0, 1.0) * pow(1.0 - age, 1.4); float k = (1.0 - exp(-1.6 * t)) / 1.6;               // it slows down, and sinks like dust
  p = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0; vec2 q = at.xy + go.xy * k + vec2(0.0, 16.0 * (t - k)) + p * at.z * 3.0; gl_Position = vec4(q.x / out_.x * 2.0 - 1.0, 1.0 - q.y / out_.y * 2.0, 0.0, 1.0); }"""
_DOT_FS = "#version 330\nin vec2 p; flat in float front; flat in vec4 c; out vec4 o;\n" + VEIL + EASE + """
void main(){ float r = length(p) * 3.0, v = veil(front), core = ease(1.0, 0.35, r), glow = exp(-r * 1.9) - exp(-5.7);
  float ray = exp(-abs(p.x) * 26.0) * exp(-abs(p.y) * 4.5) + exp(-abs(p.y) * 26.0) * exp(-abs(p.x) * 4.5);
  o = vec4((mix(c.rgb, vec3(1.0), 0.6) * core + c.rgb * max(glow, 0.0) * 0.8 + c.rgb * ray * 0.35 * step(r, 3.0)) * c.a * v, 0.0); }"""


_ALL = "#version 330\nvoid main(){ gl_Position = vec4(vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2.0 - 1.0, 0.0, 1.0); }"


LIGHT, QUAD, BONE = 0, 14, 28            # where a figure's row begins: its light on the wall, its rectangle (px, J, (light, front, number, style), tint each), what bends its joints
WIDE = BONE + 4 * ROW


def pack(f):
    """float32 (n, WIDE), what `Painter.draw` sends to the card, from a dict of arrays with a row for each figure: joints (see JOINTS), wings (how wide they beat), sway (cloth and hair hang to there, heights), look,
    t (its clock), at (px of the hip), J (2 x 2, heights to px, y up to y down), light 0..1, glow, front, style, tint (rgb), halo (px), clear 0..1, dim 0..1. stage.mapping.fairies.Life.picture writes such rows itself."""
    n = min(len(f["at"]), Painter.MOST)
    a, J = np.zeros((n, WIDE), np.float32), np.asarray(f["J"], np.float32)[:n].reshape(-1, 4)
    g = lambda k: np.asarray(f[k])[:n]
    a[:, 0:2] = g("at") + np.stack([J[:, 1], J[:, 3]], 1) * BREAST
    a[:, 2], a[:, 5], a[:, 6], a[:, 9], a[:, 10:13], a[:, 13] = g("halo"), -g("halo"), g("light") * g("glow"), g("dim"), g("tint"), g("clear")
    a[:, 14:16], a[:, 16:20], a[:, 20], a[:, 21], a[:, 22], a[:, 23], a[:, 24:27] = g("at"), J, g("light"), g("front"), np.arange(n), g("style"), g("tint")
    a[:, BONE:BONE + len(JOINTS)] = g("joints")
    a[:, -8], a[:, -7], a[:, -6:-4], a[:, -4], a[:, -3] = f["t"], g("wings"), g("sway"), g("look") % len(LOOKS), np.arange(n)
    return a


class Sparks(NamedTuple):
    rows: object               # float32 (n <= SPARKS, 12): x, y, half size, front, r, g, b, light, px a second across and down, born, life. A ring: number i lies at i % SPARKS
    made: int                  # how many there ever were
    now: float                 # the clock that `born` is told by
    light: float = 1.0


class Painter:
    """One for a window's context. `veil`: stage.mapping.hiding.Veil of the same context."""
    MOST = 16

    def __init__(self, ctx, veil):
        import moderngl
        self.ctx, self.mgl, self.veil = ctx, moderngl, veil
        self.fig = ctx.program(vertex_shader=_FIG_VS, fragment_shader=_FIG_FS)
        self.halo = ctx.program(vertex_shader=_QUAD, fragment_shader=_HALO_FS)
        self.dot = ctx.program(vertex_shader=_DOT, fragment_shader=_DOT_FS)
        self.quads, self.dots = ctx.buffer(reserve=self.MOST * 112), ctx.buffer(reserve=SPARKS * 48)
        one = lambda prog, first: ctx.vertex_array(prog, [(self.quads, ("56x " if first else "") + self._spec(prog) + ("" if first else " 56x") + "/i", *[k for k in ("at", "J", "more", "tint") if k in prog])])
        self.vaos = (one(self.fig, QUAD), one(self.halo, LIGHT), ctx.vertex_array(self.dot, [(self.dots, "4f 4f 4f/i", "at", "tint", "go")]))
        self.said = None
        self.sent = 0                                                  # sparks the card has
        self.bend = ctx.program(vertex_shader=_ALL, fragment_shader=BONES)
        w = wear()
        self.body, self.rows, self.sets = (ctx.texture(z, 4, data, dtype="f4") for z, data in (((TEXELS, self.MOST), None), ((ROW, self.MOST), None), ((SETS, len(w)), w.tobytes())))
        for t in (self.body, self.rows, self.sets):
            t.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.bend["rows"].value, self.bend["sets"].value, self.fig["body"].value = 7, 10, 7
        self.fbo, self.bender = ctx.framebuffer([self.body]), ctx.vertex_array(self.bend, [])

    @staticmethod
    def _spec(prog):
        return " ".join(s if k in prog else x for k, s, x in (("at", "2f", "8x"), ("J", "4f", "16x"), ("more", "4f", "16x"), ("tint", "4f", "16x")))

    def release(self):
        for o in (*self.vaos, self.bender, self.quads, self.dots, self.fbo, self.body, self.rows, self.sets, self.bend, self.fig, self.halo, self.dot):
            o.release()

    def _bend(self, rows, n):
        """The joints of all figures, bent by the graphics card."""
        self.rows.write(rows[:, BONE:].tobytes(), viewport=(0, 0, ROW, n))
        back = _bound(self.ctx)
        self.fbo.use()
        self.ctx.viewport = (0, 0, TEXELS, n)
        self.rows.use(7)
        self.sets.use(10)
        self.bender.render(self.mgl.TRIANGLES, vertices=3)
        if back is not None:
            back.use()

    def draw(self, output, size, figures, sparks=None, level=1.0, margin=MARGIN):
        """Draws into the framebuffer that is bound now. output: the mapping's size; size: the window's.
        figures: rows as `pack` makes them, or the dict it takes, or None.
        sparks: Sparks, or None. Only new ones are sent; the card moves them."""
        rows = pack(figures) if isinstance(figures, dict) else figures
        n = 0 if rows is None else min(len(rows), self.MOST)
        k = 0 if sparks is None else min(sparks.made, SPARKS)
        if (not n and not k) or level <= 0.0 or not self.veil.use(self.fig, self.halo, self.dot, output=output, size=size, margin=margin):
            return 0
        ctx = self.ctx
        if n:
            rows = rows[:n]
            if level != 1.0:
                rows = rows.copy()
                rows[:, (6, 20)] *= level
            self._bend(rows, n)
            self.quads.write(rows[:, :BONE].tobytes())
        ctx.viewport = (0, 0, *size)
        ctx.enable(self.mgl.BLEND)
        ctx.blend_func = (self.mgl.ONE, self.mgl.ONE_MINUS_SRC_ALPHA)
        if self.said != (output, size):
            self.said = (output, size)
            self.fig["px_"].value = output[0] / size[0]
            for prog in (self.fig, self.halo, self.dot):
                prog["out_"].value = (float(output[0]), float(output[1]))
        try:
            if n:
                self.vaos[1].render(self.mgl.TRIANGLE_STRIP, vertices=4, instances=n)
            if k:
                fresh = sparks.made - self.sent
                if not 0 <= fresh < 200:
                    self.dots.write(np.ascontiguousarray(sparks.rows, np.float32).tobytes())
                elif fresh:
                    first, end = self.sent % SPARKS, sparks.made % SPARKS
                    for lo, hi in ((first, end),) if first < end else ((first, SPARKS), (0, end)):
                        if hi > lo:
                            self.dots.write(sparks.rows[lo:hi].tobytes(), offset=48 * lo)
                self.sent = sparks.made
                self.dot["now"].value = (sparks.now, sparks.light * level)
                self.vaos[2].render(self.mgl.TRIANGLE_STRIP, vertices=4, instances=k)
            if n:
                self.body.use(7)
                self.vaos[0].render(self.mgl.TRIANGLE_STRIP, vertices=4, instances=n)
        finally:
            ctx.disable(self.mgl.BLEND)
            ctx.blend_func = self.mgl.DEFAULT_BLENDING
        return n
