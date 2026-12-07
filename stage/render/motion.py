"""Motion geometry for the Stage compositor: where each instance of a moving clip sits. Pure Python, no GL.

What it is: `instances(kind, values, phase, aspect, pic_aspect)` returns the instances of one draw's motion, already
sorted back to front, each a tuple (cx, cy, half_height, rotation, alpha, brightness) in aspect-corrected screen
units q (one unit is half the screen height, y up, (0, 0) the centre; see stage.render.shaders). The compositor
applies the draw's own transform to the whole group, culls instances outside the frame and draws the rest in one
instanced call.

Phase convention (stage.transport): `phase` is in cycles in [0, MOTION_PERIOD). Instance i of n sits at
u = fract(phase + i / n) and its lap is floor(phase + i / n) mod MOTION_PERIOD. Lanes and paths are hashed from
(seed, i, lap), so each lap takes a new lane, deterministically. Nothing depends on wall time or frame rate.

How every control maps (controls and ranges: stage.effects.MOTIONS; `speed` is carried by the phase):
  pass      angle   direction of travel, 0..1 = a full turn, 0 = to the right, 0.25 = up (counter-clockwise)
            count   instances, evenly spaced along the path (1..32)
            spread  lanes: a seeded sideways offset of up to spread x the screen's half-extent across the path
            size    instance height as a fraction of the screen height (the picture keeps its aspect)
            bob     a sideways sine drift: amplitude 0.15 x bob half-heights, two waves per crossing, seeded phase
            spin    turns per crossing (upright mid-way)
            seed    lanes and bob phases; each lap of each instance hashes a new lane
            The instance enters fully outside the edge it travels from at u = 0 and leaves fully outside the
            opposite edge at u = 1 (its rotated extent along the path is added to the screen's), for any angle/aspect.
  approach  depth z runs from Z_FAR (u = 0) to Z_NEAR (u = 1) log-uniformly (equal time for every doubling of
            apparent size). Screen position = (x, y) + lane / z, half-height = size / z.
            x, y    the vanishing point (-1..1 = the screen edges)
            spread  lane radius: a seeded direction, radius spread x (0.25..1); 0 = straight through the viewer
            size    the half-height at z = 1 (default 0.4: about 9 px tall at 720p when far, 8 screens when near)
            spin    turns over the whole approach
            far_fade   fade in over the first far_fade of the travel (at least FADE_MIN)
            near_fade  fade out over the last near_fade of the travel (at least FADE_MIN); with the default 0.3 the
                       fade starts as the picture reaches the screen height
            seed    lanes (new each lap)
  recede    approach run backwards: exactly approach at 1 - u, fades included
  orbit     x, y    centre; radius: the circle's radius in half-heights; count instances evenly spaced
            tilt    -1..1: 0 = face on, +-1 = tilted by TILT_MAX (81 degrees) so they pass in front and behind;
                    the sign chooses which half of the ellipse is in front (positive: the lower half)
                    size x (1 +- 0.25) and brightness 0.7..1.0 follow depth; drawn back to front
            spin    turns per cycle (quantised to 1/1024 so the phase wrap is seamless)
            seed    rotates the starting angle (seed x golden ratio of a turn)
  drift     range   each instance stays within `range` half-heights of the centre
            a smooth looping path per lap (three harmonics per axis, seeded by seed, i and lap), blended into the
            next lap's path with a smoothstep, so it is continuous, never repeats exactly and never pops
            spin    turns per cycle (quantised to 1/1024); size as pass
"""
import math

MOTION_PERIOD = 1024.0              # stage.transport.MOTION_PERIOD (kept equal; a power of two)
MAX_COUNT = 32
Z_FAR, Z_NEAR = 32.0, 0.05
FADE_MIN = 0.02                     # the shortest fade at either end of approach / recede: no pop even at fade 0
TILT_MAX = 0.45 * math.pi
GOLDEN = 0.6180339887498949
TAU = 2.0 * math.pi


def _h(*args):
    """A deterministic hash of small integers -> [0, 1)."""
    x = 0x9E3779B9
    for v in args:
        x = ((x ^ (int(v) & 0xFFFFFFFF)) * 0x85EBCA6B) & 0xFFFFFFFF
        x ^= x >> 13
        x = (x * 0xC2B2AE35) & 0xFFFFFFFF
        x ^= x >> 16
    return x / 4294967296.0


def _smooth(e0, e1, x):
    if e1 <= e0:
        return 1.0 if x >= e1 else 0.0
    t = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def _spin_turns(spin, t):
    """Rotation (radians) for `spin` turns per cycle at unwrapped position t: spin is quantised to 1/1024 turn per
    cycle so spin * MOTION_PERIOD is whole and the picture is identical across the phase wrap."""
    sq = round(spin * MOTION_PERIOD) / MOTION_PERIOD
    return TAU * ((sq * t) % 1.0)


def slots(phase, count):
    """[(i, u, lap)] for every instance."""
    n = int(min(max(count, 1), MAX_COUNT))
    out = []
    for i in range(n):
        t = phase + i / n
        f = math.floor(t)
        out.append((i, t - f, int(f) % int(MOTION_PERIOD), t))
    return out


def instances(kind, v, phase, aspect, pic_aspect):
    """Instances back to front: [(cx, cy, half_height, rotation, alpha, brightness)]. `v` holds every control of
    the kind, already clamped to its range; phase is finite."""
    phase = phase % MOTION_PERIOD
    seed = int(v.get("seed", 0))
    size = v.get("size", 0.4)
    spin = v.get("spin", 0.0)
    out = []                                            # (sort key: larger = farther, i, instance)
    if kind == "pass":
        th = v["angle"] * TAU
        dx, dy = math.cos(th), math.sin(th)
        nx, ny = -dy, dx
        e_d = aspect * abs(dx) + abs(dy)
        e_n = aspect * abs(nx) + abs(ny)
        hq = size
        for i, u, lap, _t in slots(phase, v["count"]):
            rot = TAU * spin * (u - 0.5)
            if spin == 0.0:
                rel = rot - th
                ext = hq * (pic_aspect * abs(math.cos(rel)) + abs(math.sin(rel)))
            else:
                ext = hq * math.hypot(pic_aspect, 1.0)
            d = e_d + ext
            along = -d + 2.0 * d * u
            side = v["spread"] * (2.0 * _h(seed, i, lap, 1) - 1.0) * e_n
            side += v["bob"] * 0.15 * math.sin(TAU * (2.0 * u + _h(seed, i, lap, 2)))
            out.append((0.0, i, (dx * along + nx * side, dy * along + ny * side, hq, rot, 1.0, 1.0)))
    elif kind in ("approach", "recede"):
        ln = math.log(Z_NEAR / Z_FAR)
        vx, vy = v["x"] * aspect, v["y"]
        ff, nf = max(v["far_fade"], FADE_MIN), max(v["near_fade"], FADE_MIN)
        for i, u, lap, _t in slots(phase, v["count"]):
            w = u if kind == "approach" else 1.0 - u
            z = Z_FAR * math.exp(ln * w)
            alpha = _smooth(0.0, ff, w) * (1.0 - _smooth(1.0 - nf, 1.0, w))
            if v["spread"] > 0.0:
                r = v["spread"] * (0.25 + 0.75 * math.sqrt(_h(seed, i, lap, 1)))
                a = TAU * _h(seed, i, lap, 2)
                lx, ly = r * math.cos(a), r * math.sin(a)
            else:
                lx = ly = 0.0
            out.append((z, i, (vx + lx / z, vy + ly / z, size / z, TAU * spin * w, alpha, 1.0)))
    elif kind == "orbit":
        phi = v["tilt"] * TILT_MAX
        cx, cy, rad = v["x"] * aspect, v["y"], v["radius"]
        start = (seed * GOLDEN) % 1.0
        for i, u, lap, t in slots(phase, v["count"]):
            th = TAU * (u + start)
            front = -math.sin(th) * math.sin(phi)
            out.append((-front, i, (cx + rad * math.cos(th), cy + rad * math.sin(th) * math.cos(phi),
                                    size * (1.0 + 0.25 * front), _spin_turns(spin, t), 1.0, 0.85 + 0.15 * front)))
    elif kind == "drift":
        rng = v["range"]
        for i, u, lap, t in slots(phase, v["count"]):
            s = _smooth(0.0, 1.0, u)
            a = _drift_path(seed, i, lap, u)
            b = _drift_path(seed, i, (lap + 1) % int(MOTION_PERIOD), u)
            out.append((0.0, i, (rng * (a[0] + (b[0] - a[0]) * s), rng * (a[1] + (b[1] - a[1]) * s), size,
                                 _spin_turns(spin, t), 1.0, 1.0)))
    out.sort(key=lambda e: (-e[0], e[1]))
    return [e[2] for e in out]


_DRIFT_COEF = {}                    # (seed, i, lap) -> per axis [(amplitude, harmonic, phase)]; a lap lasts many frames


def _drift_coef(seed, i, lap):
    key = (seed, i, lap)
    c = _DRIFT_COEF.get(key)
    if c is None:
        if len(_DRIFT_COEF) >= 4096:
            _DRIFT_COEF.clear()
        c = []
        for axis in (0, 1):
            ws = [(0.5 + _h(seed, i, lap, 10 + axis, k)) / k for k in (1, 2, 3)]
            norm = 0.7071 / sum(ws)
            c.append(tuple((ws[k - 1] * norm, k, _h(seed, i, lap, 20 + axis, k)) for k in (1, 2, 3)))
        c = _DRIFT_COEF[key] = tuple(c)
    return c


def _drift_path(seed, i, lap, u):
    """A smooth closed path through u in 0..1, inside the unit disc (each axis within 1 / sqrt 2)."""
    return [sum(a * math.sin(TAU * (k * u + ph)) for a, k, ph in axis) for axis in _drift_coef(seed, i, lap)]
