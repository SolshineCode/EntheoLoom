"""Write the explorable fly-through worlds (scenes/psy_*.sculta, scenes/stair_*.sculta ...) from their designs.

Sculta-Pipe allows 2,048 macro calls in a script, far fewer than a folded cave wall needs, so the numbers are worked out
here and written into the scene as plain lists; Sculta still makes every shape. Run it again after changing a design:

    python tools/make_worlds.py            # every world
    python tools/make_worlds.py psy_cavern

The designs are original, made for EntheoLoom. Nothing here is random at run time: the same file every time.
"""
import math
import sys
from pathlib import Path

SCENES = Path(__file__).resolve().parents[1] / "scenes"
pi = math.pi


def hh(k, c=0.0):
    """A fixed pseudo-random number in 0..1 for item k, stream c."""
    v = math.sin(k * 12.9898 + c * 78.233) * 43758.5453
    return v - math.floor(v)


def f(v):
    s = f"{v:.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def pt(p):
    return "(" + ", ".join(f(v) for v in p) + ")"


def pts(ps):
    return "[" + ", ".join(pt(p) for p in ps) + "]"


def mat(name, color, emissive=None, strength=3.0, metallic=0.0, roughness=0.6):
    s = f'mat("{name}", color={pt(color)}, metallic={f(metallic)}, roughness={f(roughness)}'
    if emissive:
        s += f", emissive={pt(emissive)}, emissive_strength={f(strength)}"
    return s + ")"


class Scene:
    def __init__(self, header, about):
        self.lines = [f"# entheoloom: {header}", "#"] + [f"# {a}" for a in about] + [
            "# Written by tools/make_worlds.py: change the design there, not the numbers here.", ""]
        self.n = 0

    def part(self, name, expr, material=None, note=None):
        if note:
            self.lines.append(f"# {note}")
        self.lines.append(f"{name} = {expr}" + (f" | {material}" if material else ""))

    def inst(self, name, proto, material, places, note=None):
        """Copies of one shape: places = [(position, rotation in degrees, scale), ...]. Nothing is written for none."""
        if not places:
            return
        if note:
            self.lines.append(f"# {note}")
        self.lines.append(f"_{name} = {proto} | {material}")
        self.lines.append(f'{name} = inst(_{name}, at={pts([p[0] for p in places])}, rot={pts([p[1] for p in places])}, '
                          f'scale={pts([p[2] if isinstance(p[2], tuple) else (p[2],) * 3 for p in places])}, name="{name}")')

    def write(self, name):
        (SCENES / f"{name}.sculta").write_text("\n".join(self.lines) + "\n", encoding="utf-8", newline="\n")


def toward(d):
    """Degrees (rx, ry, 0) that turn a shape's +z to the direction d (Sculta turns about x, then y)."""
    x, y, z = d
    n = math.sqrt(x * x + y * y + z * z) or 1.0
    x, y, z = x / n, y / n, z / n
    return (-math.degrees(math.asin(max(-1.0, min(1.0, y)))), math.degrees(math.atan2(x, z)), 0.0)


def ring(centre, axis_u, axis_v, r, n, phase=0.0):
    return [tuple(centre[i] + r * (math.cos(phase + 2 * pi * k / n) * axis_u[i] + math.sin(phase + 2 * pi * k / n) * axis_v[i])
                  for i in range(3)) for k in range(n)]


# ---------------------------------------------------------------- psy_cavern

def psy_cavern():
    L, n, m = 20.0, 56, 52
    relu = lambda x: max(x, 0.0)
    ph = lambda s: 2 * pi * s / L

    def rough(a, s):
        return (0.10 * math.sin(3 * a + ph(s)) + 0.07 * math.sin(5 * a - 2 * ph(s) + 1.3)
                + 0.05 * math.sin(8 * a + 3 * ph(s) + 2.1) + 0.035 * math.sin(13 * a - ph(s) + 0.7))

    def grot(a, s, a0, s0):
        return relu(math.cos(a - a0)) ** 3 * relu(math.cos(ph(s - s0))) ** 2

    def rr(a, s):
        return 1 + rough(a, s) + 0.95 * grot(a, s, pi, 5) + 0.95 * grot(a, s, 0, 15) + 0.42 * grot(a, s, pi / 2, 10)

    def wall(a, s, d=0.0):
        """The rock at angle a round the section, place s along it, d metres in from the surface."""
        r = rr(a, s)
        return ((4.0 * r - d) * math.cos(a), yy(s), ((2.45 + 0.45 * math.sin(a)) * r - d) * math.sin(a) + 0.3)

    # the first two and the last two rows share a section, so both ends are flat and the same
    ss = lambda i: L * min(max((i - 1) / (n - 2), 0.0), 1.0)
    yy = lambda s: L / n + s * (n - 2) / n

    sc = Scene("fly travel=y period=20 corridor=x:-1.3..1.3,z:-0.7..1.7", [
        "A cavern to explore, one 20 m segment along y. The rock is one folded sheet, with three chambers swelling out of",
        "it: a crystal grotto in the left wall (x < 0) about y = 5.3, a mushroom grotto in the right wall about y = 14.6 and",
        "a dome in the roof about y = 10 with a crystal chandelier. Stalactites, stalagmites, two columns to fly round and",
        "glowing veins the whole length. The middle (the corridor above) is clear; the chambers are outside it: fly into",
        "them with `reach` above 1 (docs/WALKTHROUGH.md, exploring inside a fly-through). The flight goes towards -y, so",
        "`along` is 0.5 - y / 20: the crystal grotto is at 0.24 on the camera's right, the dome at 0.0 overhead, the mushroom",
        "grotto at 0.76 on its left. An original design, made for EntheoLoom."])
    rows = [[(wall(2 * pi * j / m, ss(i))[0], L * i / n, wall(2 * pi * j / m, ss(i))[2]) for j in range(m)] for i in range(n + 1)]
    sc.part("rock", "sheet([" + ", ".join(pts(r) for r in rows) + "], t=0.12, closed=true)",
            mat("rock", (0.20, 0.10, 0.28), roughness=0.9))

    def vein(a0, w, wob, c):
        out = []
        for i in range(n + 1):
            s = ss(i)
            p = wall(a0 + w * ph(s) + wob * math.sin(3 * ph(s) + c), s, 0.03)
            out.append((p[0], min(max(L * i / n, 0.02), L - 0.02), p[2]))      # just short of the seam: a cap need not match
        return f"tube({pts(out)}, r=0.045)"
    sc.part("vein_cyan", vein(0.6, 1, 0.25, 0.0), mat("vein_cyan", (0.2, 0.9, 1.0), (0.1, 0.85, 1.0)),
            note="glowing veins in the rock: each winds a whole number of times round the section, so it meets itself at the seam")
    sc.part("vein_rose", vein(2.5, -1, 0.3, 1.7), mat("vein_rose", (1.0, 0.25, 0.7), (1.0, 0.15, 0.6)))
    sc.part("vein_lime", vein(4.4, 0, 0.5, 3.1), mat("vein_lime", (0.6, 1.0, 0.2), (0.5, 1.0, 0.1)))

    # stalactites and stalagmites, off the middle so the corridor stays clear
    def spikes(count, lo, hi, stream, down):
        out = []
        for k in range(count):
            side = 1 if k % 2 else -1
            a = math.radians(90 + side * (lo + (hi - lo) * hh(k, stream))) + (pi if not down else 0.0)
            s = 0.6 + (L - 1.2) * hh(k, stream + 1)
            length = 0.35 + 1.1 * hh(k, stream + 2) ** 2
            p = wall(a, s, 0.0)
            z = p[2] - (length / 2 - 0.12) if down else p[2] + (length / 2 - 0.12)
            out.append(((p[0], p[1], z), (180.0 if down else 0.0, 0.0, 360 * hh(k, stream + 3)),
                        (0.6 + 0.8 * hh(k, stream + 4), 0.6 + 0.8 * hh(k, stream + 4), length)))
        return out
    sc.inst("stalactites", "cone(0.2, 0.012, 1.0, segs=7)", mat("drip", (0.42, 0.26, 0.5), roughness=0.7),
            spikes(34, 34, 78, 1.0, True), note="stalactites and stalagmites")
    sc.inst("stalagmites", "cone(0.24, 0.015, 1.0, segs=7)", mat("mound", (0.30, 0.16, 0.36), roughness=0.8),
            spikes(26, 36, 80, 7.0, False))

    # two columns where a stalactite met its stalagmite: something to fly round
    col = "revolve([(0.62, -2.4), (0.30, -1.5), (0.17, -0.3), (0.13, 0.7), (0.24, 1.9), (0.58, 3.3)], segs=10)"
    sc.inst("columns", col, mat("column", (0.5, 0.3, 0.55), roughness=0.6),
            [((-2.55, 11.2, 0.0), (0, 0, 0), 1.0), ((2.6, 1.6, 0.0), (0, 0, 40), (0.9, 0.9, 1.0))], note="columns")
    bands = []
    for (x, y) in ((-2.55, 11.2), (2.6, 1.6)):
        for k in range(5):
            bands.append(((x, y, -1.2 + 0.75 * k), (0, 0, 0), 0.26 + 0.09 * abs(k - 2.2)))
    sc.inst("column_rings", "torus(1.0, 0.09, segs=14)" , mat("ring_gold", (1.0, 0.75, 0.2), (1.0, 0.6, 0.1)), bands)

    # ---- the crystal grotto (left wall, s = 5)
    crystal = "revolve([(0.11, -0.5), (0.13, 0.25), (0.0, 0.6)], segs=6)"
    places_v, places_c, places_w = [], [], []

    def cluster(base, out_dir, size, k0, into):
        """A big crystal, six leaning round it, twelve small ones round those."""
        d = out_dir
        u = (0.0, 1.0, 0.0)
        v = (d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0])
        vn = math.sqrt(sum(c * c for c in v)) or 1.0
        v = tuple(c / vn for c in v)
        u = (v[1] * d[2] - v[2] * d[1], v[2] * d[0] - v[0] * d[2], v[0] * d[1] - v[1] * d[0])
        at = lambda c, h: tuple(c[i] + d[i] * h for i in range(3))
        into[0].append((at(base, 0.45 * size), toward(d), (size, size, size * 1.5)))
        for j, c in enumerate(ring(base, u, v, 0.26 * size, 6, k0)):
            lean = tuple(d[i] * 0.8 + (c[i] - base[i]) * 2.2 / size for i in range(3))
            sz = size * (0.45 + 0.3 * hh(k0 + j, 3.0))
            into[1 + j % 2].append((tuple(c[i] + lean[i] * 0.3 * sz for i in range(3)), toward(lean), (sz, sz, sz * 1.2)))
        for j, c in enumerate(ring(base, u, v, 0.5 * size, 12, k0 + 0.4)):
            lean = tuple(d[i] * 0.5 + (c[i] - base[i]) * 2.0 / size for i in range(3))
            sz = size * (0.14 + 0.12 * hh(k0 + j, 5.0))
            into[j % 3].append((tuple(c[i] + lean[i] * 0.25 * sz for i in range(3)), toward(lean), sz))

    sets = (places_v, places_c, places_w)
    inward = lambda a, s: tuple(wall(a, s, 1.0)[i] - wall(a, s, 0.0)[i] for i in range(3))
    for k, (a, s, size) in enumerate(((pi, 5.3, 1.9), (pi - 0.42, 4.2, 1.1), (pi + 0.40, 6.6, 1.25), (pi + 0.75, 4.6, 0.8),
                                      (pi - 0.8, 6.1, 0.9), (pi + 0.12, 3.2, 0.7), (pi - 0.15, 7.6, 0.7),
                                      (pi / 2, 10.0, 1.0),                                    # the dome's chandelier
                                      (0.9, 2.6, 0.55), (2.3, 17.8, 0.6), (5.2, 9.0, 0.5), (4.2, 12.6, 0.5), (1.1, 12.9, 0.45))):
        cluster(wall(a, s, 0.05), inward(a, s), size, k * 1.7, sets)
    sc.inst("crystal_violet", crystal, mat("crystal_violet", (0.7, 0.35, 1.0), (0.55, 0.2, 1.0), 2.5, metallic=0.2, roughness=0.15),
            places_v, note="crystal clusters: the grotto in the left wall, the dome's chandelier and strays along the way")
    sc.inst("crystal_cyan", crystal, mat("crystal_cyan", (0.3, 0.95, 1.0), (0.15, 0.9, 1.0), 2.5, metallic=0.2, roughness=0.15), places_c)
    sc.inst("crystal_white", crystal, mat("crystal_white", (1.0, 0.9, 1.0), (1.0, 0.8, 1.0), 2.0, metallic=0.2, roughness=0.15), places_w)
    # a gate of rings at the grotto's mouth, each smaller and deeper: a way in
    gate = [((-3.9 - 0.55 * k, 5.3, 0.25), (0, 90, 0), (1.75 - 0.2 * k,) * 3) for k in range(4)]
    sc.inst("gate_rings", "torus(1.0, 0.035, segs=40)", mat("gate", (1.0, 0.45, 0.9), (1.0, 0.3, 0.85)), gate,
            note="rings at the mouth of the crystal grotto")

    # ---- the mushroom grotto (right wall, s = 15): caps, a glowing pool, spore dots in a spiral on the back wall
    stems, caps, gills, small = [], [], [], []
    for k in range(22):
        a = (hh(k, 20) - 0.5) * 1.5 - 0.62 + (0.0 if k < 16 else 0.3)
        s = 14.6 + (hh(k, 21) - 0.5) * 6.0
        size = 0.25 + 0.9 * hh(k, 22) ** 2 if k else 1.6
        if k == 0:
            a, s = -0.75, 14.6
        base = wall(a, s, 0.05)
        lean = (-(0.15 + 0.2 * hh(k, 23)), (hh(k, 24) - 0.5) * 0.3, 1.0)
        rot = toward(lean)
        if base[0] < 2.0:                                                # too near the corridor: no mushroom here
            continue
        size = min(size, (base[0] - 1.6) / 0.9)                         # the cap stays out of the corridor
        top = tuple(base[i] + lean[i] * 0.95 * size for i in range(3))
        stems.append((tuple(base[i] + lean[i] * 0.45 * size for i in range(3)), rot, size))
        caps.append((top, rot, size))
        gills.append((top, rot, size))
    sc.inst("mushroom_stems", "revolve([(0.11, -0.5), (0.07, 0.0), (0.05, 0.5)], segs=8)", mat("stem", (0.85, 0.8, 0.95), (0.3, 0.25, 0.5), 1.0),
            stems, note="the mushroom grotto in the right wall")
    sc.inst("mushroom_caps", "revolve([(0.0, 0.26), (0.2, 0.22), (0.4, 0.1), (0.5, -0.04), (0.44, -0.07), (0.0, 0.0)], segs=14)",
            mat("cap", (1.0, 0.35, 0.15), (0.9, 0.2, 0.05), 1.6), caps)
    sc.inst("mushroom_gills", "torus(0.33, 0.035, segs=14)", mat("gill", (0.2, 1.0, 0.7), (0.1, 1.0, 0.6)),
            [((p[0], p[1], p[2]), r, s) for p, r, s in gills])
    pool = wall(-0.95, 14.6, 0.0)
    sc.part("pool", f"cyl(1.25, 0.06, segs=28, at={pt((pool[0] - 0.9, 14.6, pool[2] + 0.42))})",
            mat("pool", (0.1, 0.5, 1.0), (0.05, 0.4, 1.0), 2.0))
    sc.inst("pool_rings", "torus(1.0, 0.025, segs=36)", mat("ripple", (0.6, 0.95, 1.0), (0.5, 0.9, 1.0)),
            [((pool[0] - 0.9, 14.6, pool[2] + 0.46), (0, 0, 0), 0.3 + 0.24 * k) for k in range(4)])
    spores = []
    c0, d0 = wall(0.12, 14.6, 0.04), inward(0.12, 14.6)
    for k in range(1, 150):                               # a sunflower spiral, the dots growing outward
        r, t = 0.085 * math.sqrt(k), k * 2.39996
        a = 0.12 + r * math.sin(t) / 2.6
        s = 14.6 + r * math.cos(t)
        spores.append((wall(a, s, 0.02), toward(inward(a, s)), 0.5 + 0.9 * k / 150))
    sc.inst("spores", "sphere(0.035, segs=6)", mat("spore", (1.0, 0.9, 0.3), (1.0, 0.8, 0.15)), spores,
            note="spore dots on the grotto's back wall")
    # fireflies standing in the air round the mushrooms and the chandelier (well out of the corridor)
    flies = []
    for k in range(40):
        if k < 26:
            p = (4.4 + 2.6 * hh(k, 30), 14.6 + (hh(k, 31) - 0.5) * 5.0, -1.0 + 2.6 * hh(k, 32))
        else:
            p = ((hh(k, 30) - 0.5) * 2.4, 10.0 + (hh(k, 31) - 0.5) * 3.0, 2.5 + 0.9 * hh(k, 32))
        flies.append((p, (0, 0, 0), 0.5 + hh(k, 33)))
    sc.inst("fireflies", "sphere(0.03, segs=6)", mat("firefly", (0.7, 1.0, 0.5), (0.6, 1.0, 0.3), 4.0), flies)
    sc.write("psy_cavern")


# ---------------------------------------------------------------- the cities: shared pieces

class Kit:
    """Named shapes placed many times: collect the places, then write one inst per shape."""

    def __init__(self, sc):
        self.sc, self.protos, self.places = sc, {}, {}

    def proto(self, name, expr, material):
        self.protos[name] = (expr, material)
        self.places[name] = []

    def put(self, name, at, rot=(0, 0, 0), scale=1.0):
        self.places[name].append((at, rot, scale))

    def write(self):
        for name, (expr, material) in self.protos.items():
            self.sc.inst(name, expr, material, self.places[name])


def stair_profile(steps, tread, rise, slab):
    """A flight seen from the side: up the steps, back down the underside. It starts on the ground at (0, 0)."""
    top = [(0.0, 0.0)]
    for k in range(steps):
        top += [(k * tread, (k + 1) * rise), ((k + 1) * tread, (k + 1) * rise)]
    return top + [(steps * tread, steps * rise - slab), (slab * tread / rise, 0.0)]


def flight_along(steps, tread, rise, width, slab=0.35):
    """A flight that climbs as it goes along +y, `width` across x, standing on z = 0 at y = 0."""
    return f"extrude2d({pts(stair_profile(steps, tread, rise, slab))}, {f(-width / 2)}, {f(width / 2)}) | rot(90, 0, 0) | rot(0, 0, 90)"


def flight_across(steps, tread, rise, width, slab=0.35):
    """A flight that climbs as it goes along +x, `width` along y, standing on z = 0 at x = 0."""
    return f"extrude2d({pts(stair_profile(steps, tread, rise, slab))}, {f(-width / 2)}, {f(width / 2)}) | rot(90, 0, 0)"


def side_frame(k, half):
    """Side k of a square street whose four sides are all ground (0 floor, 1 right wall, 2 ceiling, 3 left wall):
    (place, turn). place(u, y, h) is the point u across, y along and h above that side's ground; turn is the rot
    that stands a shape built for the floor on that side."""
    th = math.radians(-90.0 * k)

    def place(u, y, h):
        x, z = u, h - half
        return (x * math.cos(th) + z * math.sin(th), y, -x * math.sin(th) + z * math.cos(th))
    return place, (0.0, -90.0 * k, 0.0)


# ---------------------------------------------------------------- stair_city

def stair_city():
    L, HALF = 24.0, 9.0
    sc = Scene("fly travel=y period=24 corridor=x:-2.4..2.4,z:-2.4..2.4", [
        "A street where all four sides are ground, one 24 m segment along y. Towers stand on the floor, hang from the",
        "ceiling and grow sideways out of both walls; flights of stairs climb each side in its own direction of 'up', and",
        "in each corner a 45 degree flight is a staircase for two grounds at once (its risers are the other side's",
        "treads). Each side also has an arcade of arches inside arches (8 m, 4 m, 2 m, 1 m) and a pyramid standing on its",
        "point. The four sides are the same city turned a quarter and moved on 6 m, so the pattern screws round the way",
        "you fly. The middle is clear; fly between the towers with `reach` above 1. The flight goes towards -y, so `along`",
        "is 0.5 - y / 24: on the floor the towers are at 0.375, the long stair at 0.125, the arcade at 0.875, the pyramid and",
        "the corner flight at 0.625; each next side has them 0.25 earlier.",
        "An original design, made for EntheoLoom: no existing picture or building was copied."])
    # the four grounds: slabs side by side, the whole length, so both ends match
    T = 0.4
    for k, name in enumerate(("floor", "wall_right", "ceiling", "wall_left")):
        place, _ = side_frame(k, HALF)
        c = place(0.0, L / 2, -T / 2)
        size = (2 * HALF, L, T) if k % 2 == 0 else (T, L, 2 * HALF)
        sc.part(name, f"box({f(size[0])}, {f(size[1])}, {f(size[2])}, at={pt(c)})",
                mat("slab_" + name, ((0.10, 0.09, 0.16), (0.08, 0.11, 0.16))[k % 2], roughness=0.85))
    kit = Kit(sc)
    kit.proto("stone_violet", "box(1, 1, 1)", mat("stone_violet", (0.34, 0.24, 0.5), roughness=0.7))
    kit.proto("stone_teal", "box(1, 1, 1)", mat("stone_teal", (0.16, 0.38, 0.42), roughness=0.7))
    kit.proto("stone_rose", "box(1, 1, 1)", mat("stone_rose", (0.5, 0.22, 0.34), roughness=0.7))
    kit.proto("win_warm", "box(1, 1, 1)", mat("win_warm", (1.0, 0.75, 0.3), (1.0, 0.6, 0.15), 2.5))
    kit.proto("win_cold", "box(1, 1, 1)", mat("win_cold", (0.35, 0.9, 1.0), (0.2, 0.8, 1.0), 2.5))
    kit.proto("win_pink", "box(1, 1, 1)", mat("win_pink", (1.0, 0.4, 0.8), (1.0, 0.25, 0.7), 2.5))
    kit.proto("flight_up", flight_along(10, 0.5, 0.35, 1.6), mat("steps", (0.62, 0.6, 0.7), roughness=0.6))
    kit.proto("flight_small", flight_along(8, 0.16, 0.12, 0.5, slab=0.1), mat("steps_small", (0.8, 0.75, 0.6), (0.4, 0.3, 0.1), 1.0))
    kit.proto("flight_corner", flight_across(12, 0.5, 0.5, 2.4, slab=0.45), mat("steps_corner", (0.7, 0.55, 0.8), roughness=0.6))
    arc = "arc_tube(center=(0, 0, 0), rx=1, rz=1, start=0, end=180, r=0.035)"
    for lvl, col in enumerate(((1.0, 0.3, 0.8), (0.3, 0.9, 1.0), (1.0, 0.8, 0.25), (0.95, 0.95, 1.0))):
        kit.proto(f"arch_{lvl}", arc, mat(f"arch_{lvl}", col, col, 3.0))
    kit.proto("pier", "cyl(0.5, 1, segs=8)", mat("pier", (0.55, 0.5, 0.62), roughness=0.5))
    kit.proto("lamp", "sphere(0.12, segs=8)", mat("lamp", (1.0, 0.95, 0.7), (1.0, 0.9, 0.55), 3.0))
    kit.proto("rail", "cyl(0.5, 1, segs=6)", mat("rail", (0.9, 0.8, 0.4), (0.6, 0.45, 0.1), 1.2))

    for k in range(4):
        place, turn = side_frame(k, HALF)
        stone = ("stone_violet", "stone_teal", "stone_rose", "stone_teal")[k]
        win = ("win_warm", "win_cold", "win_pink", "win_warm")[k]
        y0 = lambda b: ((b + k) % 4) * 6.0                    # where this side's block b begins

        def block(name, u, y, h0, w, d, h):
            """A box w across, d along, h high, standing h0 above this side's ground."""
            size = (w, d, h) if k % 2 == 0 else (h, d, w)
            kit.put(name, place(u, y, h0 + h / 2), (0, 0, 0), size)

        def tower(u, y, w, d, h, floors):
            block(stone, u, y, 0.0, w, d, h)
            block(stone, u, y, h, w + 0.3, d + 0.3, 0.12)                                    # a cornice
            for fl in range(floors):                                                          # a band of light on every floor, all round
                hh_ = 0.7 + fl * (h - 1.0) / max(floors, 1)
                block(win, u, y, hh_, w + 0.06, d * 0.7, 0.22)
                block(win, u, y, hh_, w * 0.7, d + 0.06, 0.22)
            block(win, u, y - d / 2 - 0.02, 0.0, 0.5, 0.06, 0.9)                              # a lit doorway, and steps up to it
            kit.put("flight_small", place(u, y - d / 2 - 1.3, 0.0), turn)

        # block 0: towers (the middle one as tall as the clear way allows)
        a = y0(0)
        tower(0.0, a + 3.0, 2.4, 2.4, 5.6, 6)
        tower(-4.9, a + 3.1, 2.0, 2.6, 3.3, 4)
        tower(4.8, a + 4.0, 2.2, 2.2, 4.2, 5)
        tower(-7.4, a + 4.4, 1.4, 1.4, 2.4, 3)
        # a small city on the tall tower's roof: the same towers at an eighth of their size
        for (du, dy, w, h) in ((0.0, 0.0, 0.3, 0.78), (-0.62, -0.25, 0.25, 0.41), (0.6, 0.3, 0.27, 0.52), (-0.5, 0.55, 0.18, 0.3),
                               (0.45, -0.6, 0.2, 0.36)):
            block(stone, du, a + 3.0 + dy, 5.72, w, w, h)
            block(win, du, a + 3.0 + dy, 5.72 + h * 0.45, w + 0.02, w * 0.7, 0.04)
            block(win, du, a + 3.0 + dy, 5.72 + h * 0.75, w * 0.7, w + 0.02, 0.04)
        # block 1: a long flight up to a deck, with a rail of posts, and lamps
        a = y0(1)
        kit.put("flight_up", place(-3.6, a + 0.4, 0.0), turn)
        block(stone, -3.6, a + 5.55, 0.0, 1.6, 0.5, 3.5)
        block(stone, -5.6, a + 5.55, 3.2, 5.6, 0.5, 0.3)                                      # the deck it reaches
        for j in range(8):
            block("rail", -3.2 - 0.7 * j, a + 5.35, 3.5, 0.05, 0.05, 0.6)
        block("rail", -5.65, a + 5.35, 4.1, 5.0, 0.05, 0.05)
        tower(4.4, a + 3.5, 1.8, 3.0, 3.6, 4)
        for j in range(4):
            block("pier", 2.9, a + 0.8 + 1.4 * j, 0.0, 0.09, 0.09, 2.0)
            kit.put("lamp", place(2.9, a + 0.8 + 1.4 * j, 2.1))
        # block 2: the arcade, arches inside arches, each level a step further on
        a = y0(2)
        spring = 1.7
        for lvl in range(4):
            r = 4.0 / 2 ** lvl
            y = a + 1.2 + 1.1 * lvl
            for j in range(2 ** lvl):
                c = -4.0 + r + 2 * r * j
                kit.put(f"arch_{lvl}", place(c, y, spring), turn, r)
            for j in range(2 ** lvl + 1):
                block("pier", -4.0 + 2 * r * j, y, 0.0, 0.26 / (1 + 0.5 * lvl), 0.26 / (1 + 0.5 * lvl), spring)
        tower(6.9, a + 3.0, 1.6, 1.6, 2.6, 3)
        tower(-6.9, a + 3.6, 1.6, 1.6, 2.0, 2)
        # block 3: a pyramid on its point, and the corner flight shared with the next side
        a = y0(3)
        for j in range(7):
            w = 0.5 + 0.62 * j
            block(stone, -4.3, a + 2.6, 0.55 * j, w, w, 0.5)
            block(win, -4.3, a + 2.6, 0.55 * j + 0.5, w * 0.82, w * 0.82, 0.05)
        kit.put("flight_corner", place(3.0, a + 3.4, 0.0), turn)
        block(stone, 0.0, a + 4.9, 0.0, 1.2, 1.2, 4.6)
        for fl in range(5):
            block(win, 0.0, a + 4.9, 0.6 + 0.85 * fl, 1.26, 0.7, 0.18)
            block(win, 0.0, a + 4.9, 0.6 + 0.85 * fl, 0.7, 1.26, 0.18)
    kit.write()
    sc.write("stair_city")


# ---------------------------------------------------------------- stair_well

def stair_well():
    L, HALF = 12.0, 6.0
    sc = Scene("fly travel=z period=12 corridor=x:-1.9..1.9,y:-1.9..1.9", [
        "A square stairwell without top or bottom, one 12 m storey along z (fly it with axis 2). A stair climbs round the",
        "four walls, a quarter of the storey on each, and since the storey repeats it never arrives. A second stair runs",
        "the same way hanging upside down under it, and from every wall a third one walks straight out into the well, for",
        "people who stand on the wall. Each wall has a tall lit doorway on a landing and an arcade of arches inside arches.",
        "The middle is clear; fly out to the stairs with `reach` above 1. `along` is 0.5 + z / 12.",
        "An original design, made for EntheoLoom: no existing picture or building was copied."])
    T = 0.4
    for k, name in enumerate(("wall_front", "wall_right", "wall_back", "wall_left")):
        c = (0.0, -HALF - T / 2) if k == 0 else (HALF + T / 2, 0.0) if k == 1 else (0.0, HALF + T / 2) if k == 2 else (-HALF - T / 2, 0.0)
        size = (2 * HALF, T, L) if k % 2 == 0 else (T, 2 * HALF, L)
        sc.part(name, f"box({f(size[0])}, {f(size[1])}, {f(size[2])}, at={pt((c[0], c[1], L / 2))})",
                mat("well_" + name, ((0.11, 0.09, 0.17), (0.08, 0.12, 0.17))[k % 2], roughness=0.85))
    kit = Kit(sc)
    for nm, col in (("stone_a", (0.36, 0.26, 0.52)), ("stone_b", (0.17, 0.40, 0.44))):
        kit.proto(nm, "box(1, 1, 1)", mat(nm, col, roughness=0.7))
    kit.proto("glow_warm", "box(1, 1, 1)", mat("glow_warm", (1.0, 0.72, 0.3), (1.0, 0.6, 0.15), 2.5))
    kit.proto("glow_cold", "box(1, 1, 1)", mat("glow_cold", (0.35, 0.9, 1.0), (0.2, 0.8, 1.0), 2.5))
    steps, tread, rise, width = 10, 0.8, 0.29, 1.5
    kit.proto("stair", flight_across(steps, tread, rise, width), mat("stair", (0.66, 0.62, 0.74), roughness=0.6))
    kit.proto("stair_under", flight_across(steps, tread, rise, width) + " | rot(0, 180, 0)", mat("stair_under", (0.74, 0.5, 0.62), roughness=0.6))
    kit.proto("stair_out", flight_along(8, 0.35, 0.3, 1.2, slab=0.3) + " | rot(-90, 0, 0)", mat("stair_out", (0.5, 0.7, 0.72), roughness=0.6))
    arc = "arc_tube(center=(0, 0, 0), rx=1, rz=1, start=0, end=180, r=0.04)"
    for lvl, col in enumerate(((1.0, 0.3, 0.8), (0.3, 0.9, 1.0), (1.0, 0.8, 0.25))):
        kit.proto(f"well_arch_{lvl}", arc, mat(f"well_arch_{lvl}", col, col, 3.0))
    kit.proto("well_lamp", "sphere(0.1, segs=8)", mat("well_lamp", (1.0, 0.95, 0.7), (1.0, 0.9, 0.55), 3.0))

    for k in range(4):
        th = math.radians(90.0 * k)
        turn = (0.0, 0.0, 90.0 * k)

        def place(u, z, h):
            x, y = u, -HALF + h
            return (x * math.cos(th) - y * math.sin(th), x * math.sin(th) + y * math.cos(th), z)

        def block(name, u, z, h, w, d, t_):
            """A box w along the wall, d out from it, t_ high, its middle at (u, z), standing h out from the wall. One
            that would cross the end of the storey is made as two, cut there: the same section on both ends."""
            z = z % L
            lo, hi = z - t_ / 2, z + t_ / 2
            spans = [(lo, hi)] if lo >= 0 and hi <= L else [(max(lo, 0.0), L), (0.0, hi - L)] if hi > L else [(lo + L, L), (0.0, hi)]
            for z0_, z1_ in spans:
                if z1_ - z0_ > 1e-6:
                    size = (w, d, z1_ - z0_) if k % 2 == 0 else (d, w, z1_ - z0_)
                    kit.put(name, place(u, (z0_ + z1_) / 2, h + d / 2), (0, 0, 0), size)
        stone = ("stone_a", "stone_b")[k % 2]
        glow = ("glow_warm", "glow_cold")[k % 2]
        slot = lambda j: 0.2 + 2.95 * ((k + j) % 4)              # each wall's storey in four parts: its own flight first
        z0 = slot(0)
        u0 = -HALF + width + 0.3                                  # after the landing in the corner
        kit.put("stair", place(u0, z0, width / 2), turn)
        top = z0 + steps * rise
        block(stone, HALF - width / 2 - 0.15, top - 0.125, 0.0, width + 0.3, width, 0.25)                 # the landing it reaches
        block(glow, HALF - width / 2 - 0.15, top + 1.1, 0.0, 0.8, 0.07, 1.9)                              # a doorway on the landing
        block(stone, HALF - width / 2 - 0.15, top + 2.15, 0.0, 1.1, 0.16, 0.14)                           # and its lintel
        # the same stair hanging upside down, where the wall opposite has its flight
        kit.put("stair_under", place(u0 + steps * tread, slot(2) + steps * rise, width / 2 + 1.8), turn)
        # a stair straight out of the wall, for those who stand on it
        kit.put("stair_out", place(-1.6, slot(1) + 2.85, 0.0), turn)
        block(glow, -1.6, slot(1) + 1.4, 0.0, 0.5, 0.05, 0.9)                                             # the door at its foot
        # the arcade: arches inside arches on the wall
        za = slot(3) + 0.95
        for lvl in range(3):
            r = 1.6 / 2 ** lvl
            for j in range(2 ** lvl):
                kit.put(f"well_arch_{lvl}", place(-0.6 + r + 2 * r * j, za, 0.12 + 0.2 * lvl), turn, r)
            for j in range(2 ** lvl + 1):
                block(stone, -0.6 + 2 * r * j, za - 0.45, 0.05 + 0.2 * lvl, 0.12, 0.14, 0.9)
        for j in range(4):
            kit.put("well_lamp", place(-4.6 + 0.5 * j, slot(3) + 0.5 + 0.6 * j, 0.25))
        # bands of light round the wall
        for j in range(3):
            block(glow, 3.6, slot(2) + 0.4 + 0.9 * j, 0.0, 2.6 - 0.6 * j, 0.05, 0.12)
    kit.write()
    sc.write("stair_well")


# ---------------------------------------------------------------- glow_burrow

def glow_burrow():
    L, n, m = 16.0, 52, 44
    ph = lambda s: 2 * pi * s / L
    relu = lambda x: max(x, 0.0)
    ss = lambda i: L * min(max((i - 1) / (n - 2), 0.0), 1.0)
    yy = lambda s: L / n + s * (n - 2) / n

    def centre(s):                                               # the burrow corkscrews round the straight way through
        return (1.0 * math.cos(ph(s)), 1.0 * math.sin(ph(s)))

    def rr(a, s):
        lobes = 0.16 * math.sin(5 * (a - ph(s)))                 # five folds that turn once per segment
        ribs = 0.07 * math.sin(11 * ph(s))                       # and ribs along it
        side = 0.9 * relu(math.cos(a - 0.3)) ** 4 * relu(math.cos(ph(s - 4))) ** 3 \
            + 0.9 * relu(math.cos(a - 3.5)) ** 4 * relu(math.cos(ph(s - 12))) ** 3
        return 3.0 * (1 + lobes + ribs + side)

    def wall(a, s, d=0.0):
        c, r = centre(s), rr(a, s) - d
        return (c[0] + r * math.cos(a), yy(s), c[1] + r * math.sin(a))

    sc = Scene("fly travel=y period=16 corridor=x:-0.95..0.95,z:-0.95..0.95", [
        "A burrow that corkscrews round the straight way through it, one 16 m segment along y: five soft folds that turn",
        "once per segment, ribs, strands of light strung across it, pods and eyes on the walls, and two side burrows (off",
        "the wall about y = 4.5 and y = 12) lined with rings that shrink into the dark and a nest of eggs at the end.",
        "The straight middle is clear; fly out along the corkscrew and into the side burrows with `reach` above 1. The",
        "flight goes towards -y, so `along` is 0.5 - y / 16: the side burrows are at 0.22 and 0.72.",
        "An original design, made for EntheoLoom."])
    rows = [[(wall(2 * pi * j / m, ss(i))[0], L * i / n, wall(2 * pi * j / m, ss(i))[2]) for j in range(m)] for i in range(n + 1)]
    sc.part("flesh", "sheet([" + ", ".join(pts(r) for r in rows) + "], t=0.12, closed=true)",
            mat("flesh", (0.26, 0.08, 0.2), roughness=0.85))
    # strands along the folds' ridges
    for name, a0, col in (("strand_gold", 0.31, (1.0, 0.75, 0.2)), ("strand_mint", 0.31 + 2 * pi / 5 * 2, (0.3, 1.0, 0.7)),
                          ("strand_pink", 0.31 + 2 * pi / 5 * 4, (1.0, 0.3, 0.75))):
        out = []
        for i in range(n + 1):
            p = wall(a0 + ph(ss(i)), ss(i), 0.04)
            out.append((p[0], min(max(L * i / n, 0.02), L - 0.02), p[2]))
        sc.part(name, f"tube({pts(out)}, r=0.05)", mat(name, col, col, 3.0))
    kit = Kit(sc)
    kit.proto("web", "cyl(0.5, 1, segs=6)", mat("web", (0.7, 0.9, 1.0), (0.5, 0.8, 1.0), 2.0))
    kit.proto("pod", "revolve([(0.0, -0.5), (0.22, -0.3), (0.3, 0.0), (0.2, 0.32), (0.06, 0.5), (0.0, 0.52)], segs=10)",
              mat("pod", (0.9, 0.5, 0.15), (0.8, 0.35, 0.05), 1.5))
    kit.proto("eye_ring", "torus(0.3, 0.05, segs=16)", mat("eye_ring", (0.3, 1.0, 0.6), (0.2, 1.0, 0.5), 2.5))
    kit.proto("eye_ball", "sphere(0.2, segs=10)", mat("eye_ball", (0.95, 0.95, 1.0), (0.8, 0.8, 1.0), 1.5))
    kit.proto("eye_pupil", "sphere(0.09, segs=8)", mat("eye_pupil", (0.5, 0.1, 0.9), (0.5, 0.05, 1.0), 3.0))
    kit.proto("burrow_ring", "torus(1.0, 0.03, segs=32)", mat("burrow_ring", (1.0, 0.5, 0.2), (1.0, 0.4, 0.1), 3.0))
    kit.proto("egg", "sphere(0.16, segs=10)", mat("egg", (0.6, 0.9, 1.0), (0.4, 0.8, 1.0), 2.5))
    kit.proto("egg_small", "sphere(0.07, segs=8)", mat("egg_small", (1.0, 0.9, 0.5), (1.0, 0.8, 0.3), 3.0))
    inward = lambda a, s: tuple(wall(a, s, 1.0)[i] - wall(a, s, 0.0)[i] for i in range(3))
    clear = lambda p, r=0.0: max(abs(p[0]), abs(p[2])) - r > 1.1     # outside the corridor, with room

    def strand(p, q, thick):
        d = tuple(q[i] - p[i] for i in range(3))
        ln = math.sqrt(sum(c * c for c in d))
        kit.put("web", tuple((p[i] + q[i]) / 2 for i in range(3)), toward(d), (thick, thick, ln))
    # webs: threads strung between the folds, across the corners of the section, never through the middle
    for k in range(46):
        s = 0.5 + (L - 1.0) * hh(k, 40)
        a = 2 * pi * hh(k, 41)
        b = a + 0.5 + 0.5 * hh(k, 42)
        p, q = wall(a, s, 0.05), wall(b, s + (hh(k, 43) - 0.5) * 0.8, 0.05)
        mid = tuple((p[i] + q[i]) / 2 for i in range(3))
        if clear(mid, 0.1) and 0.2 < q[1] < L - 0.2:
            strand(p, q, 0.03 + 0.03 * hh(k, 44))
    for k in range(40):
        s, a = 0.6 + (L - 1.2) * hh(k, 50), 2 * pi * hh(k, 51)
        size = 0.5 + 1.0 * hh(k, 52) ** 2
        d = inward(a, s)
        p = wall(a, s, 0.3 * size)
        if clear(p, 0.5 * size):
            kit.put("pod", p, toward(d), size)
    for k in range(26):
        s, a = 0.6 + (L - 1.2) * hh(k, 60), 2 * pi * hh(k, 61)
        size = 0.6 + 1.2 * hh(k, 62) ** 2
        d = inward(a, s)
        p = wall(a, s, 0.02)
        if clear(p, 0.5 * size):
            kit.put("eye_ring", p, toward(d), size)
            kit.put("eye_ball", tuple(p[i] - d[i] * 0.06 * size for i in range(3)), (0, 0, 0), size)
            kit.put("eye_pupil", tuple(p[i] + d[i] * 0.15 * size for i in range(3)), (0, 0, 0), size)
    # the side burrows: rings that shrink into them, eggs at the end
    for a0, s0 in ((0.3, 4.0), (3.5, 12.0)):
        d = inward(a0, s0)
        mouth, end = wall(a0, s0, 2.6), wall(a0, s0, 0.25)
        for j in range(7):
            t_ = j / 6
            c = tuple(mouth[i] + (end[i] - mouth[i]) * t_ for i in range(3))
            kit.put("burrow_ring", c, toward(d), 1.25 - 0.95 * t_)
        for j in range(60):
            r, t_ = 0.11 * math.sqrt(j), j * 2.39996
            a, s = a0 + r * math.sin(t_) / 3.0, s0 + r * math.cos(t_)
            kit.put("egg" if j % 3 == 0 else "egg_small", wall(a, s, 0.1), (0, 0, 0), 0.6 + 0.8 * hh(j, 70))
    kit.write()
    sc.write("glow_burrow")


WORLDS = dict(psy_cavern=psy_cavern, glow_burrow=glow_burrow, stair_city=stair_city, stair_well=stair_well)

if __name__ == "__main__":
    for name in sys.argv[1:] or WORLDS:
        WORLDS[name]()
        print("wrote", name)
