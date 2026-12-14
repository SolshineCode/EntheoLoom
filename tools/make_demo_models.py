"""Demo models for the 3D fly-through (stage "Fly-through" in stage/DESIGN.md): tileable segments, so that the camera
can fly along them for ever with the model repeated end to end.

    python tools/make_demo_models.py <library>/models

writes three .glb files into that folder (made if it is missing):

    city_street.glb   a street along Z between blocks of box buildings of varied heights, with windows, lamps and
                      bridges overhead. Fly it with axis 0 (Z). The camera starts in the street (the open corridor under the
                      bridges); lane_y moves it up and down within that.
    tunnel_ribs.glb   a sixteen-sided tube along Z with ribs and light strips. axis 0.
    shaft.glb         a square shaft along Y with ledges, pipes in the corners and bands. axis 2 (up the shaft).

Each segment ends where it begins: the two ends have the same section and nothing sticks out past them, so the
model's length along its travel axis is exactly its period and the repeats join with no seam. Pure numpy; the files
use one flat colour per material (switch `own_colors` on to see them; otherwise `hue` colours everything).
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

SPECS = {
    # coord: which of x, y, z the model runs along; fly_axis: the `axis` control that flies it (0 Z, 1 X, 2 Y)
    "city_street": dict(coord=2, fly_axis=0, period=8.0),
    "tunnel_ribs": dict(coord=2, fly_axis=0, period=4.0),
    "shaft": dict(coord=1, fly_axis=2, period=4.0),
}


# ---------------------------------------------------------------- triangles

def facing(tris, point, toward=True):
    """The triangles (n, 3, 3), each turned round if need be so that its front looks `toward` the point (or away)."""
    tris = np.array(tris, np.float64).reshape(-1, 3, 3)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    d = np.einsum("ij,ij->i", n, np.asarray(point, np.float64) - tris.mean(1))
    flip = (d < 0) if toward else (d > 0)
    tris[flip] = tris[flip][:, [0, 2, 1]]
    return tris


def quad(a, b, c, d, point, toward=True):
    return facing([[a, b, c], [a, c, d]], point, toward)


def box(lo, hi):
    """A closed box, outside faces out."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    c = (lo + hi) / 2
    faces = [((x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)), ((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)),
             ((x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)), ((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)),
             ((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)), ((x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1))]
    return np.concatenate([quad(*f, c, toward=False) for f in faces])


def prism(centre, radius, lo, hi, axis, sides=8):
    """A closed many-sided post of the given radius running from lo to hi along `axis`, round `centre` (its two other
    coordinates)."""
    o = [i for i in range(3) if i != axis]
    ring = [(centre[0] + radius * np.cos(2 * np.pi * i / sides), centre[1] + radius * np.sin(2 * np.pi * i / sides))
            for i in range(sides)]

    def at(k, t):
        p = np.zeros(3)
        p[o[0]], p[o[1]], p[axis] = ring[k % sides][0], ring[k % sides][1], t
        return p
    mid = np.zeros(3)
    mid[o[0]], mid[o[1]], mid[axis] = centre[0], centre[1], (lo + hi) / 2
    out = [quad(at(k, lo), at(k + 1, lo), at(k + 1, hi), at(k, hi), mid, toward=False) for k in range(sides)]
    for t in (lo, hi):
        c = at(0, t) * 0
        c[o[0]], c[o[1]], c[axis] = centre[0], centre[1], t
        out += [facing([[c, at(k, t), at(k + 1, t)]], mid, toward=False) for k in range(sides)]
    return np.concatenate(out)


# ---------------------------------------------------------------- the three segments

def city_street():
    rng = np.random.default_rng(7)
    P, half_street, setback = 8.0, 1.7, 0.15
    z0, z1 = -P / 2, P / 2
    palette = [(0.25, 0.3, 0.55), (0.45, 0.25, 0.55), (0.2, 0.45, 0.55), (0.55, 0.3, 0.4), (0.3, 0.35, 0.4)]
    groups = {i: [] for i in range(len(palette))}
    windows, lamps, beams = [], [], []
    floor = quad((-5, 0, z0), (5, 0, z0), (5, 0, z1), (-5, 0, z1), (0, 5, 0))
    for side in (-1, 1):
        z = z0 + 0.3
        while True:
            w = float(rng.uniform(1.3, 2.4))
            if z + w > z1 - 0.3:
                break
            depth = float(rng.uniform(1.3, 2.6))
            h = float(7.8 + 8.0 * rng.random() ** 1.7)
            xa, xb = sorted((side * (half_street + setback), side * (half_street + setback + depth)))
            groups[int(rng.integers(len(palette)))].append(box((xa, 0, z), (xb, h, z + w)))
            if h > 7.0:                                              # a setback tier on the tall ones
                groups[int(rng.integers(len(palette)))].append(box((xa + 0.3, h, z + 0.25), (xb - 0.3, h + 1.3, z + w - 0.25)))
            fx = side * (half_street + setback)                      # the street-facing wall
            cols = max(int(w // 0.55), 1)
            for ci in range(cols):
                zc = z + (ci + 0.5) * w / cols
                for yc in np.arange(1.0, h - 0.5, 0.75):
                    if rng.random() < 0.28:
                        continue
                    wx = fx - side * 0.006
                    windows.append(quad((wx, yc - 0.17, zc - 0.13), (wx, yc - 0.17, zc + 0.13), (wx, yc + 0.17, zc + 0.13),
                                        (wx, yc + 0.17, zc - 0.13), (0, yc, zc)))
            z += w + float(rng.uniform(0.12, 0.3))
        for lz in (-2.0, 2.0):                                       # lamp posts at the kerb
            lx = side * (half_street - 0.1)
            lamps.append(box((lx - 0.03, 0, lz - 0.03), (lx + 0.03, 1.5, lz + 0.03)))
            lamps.append(box((lx - 0.12 * side - 0.1, 1.5, lz - 0.1), (lx - 0.12 * side + 0.1, 1.62, lz + 0.1)))
    for bz, by in ((-1.0, 6.4), (2.5, 7.2)):                    # overhead: the street below them is the open corridor                         # bridges across the street
        beams.append(box((-half_street - 0.3, by, bz - 0.12), (half_street + 0.3, by + 0.14, bz + 0.12)))
    prims = [(floor.reshape(-1, 3), (0.12, 0.12, 0.2))]
    prims += [(np.concatenate(g).reshape(-1, 3), palette[i]) for i, g in groups.items() if g]
    prims += [(np.concatenate(windows).reshape(-1, 3), (1.0, 0.85, 0.45)), (np.concatenate(lamps).reshape(-1, 3), (1.0, 0.9, 0.6)),
              (np.concatenate(beams).reshape(-1, 3), (0.6, 0.6, 0.75))]
    return prims


def tunnel_ribs():
    P, R, sides = 4.0, 1.5, 16
    z0, z1 = -P / 2, P / 2
    ang = [2 * np.pi * i / sides for i in range(sides + 1)]

    def ring(r, z, k):
        return (r * np.cos(ang[k]), r * np.sin(ang[k]), z)
    origin = (0, 0, 0)
    walls = np.concatenate([quad(ring(R, z0, k), ring(R, z0, k + 1), ring(R, z1, k + 1), ring(R, z1, k), origin) for k in range(sides)])
    ribs, rib_faces = [], []
    for zc in (-1.0, 1.0):
        a, b, r_in = zc - 0.12, zc + 0.12, 1.05
        for k in range(sides):
            rib_faces.append(quad(ring(r_in, a, k), ring(r_in, a, k + 1), ring(r_in, b, k + 1), ring(r_in, b, k), origin))
            for z in (a, b):
                ribs.append(quad(ring(r_in, z, k), ring(r_in, z, k + 1), ring(R, z, k + 1), ring(R, z, k), (0, 0, zc)))
    strips = []
    for k in range(0, sides, 4):                                    # four light strips along the walls
        for dk0, dk1 in ((0.38, 0.62),):
            def at(u, z, r=R - 0.012):
                a = ang[k] + (ang[1] - ang[0]) * u
                return (r * np.cos(a), r * np.sin(a), z)
            strips.append(quad(at(dk0, z0), at(dk1, z0), at(dk1, z1), at(dk0, z1), origin))
    return [(walls.reshape(-1, 3), (0.3, 0.35, 0.55)), (np.concatenate(ribs).reshape(-1, 3), (0.6, 0.3, 0.85)),
            (np.concatenate(rib_faces).reshape(-1, 3), (1.0, 0.45, 0.9)), (np.concatenate(strips).reshape(-1, 3), (0.2, 1.0, 0.9))]


def shaft():
    P, H = 4.0, 1.6
    y0, y1 = -P / 2, P / 2
    c = [(-H, -H), (H, -H), (H, H), (-H, H)]                         # the four corners in (x, z)
    walls = np.concatenate([quad((c[i][0], y0, c[i][1]), (c[(i + 1) % 4][0], y0, c[(i + 1) % 4][1]),
                                 (c[(i + 1) % 4][0], y1, c[(i + 1) % 4][1]), (c[i][0], y1, c[i][1]), (0, 0, 0)) for i in range(4)])
    ledges = [box((-H, -1.06, -H), (-0.5, -0.94, 0.4)), box((-0.4, 0.94, 0.5), (H, 1.06, H))]
    rails = [box((-0.54, -0.94, -H), (-0.5, -0.5, 0.4)), box((-0.4, 1.06, 0.5), (-0.36, 1.5, H))]
    pipes = [prism((sx * (H - 0.14), sz * (H - 0.14)), 0.1, y0, y1, 1, 8) for sx in (-1, 1) for sz in (-1, 1)]
    bands = []
    for sx, sz in ((0, -1), (0, 1), (-1, 0), (1, 0)):                # a band on each wall at both ends: they join into one
        for ya, yb in ((y0, y0 + 0.1), (y1 - 0.1, y1)):
            if sx == 0:
                bands.append(box((-H, ya, sz * H - (0.12 if sz > 0 else 0.0)), (H, yb, sz * H + (0.0 if sz > 0 else 0.12))))
            else:
                bands.append(box((sx * H - (0.12 if sx > 0 else 0.0), ya, -H), (sx * H + (0.0 if sx > 0 else 0.12), yb, H)))
    cat = lambda g: np.concatenate(g).reshape(-1, 3)
    return [(walls.reshape(-1, 3), (0.28, 0.3, 0.42)), (cat(ledges), (0.7, 0.5, 0.9)), (cat(rails), (1.0, 0.8, 0.3)),
            (cat(pipes), (0.3, 0.9, 0.9)), (cat(bands), (1.0, 0.35, 0.65))]


_BUILDERS = {"city_street": city_street, "tunnel_ribs": tunnel_ribs, "shaft": shaft}


def build(name):
    """[(positions (n * 3, 3), colour (r, g, b))] of a demo model, in its own units: front faces wound counter-clockwise."""
    return _BUILDERS[name]()


# ---------------------------------------------------------------- binary glTF

def glb_bytes(prims, extras=None):
    """A .glb with one triangle primitive (and one flat-coloured material) for each (positions, colour). `extras`
    goes into the file's top-level "extras" as it is."""
    blob, views, accs, mprims, mats = bytearray(), [], [], [], []
    for i, (pos, colour) in enumerate(prims):
        pos = np.ascontiguousarray(pos, np.float32).reshape(-1, 3)
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=pos.nbytes, target=34962))
        blob += pos.tobytes()
        accs.append(dict(bufferView=i, componentType=5126, count=len(pos), type="VEC3",
                         min=pos.min(0).tolist(), max=pos.max(0).tolist()))
        mats.append(dict(pbrMetallicRoughness=dict(baseColorFactor=[float(c) for c in colour] + [1.0])))
        mprims.append(dict(attributes=dict(POSITION=i), mode=4, material=i))
    js = dict(asset=dict(version="2.0", generator="make_demo_models.py"), buffers=[dict(byteLength=len(blob))],
              bufferViews=views, accessors=accs, materials=mats, meshes=[dict(primitives=mprims)], nodes=[dict(mesh=0)],
              scenes=[dict(nodes=[0])], scene=0)
    if extras is not None:
        js["extras"] = extras
    jb = json.dumps(js).encode()
    jb += b" " * (-len(jb) % 4)
    blob += b"\0" * (-len(blob) % 4)
    body = struct.pack("<II", len(jb), 0x4E4F534A) + jb + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob)
    return struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body


def main(argv):
    if len(argv) != 2 or argv[1] in ("-h", "--help"):
        print("usage: python tools/make_demo_models.py <library>/models", file=sys.stderr)
        return 2
    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name in SPECS:
        data = glb_bytes(build(name))
        (out / f"{name}.glb").write_bytes(data)
        tris = sum(len(p) // 3 for p, _ in build(name))
        print(f"{name}.glb: {tris:,} triangles, {len(data) // 1024} KB (fly it with axis {SPECS[name]['fly_axis']})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
