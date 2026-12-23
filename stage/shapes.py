"""Ready-made shapes with real measurements, as ordinary 3D models (`.glb` files in the library's models folder).

    box       width, height, depth              6 faces
    cylinder  width (across), height            the side (unrolled), top, bottom
    sphere    width                             one face, wrapped like a globe
    dome      width, height                     the upper half (flattened or raised to `height`), and its base
    corner    left, right, height, angle        two walls that meet, seen from inside (angle 90: a room's corner)
    stairs    width, height, depth, steps       a riser and a tread for each step, two sides, back and underside

All in millimetres, as a tape measure gives them (angle in degrees, steps a number). Because the result is a model like any
other, a clip, a skin, the calibration and the Object card work on it without knowing where it came from.

Each face is one part of the file, with texture coordinates that run 0..1 across it (left to right and top to bottom as seen from
outside, upright), so a picture put on a face sits straight and is not stretched. The file's "extras" name the shape, its size
and its faces, and list the points a person can find on the real thing (`stage_landmarks`, see meshes.glb_landmarks)."""
import json
import math
import struct
from collections import namedtuple

import numpy as np

Face = namedtuple("Face", "name pos nrm uv size")          # n x 3, n x 3, n x 2 (three rows a triangle), (width, height) in mm

LENGTH = (1.0, 100000.0)
KINDS = {
    "box": dict(width=300.0, height=200.0, depth=150.0),
    "cylinder": dict(width=300.0, height=500.0),
    "sphere": dict(width=400.0),
    "dome": dict(width=600.0, height=300.0),
    "corner": dict(left=1000.0, right=1000.0, height=1000.0, angle=90.0),
    "stairs": dict(width=800.0, height=600.0, depth=900.0, steps=3),
}
LIMITS = dict(angle=(30.0, 170.0), steps=(1, 20))
AROUND = 96                    # pieces round a cylinder or a sphere
DOWN = 32                      # pieces from the pole of a sphere to its equator, times two
COLOUR = (0.85, 0.85, 0.85)


def clean(kind, dims=None):
    """The shape's measurements from untrusted JSON, the missing ones as KINDS has them. ValueError says what is wrong."""
    if not isinstance(kind, str) or kind not in KINDS:
        raise ValueError("'kind' must be one of " + ", ".join(KINDS))
    dims = {} if dims is None else dims
    if not isinstance(dims, dict):
        raise ValueError("the measurements must be named: " + ", ".join(KINDS[kind]))
    odd = [k for k in dims if k not in KINDS[kind]]
    if odd:
        raise ValueError(f"a {kind} has " + ", ".join(KINDS[kind]) + f", not '{str(odd[0])[:20]}'")
    out = {}
    for k, usual in KINDS[kind].items():
        v = dims.get(k, usual)
        lo, hi = LIMITS.get(k, LENGTH)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi or (k == "steps" and v != int(v)):
            raise ValueError(f"'{k}' must be {'a whole number' if k == 'steps' else 'a number'} from {lo:g} to {hi:g}")
        out[k] = int(v) if k == "steps" else round(float(v), 1)
    return out


def name_of(kind, dims):
    """The file's name without .glb: the kind and its measurements, like box_300x200x150."""
    return kind + "_" + "x".join(f"{v:g}".replace(".", "p") for v in dims.values())


# ---------------------------------------------------------------------------------------------- the faces

def _quad(name, corner, right, down):
    """A flat four-sided face: its top left corner, and the ways to its top right and bottom left."""
    c, r, d = (np.asarray(v, float) for v in (corner, right, down))
    p = np.array([c, c + d, c + r + d, c, c + r + d, c + r])
    n = np.cross(d, r)
    uv = np.array([(0, 0), (0, 1), (1, 1), (0, 0), (1, 1), (1, 0)], float)
    return Face(name, p, np.tile(n / np.linalg.norm(n), (6, 1)), uv, (float(np.linalg.norm(r)), float(np.linalg.norm(d))))


def _grid(name, at, size, across, down):
    """A curved face: at(u, v) -> (places, normals) for arrays u, v of 0..1, drawn as across x down cells."""
    u, v = np.meshgrid(np.linspace(0, 1, across + 1), np.linspace(0, 1, down + 1))
    p, n = at(u, v)
    a = np.arange((across + 1) * (down + 1)).reshape(down + 1, across + 1)
    k = np.stack([a[:-1, :-1], a[1:, :-1], a[1:, 1:], a[:-1, :-1], a[1:, 1:], a[:-1, 1:]], -1).reshape(-1, 3)
    P, N, UV = p.reshape(-1, 3), n.reshape(-1, 3), np.stack([u, v], -1).reshape(-1, 2)
    area = np.linalg.norm(np.cross(P[k[:, 1]] - P[k[:, 0]], P[k[:, 2]] - P[k[:, 0]]), axis=1)
    k = k[area > 1e-9 * area.max()].ravel()                     # at a pole one side of a cell has no length
    return Face(name, P[k], N[k], UV[k], size)


def _disc(name, y, r, up):
    """A flat round face seen from above (up) or from below, its picture the square round it."""
    a = np.linspace(0, 2 * np.pi, AROUND + 1)
    ring = np.stack([r * np.sin(a), np.full(len(a), y), r * np.cos(a)], 1)
    mid = np.array([0.0, y, 0.0])
    p = np.concatenate([np.stack([mid, q, s] if up else [mid, s, q]) for q, s in zip(ring, ring[1:])])
    s = 1.0 if up else -1.0
    uv = np.stack([0.5 + p[:, 0] / (2 * r), 0.5 + s * p[:, 2] / (2 * r)], 1)
    return Face(name, p, np.tile((0.0, s, 0.0), (len(p), 1)), uv, (2 * r, 2 * r))


def _round(u):
    """The way round the upright axis as a face shows it: the middle of the picture faces the front (+z)."""
    a = (u - 0.5) * 2 * np.pi
    return np.sin(a), np.cos(a)


def box(width, height, depth):
    w, h, d = width / 2, height / 2, depth / 2
    return [_quad("front", (-w, h, d), (width, 0, 0), (0, -height, 0)), _quad("right", (w, h, d), (0, 0, -depth), (0, -height, 0)),
            _quad("back", (w, h, -d), (-width, 0, 0), (0, -height, 0)), _quad("left", (-w, h, -d), (0, 0, depth), (0, -height, 0)),
            _quad("top", (-w, h, -d), (width, 0, 0), (0, 0, depth)), _quad("bottom", (-w, -h, d), (width, 0, 0), (0, 0, -depth))]


def cylinder(width, height):
    r, h = width / 2, height / 2

    def side(u, v):
        s, c = _round(u)
        return np.stack([r * s, h - height * v, r * c], -1), np.stack([s, 0 * s, c], -1)
    return [_grid("side", side, (math.pi * width, height), AROUND, 1), _disc("top", h, r, True), _disc("bottom", -h, r, False)]


def sphere(width):
    r = width / 2

    def ball(u, v):
        s, c = _round(u)
        t = v * np.pi
        n = np.stack([np.sin(t) * s, np.cos(t), np.sin(t) * c], -1)
        return r * n, n
    return [_grid("ball", ball, (math.pi * width, math.pi * r), AROUND, 2 * DOWN)]


def dome(width, height):
    r = width / 2

    def cap(u, v):
        s, c = _round(u)
        t = v * np.pi / 2
        n = np.stack([np.sin(t) * s / r, np.cos(t) / height, np.sin(t) * c / r], -1)
        return np.stack([r * np.sin(t) * s, height * np.cos(t), r * np.sin(t) * c], -1), n / np.linalg.norm(n, axis=-1, keepdims=True)
    t = np.linspace(0, np.pi / 2, 200)
    arc = float(np.hypot(np.diff(r * np.sin(t)), np.diff(height * np.cos(t))).sum())
    return [_grid("dome", cap, (math.pi * width, arc), AROUND, DOWN), _disc("base", 0.0, r, False)]


def corner(left, right, height, angle):
    """The two walls open towards +z, the line where they meet at the back."""
    a = math.radians(angle) / 2
    along = lambda n, s: np.array([s * n * math.sin(a), 0.0, n * math.cos(a)])     # noqa: E731  from the meeting line outwards
    tl = along(left, -1) + (0, height, 0)
    return [_quad("left", tl, -along(left, -1), (0, -height, 0)), _quad("right", (0, height, 0), along(right, 1), (0, -height, 0))]


def stairs(width, height, depth, steps):
    """The lowest step in front (+z), the highest at the back."""
    w, rise, tread, out = width / 2, height / steps, depth / steps, []
    for k in range(steps):
        z = depth / 2 - k * tread
        out.append(_quad(f"riser {k + 1}", (-w, (k + 1) * rise, z), (width, 0, 0), (0, -rise, 0)))
        out.append(_quad(f"tread {k + 1}", (-w, (k + 1) * rise, z - tread), (width, 0, 0), (0, 0, tread)))
    for name, x, s in (("right", w, 1.0), ("left", -w, -1.0)):
        bars = []
        for k in range(steps):                                   # upright bars under the treads, in cells that meet corner to corner
            z0 = depth / 2 - k * tread
            bars += [_quad(name, (x, (j + 1) * rise, z0 if s > 0 else z0 - tread), (0, 0, -s * tread), (0, -rise, 0)) for j in range(k + 1)]
        p = np.concatenate([b.pos for b in bars])
        uv = np.stack([0.5 - s * p[:, 2] / depth, 1 - p[:, 1] / height], 1)
        out.append(Face(name, p, np.concatenate([b.nrm for b in bars]), uv, (depth, height)))
    out.append(_quad("back", (w, height, -depth / 2), (-width, 0, 0), (0, -height, 0)))
    out.append(_quad("bottom", (-w, 0, depth / 2), (width, 0, 0), (0, 0, -depth)))
    return out


BUILD = dict(box=box, cylinder=cylinder, sphere=sphere, dome=dome, corner=corner, stairs=stairs)


def faces(kind, dims=None):
    return BUILD[kind](**clean(kind, dims))


# ---------------------------------------------------------------------------------------------- what can be found on the real thing

def _marks(kind, d):
    """Places that are no corners of the mesh but easy to mark on the real thing, in millimetres."""
    out = []
    if kind == "box":
        for f in box(**d):
            out.append(f.pos.reshape(-1, 3).min(0) / 2 + f.pos.max(0) / 2)
    elif kind in ("cylinder", "dome"):
        r = d["width"] / 2
        top, low = (d["height"] / 2, -d["height"] / 2) if kind == "cylinder" else (d["height"], 0.0)
        for y in (top, low):
            for k in range(8):                                   # every eighth of a turn, the first in front
                a = k * math.pi / 4
                if kind == "cylinder" or y == low:
                    out.append((r * math.sin(a), y, r * math.cos(a)))
        out.append((0.0, top, 0.0))
    elif kind == "sphere":
        r = d["width"] / 2
        out += [(0, r, 0), (0, -r, 0)] + [(r * math.sin(k * math.pi / 4), 0.0, r * math.cos(k * math.pi / 4)) for k in range(8)]
    elif kind == "corner":
        for f in corner(**d):
            out.append((f.pos.min(0) + f.pos.max(0)) / 2)
    return [np.asarray(p, float) for p in out]


def glb(kind, dims=None):
    """The .glb bytes of a shape."""
    d = clean(kind, dims)
    fs = BUILD[kind](**d)
    pts = np.concatenate([f.pos for f in fs])
    mid = (pts.min(0) + pts.max(0)) / 2                           # as the loader centres and scales it (meshes._load)
    r = float(np.linalg.norm(pts - mid, axis=1).max())
    marks = [[round(float(v), 7) for v in (p - mid) / r] for p in _marks(kind, d)]
    blob, views, accs, prims = bytearray(), [], [], []
    for f in fs:
        attr = {}
        for sem, a, t in (("POSITION", f.pos, "VEC3"), ("NORMAL", f.nrm, "VEC3"), ("TEXCOORD_0", f.uv, "VEC2")):
            a = np.ascontiguousarray(a, np.float32)
            attr[sem] = len(accs)
            views.append(dict(buffer=0, byteOffset=len(blob), byteLength=a.nbytes, target=34962))
            accs.append(dict(bufferView=len(views) - 1, componentType=5126, count=len(a), type=t, min=a.min(0).tolist(), max=a.max(0).tolist()))
            blob += a.tobytes()
        prims.append(dict(attributes=attr, mode=4, material=0))
    js = dict(asset=dict(version="2.0", generator="EntheoLoom shapes"), buffers=[dict(byteLength=len(blob))], bufferViews=views, accessors=accs,
              materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[*COLOUR, 1.0]))], meshes=[dict(primitives=prims)], nodes=[dict(mesh=0)],
              scenes=[dict(nodes=[0])], scene=0,
              extras=dict(stage_shape=dict(kind=kind, **d), stage_radius_mm=round(r, 3), stage_landmarks=marks,
                          stage_faces=[dict(name=f.name, w=round(f.size[0], 1), h=round(f.size[1], 1)) for f in fs]))
    jb = json.dumps(js).encode()
    jb += b" " * (-len(jb) % 4)
    body = struct.pack("<II", len(jb), 0x4E4F534A) + jb + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob)
    return struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body
