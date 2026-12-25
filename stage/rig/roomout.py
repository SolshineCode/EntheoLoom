"""A measured room (stage.rig.roomfit) for other 3D programs: `room.glb` with the walls, a front-side mesh of the things and the projector as a
camera, and `room_blender.py`, which sets up Blender so that a film rendered there fits the wall pixel for pixel.

Why a script as well: a projector's lens looks past its picture (it stands low and throws upwards). A camera in a .glb cannot say that, so the
one in there only stands in the right place; the script sets Blender's lens shift, and with it the projector's own view is exact.

Axes of the files: x right, y up, z out of the back wall (Blender turns that into its own, z up). Lengths: metres when the room was measured with a
tape, else units. Blender is a separate program and not needed for anything else here."""
import json
import math
import struct

import numpy as np

STEP = 6                       # projector px between two points of the things' mesh
GAP = 0.03                     # neighbours whose distances differ by more than this share are not one surface
LEAST = 40                     # triangles: smaller crumbs are left out
OFF_WALL = 0.012               # share of the distance: nearer to a wall than this is the wall


def _axes(m):
    """(room axes <- the projector's, scale)."""
    return np.asarray(m["axes"], float), float(m["unit"] or 1.0)


def wall_shapes(m):
    """[(name, corners [n, 3] in the projector's axes, colour, square or not)]: each flat part as the outline of what was measured of it."""
    import cv2
    c, out = m["cloud"], []
    k = np.random.default_rng(0).permutation(len(c["X"]))[:200000]
    X, col = c["X"][k].astype(float), c["color"][k]
    far = np.linalg.norm(X, axis=1)
    taken = np.zeros(len(X), bool)
    for i, p in enumerate(m["parts"]):
        n, at = np.asarray(p["normal"], float), np.asarray(p["at"], float)
        on = ~taken & (np.abs((X - at) @ n) < 0.006 * far)
        if on.sum() < 50:
            continue
        taken |= on
        n = np.asarray(p.get("square", n), float)                       # drawn square when that was asked for, through its measured middle
        u = np.cross(n, [0.0, 1.0, 0.0] if abs(n[1]) < 0.9 else [1.0, 0.0, 0.0])
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        q = np.stack([(X[on] - at) @ u, (X[on] - at) @ v], 1).astype(np.float32)
        lo, hi = np.percentile(q, 0.5, axis=0), np.percentile(q, 99.5, axis=0)
        q = q[((q >= lo) & (q <= hi)).all(1)]
        hull = cv2.convexHull(q)[:, 0]
        hull = cv2.approxPolyDP(hull[:, None], 0.004 * float(np.linalg.norm(hi - lo)), True)[:, 0]
        name = "ceiling" if abs((m["axes"] @ n)[1]) > 0.8 and (m["axes"] @ n)[1] < 0 else "floor" if (m["axes"] @ n)[1] > 0.8 else f"wall_{i + 1}"
        out.append((name, at + hull[:, :1] * u + hull[:, 1:] * v, np.median(col[on], axis=0) / 255, "square" in p))
    return out


def things_mesh(m, step=STEP):
    """(points, colours 0..1, triangles) of what stands before the walls, as the projector sees it: a skin of the front, open behind."""
    c, P = m["cloud"], m["projector"]
    w, h = P.size
    cols, rows = int(math.ceil(w / step)), int(math.ceil(h / step))
    i = np.minimum(c["px"][:, 0] // step, cols - 1).astype(int) + cols * np.minimum(c["px"][:, 1] // step, rows - 1).astype(int)
    z = c["X"][:, 2].astype(float)
    order = np.lexsort((z, i))
    n = np.bincount(i, minlength=rows * cols)
    start = np.concatenate([[0], np.cumsum(n)[:-1]])
    have = n > 0
    mid = np.zeros(rows * cols)
    mid[have] = z[order][(start + n // 2)[have]]                        # the median distance: an average would hang between two things
    col = np.stack([np.bincount(i, c["color"][:, k], rows * cols) for k in range(3)], 1) / np.maximum(n, 1)[:, None] / 255
    gx, gy = np.meshgrid((np.arange(cols) + 0.5) * step, (np.arange(rows) + 0.5) * step)
    X = P.rays(np.stack([gx.ravel(), gy.ravel()], 1)) * mid[:, None]
    far = np.linalg.norm(X, axis=1)
    free = have.copy()
    for p in m["parts"]:
        free &= np.abs((X - np.asarray(p["at"], float)) @ np.asarray(p["normal"], float)) > OFF_WALL * np.maximum(far, 1e-9)
    k = np.arange(rows * cols).reshape(rows, cols)
    a, b, d, e = k[:-1, :-1].ravel(), k[:-1, 1:].ravel(), k[1:, :-1].ravel(), k[1:, 1:].ravel()
    T = np.concatenate([np.stack([a, d, b], 1), np.stack([b, d, e], 1)])
    T = T[free[T].all(1)]
    D = mid[T]
    T = T[(D.max(1) - D.min(1)) < GAP * D.min(1)]
    T = _big(T, rows * cols)
    used, t = np.unique(T, return_inverse=True)
    return X[used], np.clip(col[used], 0, 1), t.reshape(-1, 3)


def _big(T, n):
    """Triangles that belong to a piece of at least LEAST of them."""
    root = np.arange(n)
    for _ in range(60):                                                 # the smallest number of each piece spreads through it
        low = root[T].min(1)
        new = root.copy()
        for k in range(3):
            np.minimum.at(new, T[:, k], low)
        new = new[new]
        if (new == root).all():
            break
        root = new
    size = np.bincount(root[T[:, 0]], minlength=n) if len(T) else np.zeros(n, int)
    return T[size[root[T[:, 0]]] >= LEAST] if len(T) else T


def camera_of(m, seen=None):
    """The projector as a camera, or with `seen` (to the right, above, in front of the projector's lens, in distances to the back wall) the viewers' place: dict(at, R: camera axes (x right, y up, z back) -> room, lens and shift as Blender counts them, yfov, size)."""
    P, (A, _) = m["projector"], _axes(m)
    w, h = P.size
    big = max(w, h)
    if seen is not None:
        from ..mapping import blocks as B
        d = dict(projector=dict(focal=P.focal, centre=list(P.centre), size=[w, h]), axes=m["axes"], parts=[{k: v for k, v in p.items()} for p in m["parts"]])
        g = B.geometry(d)
        c = B.film_camera(g, B.viewer(g, 1.0, *seen))
        A, unit = _axes(m)
        first = next((p for p in m["parts"] if "square" in p), m["parts"][0])
        far = float(np.linalg.norm(np.asarray(first["at"], float)) / np.linalg.norm(g.walls[0][1]))
        R = A @ np.stack([c.right, c.up, -c.ahead], 1)
        return dict(at=(A @ c.at * far * unit).tolist(), R=R.tolist(), lens=36.0 * c.wide * w / big, shift=(0.0, 0.0), yfov=2 * math.atan(0.5 * h / w / c.wide), size=[w, h],
                    focal=c.wide * w, centre=[w / 2, h / 2], seen=list(seen))
    return dict(at=[0.0, 0.0, 0.0], R=(A @ np.diag([1.0, -1.0, -1.0])).tolist(), lens=36.0 * P.focal / big, shift=((w / 2 - P.centre[0]) / big, (P.centre[1] - h / 2) / big),
                yfov=2 * math.atan(h / 2 / P.focal), size=[w, h], focal=P.focal, centre=list(P.centre))


def glb(m):
    """The bytes of room.glb. The projector stands at the origin."""
    A, unit = _axes(m)
    js = dict(asset=dict(version="2.0", generator="EntheoLoom room"), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], accessors=[], bufferViews=[], cameras=[])
    blob = bytearray()

    def put(a, target, kind, comp, bounds=False):
        while len(blob) % 4:
            blob.append(0)
        js["bufferViews"].append(dict(buffer=0, byteOffset=len(blob), byteLength=a.nbytes, target=target))
        blob.extend(a.tobytes())
        js["accessors"].append(dict(bufferView=len(js["bufferViews"]) - 1, componentType=comp, count=len(a), type=kind, **(dict(min=a.min(0).tolist(), max=a.max(0).tolist()) if bounds else {})))
        return len(js["accessors"]) - 1

    def mesh(name, X, tris, colour, each=None, extras=None):
        X = (np.asarray(X, float) @ A.T * unit).astype("<f4")
        t = np.asarray(tris, "<u4").reshape(-1)
        n = np.zeros(X.shape)
        a, b, c = (X[tris[:, k]].astype(float) for k in range(3))
        f = np.cross(b - a, c - a)
        for k in range(3):
            np.add.at(n, tris[:, k], f)
        n = (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)).astype("<f4")
        at = dict(POSITION=put(X, 34962, "VEC3", 5126, True), NORMAL=put(n, 34962, "VEC3", 5126))
        if each is not None:
            at["COLOR_0"] = put(np.concatenate([np.asarray(each) ** 2.2, np.ones((len(each), 1))], 1).astype("<f4"), 34962, "VEC4", 5126)
        js["materials"].append(dict(name=name, doubleSided=True, pbrMetallicRoughness=dict(baseColorFactor=[*(float(v) ** 2.2 for v in colour), 1.0], metallicFactor=0.0, roughnessFactor=0.9)))
        js["meshes"].append(dict(name=name, primitives=[dict(attributes=at, indices=put(t, 34963, "SCALAR", 5125), material=len(js["materials"]) - 1)]))
        js["nodes"].append(dict(name=name, mesh=len(js["meshes"]) - 1, **(dict(extras=extras) if extras else {})))
    for name, q, col, square in wall_shapes(m):
        t = np.array([(0, k, k + 1) for k in range(1, len(q) - 1)])
        toward = np.cross(q[1] - q[0], q[2] - q[0]) @ q[0]
        mesh(name, q, t if toward < 0 else t[:, ::-1], col, extras=dict(assumed_square=square))
    X, col, t = things_mesh(m)
    if len(t):
        mesh("things", X, t, (1.0, 1.0, 1.0), col)
    c = camera_of(m)
    js["cameras"].append(dict(type="perspective", name="projector", perspective=dict(yfov=c["yfov"], aspectRatio=c["size"][0] / c["size"][1], znear=0.01 * unit)))
    M = np.eye(4)
    M[:3, :3] = c["R"]
    js["nodes"].append(dict(name="projector", camera=0, matrix=[round(float(v), 9) for v in M.T.ravel()],
                            extras=dict(focal_px=c["focal"], centre_px=c["centre"], size_px=c["size"], note="its lens looks past the picture: use room_blender.py for the exact view")))
    js["scenes"][0]["nodes"] = list(range(len(js["nodes"])))
    js["buffers"] = [dict(byteLength=len(blob) + (-len(blob) % 4))]
    head = json.dumps(js, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 4)
    body = bytes(blob) + b"\0" * (-len(blob) % 4)
    return struct.pack("<III", 0x46546C67, 2, 28 + len(head) + len(body)) + struct.pack("<II", len(head), 0x4E4F534A) + head + struct.pack("<II", len(body), 0x004E4942) + body


SCRIPT = '''"""EntheoLoom room @ID@: open Blender's Scripting tab, open this file and press Run (or: blender --python room_blender.py).

It loads room.glb from beside this file and makes the camera "Projector": @WHAT@
Render @W@ x @H@ and play the film in EntheoLoom with the surfaces' picture set to "@SET@". It fits as long as nothing is moved.
Hide the room's own meshes from the render, or use them to catch light and shadow."""
import os

import bpy
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.dirname(bpy.data.filepath)
ROOM, SIZE, LENS, SHIFT = "@ID@", (@W@, @H@), @LENS@, (@SX@, @SY@)      # 36 mm sensor
TURN = Matrix(@R@)                          # the camera in the room's axes, y up
PLACE = @AT@                               # where it stands
UP = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))       # y up -> Blender's z up

file = os.path.join(HERE, "room.glb")
if os.path.exists(file) and "things" not in bpy.data.objects:
    bpy.ops.import_scene.gltf(filepath=file)
for o in [o for o in bpy.data.objects if o.type == "CAMERA" and o.name.lower().startswith("projector")]:
    bpy.data.objects.remove(o, do_unlink=True)
cam = bpy.data.cameras.new("Projector")
cam.sensor_fit, cam.sensor_width, cam.sensor_height, cam.lens = ("HORIZONTAL" if SIZE[0] >= SIZE[1] else "VERTICAL"), 36.0, 36.0, LENS
cam.shift_x, cam.shift_y = SHIFT
cam.clip_start, cam.clip_end = 0.01, 1000.0
obj = bpy.data.objects.new("Projector", cam)
bpy.context.scene.collection.objects.link(obj)
obj.matrix_world = Matrix.Translation(UP @ Vector(PLACE)) @ (UP @ TURN).to_4x4()
sc = bpy.context.scene
sc.camera = obj
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = SIZE[0], SIZE[1], 100
sc.render.pixel_aspect_x = sc.render.pixel_aspect_y = 1.0
sc["entheoloom_room"] = ROOM
if sc.world is None:
    sc.world = bpy.data.worlds.new("World")
sc.world.use_nodes = True
sc.world.node_tree.nodes["Background"].inputs[0].default_value = (0, 0, 0, 1)       # black is no light: the wall stays dark there
print("EntheoLoom: camera 'Projector' is set, render", SIZE)
'''


LIT = "what it sees is, pixel for pixel, what the projector lights."
SEEN = "it stands where people sit. What is deep behind the wall is right from\nthis place only; relief near the wall holds from everywhere. EntheoLoom needs the same place under Room look, Seen from."


def script(m, seen=None):
    c = camera_of(m, seen)
    R = "(" + ", ".join("(" + ", ".join(f"{v:.9f}" for v in row) + ")" for row in c["R"]) + ")"
    t = SCRIPT
    for k, v in dict(ID=str(m.get("id", "")), W=c["size"][0], H=c["size"][1], LENS=f"{c['lens']:.6f}", SX=f"{c['shift'][0]:.8f}", SY=f"{c['shift'][1]:.8f}", R=R, AT="(" + ", ".join(f"{v:.9f}" for v in c["at"]) + ")", WHAT=SEEN if seen else LIT, SET="From the viewers' place" if seen else "From the projector").items():
        t = t.replace(f"@{k}@", str(v))
    return t


def export(m, folder, seen=None):
    """Writes both files; returns their paths. They show the room: private, like the scans."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "room.glb").write_bytes(glb(m))
    (folder / "room_blender.py").write_text(script(m), encoding="utf-8")
    if seen is not None:
        (folder / "room_blender_seen.py").write_text(script(m, seen), encoding="utf-8")
    return folder / "room.glb", folder / "room_blender.py"
