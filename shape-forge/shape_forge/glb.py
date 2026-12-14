"""A small raw .glb reader for checking models: world-space positions and triangles, nothing normalised.

EntheoLoom's own reader (stage/meshes.py) centres and scales a model; the checks here need the model's real
coordinates (its period along the travel axis, its corridor), so they read the file as it is.
"""
import json
import struct
from dataclasses import dataclass

import numpy as np

_COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


@dataclass
class RawMesh:
    positions: np.ndarray    # (n, 3) float64, glTF space (Y up)
    triangles: np.ndarray    # (m, 3) int64


def sculta_to_gltf(p):
    """Sculta is Z up; its .glb is glTF Y up: (x, y, z) -> (x, z, -y)."""
    p = np.asarray(p, dtype=np.float64)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], axis=-1)


def _chunks(data):
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or version != 2:
        raise ValueError("not a glTF 2 binary file")
    off, doc, binary = 12, None, b""
    while off + 8 <= min(length, len(data)):
        clen, ctype = struct.unpack_from("<II", data, off)
        body = data[off + 8: off + 8 + clen]
        if ctype == 0x4E4F534A:
            doc = json.loads(body.decode("utf-8"))
        elif ctype == 0x004E4942:
            binary = body
        off += 8 + clen
    if doc is None:
        raise ValueError("no JSON chunk")
    return doc, binary


def _accessor(doc, binary, i):
    acc = doc["accessors"][i]
    view = doc["bufferViews"][acc["bufferView"]]
    dt = np.dtype(_COMP[acc["componentType"]])
    n = _NCOMP[acc["type"]]
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = view.get("byteStride", 0) or dt.itemsize * n
    count = acc["count"]
    inside = acc.get("byteOffset", 0)
    length = view["byteLength"]
    last = inside + stride * (count - 1) + dt.itemsize * n          # one past the last byte the accessor reads
    if count < 0 or stride < 0 or start < 0 or inside < 0 or view.get("byteOffset", 0) + length > len(binary) or (count and last > length):
        raise ValueError(f"accessor {i} reaches past its data")
    raw = np.frombuffer(binary, dtype=np.uint8, count=length - inside, offset=start)
    rows = np.lib.stride_tricks.as_strided(raw, shape=(count, dt.itemsize * n), strides=(stride, 1))
    return np.ascontiguousarray(rows).view(dt).reshape(count, n)


def _matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.array(node.get("translation", [0, 0, 0]), dtype=np.float64)
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    s = np.array(node.get("scale", [1, 1, 1]), dtype=np.float64)
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = r * s
    m[:3, 3] = t
    return m


def read_glb(path):
    data = open(path, "rb").read()
    doc, binary = _chunks(data)
    pos_all, tri_all, base = [], [], 0
    scene = doc.get("scenes", [{}])[doc.get("scene", 0)] if doc.get("scenes") else {"nodes": range(len(doc.get("nodes", [])))}

    def walk(ni, parent):
        nonlocal base
        node = doc["nodes"][ni]
        m = parent @ _matrix(node)
        if "mesh" in node:
            for prim in doc["meshes"][node["mesh"]]["primitives"]:
                if prim.get("mode", 4) != 4:
                    continue
                p = _accessor(doc, binary, prim["attributes"]["POSITION"]).astype(np.float64)
                p = p @ m[:3, :3].T + m[:3, 3]
                if "indices" in prim:
                    idx = _accessor(doc, binary, prim["indices"]).astype(np.int64).reshape(-1, 3)
                else:
                    idx = np.arange(len(p), dtype=np.int64).reshape(-1, 3)
                pos_all.append(p)
                tri_all.append(idx + base)
                base += len(p)
        for c in node.get("children", []):
            walk(c, m)

    for ni in scene.get("nodes", []):
        walk(ni, np.eye(4))
    if not pos_all:
        return RawMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
    return RawMesh(np.concatenate(pos_all), np.concatenate(tri_all))
