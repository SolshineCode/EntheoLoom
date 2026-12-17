"""TDD tests for stage.bake.decimate: pure-numpy .glb triangle & texture decimation keeping skin UVs."""
import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stage import meshes  # noqa: E402
from stage.bake import decimate  # noqa: E402


def _make_grid_mesh(nx=16, ny=16):
    """A synthetic bumpy grid with 2*nx*ny triangles, smooth normals, and [0,1] UVs."""
    xs = np.linspace(-1.0, 1.0, nx + 1, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, ny + 1, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    gz = (0.15 * np.sin(gx * np.pi) * np.cos(gy * np.pi)).astype(np.float32)
    pos = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)
    us = np.linspace(0.0, 1.0, nx + 1, dtype=np.float32)
    vs = np.linspace(0.0, 1.0, ny + 1, dtype=np.float32)
    gu, gv = np.meshgrid(us, vs, indexing="ij")
    uvs = np.stack([gu, gv], axis=-1).reshape(-1, 2)
    tris = []
    stride = ny + 1
    for i in range(nx):
        for j in range(ny):
            a = i * stride + j
            b = (i + 1) * stride + j
            c = (i + 1) * stride + (j + 1)
            d = i * stride + (j + 1)
            tris.append([a, b, c])
            tris.append([a, c, d])
    return pos, np.asarray(tris, dtype=np.uint32), uvs


def _make_sphere_mesh(lat=18, lon=24):
    """A synthetic UV-mapped sphere with 2*lat*lon triangles and a UV seam at lon=0/lon."""
    verts, uvs, tris = [], [], []
    for i in range(lat + 1):
        v = i / lat
        phi = np.pi * v
        for j in range(lon + 1):
            u = j / lon
            theta = 2.0 * np.pi * u
            x = np.sin(phi) * np.cos(theta)
            y = np.cos(phi)
            z = np.sin(phi) * np.sin(theta)
            verts.append([x, y, z])
            uvs.append([u, v])
    stride = lon + 1
    for i in range(lat):
        for j in range(lon):
            a = i * stride + j
            b = (i + 1) * stride + j
            c = (i + 1) * stride + (j + 1)
            d = i * stride + (j + 1)
            if i > 0:
                tris.append([a, c, b])
            if i < lat - 1:
                tris.append([a, d, c])
    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(tris, dtype=np.uint32),
        np.asarray(uvs, dtype=np.float32),
    )


def _png_bytes(width, height, color=(80, 160, 220, 255)):
    buf = io.BytesIO()
    Image.new("RGBA", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _build_glb(pos, tris, uvs=None, color=(0.8, 0.4, 0.2), emissive=None, tex_bytes=None, mime="image/png"):
    blob = bytearray()
    views, accs = [], []

    def add_view(data_bytes, target=None):
        while len(blob) % 4:
            blob.append(0)
        off = len(blob)
        blob.extend(data_bytes)
        v = {"buffer": 0, "byteOffset": off, "byteLength": len(data_bytes)}
        if target is not None:
            v["target"] = target
        views.append(v)
        return len(views) - 1

    def add_acc(arr, target, comp, typ, mn=None, mx=None):
        vi = add_view(arr.tobytes(), target)
        a = {"bufferView": vi, "componentType": comp, "count": len(arr), "type": typ}
        if mn is not None:
            a["min"] = mn
            a["max"] = mx
        accs.append(a)
        return len(accs) - 1

    pos = np.ascontiguousarray(pos, np.float32)
    pa = add_acc(pos, 34962, 5126, "VEC3", pos.min(0).tolist(), pos.max(0).tolist())
    attrs = {"POSITION": pa}
    if uvs is not None:
        uvs = np.ascontiguousarray(uvs, np.float32)
        attrs["TEXCOORD_0"] = add_acc(uvs, 34962, 5126, "VEC2")
    idx = np.ascontiguousarray(tris.reshape(-1), np.uint32)
    ia = add_acc(idx, 34963, 5125, "SCALAR")

    mat = {"pbrMetallicRoughness": {"baseColorFactor": [float(c) for c in color] + [1.0]}}
    if emissive is not None:
        mat["emissiveFactor"] = [float(c) for c in emissive]

    js = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": 0}],
        "bufferViews": views,
        "accessors": accs,
        "materials": [mat],
        "meshes": [{"primitives": [{"attributes": attrs, "indices": ia, "mode": 4, "material": 0}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
    }
    if tex_bytes is not None:
        img_vi = add_view(tex_bytes)
        js["images"] = [{"bufferView": img_vi, "mimeType": mime}]
        js["textures"] = [{"source": 0}]
        mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}

    js["buffers"][0]["byteLength"] = len(blob)
    jb = json.dumps(js).encode("utf-8")
    jb += b" " * (-len(jb) % 4)
    blob += b"\0" * (-len(blob) % 4)
    body = struct.pack("<II", len(jb), 0x4E4F534A) + jb + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob)
    return struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body


def test_decimate_mesh_reduces_triangles_and_preserves_uvs_and_bounds():
    pos, tris, uvs = _make_grid_mesh(20, 20)  # 800 triangles
    raw = _build_glb(pos, tris, uvs=uvs)
    m = meshes.load_glb(raw)
    assert m.triangles == 800
    assert m.uvs is not None

    out = decimate.decimate_mesh(m, max_triangles=180)
    assert isinstance(out, meshes.Mesh)
    assert 0 < out.triangles <= 180
    assert out.positions.shape == (out.triangles * 3, 3)
    assert out.normals.shape == (out.triangles * 3, 3)
    assert out.colors.shape == (out.triangles * 3, 3)
    assert out.uvs is not None
    assert out.uvs.shape == (out.triangles * 3, 2)
    assert np.isfinite(out.positions).all()
    assert np.isfinite(out.normals).all()
    assert np.isfinite(out.uvs).all()
    # UVs stay within the original [0, 1] range and span most of the texture
    assert out.uvs.min() >= -1e-4 and out.uvs.max() <= 1.0 + 1e-4
    assert (out.uvs.max(0) - out.uvs.min(0)).min() > 0.7
    # Normals remain unit length
    norms = np.linalg.norm(out.normals, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_decimate_mesh_noop_when_already_within_budget():
    pos, tris, uvs = _make_grid_mesh(4, 4)  # 32 triangles
    m = meshes.load_glb(_build_glb(pos, tris, uvs=uvs))
    out = decimate.decimate_mesh(m, max_triangles=100)
    assert out.triangles == m.triangles
    assert np.allclose(out.positions, m.positions)
    assert np.allclose(out.uvs, m.uvs)


def test_decimate_glb_roundtrips_through_stage_meshes_and_keeps_uvs_and_glows():
    pos, tris, uvs = _make_sphere_mesh(16, 24)  # ~720 triangles
    raw = _build_glb(pos, tris, uvs=uvs, color=(0.3, 0.7, 0.9), emissive=(0.5, 0.2, 0.1))
    before = meshes.load_glb(raw)
    assert before.triangles > 300

    res = decimate.decimate_glb(raw, max_triangles=200, max_texture_px=1024)
    assert res.decimated is True
    assert res.original_triangles == before.triangles
    assert 0 < res.final_triangles <= 200
    assert res.uvs_preserved is True

    after = meshes.load_glb(res.data)
    assert after.triangles == res.final_triangles
    assert after.triangles <= 200
    assert after.uvs is not None
    assert after.uvs.shape == (after.triangles * 3, 2)
    assert after.uvs.min() >= -1e-4 and after.uvs.max() <= 1.0 + 1e-4
    assert after.glows is not None
    assert np.allclose(after.glows, [0.5, 0.2, 0.1], atol=1e-4)
    assert np.allclose(after.colors, [0.3, 0.7, 0.9], atol=1e-4)


def test_decimate_glb_downscales_oversized_embedded_textures():
    pos, tris, uvs = _make_grid_mesh(6, 6)  # 72 triangles (already under triangle cap)
    big_tex = _png_bytes(512, 256)
    raw = _build_glb(pos, tris, uvs=uvs, tex_bytes=big_tex)

    res = decimate.decimate_glb(raw, max_triangles=50_000, max_texture_px=128)
    assert res.decimated is True
    assert res.original_textures == 1
    assert res.resized_textures == 1
    assert res.final_triangles == 72

    # Inspect the resized image inside the output .glb
    js, bin_ = meshes._chunks(memoryview(res.data))
    assert len(js["images"]) == 1
    bv = js["bufferViews"][js["images"][0]["bufferView"]]
    img_bytes = bytes(bin_[bv["byteOffset"]: bv["byteOffset"] + bv["byteLength"]])
    img = Image.open(io.BytesIO(img_bytes))
    assert max(img.size) <= 128
    assert img.size == (128, 64)  # aspect ratio preserved

    # Still loads cleanly in stage.meshes
    m = meshes.load_glb(res.data)
    assert m.triangles == 72 and m.uvs is not None


def test_decimate_glb_file_to_file_and_passthrough_when_within_budget(tmp_path):
    pos, tris, uvs = _make_grid_mesh(4, 4)  # 32 triangles
    small_tex = _png_bytes(64, 64)
    raw = _build_glb(pos, tris, uvs=uvs, tex_bytes=small_tex)
    src = tmp_path / "small.glb"
    dst = tmp_path / "out.glb"
    src.write_bytes(raw)

    res = decimate.decimate_glb_file(src, dst, max_triangles=50_000, max_texture_px=1024)
    assert res.decimated is False
    assert res.resized_textures == 0
    assert dst.read_bytes() == raw


def test_decimate_glb_rejects_invalid_budgets():
    pos, tris, uvs = _make_grid_mesh(4, 4)
    raw = _build_glb(pos, tris, uvs=uvs)
    with pytest.raises(ValueError, match="max_triangles"):
        decimate.decimate_glb(raw, max_triangles=0)
    with pytest.raises(ValueError, match="max_texture_px"):
        decimate.decimate_glb(raw, max_texture_px=0)


def test_allocate_budgets_never_exceeds_total_budget_with_many_groups():
    alloc = decimate._allocate_budgets([10, 50, 20, 40, 30], 3)
    assert sum(alloc) <= 3
    assert all(a >= 0 for a in alloc)
    # Largest groups keep budget
    assert alloc[1] == 1 and alloc[3] == 1 and alloc[4] == 1


def test_decimate_arrays_rejects_non_finite_positions():
    from stage.lean.budgets import decimate_arrays
    bad = np.array([[0.0, 0.0, 0.0], [1.0, np.nan, 0.0], [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="finite"):
        decimate_arrays(bad, None, None, None, None, 1)
