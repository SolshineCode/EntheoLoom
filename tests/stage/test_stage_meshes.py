"""3D model clips: reading .glb files and naming them (stage/meshes.py). No GL needed here."""
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stage import meshes  # noqa: E402

CUBE_V = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], np.float32)
CUBE_T = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                   [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.uint16)


def glb(prims, nodes=None, scene_nodes=None, materials=None, extra_json=None, index_type=np.uint16, stride=None,
        normals=None, uvs=None, uv_type=np.float32):
    """A minimal binary glTF 2.0: `prims` is a list of (positions Nx3, triangles Mx3 or None, mode)."""
    blob, views, accs, mesh_prims = bytearray(), [], [], []

    def add(arr, target, comp, typ, count, mn=None, mx=None, byte_stride=None):
        while len(blob) % 4:
            blob.append(0)
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=len(arr), target=target,
                          **({"byteStride": byte_stride} if byte_stride else {})))
        blob.extend(arr)
        a = dict(bufferView=len(views) - 1, componentType=comp, count=count, type=typ)
        if mn is not None:
            a.update(min=mn, max=mx)
        accs.append(a)
        return len(accs) - 1

    for i, (pos, tri, mode) in enumerate(prims):
        pos = np.asarray(pos, np.float32)
        if stride:
            padded = np.zeros((len(pos), stride // 4), np.float32)
            padded[:, :3] = pos
            pa = add(padded.tobytes(), 34962, 5126, "VEC3", len(pos), pos.min(0).tolist(), pos.max(0).tolist(), stride)
        else:
            pa = add(pos.tobytes(), 34962, 5126, "VEC3", len(pos), pos.min(0).tolist(), pos.max(0).tolist())
        p = dict(attributes=dict(POSITION=pa), mode=mode)
        if normals is not None:
            p["attributes"]["NORMAL"] = add(np.asarray(normals[i], np.float32).tobytes(), 34962, 5126, "VEC3", len(pos))
        if uvs is not None and uvs[i] is not None:
            if uv_type is np.float32:
                p["attributes"]["TEXCOORD_0"] = add(np.asarray(uvs[i], np.float32).tobytes(), 34962, 5126, "VEC2", len(uvs[i]))
            else:                                         # normalized whole numbers, as glTF allows
                q = np.round(np.asarray(uvs[i], np.float64) * np.iinfo(uv_type).max).astype(uv_type)
                p["attributes"]["TEXCOORD_0"] = add(q.tobytes(), 34962, {np.uint8: 5121, np.uint16: 5123}[uv_type],
                                                    "VEC2", len(uvs[i]))
                accs[-1]["normalized"] = True
        if tri is not None:
            comp = {np.uint8: 5121, np.uint16: 5123, np.uint32: 5125}[index_type]
            p["indices"] = add(np.asarray(tri, index_type).tobytes(), 34963, comp, "SCALAR", int(np.size(tri)))
        if materials:
            p["material"] = i % len(materials)
        mesh_prims.append(p)
    js = dict(asset=dict(version="2.0"), buffers=[dict(byteLength=len(blob))], bufferViews=views, accessors=accs,
              meshes=[dict(primitives=mesh_prims)], nodes=nodes or [dict(mesh=0)], scenes=[dict(nodes=scene_nodes or [0])],
              scene=0)
    if materials:
        js["materials"] = [dict(pbrMetallicRoughness=dict(baseColorFactor=list(c) + [1.0])) for c in materials]
    js.update(extra_json or {})
    jb = json.dumps(js).encode()
    jb += b" " * (-len(jb) % 4)
    blob += b"\0" * (-len(blob) % 4)
    body = struct.pack("<II", len(jb), 0x4E4F534A) + jb + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob)
    return struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body


def cube_glb(**kw):
    return glb([(CUBE_V, CUBE_T, 4)], **kw)


# ---------------------------------------------------------------- reading

def test_a_cube_reads_as_twelve_flat_shaded_triangles_centred_and_sized_to_a_unit_sphere():
    m = meshes.load_glb(cube_glb())
    assert m.positions.shape == (36, 3) and m.normals.shape == (36, 3) and m.colors.shape == (36, 3)
    assert m.triangles == 12
    assert np.allclose(m.positions.mean(0), 0, atol=1e-6)                       # centred on its box
    assert np.isclose(np.linalg.norm(m.positions, axis=1).max(), 1.0, atol=1e-5)  # fits a sphere of radius 1
    assert np.allclose(np.linalg.norm(m.normals, axis=1), 1.0, atol=1e-5)
    # flat shading: each face's normal is one of the six axes, pointing out of the cube
    for t in range(12):
        n = m.normals[3 * t]
        assert np.allclose(m.normals[3 * t: 3 * t + 3], n)
        assert np.isclose(np.abs(n).max(), 1.0, atol=1e-5)
        centre = m.positions[3 * t: 3 * t + 3].mean(0)
        assert np.dot(n, centre) > 0


def test_triangles_wound_the_other_way_still_get_outward_normals_on_a_closed_shape():
    m = meshes.load_glb(glb([(CUBE_V, CUBE_T[:, ::-1].copy(), 4)]))
    for t in range(12):
        assert np.dot(m.normals[3 * t], m.positions[3 * t: 3 * t + 3].mean(0)) > 0


@pytest.mark.parametrize("itype", [np.uint8, np.uint16, np.uint32])
def test_every_index_width_reads_the_same(itype):
    a = meshes.load_glb(glb([(CUBE_V, CUBE_T, 4)], index_type=itype))
    assert a.triangles == 12


def test_unindexed_triangles_and_a_strided_buffer_read():
    flat = CUBE_V[CUBE_T.reshape(-1)]
    a = meshes.load_glb(glb([(flat, None, 4)]))
    b = meshes.load_glb(cube_glb(stride=16))
    c = meshes.load_glb(cube_glb())
    assert a.triangles == b.triangles == 12
    assert np.allclose(np.sort(a.positions, 0), np.sort(c.positions, 0), atol=1e-6)
    assert np.allclose(b.positions, c.positions, atol=1e-6)


def test_node_transforms_are_applied_through_the_tree():
    # two cubes, one moved 3 along x by its parent: the whole is 4 wide, so centred x spans -2..2 before sizing
    nodes = [dict(children=[1, 2]), dict(mesh=0), dict(children=[3], translation=[3, 0, 0]), dict(mesh=0)]
    m = meshes.load_glb(cube_glb(nodes=nodes))
    assert m.triangles == 24
    span = m.positions.max(0) - m.positions.min(0)
    assert span[0] / span[1] == pytest.approx(4.0, rel=1e-4)


def test_a_node_matrix_and_scale_are_honoured():
    mat = np.eye(4, dtype=float)
    mat[0, 0] = 2.0                                     # column-major in glTF; a pure scale reads the same either way
    m = meshes.load_glb(cube_glb(nodes=[dict(mesh=0, matrix=mat.T.reshape(-1).tolist())]))
    span = m.positions.max(0) - m.positions.min(0)
    assert span[0] / span[1] == pytest.approx(2.0, rel=1e-4)
    m2 = meshes.load_glb(cube_glb(nodes=[dict(mesh=0, scale=[1, 3, 1])]))
    span = m2.positions.max(0) - m2.positions.min(0)
    assert span[1] / span[0] == pytest.approx(3.0, rel=1e-4)


def test_material_colours_carry_to_their_triangles_and_default_to_white():
    two = glb([(CUBE_V, CUBE_T[:6], 4), (CUBE_V, CUBE_T[6:], 4)], materials=[(1, 0, 0), (0, 0, 1)])
    m = meshes.load_glb(two)
    assert np.allclose(m.colors[:18], [1, 0, 0]) and np.allclose(m.colors[18:], [0, 0, 1])
    assert np.allclose(meshes.load_glb(cube_glb()).colors, 1.0)


def test_the_files_own_normals_give_smooth_shading_and_follow_the_node_transform():
    n = CUBE_V - 0.5
    n = n / np.linalg.norm(n, axis=1, keepdims=True)               # corner normals, as a smooth export would give
    m = meshes.load_glb(glb([(CUBE_V, CUBE_T, 4)], normals=[n]))
    corner = m.positions[0] / np.linalg.norm(m.positions[0])
    assert np.allclose(m.normals[0], corner, atol=1e-5)            # the vertex keeps its own normal, not the face's
    turned = meshes.load_glb(glb([(CUBE_V, CUBE_T, 4)], normals=[np.tile([0, 0, 1.0], (8, 1))],
                                 nodes=[dict(mesh=0, rotation=[0, np.sin(np.pi / 4), 0, np.cos(np.pi / 4)])]))
    assert np.allclose(turned.normals, [1, 0, 0], atol=1e-5)       # a quarter turn about y takes +z to +x
    squashed = meshes.load_glb(glb([(CUBE_V, CUBE_T, 4)], normals=[np.tile([1.0, 1.0, 0], (8, 1)) / 2 ** 0.5],
                                   nodes=[dict(mesh=0, scale=[2, 1, 1])]))
    assert np.allclose(np.linalg.norm(squashed.normals, axis=1), 1.0, atol=1e-5)
    assert squashed.normals[0, 1] > squashed.normals[0, 0]          # inverse transpose: a stretch along x tips it to y


def test_broken_normals_fall_back_to_the_face_normal():
    n = np.zeros((8, 3), np.float32)
    n[0] = np.nan
    m = meshes.load_glb(glb([(CUBE_V, CUBE_T, 4)], normals=[n]))
    assert np.isfinite(m.normals).all() and np.allclose(np.linalg.norm(m.normals, axis=1), 1.0, atol=1e-5)


def test_lines_and_points_are_skipped_and_a_file_with_no_triangles_is_an_error():
    m = meshes.load_glb(glb([(CUBE_V, CUBE_T, 4), (CUBE_V, None, 1)]))
    assert m.triangles == 12
    with pytest.raises(meshes.ModelError, match="no triangles"):
        meshes.load_glb(glb([(CUBE_V, None, 0)]))


@pytest.mark.parametrize("bad, why", [
    (b"", "not a .glb"),
    (b"PK\x03\x04" + b"\0" * 30, "not a .glb"),
    (struct.pack("<III", 0x46546C67, 2, 12), "empty"),
    (struct.pack("<III", 0x46546C67, 1, 12), "version"),
])
def test_broken_files_give_a_clear_error(bad, why):
    with pytest.raises(meshes.ModelError, match=why):
        meshes.load_glb(bad)


def test_an_index_past_the_end_is_an_error_not_a_crash():
    tri = CUBE_T.copy()
    tri[0, 0] = 99
    with pytest.raises(meshes.ModelError, match="index"):
        meshes.load_glb(glb([(CUBE_V, tri, 4)]))


def test_an_accessor_past_the_buffer_is_an_error_not_a_crash():
    data = bytearray(cube_glb())
    jlen = struct.unpack_from("<I", data, 12)[0]
    js = json.loads(bytes(data[20:20 + jlen]))
    js["accessors"][0]["count"] = 10_000
    jb = json.dumps(js).encode()
    jb += b" " * (-len(jb) % 4)
    rest = bytes(data[20 + jlen:])
    body = struct.pack("<II", len(jb), 0x4E4F534A) + jb + rest
    with pytest.raises(meshes.ModelError):
        meshes.load_glb(struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body)


def test_external_buffers_and_compressed_meshes_are_refused_with_the_reason():
    with pytest.raises(meshes.ModelError, match="Draco"):
        meshes.load_glb(cube_glb(extra_json=dict(extensionsRequired=["KHR_draco_mesh_compression"])))


def test_too_many_triangles_is_refused(monkeypatch):
    monkeypatch.setattr(meshes, "MAX_TRIANGLES", 10)
    with pytest.raises(meshes.ModelError, match="triangles"):
        meshes.load_glb(cube_glb())


def test_a_flat_or_degenerate_model_still_loads_without_dividing_by_zero():
    tri = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    m = meshes.load_glb(glb([(tri, np.array([[0, 1, 2]], np.uint16), 4)]))
    assert np.isfinite(m.positions).all() and np.isfinite(m.normals).all()
    dot = meshes.load_glb(glb([(np.zeros((3, 3), np.float32), np.array([[0, 1, 2]], np.uint16), 4)]))
    assert np.isfinite(dot.positions).all() and np.isfinite(dot.normals).all()


# ---------------------------------------------------------------- names and the models folder

@pytest.mark.parametrize("name", ["cube", "sacred-lattice_2", "a" * 58])
def test_good_names_make_ids(name):
    assert meshes.model_id(name) == "model:" + name
    assert meshes.model_name("model:" + name) == name


@pytest.mark.parametrize("bad", ["", "Cube", "../x", "a b", "x.glb", "a" * 59, "gen:noise", None, 3])
def test_bad_names_are_refused(bad):
    assert meshes.model_name(bad if not isinstance(bad, str) else "model:" + bad) is None
    if isinstance(bad, str):
        with pytest.raises(ValueError):
            meshes.model_id(bad)


def test_slug_of_turns_a_file_name_into_a_name():
    assert meshes.slug_of("Sacred Lattice (v2).GLB") == "sacred-lattice-v2"
    assert meshes.slug_of("###.glb") == "model"
    assert len(meshes.slug_of("x" * 200 + ".glb")) <= 58


def test_list_models_lists_glb_files_by_name_and_ignores_the_rest(tmp_path):
    (tmp_path / "cube.glb").write_bytes(cube_glb())
    (tmp_path / "Not Valid.glb").write_bytes(cube_glb())
    (tmp_path / "notes.txt").write_text("x")
    (tmp_path / "sub").mkdir()
    out = meshes.list_models(tmp_path)
    assert [m["id"] for m in out] == ["model:cube"]
    assert out[0]["name"] == "cube" and out[0]["size"] > 0
    assert meshes.list_models(tmp_path / "missing") == []


def test_clip_dict_is_what_a_slot_holds(tmp_path):
    c = meshes.clip_dict("model:cube")
    assert c["id"] == "model:cube" and c["frames"] == 1 and c["beats"] == 4
    assert "cube" in c["name"]
    with pytest.raises(ValueError):
        meshes.clip_dict("model:../x")


def test_path_of_stays_inside_the_folder(tmp_path):
    assert meshes.path_of(tmp_path, "model:cube") == tmp_path / "cube.glb"
    assert meshes.path_of(tmp_path, "model:../x") is None
    assert meshes.path_of(None, "model:cube") is None


def test_an_inside_out_shape_is_turned_round_so_its_winding_matches_its_normals():
    # the renderer lights the side a triangle's winding faces (gl_FrontFacing): normals and winding must agree
    for tri in (CUBE_T, CUBE_T[:, ::-1].copy()):
        m = meshes.load_glb(glb([(CUBE_V, tri, 4)]))
        t = m.positions.reshape(-1, 3, 3)
        wound = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        assert (np.einsum("ij,ij->i", wound, m.normals[::3]) > 0).all()


def test_a_huge_count_with_no_data_is_refused_before_anything_is_allocated():
    data = bytearray(cube_glb())
    jlen = struct.unpack_from("<I", data, 12)[0]
    js = json.loads(bytes(data[20:20 + jlen]))
    js["accessors"][0].pop("bufferView")
    js["accessors"][0]["count"] = 3_000_000_000
    jb = json.dumps(js).encode()
    jb += b" " * (-len(jb) % 4)
    body = struct.pack("<II", len(jb), 0x4E4F534A) + jb + bytes(data[20 + jlen:])
    with pytest.raises(meshes.ModelError):
        meshes.load_glb(struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body)


def _with_json(js):
    jb = json.dumps(js).encode()
    jb += b" " * (-len(jb) % 4)
    body = struct.pack("<II", len(jb), 0x4E4F534A) + jb
    return struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body


@pytest.mark.parametrize("js", [
    dict(scenes=[dict(nodes=["x"])], nodes=[dict(mesh=0)], meshes=[]),
    dict(scenes=[dict(nodes=[0])], nodes=[dict(children=["a"])]),
    dict(scenes=[dict(nodes=[0])], nodes=["not a dict"]),
    dict(scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)], meshes=[dict(primitives=[dict(attributes={})])]),
    dict(scenes=[dict(nodes=[0])], nodes=[dict(rotation=[1, 2])]),
    dict(extensionsRequired=7),
    dict(scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)], meshes=[dict(primitives="x")]),
])
def test_malformed_descriptions_are_a_model_error(js):
    with pytest.raises(meshes.ModelError):
        meshes.load_glb(_with_json(js))


def test_deeply_nested_json_is_a_model_error():
    deep = b"[" * 100_000 + b"]" * 100_000
    body = struct.pack("<II", len(deep), 0x4E4F534A) + deep
    with pytest.raises(meshes.ModelError):
        meshes.load_glb(struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body)


# ---------------------------------------------------------------- texture coordinates (for skins)

CUBE_UV = np.array([[(i % 4) / 3.0, (i // 4) * 1.0] for i in range(8)], np.float32)


def test_a_file_without_texture_coordinates_has_none_and_old_code_can_still_build_a_mesh():
    assert meshes.load_glb(cube_glb()).uvs is None
    m = meshes.Mesh(np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3)), 1)      # the four fields it always had
    assert m.uvs is None and len(m[:4]) == 4


def test_texture_coordinates_are_read_per_triangle_corner():
    m = meshes.load_glb(cube_glb(uvs=[CUBE_UV]))
    assert m.uvs.shape == (36, 2) and m.uvs.dtype == np.float32
    assert np.allclose(m.uvs, CUBE_UV[CUBE_T.reshape(-1)], atol=1e-6)


@pytest.mark.parametrize("uv_type", [np.uint8, np.uint16])
def test_whole_number_texture_coordinates_are_scaled_to_0_1(uv_type):
    m = meshes.load_glb(cube_glb(uvs=[CUBE_UV], uv_type=uv_type))
    assert np.allclose(m.uvs, CUBE_UV[CUBE_T.reshape(-1)], atol=1 / 200)


def test_texture_coordinates_follow_their_corners_when_an_inside_out_shape_is_turned_round():
    m = meshes.load_glb(glb([(CUBE_V, CUBE_T[:, ::-1].copy(), 4)], uvs=[CUBE_UV]))
    want = CUBE_UV[CUBE_T[:, ::-1][:, [0, 2, 1]].reshape(-1)]
    assert np.allclose(m.uvs, want, atol=1e-6)


def test_a_part_without_texture_coordinates_gets_zeros_and_a_wrong_count_is_ignored():
    m = meshes.load_glb(glb([(CUBE_V, CUBE_T, 4), (CUBE_V + 2, CUBE_T, 4)], uvs=[CUBE_UV, None]))
    assert m.uvs.shape == (72, 2) and np.isfinite(m.uvs).all() and np.abs(m.uvs).max() > 0
    assert meshes.load_glb(cube_glb(uvs=[CUBE_UV[:5]])).uvs is None
