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


# ---------------------------------------------------------------- emissive materials (glows)

def two_cubes(emissive):
    """Two cubes, the first with the given material emissiveFactor (or none), the second plain."""
    mats = [dict(pbrMetallicRoughness=dict(baseColorFactor=[0.2, 0.3, 0.4, 1.0])),
            dict(pbrMetallicRoughness=dict(baseColorFactor=[0.9, 0.9, 0.9, 1.0]))]
    if emissive is not None:
        mats[0]["emissiveFactor"] = emissive
    return glb([(CUBE_V, CUBE_T, 4), (CUBE_V + 2, CUBE_T, 4)], materials=[(1, 1, 1), (1, 1, 1)], extra_json=dict(materials=mats))


def test_an_emissive_material_gives_its_vertices_a_glow_colour_and_the_others_none():
    m = meshes.load_glb(two_cubes([1.0, 0.5, 0.25]))
    assert m.glows is not None and m.glows.shape == (72, 3) and m.glows.dtype == np.float32
    assert np.allclose(m.glows[:36], [1.0, 0.5, 0.25]) and np.allclose(m.glows[36:], 0.0)


def test_an_emissive_texture_means_no_glow_since_textures_are_not_sampled():
    """Exporters pair emissiveTexture with emissiveFactor [1, 1, 1]: that would turn the whole material flat white."""
    mats = [dict(pbrMetallicRoughness=dict(baseColorFactor=[0.2, 0.3, 0.4, 1.0]), emissiveFactor=[1.0, 1.0, 1.0],
                 emissiveTexture=dict(index=0)),
            dict(pbrMetallicRoughness=dict(baseColorFactor=[0.9, 0.9, 0.9, 1.0]), emissiveFactor=[1.0, 0.5, 0.0])]
    m = meshes.load_glb(glb([(CUBE_V, CUBE_T, 4), (CUBE_V + 2, CUBE_T, 4)], materials=[(1, 1, 1), (1, 1, 1)],
                            extra_json=dict(materials=mats)))
    assert m.glows is not None
    assert np.allclose(m.glows[:36], 0.0) and np.allclose(m.glows[36:], [1.0, 0.5, 0.0])


def test_a_model_with_no_emissive_material_has_no_glows():
    assert meshes.load_glb(cube_glb()).glows is None
    assert meshes.load_glb(two_cubes([0.0, 0.0, 0.0])).glows is None
    assert meshes.load_glb(two_cubes(None)).glows is None


@pytest.mark.parametrize("bad", [[1, 2], "red", [1, 2, "x"], [float("nan"), 0, 0], None, {"a": 1}])
def test_a_broken_emissive_factor_is_ignored_not_fatal(bad):
    m = meshes.load_glb(two_cubes(bad))
    assert m.glows is None and m.triangles == 24


def test_emissive_factors_are_held_to_0_1_and_follow_the_turned_round_faces():
    m = meshes.load_glb(two_cubes([4.0, -1.0, 0.5]))
    assert np.allclose(m.glows[:36], [1.0, 0.0, 0.5])
    inside_out = meshes.load_glb(glb([(CUBE_V, CUBE_T[:, ::-1].copy(), 4)], materials=[(1, 1, 1)],
                                     extra_json=dict(materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[1, 1, 1, 1]),
                                                                     emissiveFactor=[0.3, 0.6, 0.9])])))
    assert inside_out.glows.shape == (36, 3) and np.allclose(inside_out.glows, [0.3, 0.6, 0.9])


# ---------------------------------------------------------------- the open corridor of a segment

def slab(x0, x1, y0, y1, z0, z1):
    v = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], np.float32)
    return v, CUBE_T


def street_with_tower():
    """A ground plane 6 wide and a tower on the +X side filling the middle: the box's centre is inside the tower."""
    ground = np.array([[-3, 0, -1], [3, 0, -1], [3, 0, 1], [-3, 0, 1]], np.float32)
    gt = np.array([[0, 1, 2], [0, 2, 3]], np.uint16)
    tv, tt = slab(-0.5, 3.0, 0.0, 4.0, -0.8, 0.8)
    return glb([(ground, gt, 4), (tv, tt, 4)])


def test_the_corridor_of_a_street_with_a_tower_is_the_clear_side_not_the_boxs_middle():
    m = meshes.load_glb(street_with_tower())
    c = meshes.find_corridor(m.positions, 2)                    # flying along Z
    assert c is not None
    (x0, y0), (x1, y1) = c                                       # corners across the section (x, y) in the model's own units
    scale = float(np.linalg.norm(np.array([[-3, 0, -1], [3, 4, 1]], np.float64) - np.array([0, 2, 0]), axis=1).max())
    # the tower is x from -0.5 to 3 (normalized by `scale`, about the box's middle x = 0): the clear part is left of it
    assert x1 < -0.5 / scale + 1e-6 and x0 >= -3 / scale - 1e-6
    assert y1 - y0 > 0.5 / scale
    assert (x0 + x1) / 2 < 0 and (x1 - x0) > 1.0 / scale


def test_a_tube_has_its_corridor_inside_the_wall_and_a_solid_block_has_none():
    h = 0.4
    walls = []
    for a, b in (((-h, -h), (h, -h)), ((h, -h), (h, h)), ((h, h), (-h, h)), ((-h, h), (-h, -h))):
        walls.append(np.array([[a[0], a[1], -1], [b[0], b[1], -1], [b[0], b[1], 1], [a[0], a[1], 1]], np.float32))
    quads = np.array([[0, 1, 2], [0, 2, 3]], np.uint16)
    tube = meshes.load_glb(glb([(w, quads, 4) for w in walls]))
    c = meshes.find_corridor(tube.positions, 2)
    r = float(np.linalg.norm(np.array([h, h, 1.0])))
    (x0, y0), (x1, y1) = c
    assert -h / r <= x0 < 0 < x1 <= h / r and -h / r <= y0 < 0 < y1 <= h / r
    assert (x1 - x0) > 1.2 * h / r                               # most of the section is open
    block = meshes.load_glb(glb([(*slab(-1, 1, -1, 1, -1, 1), 4)]))
    assert meshes.find_corridor(block.positions, 2) is None


def test_the_corridor_is_found_for_each_travel_axis_with_the_cross_axes_in_order():
    m = meshes.load_glb(street_with_tower())
    scale = float(np.linalg.norm(np.array([[-3, 0, -1], [3, 4, 1]], np.float64) - np.array([0, 2, 0]), axis=1).max())
    c = meshes.find_corridor(m.positions, 0)                    # along X the section is (y, z): only the strips beside the tower
    assert c is not None
    (y0, z0), (y1, z1) = c
    assert y0 < y1 and z0 < z1
    assert z0 >= 0.8 / scale - 1e-6 or z1 <= -0.8 / scale + 1e-6      # outside the tower's 0.8 half width


def _big(n, spread, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.uniform(-1, 1, (n, 3))
    return (centres[:, None, :] + rng.normal(0, spread, (n, 3, 3))).reshape(-1, 3).astype(np.float32)


def test_the_corridor_search_is_fast_for_120k_large_triangles():
    import time
    pos = _big(120_000, 0.6)                                    # large random triangles: the whole section is covered
    t0 = time.perf_counter()
    meshes.find_corridor(pos, 2)
    assert time.perf_counter() - t0 < 1.0


def test_the_corridor_search_is_fast_for_120k_small_triangles():
    import time
    pos = _big(120_000, 0.01)
    t0 = time.perf_counter()
    meshes.find_corridor(pos, 2)
    assert time.perf_counter() - t0 < 1.0


def test_the_corridor_search_keeps_its_transient_memory_small():
    import tracemalloc
    pos = _big(120_000, 0.05)
    tracemalloc.start()
    try:
        meshes.find_corridor(pos, 2)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 80 * 1024 * 1024, peak                        # the input copy (~6 MB) plus the chunks (cap about 32 MB)


def test_a_cancelled_or_overdue_search_gives_up_with_a_clear_error():
    import threading
    pos = _big(50_000, 0.05)
    flag = threading.Event()
    flag.set()
    with pytest.raises(meshes.CorridorGaveUp):
        meshes.find_corridor(pos, 2, cancel=flag)
    with pytest.raises(meshes.CorridorGaveUp):
        meshes.find_corridor(pos, 2, deadline=0.0)


def _reference_corridor(positions, axis, grid=64):
    """The first implementation, kept as a slow reference: every triangle marks the cells that sample points of it land in."""
    pos = np.asarray(positions, np.float64).reshape(-1, 3, 3)
    ci = [i for i in range(3) if i != axis]
    p2 = pos[:, :, ci]
    lo, hi = p2.reshape(-1, 2).min(0), p2.reshape(-1, 2).max(0)
    size = hi - lo
    cell = size / grid
    q = (p2 - lo) / cell
    blocked = np.zeros((grid, grid), bool)
    for t in q:
        n = max(2, int(np.ceil((t.max(0) - t.min(0)).max() * 4)))
        ii, jj = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = ii + jj <= n
        u, v = (ii[keep] / n)[:, None], (jj[keep] / n)[:, None]
        pt = u * t[1] + v * t[2] + (1 - u - v) * t[0]
        blocked[np.minimum(np.floor(pt[:, 0]).astype(int), grid - 1), np.minimum(np.floor(pt[:, 1]).astype(int), grid - 1)] = True
    return blocked


def _demo(name):
    import importlib.util
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("make_demo_models_m", root / "tools" / "make_demo_models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return meshes.load_glb(mod.glb_bytes(mod.build(name)))


@pytest.mark.parametrize("name", ["city_street", "tunnel_ribs"])
def test_the_coverage_test_blocks_the_cells_the_slow_reference_blocks_on_the_demo_models(name):
    m = _demo(name)
    for axis in range(3):
        ref = _reference_corridor(m.positions, axis)
        got = meshes.coverage(m.positions, axis)
        assert got.shape == ref.shape
        # the reference samples the triangle (it can miss a cell a thin sliver only grazes): the exact test blocks at
        # least what it does, and the two agree on all but a few percent of the cells
        assert (ref & ~got).sum() == 0
        assert (got != ref).mean() < 0.03, (axis, (got != ref).mean())


def test_an_edge_on_triangle_blocks_the_cells_its_line_passes_through():
    wall = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1]], np.float32)            # a wall standing along X and Z at y = 0
    box = np.array([[0, -1, 0], [0, 1, 0], [0.01, 1, 0]], np.float32)        # to give the section a size
    got = meshes.coverage(np.vstack([wall, box]), 2)                           # flown along Z the wall is a line in (x, y)
    assert got.any() and not got.all()
    assert got[:, 31:33].any()


# ---------------------------------------------------------------- points to pick from (calibrating a real object)

def test_model_points_of_a_cube_are_its_eight_corners_all_landmarks():
    m = meshes.load_glb(cube_glb())
    d = meshes.model_points(m)
    assert d["landmarks"] == 8 and d["total"] == 8 and len(d["points"]) == 8 and len(d["normals"]) == 8
    assert sorted(map(tuple, np.round(np.abs(d["points"]), 4))) == [(0.5774, 0.5774, 0.5774)] * 8
    for p, n in zip(d["points"], d["normals"]):
        assert np.isclose(np.linalg.norm(n), 1.0, atol=1e-3) and np.dot(p, n) > 0.9       # a corner's normal points out of it
    json.dumps(d)


def test_model_points_keeps_at_most_four_thousand_with_the_landmarks_first():
    # a cube whose faces are finely divided: 6 x 41 x 41 grid points, shared along the edges
    n = 40
    g = np.linspace(0.0, 1.0, n + 1)
    verts, tris = [], []
    for axis in range(3):
        for side in (0.0, 1.0):
            base = len(verts)
            for a in g:
                for b in g:
                    v = [0.0, 0.0, 0.0]
                    v[axis], v[(axis + 1) % 3], v[(axis + 2) % 3] = side, a, b
                    verts.append(v)
            for i in range(n):
                for j in range(n):
                    k = base + i * (n + 1) + j
                    tris += [[k, k + 1, k + n + 2], [k, k + n + 2, k + n + 1]]
    m = meshes.load_glb(glb([(np.array(verts, np.float32), np.array(tris, np.uint32), 4)], index_type=np.uint32))
    d = meshes.model_points(m)
    assert d["total"] == 6 * (n + 1) ** 2 - 12 * (n + 1) + 8              # the shared edge and corner points count once
    assert d["landmarks"] == 8 and len(d["points"]) <= meshes.POINTS_MAX and len(d["points"]) > meshes.POINTS_MAX // 2
    corners = np.abs(np.array(d["points"][:8]))
    assert np.allclose(corners, 1 / np.sqrt(3.0), atol=1e-4)
    rest = np.abs(np.array(d["points"][8:]))
    assert (np.isclose(rest, 1 / np.sqrt(3.0), atol=1e-4).sum(1) < 3).all()            # no corner twice


def test_model_points_of_a_smooth_shape_still_names_its_extremes():
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    ring = np.stack([np.cos(t), np.sin(t), np.zeros_like(t)], 1)
    verts = np.vstack([ring, ring + [0, 0, 0.05], [[0, 0, 0.0]], [[0, 0, 0.05]]]).astype(np.float32)
    tris = [[i, (i + 1) % 40, 80] for i in range(40)] + [[40 + i, 81, 40 + (i + 1) % 40] for i in range(40)]
    m = meshes.load_glb(glb([(verts, np.array(tris, np.uint16), 4)]))
    d = meshes.model_points(m)
    assert 1 <= d["landmarks"] <= 8 and d["landmarks"] <= len(d["points"]) <= d["total"]


def test_the_points_cache_reads_a_file_once_and_again_when_it_changes(tmp_path):
    (tmp_path / "cube.glb").write_bytes(cube_glb())
    c = meshes.PointsCache(tmp_path)
    assert c.peek("model:cube") is None                                   # peek never reads
    a = c.get("model:cube")
    assert a["landmarks"] == 8 and a["model"] == "model:cube" and c.get("model:cube") is a and c.peek("model:cube") is a
    assert c.get("model:nope") is None and c.get("../cube") is None and c.get("model:../cube") is None
    import os
    (tmp_path / "cube.glb").write_bytes(cube_glb() + b"\0\0\0\0")
    os.utime(tmp_path / "cube.glb", ns=(1, 1))
    assert c.get("model:cube") is not a
    (tmp_path / "bad.glb").write_bytes(b"not a model")
    with pytest.raises(meshes.ModelError):
        c.get("model:bad")


def test_an_unreadable_file_is_read_once_not_every_time_it_is_asked_for(tmp_path, monkeypatch):
    import os
    (tmp_path / "bad.glb").write_bytes(b"not a model")
    c = meshes.PointsCache(tmp_path)
    reads, real = [], meshes.load_glb
    monkeypatch.setattr(meshes, "load_glb", lambda path: reads.append(path) or real(path))
    assert c.wanted("model:bad") is True
    c.load_quietly("model:bad")
    assert len(reads) == 1 and c.peek("model:bad") is None
    for _ in range(5):                                          # the render thread asks every frame
        if c.wanted("model:bad"):
            c.load_quietly("model:bad")
    assert len(reads) == 1
    with pytest.raises(meshes.ModelError):
        c.get("model:bad")                                      # the HTTP route still gets the reason
    assert len(reads) == 1
    (tmp_path / "bad.glb").write_bytes(cube_glb())              # the file was replaced: read again
    os.utime(tmp_path / "bad.glb", ns=(5, 5))
    assert c.wanted("model:bad") is True
    c.load_quietly("model:bad")
    assert len(reads) == 2 and c.peek("model:bad")["landmarks"] == 8
    assert isinstance(c.peek("model:bad")["stamp"], int)
