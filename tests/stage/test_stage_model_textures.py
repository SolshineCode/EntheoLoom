"""A model's own photo texture (glTF baseColorTexture, e.g. museum scans): read by stage/meshes.py, drawn by the model
pass when `own_colors` is on, under a skin, released with the model. GL tests need an OpenGL 3.3 context."""
import io
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image  # noqa: E402

from stage import meshes  # noqa: E402
from test_stage_meshes import glb  # noqa: E402

# A square in the XY plane facing +z (x right, y up). glTF's (0, 0) is the picture's top-left, so v = 1 - y.
QUAD_V = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], np.float32)
QUAD_T = np.array([[0, 1, 2], [0, 2, 3]], np.uint16)
QUAD_UV = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], np.float32)
RED, GREEN, BLUE, WHITE = (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255)


def picture(w=2, h=2, cells=(RED, GREEN, BLUE, WHITE)):
    """A picture of four flat quarters: top-left, top-right, bottom-left, bottom-right."""
    a = np.zeros((h, w, 3), np.uint8)
    a[: h // 2, : w // 2], a[: h // 2, w // 2:], a[h // 2:, : w // 2], a[h // 2:, w // 2:] = cells
    return a


def png(a, fmt="PNG"):
    b = io.BytesIO()
    Image.fromarray(a).save(b, fmt)
    return b.getvalue()


def textured(image=None, factor=None, image_json=None, tex_extra=None, info_extra=None, uvs=QUAD_UV, mat_extra=None,
             prims=None, mime=None, node=None):
    """The quad as a .glb whose material has a baseColorTexture: `image` is the embedded file's bytes."""
    g = glb(prims or [(QUAD_V, QUAD_T, 4)], uvs=[uvs] * len(prims or [0]) if uvs is not None else None)
    js, bin_ = meshes._chunks(memoryview(g))
    blob = bytearray(bin_)
    if image is not None:
        while len(blob) % 4:
            blob.append(0)
        js["bufferViews"].append(dict(buffer=0, byteOffset=len(blob), byteLength=len(image)))
        blob.extend(image)
        img = dict(bufferView=len(js["bufferViews"]) - 1, mimeType=mime or "image/png" if image[:4] == b"\x89PNG" else "image/jpeg")
    else:
        img = image_json
    js["buffers"][0]["byteLength"] = len(blob)
    js["images"] = [img]
    js["textures"] = [dict(source=0, **(tex_extra or {}))]
    pbr = dict(baseColorTexture=dict(index=0, **(info_extra or {})))
    if factor is not None:
        pbr["baseColorFactor"] = list(factor)
    js["materials"] = [dict(pbrMetallicRoughness=pbr, **(mat_extra or {}))]
    for p in js["meshes"][0]["primitives"]:
        p["material"] = 0
    if node:
        js["nodes"][0].update(node)
    jb = json.dumps(js).encode()
    jb += b" " * (-len(jb) % 4)
    blob += b"\0" * (-len(blob) % 4)
    body = struct.pack("<II", len(jb), 0x4E4F534A) + jb + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob)
    return struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body


# ---------------------------------------------------------------- reading

def test_the_embedded_picture_and_the_uvs_are_read():
    m = meshes.load_glb(textured(png(picture())))
    assert m.texture is not None and m.texture.shape == (2, 2, 3) and m.texture.dtype == np.uint8
    assert m.texture[0, 0].tolist() == list(RED) and m.texture[1, 1].tolist() == list(WHITE)
    assert m.uvs is not None and len(m.uvs) == 6
    assert m.uvs.min() == 0.0 and m.uvs.max() == 1.0
    assert m.tex_on is None or bool(np.all(m.tex_on == 1.0))           # every corner shows the picture


def test_a_jpeg_is_read_too():
    m = meshes.load_glb(textured(png(picture(8, 8), "JPEG")))
    assert m.texture is not None and m.texture.shape == (8, 8, 3)
    assert m.texture[0, 0, 0] > 200 and m.texture[0, 0, 2] < 60


def test_a_plain_model_has_no_texture():
    m = meshes.load_glb(glb([(QUAD_V, QUAD_T, 4)], uvs=[QUAD_UV]))
    assert m.texture is None


def test_a_large_picture_is_scaled_down_so_its_longest_side_is_2048():
    m = meshes.load_glb(textured(png(picture(3000, 1500))))
    assert m.texture.shape == (1024, 2048, 3)                          # the aspect ratio is kept
    assert m.texture[0, 0].tolist() == list(RED) and m.texture[-1, -1].tolist() == list(WHITE)


def test_a_small_picture_is_not_scaled():
    assert meshes.load_glb(textured(png(picture(2048, 4)))).texture.shape == (4, 2048, 3)


def test_base_colour_factor_multiplies_the_picture():
    m = meshes.load_glb(textured(png(picture()), factor=(0.5, 1.0, 1.0, 1.0)))
    assert m.texture[0, 0].tolist() == [128, 0, 0] and m.texture[0, 1].tolist() == [0, 255, 0]
    assert m.texture[1, 1].tolist() == [128, 255, 255]


@pytest.mark.parametrize("what", ["external", "missing", "garbage", "webp", "basisu", "texcoord1", "transform", "no_uv"])
def test_what_cannot_be_used_falls_back_to_the_flat_colour(what):
    kw = dict(factor=(0.2, 0.4, 0.6, 1.0))
    if what == "external":
        g = textured(None, image_json=dict(uri="skin.png"), **kw)
    elif what == "missing":
        g = textured(None, image_json=dict(bufferView=99, mimeType="image/png"), **kw)
    elif what == "garbage":
        g = textured(b"\x89PNG not really a picture", **kw)
    elif what == "webp":
        g = textured(png(picture(), "PNG"), mime="image/webp", **kw)
    elif what == "basisu":
        g = textured(None, image_json=dict(uri="x.ktx2"), tex_extra=dict(extensions=dict(KHR_texture_basisu=dict(source=0))),
                     **kw)
    elif what == "texcoord1":
        g = textured(png(picture()), info_extra=dict(texCoord=1), **kw)
    elif what == "transform":
        g = textured(png(picture()), info_extra=dict(extensions=dict(KHR_texture_transform=dict(scale=[2, 2]))), **kw)
    else:
        g = textured(png(picture()), uvs=None, **kw)
    m = meshes.load_glb(g)                                              # never an error
    assert m.texture is None
    assert np.allclose(m.colors, [0.2, 0.4, 0.6])
    assert m.triangles == 2


def test_a_bomb_of_a_picture_is_refused_softly(monkeypatch):
    monkeypatch.setattr(meshes, "MAX_TEXTURE_PIXELS", 100)
    assert meshes.load_glb(textured(png(picture(20, 20)))).texture is None


def test_the_first_texture_wins_and_other_parts_keep_their_flat_colour():
    # two parts, two different pictures: the first one's picture is shown, the second part is drawn flat
    g = textured(png(picture()), prims=[(QUAD_V, QUAD_T, 4), (QUAD_V + 5, QUAD_T, 4)])
    js, bin_ = meshes._chunks(memoryview(g))
    js["images"].append(dict(js["images"][0]))
    js["images"][1]["bufferView"] = js["images"][0]["bufferView"]
    js["textures"].append(dict(source=1))
    js["materials"].append(dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=1), baseColorFactor=[0, 1, 0, 1])))
    js["meshes"][0]["primitives"][1]["material"] = 1
    js["meshes"][0]["primitives"][1]["attributes"]["TEXCOORD_0"] = js["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"]
    jb = json.dumps(js).encode()
    jb += b" " * (-len(jb) % 4)
    body = struct.pack("<II", len(jb), 0x4E4F534A) + jb + struct.pack("<II", len(bin_), 0x004E4942) + bytes(bin_)
    m = meshes.load_glb(struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body)
    assert m.texture is not None and m.texture[0, 0].tolist() == list(RED)
    assert m.tex_on is not None and m.tex_on[:6].min() == 1.0 and m.tex_on[6:].max() == 0.0
    assert np.allclose(m.colors[6:], [0, 1, 0])


def test_the_picture_that_covers_most_of_the_model_wins_whatever_order_the_parts_come_in():
    # a museum scan (the Smithsonian's Bell X-1) lists a small part with its own picture before the airframe: the
    # airframe's picture, not the small part's, must be the one shown
    big_t = np.vstack([QUAD_T] * 4)                                   # 8 triangles
    g = textured(png(picture()), prims=[(QUAD_V, QUAD_T, 4), (QUAD_V + 5, big_t, 4)])
    js, bin_ = meshes._chunks(memoryview(g))
    blob = bytearray(bin_)
    blue = png(picture(cells=(BLUE, BLUE, BLUE, BLUE)))
    js["bufferViews"].append(dict(buffer=0, byteOffset=len(blob), byteLength=len(blue)))
    blob.extend(blue)
    blob += b"\0" * (-len(blob) % 4)
    js["buffers"][0]["byteLength"] = len(blob)
    js["images"].append(dict(bufferView=len(js["bufferViews"]) - 1, mimeType="image/png"))
    js["textures"].append(dict(source=1))
    js["materials"].append(dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=1))))
    js["meshes"][0]["primitives"][1]["material"] = 1
    js["meshes"][0]["primitives"][1]["attributes"]["TEXCOORD_0"] = js["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"]
    jb = json.dumps(js).encode()
    jb += b" " * (-len(jb) % 4)
    body = struct.pack("<II", len(jb), 0x4E4F534A) + jb + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob)
    m = meshes.load_glb(struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body)
    assert m.texture is not None and m.texture[0, 0].tolist() == list(BLUE)
    assert m.tex_on is not None and m.tex_on.sum() == 24 and m.tex_on[:6].max() == 0.0   # the big part's 24 corners


def test_a_mirrored_or_inside_out_model_keeps_its_uvs_with_their_corners():
    a = meshes.load_glb(textured(png(picture())))
    b = meshes.load_glb(textured(png(picture()), node=dict(scale=[-1, 1, 1])))
    for m in (a, b):                                                    # the corner at the picture's top-left is at the top
        top = m.positions[:, 1] > 0
        assert np.all(m.uvs[top][:, 1] == 0.0) and np.all(m.uvs[~top][:, 1] == 1.0)


# ---------------------------------------------------------------- drawing (needs OpenGL 3.3)

pytest.importorskip("moderngl")
from test_stage_models_looks_gl import ctx, env, look, settle, shot  # noqa: E402,F401
from test_stage_models_gl import lit  # noqa: E402

FACE = dict(own_colors=1, speed=0.0, tilt=0.0)


def quarters(img):
    """The picture's colour at the middle of each quarter of the lit box: top-left, top-right, bottom-left, bottom-right."""
    ys, xs = np.nonzero(lit(img))
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    out = []
    for fy in (0.25, 0.75):
        for fx_ in (0.25, 0.75):
            y, x = int(y0 + (y1 - y0) * fy), int(x0 + (x1 - x0) * fx_)
            out.append(img[y, x, :3])
    return out


def dominant(c):
    c = np.asarray(c)
    if c.max() < 0.05:
        return "black"
    if c.min() > 0.6 * c.max():
        return "white"
    return "rgb"[int(np.argmax(c))]


@pytest.fixture()
def quad(env):
    (env["dir"] / "quad.glb").write_bytes(textured(png(picture())))
    return env


def test_own_colours_show_the_models_picture_the_right_way_up(quad):
    img = settle(quad, look(quad, "model:quad", **FACE))
    assert [dominant(c) for c in quarters(img)] == ["r", "g", "b", "white"]


def test_the_picture_is_lit_like_the_flat_colour(quad):
    img = settle(quad, look(quad, "model:quad", **FACE))
    r = quarters(img)[0]
    assert 0.15 < r[0] < 1.0 and r[1] < 0.05 and r[2] < 0.05               # lit, not drawn at full strength


def test_without_own_colours_the_picture_is_not_shown(quad):
    img = settle(quad, look(quad, "model:quad", **dict(FACE, own_colors=0)))
    q = quarters(img)
    assert all(np.allclose(q[0], c, atol=0.03) for c in q[1:])


def test_a_skin_replaces_the_picture(quad):
    settle(quad, look(quad, "model:quad", **FACE))
    img = shot(quad, look(quad, "model:quad", wrap=dict(clip_id="green", frame=0.0), **FACE))
    assert [dominant(c) for c in quarters(img)] == ["g"] * 4


def test_a_part_without_the_picture_keeps_its_flat_colour(env):
    g = textured(png(picture()), prims=[(QUAD_V, QUAD_T, 4), (QUAD_V * 0.5 + np.array([0, 0, 0.5], np.float32), QUAD_T, 4)])
    js, bin_ = meshes._chunks(memoryview(g))
    js["materials"].append(dict(pbrMetallicRoughness=dict(baseColorFactor=[0, 1, 1, 1])))
    js["meshes"][0]["primitives"][1]["material"] = 1                    # no picture: a flat cyan one in front
    jb = json.dumps(js).encode()
    jb += b" " * (-len(jb) % 4)
    body = struct.pack("<II", len(jb), 0x4E4F534A) + jb + struct.pack("<II", len(bin_), 0x004E4942) + bytes(bin_)
    (env["dir"] / "two.glb").write_bytes(struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body)
    img = settle(env, look(env, "model:two", **FACE))
    cy, cx = np.array(img.shape[:2]) // 2
    assert dominant(img[cy, cx, :3]) == "white" or img[cy, cx, 1] > 0.15 and img[cy, cx, 2] > 0.15 and img[cy, cx, 0] < 0.05
    assert img[cy, cx, 0] < 0.05                                       # the middle is the cyan part, not the red-ish corner


def test_the_edges_look_and_the_glow_still_work_on_a_textured_model(quad):
    img = settle(quad, look(quad, "model:quad", **dict(FACE, glow=0.5, copies=2, spread=0.3, scan=0.0)))
    assert lit(img).any() and set(dominant(c) for c in quarters(img)) - {"black"}


# ---------------------------------------------------------------- memory

def _models(ctx, tmp_path, clock):
    import collections
    from stage.render import models as rm
    return rm.Models(ctx, collections.Counter(), tmp_path, clock=clock)


def _load(m, cid, t):
    t0 = time.monotonic()
    while time.monotonic() - t0 < 3:
        t[0] += 0.01
        if m._entry(cid) is not None:
            return m._gpu[cid]
        time.sleep(0.01)
    raise AssertionError(m.issues)


def test_the_picture_is_counted_and_released_with_the_model(ctx, tmp_path, monkeypatch):
    from stage.render import models as rm
    (tmp_path / "quad.glb").write_bytes(textured(png(picture(64, 32))))
    (tmp_path / "plain.glb").write_bytes(textured(None, image_json=dict(uri="x.png")))
    t = [0.0]
    m = _models(ctx, tmp_path, lambda: t[0])
    try:
        assert m.stats()["texture_bytes"] == 0
        e = _load(m, "model:quad", t)
        tex = e["tex"]
        want = 64 * 32 * 3
        assert want <= m.stats()["texture_bytes"] <= want * 4 // 3 + 64 and m.stats()["textures"] == 1
        monkeypatch.setattr(rm, "KEEP", 1)
        t[0] += 10
        _load(m, "model:plain", t)
        t[0] += 10
        m._entry("model:plain")                                          # the older model is let go beyond KEEP
        assert "model:quad" not in m._gpu
        assert m.stats()["texture_bytes"] == 0 and m.stats()["textures"] == 0
        assert type(tex.mglo).__name__ == "InvalidObject"
    finally:
        m.release()


def test_a_reloaded_model_gives_back_its_old_picture(ctx, tmp_path):
    (tmp_path / "quad.glb").write_bytes(textured(png(picture(64, 32))))
    t = [0.0]
    m = _models(ctx, tmp_path, lambda: t[0])
    try:
        e = _load(m, "model:quad", t)
        old = e["tex"]
        m._upload(e, meshes.load_glb(tmp_path / "quad.glb"))
        assert type(old.mglo).__name__ == "InvalidObject" and m.stats()["textures"] == 1
        m._upload(e, meshes.load_glb(textured(None, image_json=dict(uri="x.png"))))     # now without one
        assert m.stats()["textures"] == 0 and m.stats()["texture_bytes"] == 0
    finally:
        m.release()


def test_a_picture_that_could_not_be_used_is_listed_with_the_issues(ctx, tmp_path):
    (tmp_path / "ext.glb").write_bytes(textured(None, image_json=dict(uri="skin.png")))
    t = [0.0]
    m = _models(ctx, tmp_path, lambda: t[0])
    try:
        _load(m, "model:ext", t)
        why = [i["reason"] for i in m.stats()["issues"] if i["clip_id"] == "model:ext"]
        assert any("separate file" in r for r in why), why
    finally:
        m.release()


# ---------------------------------------------------------------- hostile files

@pytest.mark.parametrize("fmt", ["BMP", "GIF", "TIFF", "WEBP"])
def test_only_real_png_and_jpeg_are_decoded_whatever_the_file_calls_them(fmt):
    js, blob = meshes._chunks(memoryview(textured(png(picture(), fmt))))
    js["images"][0]["mimeType"] = "image/png"                     # the label lies
    pic, why = meshes._decode_image(js, blob, 0)
    assert pic is None and "cannot be read" in why


def test_the_picture_size_cap_is_8192_squared():
    assert meshes.MAX_TEXTURE_PIXELS == 8192 * 8192


def test_after_two_pictures_that_fail_to_decode_no_more_are_tried(monkeypatch):
    tried = []
    monkeypatch.setattr(meshes, "_decode_image", lambda js, b, i: (tried.append(i), (None, "texture ignored: broken"))[1])
    key, img, notes, on = meshes._choose_picture({}, b"", [(i, (1.0, 1.0, 1.0), None, 10 - i) for i in range(6)])
    assert img is None and tried == [0, 1] and len(on) == sum(10 - i for i in range(6))


def test_a_nonsense_texcoord_costs_the_texture_not_the_model():
    js = dict(materials=[dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0, texCoord=float("inf"))))], textures=[dict(source=0)])
    ref, factor, why = meshes._texture_ref(js, dict(material=0), True)
    assert ref is None and "broken" in why
