import importlib.util
import io
import json
import struct
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")

spec = importlib.util.spec_from_file_location("gild", Path(__file__).resolve().parents[1] / "tools" / "gild_gwaneum.py")
gild = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gild)


def two_part_glb(parts=2):
    blob, views, images, accessors, prims = bytearray(), [], [], [], []

    def add(data):
        blob.extend(b"\0" * (-len(blob) % 4))
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=len(data)))
        blob.extend(data)
        return len(views) - 1

    for _ in range(4):
        png = io.BytesIO()
        Image.new("RGB", (8, 8), (128, 128, 255)).save(png, "PNG")
        images.append(dict(bufferView=add(png.getvalue()), mimeType="image/png"))
    for _ in range(parts):
        uv = np.array([[0, 0], [1, 0], [1, 1]], "<f4").tobytes()
        accessors.append(dict(bufferView=add(uv), componentType=5126, count=3, type="VEC2"))
        prims.append(dict(attributes=dict(TEXCOORD_0=len(accessors) - 1)))
    js = dict(asset=dict(version="2.0"), buffers=[dict(byteLength=len(blob))], bufferViews=views, images=images,
              accessors=accessors, meshes=[dict(primitives=prims)], materials=[dict(normalTexture=dict(index=0), occlusionTexture=dict(index=1))])
    text = json.dumps(js).encode()
    text += b" " * (-len(text) % 4)
    return (b"glTF" + struct.pack("<II", 2, 28 + len(text) + len(blob)) + struct.pack("<I4s", len(text), b"JSON") + text
            + struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob))


def parts_of(data):
    n = struct.unpack("<I", data[12:16])[0]
    return json.loads(data[20:20 + n]), data[28 + n:]


def test_both_parts_share_one_gold_picture_and_keep_to_their_own_half():
    out = gild.gild(two_part_glb())
    js, blob = parts_of(out)
    assert struct.unpack("<I", out[8:12])[0] == len(out)
    assert js["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"] == 0
    split = gild.BODY / gild.SIZE
    for i, (low, high) in enumerate(((0.0, split), (split, 1.0))):
        view = js["bufferViews"][js["accessors"][i]["bufferView"]]
        uv = np.frombuffer(blob[view["byteOffset"]:view["byteOffset"] + 24], "<f4").reshape(3, 2)
        assert uv[:, 1].min() == pytest.approx(low) and uv[:, 1].max() == pytest.approx(high)


def test_the_gold_picture_is_added_and_the_maps_that_would_be_misplaced_are_dropped():
    js, blob = parts_of(gild.gild(two_part_glb()))
    for material in js["materials"]:
        assert "normalTexture" not in material and "occlusionTexture" not in material
    view = js["bufferViews"][js["images"][-1]["bufferView"]]
    picture = Image.open(io.BytesIO(blob[view["byteOffset"]:view["byteOffset"] + view["byteLength"]]))
    assert js["images"][-1]["name"] == "gilt" and picture.size == (gild.SIZE, gild.SIZE)
    r, g, b = picture.convert("RGB").getpixel((gild.SIZE // 2, gild.SIZE // 4))
    assert r > g > b                                               # gold, not the maps' colours


def test_another_model_is_refused():
    with pytest.raises(ValueError, match="two-part"):
        gild.gild(two_part_glb(parts=1))
