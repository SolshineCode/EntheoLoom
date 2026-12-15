"""Give the Gwaneum scan a gilt-wood colour. The scan has no colour picture, only a normal map and an occlusion map
for each of its two parts (body and crown), so the colour made here is invented from those two maps: it is not a
photograph of the real surface. Needs numpy and Pillow, and a .glb without Draco compression.

usage: python tools/gild_gwaneum.py IN.glb OUT.glb"""
import io
import json
import struct
import sys

import numpy as np
from PIL import Image, ImageFilter

SIZE = 2048
BODY = 1365                                    # the body and face get two thirds of the picture, the crown the rest
STOPS = (0.0, 0.4, 0.9, 1.0)
TONES = ((0.10, 0.03, 0.02), (0.45, 0.13, 0.05), (0.93, 0.62, 0.17), (1.0, 0.86, 0.50))   # deep, lacquer, gold, pale


def gilt(normal, occlusion, size):
    nm = np.asarray(normal.resize(size, Image.LANCZOS), np.float32) / 255.0
    grey = occlusion.convert("L")
    ao = np.asarray(grey.resize(size, Image.LANCZOS), np.float32) / 255.0
    wide = np.asarray(grey.filter(ImageFilter.GaussianBlur(5)).resize(size, Image.LANCZOS), np.float32) / 255.0
    slope = np.clip(np.hypot(nm[..., 0] - 0.5, nm[..., 1] - 0.5) * 2.0, 0.0, 1.0)    # carving and tool marks
    crease = np.clip(ao - wide, -0.5, 0.5)
    t = np.clip(ao ** 1.6 * (1.0 - 0.9 * slope) + 0.8 * crease, 0.0, 1.0) * 0.93
    t = t * t * (3.0 - 2.0 * t)
    out = np.stack([np.interp(t, STOPS, [tone[k] for tone in TONES]) for k in range(3)], -1)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def gild(data):
    """The .glb bytes with one colour picture for both parts."""
    n = struct.unpack("<I", data[12:16])[0]
    js = json.loads(data[20:20 + n])
    blob = bytearray(data[20 + n + 8:])

    def image(i):
        view = js["bufferViews"][js["images"][i]["bufferView"]]
        start = view.get("byteOffset", 0)
        return Image.open(io.BytesIO(bytes(blob[start:start + view["byteLength"]]))).convert("RGB")

    prims = [p for mesh in js["meshes"] for p in mesh["primitives"]]
    if len(prims) != 2 or len(js.get("images", ())) < 4:
        raise ValueError("this is not the two-part Gwaneum scan (body and crown, a normal and an occlusion map each)")
    atlas = np.zeros((SIZE, SIZE, 3), np.uint8)
    atlas[:BODY] = gilt(image(0), image(1), (SIZE, BODY))
    atlas[BODY:] = gilt(image(2), image(3), (SIZE, SIZE - BODY))
    for prim, (top, height) in zip(prims, ((0.0, BODY / SIZE), (BODY / SIZE, 1.0 - BODY / SIZE))):
        acc = js["accessors"][prim["attributes"]["TEXCOORD_0"]]
        view = js["bufferViews"][acc["bufferView"]]
        if acc["componentType"] != 5126 or view.get("byteStride"):
            raise ValueError("texture coordinates must be plain floats (export the file from Blender first)")
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        uv = np.frombuffer(bytes(blob[start:start + acc["count"] * 8]), "<f4").reshape(-1, 2).copy()
        uv = np.clip(uv, 0.0, 1.0)
        uv[:, 1] = top + uv[:, 1] * height
        blob[start:start + acc["count"] * 8] = uv.astype("<f4").tobytes()
        acc.pop("min", None)
        acc.pop("max", None)
    jpg = io.BytesIO()
    Image.fromarray(atlas).save(jpg, "JPEG", quality=93)
    jpg = jpg.getvalue()
    blob += b"\0" * (-len(blob) % 4)
    js["bufferViews"].append(dict(buffer=0, byteOffset=len(blob), byteLength=len(jpg)))
    blob += jpg
    blob += b"\0" * (-len(blob) % 4)
    js["images"].append(dict(bufferView=len(js["bufferViews"]) - 1, mimeType="image/jpeg", name="gilt"))
    js.setdefault("textures", []).append(dict(source=len(js["images"]) - 1,
                                              **({"sampler": 0} if js.get("samplers") else {})))
    for material in js["materials"]:
        pbr = material.setdefault("pbrMetallicRoughness", {})
        pbr["baseColorTexture"] = dict(index=len(js["textures"]) - 1)
        pbr["baseColorFactor"] = [1, 1, 1, 1]
        # these two used the old texture coordinates, which now address the gold picture instead
        material.pop("normalTexture", None)
        material.pop("occlusionTexture", None)
    js["buffers"][0]["byteLength"] = len(blob)
    text = json.dumps(js, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    return (b"glTF" + struct.pack("<II", 2, 28 + len(text) + len(blob)) + struct.pack("<I4s", len(text), b"JSON") + text
            + struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob))


if __name__ == "__main__":
    src, dst = sys.argv[1:3]
    with open(src, "rb") as f:
        out = gild(f.read())
    with open(dst, "wb") as f:
        f.write(out)
    print("wrote", dst, len(out), "bytes")
