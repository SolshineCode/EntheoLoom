"""3D model clips: `.glb` files in the library's `models` folder, played in a grid cell like a clip.

A slot holds one with the clip id `model:<name>`, where `<name>` is the file's name without `.glb` (lower case
letters, digits, `-` and `_`, at most 58 characters, so the id fits the model's 64 character clip id). The models are
made elsewhere (for example by an agent using a CAD tool such as Sculta) and only played here: Stage draws them live
with the controls in `stage.effects.MODEL` (compositor `_model_draw`).

`load_glb` reads binary glTF 2.0 with plain numpy: triangle primitives of every mesh in the default scene, through the
node tree's transforms, with each material's base colour. It returns flat-shaded triangles (three vertices each, the
face normal on each, or the file's own normals where it has them, for smooth curved surfaces) centred on their bounding box and scaled to fit a sphere of radius 1. Lines, points, every texture but the base colour,
skins, morph targets and animations are ignored (a material's base colour picture, when it is embedded in the file as a
PNG or JPEG, is read: see `Mesh.texture`); compressed meshes (Draco, meshopt) and external buffers are refused
with the reason. Every read is bounds-checked: a broken file is a `ModelError`, never a crash.
"""
import json
import math
import threading
import zlib
import time
import re
import struct
from collections import namedtuple
from pathlib import Path

import numpy as np

PREFIX = "model:"
EXT = ".glb"
MAX_NAME = 58
MAX_TRIANGLES = 2_000_000
MAX_BYTES = 256 * 1024 * 1024
_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,%d}" % (MAX_NAME - 1))

_MAGIC, _JSON, _BIN = 0x46546C67, 0x4E4F534A, 0x004E4942
_COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
_REFUSED = {"KHR_draco_mesh_compression": "Draco-compressed meshes",
            "EXT_meshopt_compression": "meshopt-compressed meshes",
            "KHR_meshopt_compression": "meshopt-compressed meshes"}

# `uvs`: the file's own texture coordinates (TEXCOORD_0) per triangle corner, (0, 0) the picture's top-left; None
# when no part of the model has any (a part without them gets zeros).
# `glows`: per triangle corner the material's emissiveFactor (rgb 0..1), None when no part of the model glows.
# `texture`: the first material's baseColorTexture (an embedded PNG or JPEG, a uint8 array h x w x 3, longest side at
# most MAX_TEXTURE, the material's baseColorFactor already multiplied in), sampled with `uvs` (glTF and GL agree: (0, 0)
# is the picture's top-left, the first row is the top, no flip). None when no part has a usable one. `tex_on`: per
# triangle corner 1.0 where the texture is shown and 0.0 where the part has another picture (or none), which keep their
# flat colour; None means every corner. `notes`: why part of a texture could not be used (listed with the issues).
# `parts`: per triangle, which part (primitive) of the file it came from, counted in the order they were read.
Mesh = namedtuple("Mesh", "positions normals colors triangles uvs glows texture tex_on notes parts",
                  defaults=(None, None, None, None, (), None))
MAX_TEXTURE = 2048                  # longest side of a model's picture, in texels (bigger ones are scaled down)
MAX_TEXTURE_PIXELS = 8192 * 8192          # decoding costs about 12 bytes a pixel at the peak
CORRIDOR_GRID = 64                  # cells across each side of the section when looking for the open corridor


class ModelError(ValueError):
    pass


# ---------------------------------------------------------------- names

def model_name(clip_id):
    """"model:cube" -> "cube"; None for anything that is not a well-formed model id."""
    if isinstance(clip_id, str) and clip_id.startswith(PREFIX) and _NAME.fullmatch(clip_id[len(PREFIX):]):
        return clip_id[len(PREFIX):]
    return None


def model_id(name):
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError(f"a model name is lower case letters, digits, - and _ (at most {MAX_NAME}): {name!r}")
    return PREFIX + name


def slug_of(filename):
    """A model name from any file name: "Sacred Lattice (v2).GLB" -> "sacred-lattice-v2"."""
    stem = Path(str(filename)).name
    if stem.lower().endswith(EXT):
        stem = stem[:-len(EXT)]
    s = re.sub(r"[^a-z0-9_]+", "-", stem.lower()).strip("-_")[:MAX_NAME].strip("-_")
    return s or "model"


def clip_dict(clip_id):
    """What the model's `slot_set` takes (`clip`). ValueError for a bad id."""
    name = model_name(clip_id)
    if name is None:
        raise ValueError(f"not a model id: {clip_id!r}")
    return dict(id=PREFIX + name, name=f"3D: {name}", beats=4, frames=1, fps=60)


def path_of(models_dir, clip_id):
    """The file a model id names inside `models_dir`, or None (bad id, no folder)."""
    name = model_name(clip_id)
    if name is None or models_dir is None:
        return None
    return Path(models_dir) / (name + EXT)


def list_models(models_dir):
    """`[{id, name, size}]` for the well-named `.glb` files in `models_dir`, by name. A missing folder lists nothing."""
    out = []
    try:
        files = sorted(Path(models_dir).iterdir())
    except OSError:
        return out
    for f in files:
        if f.suffix != EXT or not f.is_file() or not _NAME.fullmatch(f.stem):
            continue
        try:
            size = f.stat().st_size
        except OSError:
            continue
        out.append(dict(id=PREFIX + f.stem, name=f.stem, size=size))
    return out


# ---------------------------------------------------------------- reading

def _chunks(data):
    if len(data) < 12 or struct.unpack_from("<I", data, 0)[0] != _MAGIC:
        raise ModelError("not a .glb file (binary glTF)")
    version, total = struct.unpack_from("<II", data, 4)
    if version != 2:
        raise ModelError(f"glTF version {version} is not supported (only version 2)")
    if len(data) < 20:
        raise ModelError("not a .glb file (it is empty after the header)")
    total = min(total, len(data))
    off, js, bin_ = 12, None, None
    while off + 8 <= total:
        clen, ctype = struct.unpack_from("<II", data, off)
        body = data[off + 8: off + 8 + clen]
        if len(body) != clen:
            raise ModelError("the file is cut short")
        if ctype == _JSON and js is None:
            try:
                js = json.loads(bytes(body).decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as ex:
                raise ModelError(f"the file's description is not valid JSON: {ex}") from None
        elif ctype == _BIN and bin_ is None:
            bin_ = memoryview(body)
        off += 8 + clen + (-clen % 4)
    if not isinstance(js, dict):
        raise ModelError("not a .glb file (no description chunk)")
    return js, bin_


def _accessor(js, bin_, i, want_type):
    try:
        a = js["accessors"][i]
        if "sparse" in a:
            raise ModelError("sparse accessors are not supported")
        typ, comp, count = a["type"], a["componentType"], int(a["count"])
        if count < 0 or count > MAX_TRIANGLES * 3:       # checked before anything the size of `count` is made
            raise ModelError(f"the model has more than {MAX_TRIANGLES:,} triangles' worth of data in one part")
        if typ != want_type and not (want_type == "SCALAR" and typ == "SCALAR"):
            raise ModelError(f"expected {want_type} data, found {typ}")
        if "bufferView" not in a:
            return np.zeros((count, _NCOMP[typ]), _COMP[comp]) if typ != "SCALAR" else np.zeros(count, _COMP[comp])
        v = js["bufferViews"][a["bufferView"]]
        if v.get("buffer", 0) != 0 or bin_ is None:
            raise ModelError("the model's data is in a separate file; only self-contained .glb files are supported")
        dt = np.dtype(_COMP[comp]).newbyteorder("<")
        n = _NCOMP[typ]
        elem = dt.itemsize * n
        stride = int(v.get("byteStride") or elem)
        start = int(v.get("byteOffset", 0)) + int(a.get("byteOffset", 0))
        vend = int(v.get("byteOffset", 0)) + int(v["byteLength"])
        if count < 0 or stride < elem or start < 0 or vend > len(bin_):
            raise ModelError("the model's data runs past the end of the file")
        if count == 0:
            return np.zeros((0, n) if n > 1 else 0, dt)
        need = start + stride * (count - 1) + elem
        if need > vend:
            raise ModelError("the model's data runs past the end of the file")
        raw = np.frombuffer(bin_, np.uint8, need - start, start)
        if stride == elem:
            out = raw.view(dt).reshape(count, n) if n > 1 else raw.view(dt)
        else:
            rows = np.lib.stride_tricks.as_strided(raw, (count, elem), (stride, 1))
            out = np.ascontiguousarray(rows).view(dt).reshape(count, n)
            if n == 1:
                out = out[:, 0]
        if a.get("normalized") and dt.kind in "iu":
            out = out.astype(np.float32) / float(np.iinfo(dt).max)
        return out
    except ModelError:
        raise
    except (KeyError, IndexError, TypeError, ValueError) as ex:
        raise ModelError(f"the model's data is broken ({type(ex).__name__}: {ex})") from None


def _node_matrix(n):
    if "matrix" in n:
        m = np.asarray(n["matrix"], np.float64)
        if m.shape != (16,):
            raise ModelError("a node matrix is not 16 numbers")
        return m.reshape(4, 4).T                      # glTF matrices are column-major
    t = np.asarray(n.get("translation", (0, 0, 0)), np.float64)
    x, y, z, w = np.asarray(n.get("rotation", (0, 0, 0, 1)), np.float64)
    s = np.asarray(n.get("scale", (1, 1, 1)), np.float64)
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = r * s
    m[:3, 3] = t
    return m


def _material_colour(js, prim):
    try:
        f = js["materials"][prim["material"]]["pbrMetallicRoughness"]["baseColorFactor"]
        return np.clip(np.asarray(f[:3], np.float32), 0.0, 1.0)
    except (KeyError, IndexError, TypeError, ValueError):
        return np.ones(3, np.float32)


def _material_emissive(js, prim):
    """The primitive's material emissiveFactor as rgb in 0..1; zeros when it has none or it is malformed."""
    try:
        mat = js["materials"][prim["material"]]
        if mat.get("emissiveTexture") is not None:       # the factor tints a texture we do not sample: flat white otherwise
            return np.zeros(3, np.float32)
        f = np.asarray(mat["emissiveFactor"], np.float64)
        if f.shape != (3,) or not np.isfinite(f).all():
            return np.zeros(3, np.float32)
        return np.clip(f, 0.0, 1.0).astype(np.float32)
    except (KeyError, IndexError, TypeError, ValueError):
        return np.zeros(3, np.float32)


def _texture_ref(js, prim, has_uv):
    """(image index, baseColorFactor rgb, None) for a primitive whose material has a base colour picture we can try to
    read, else (None, None, why or None). Nothing here raises: a broken description is simply no texture."""
    try:
        mat = js["materials"][prim["material"]]
        pbr = mat["pbrMetallicRoughness"]
        info = pbr["baseColorTexture"]
    except (KeyError, IndexError, TypeError):
        return None, None, None
    try:
        if not has_uv:
            return None, None, "texture ignored: no TEXCOORD_0"
        if int(info.get("texCoord", 0)) != 0 or info.get("extensions"):
            return None, None, "texture ignored: it needs a second UV set or KHR_texture_transform"
        src = js["textures"][int(info["index"])]["source"]
        f = pbr.get("baseColorFactor")
        f = np.ones(3) if f is None else np.clip(np.asarray(f[:3], np.float64), 0.0, 1.0)
        if f.shape != (3,) or not np.isfinite(f).all():
            f = np.ones(3)
        return int(src), tuple(float(x) for x in f), None
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, OverflowError):
        return None, None, "texture ignored: its description is broken"


def _choose_picture(js, bin_, parts):
    """The one picture a model shows: of the parts' (image, factor) pairs, the one covering the most corners that
    decodes (the order parts are listed in says nothing about which is the main surface: a scan may list a small
    fitting first). Returns ((image, factor) or None, the decoded picture or None, notes, per-corner 1/0 array)."""
    notes, bad, cover = [], {}, {}
    for ref, factor, why, n in parts:
        if why and why not in notes:
            notes.append(why)
        if ref is not None:
            cover[(ref, factor)] = cover.get((ref, factor), 0) + n
    key, img = None, None
    for k in sorted(cover, key=lambda k: -cover[k]):                # stable: a tie keeps the first listed
        if k[0] in bad:
            continue
        if len(bad) >= 2:                                           # each try can cost seconds: a file full of broken
            break                                                   # pictures must not hold the loader for all of them
        pic, why = _decode_image(js, bin_, k[0])
        if pic is None:
            bad[k[0]] = why
            if why and why not in notes:
                notes.append(why)
            continue
        key, img = k, pic
        break
    on = []
    for ref, factor, why, n in parts:
        hit = key is not None and (ref, factor) == key
        on.append(np.full(n, 1.0 if hit else 0.0, np.float32))
        if key is not None and ref is not None and not hit and ref not in bad:
            why = ("a part's own base colour factor differs from the main picture's: it is drawn flat" if ref == key[0]
                   else "the model has several pictures: only the one covering most of it is shown, other parts are drawn flat")
            if why not in notes:
                notes.append(why)
    return key, img, notes, (np.concatenate(on) if on else np.zeros(0, np.float32))


def _decode_image(js, bin_, i):
    """The embedded image `i` as uint8 h x w x 3 (longest side at most MAX_TEXTURE), or (None, why)."""
    try:
        from PIL import Image
    except ImportError:                                                  # pragma: no cover
        return None, "texture ignored: Pillow is not installed"
    try:
        img = js["images"][i]
        if "bufferView" not in img:
            return None, "texture ignored: the picture is a separate file (only pictures inside the .glb are read)"
        if img.get("mimeType") not in ("image/png", "image/jpeg"):
            return None, f"texture ignored: {img.get('mimeType', 'unknown')} pictures are not supported (PNG and JPEG only)"
        v = js["bufferViews"][img["bufferView"]]
        if v.get("buffer", 0) != 0 or bin_ is None:
            return None, "texture ignored: the picture is not in the file's data"
        start = int(v.get("byteOffset", 0))
        end = start + int(v["byteLength"])
        if start < 0 or end > len(bin_) or end <= start:
            return None, "texture ignored: the picture runs past the end of the file"
        import io
        im = Image.open(io.BytesIO(bytes(bin_[start:end])), formats=("PNG", "JPEG"))    # by content, not by the label
        w, h = im.size
        if w < 1 or h < 1 or w * h > MAX_TEXTURE_PIXELS:
            return None, "texture ignored: the picture is too big to read"
        if im.format == "JPEG":
            im.draft("RGB", (MAX_TEXTURE, MAX_TEXTURE))                  # the decoder skips ahead: a 4096 px photo is fast
        im.load()
        if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))              # over white: base colour alpha is blending,
            bg.paste(im, mask=im.getchannel("A"))                        # not colour (one copy less than compositing)
            im = bg
        im = im.convert("RGB")
        if max(im.size) > MAX_TEXTURE:
            k = MAX_TEXTURE / float(max(im.size))
            im = im.resize((max(1, round(im.size[0] * k)), max(1, round(im.size[1] * k))), Image.LANCZOS)
        return np.asarray(im, np.uint8).copy(), None
    except Exception as ex:                                              # Pillow raises many kinds; none may escape
        return None, f"texture ignored: the picture cannot be read ({type(ex).__name__})"


class CorridorGaveUp(Exception):
    """The corridor search was cancelled (the model was evicted or reloaded) or ran past its time limit."""


CORRIDOR_CHUNK = 400_000                     # (triangle, cell) pairs per step: about 8 arrays of 8 bytes, 25 MB at most
CORRIDOR_SECONDS = 2.0


def coverage(positions, axis, grid=CORRIDOR_GRID, cancel=None, deadline=CORRIDOR_SECONDS):
    """(grid x grid bool) the cells of the section across `axis` that a ray along it can meet a triangle in.

    A ray along the axis meets a triangle exactly where it lies inside the triangle's projection onto the section, so a
    cell is blocked when a triangle's projection overlaps it (an exact test, edge normals of the projection against the
    square: a projection that is a line, a wall seen edge on, blocks the cells the line passes through). Each triangle is
    tested only over the cells of its own box, in chunks, so the cost is the triangles plus the cells they cover; a cell
    already blocked ends no work early but the search ends as soon as the whole section is covered. `cancel` (an Event)
    and `deadline` (seconds) are checked between chunks: CorridorGaveUp."""
    pos = np.asarray(positions, np.float64).reshape(-1, 3, 3)
    ci = [i for i in range(3) if i != axis]
    q = pos[:, :, ci]
    if len(q) == 0 or not np.isfinite(q).all():
        return np.zeros((grid, grid), bool)
    lo, hi = q.reshape(-1, 2).min(0), q.reshape(-1, 2).max(0)
    size = hi - lo
    if not (size > 1e-9).all():
        return np.ones((grid, grid), bool)
    q = (q - lo) / (size / grid)                              # cell units: cell (i, j) is [i, i+1) x [j, j+1)
    c0 = np.clip(np.floor(q.min(1)), 0, grid - 1).astype(np.int64)
    c1 = np.clip(np.floor(q.max(1)), 0, grid - 1).astype(np.int64)
    wh = c1 - c0 + 1                                          # cells across and up of each triangle's box
    key = np.ceil(np.log2(wh)).astype(np.int64)               # box padded to a power of two: at most 4 x waste
    order = np.lexsort((key[:, 1], key[:, 0], wh[:, 0] * wh[:, 1]))
    blocked = np.zeros((grid, grid), bool)
    t_end = None if deadline is None else time.monotonic() + float(deadline)
    k = 0
    n = len(order)
    while k < n:
        if (cancel is not None and cancel.is_set()) or (t_end is not None and time.monotonic() > t_end):
            raise CorridorGaveUp("the corridor search was stopped")
        kk = key[order[k]]
        cap = max(CORRIDOR_CHUNK // int((1 << kk[0]) * (1 << kk[1])), 1)
        idx = order[k:k + cap]
        same = (key[idx] == kk).all(1)                        # a chunk is one padded shape: stop at the first change
        if not same.all():
            idx = idx[: int(np.argmin(same))]
        k += len(idx)
        sat = np.zeros((grid + 1, grid + 1), np.int64)        # triangles whose whole box is already blocked add nothing
        sat[1:, 1:] = blocked.cumsum(0).cumsum(1)
        x0, y0, x1, y1 = c0[idx, 0], c0[idx, 1], c1[idx, 0] + 1, c1[idx, 1] + 1
        full = sat[x1, y1] - sat[x0, y1] - sat[x1, y0] + sat[x0, y0] == (x1 - x0) * (y1 - y0)
        if full.any():
            idx = idx[~full]
            if not len(idx):
                continue
        W, H = 1 << int(kk[0]), 1 << int(kk[1])
        t = q[idx]                                            # (m, 3, 2)
        ii = c0[idx, 0][:, None] + np.arange(W)[None, :]      # (m, W) cell columns
        jj = c0[idx, 1][:, None] + np.arange(H)[None, :]
        cx = (ii + 0.5)[:, :, None]                           # centres, (m, W, 1) and (m, 1, H)
        cy = (jj + 0.5)[:, None, :]
        ok = (ii <= c1[idx, 0][:, None])[:, :, None] & (jj <= c1[idx, 1][:, None])[:, None, :]
        ok &= (ii < grid)[:, :, None] & (jj < grid)[:, None, :]
        area = ((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1]))
        flat = np.abs(area) < 1e-12                           # edge on: only the line it makes
        sgn = np.where(area < 0, -1.0, 1.0)
        for e in range(3):
            p, r = t[:, e], t[:, (e + 1) % 3]
            dx, dy = (r[:, 0] - p[:, 0]) * sgn, (r[:, 1] - p[:, 1]) * sgn
            nx, ny = dy, -dx                                  # outward normal of a counter-clockwise triangle
            rad = 0.5 * (np.abs(nx) + np.abs(ny)) + 1e-9
            dist = nx[:, None, None] * (cx - p[:, 0][:, None, None]) + ny[:, None, None] * (cy - p[:, 1][:, None, None])
            ok &= dist <= rad[:, None, None]
        if flat.any():                                        # a flat triangle's inside is the line along its long edge
            ok[flat] = _flat_hits(t[flat], cx[flat], cy[flat], ii[flat], jj[flat], grid) & (ok[flat] | True)
        mi, mx, my = np.nonzero(ok)
        blocked[ii[mi, mx], jj[mi, my]] = True
        if blocked.all():
            break
    return blocked


def _flat_hits(t, cx, cy, ii, jj, grid):
    """(m, W, H) which cells the line through a flat triangle's three points touches: the cells within half a cell
    (in the normal's metric) of the long edge's line and inside the triangle's box."""
    d = np.stack([t[:, 1] - t[:, 0], t[:, 2] - t[:, 1], t[:, 0] - t[:, 2]], 1)
    start = np.stack([t[:, 0], t[:, 1], t[:, 2]], 1)
    k = np.argmax(np.linalg.norm(d, axis=2), axis=1)
    m = np.arange(len(t))
    dv, p = d[m, k], start[m, k]
    nx, ny = dv[:, 1], -dv[:, 0]
    rad = 0.5 * (np.abs(nx) + np.abs(ny)) + 1e-9
    dist = nx[:, None, None] * (cx - p[:, 0][:, None, None]) + ny[:, None, None] * (cy - p[:, 1][:, None, None])
    ok = np.abs(dist) <= rad[:, None, None]
    # along the line: the cell's centre must be within the segment's extent widened by the cell's radius
    lo, hi = t.min(1) - 0.5, t.max(1) + 0.5
    ok &= (cx >= lo[:, 0][:, None, None]) & (cx <= hi[:, 0][:, None, None])
    ok &= (cy >= lo[:, 1][:, None, None]) & (cy <= hi[:, 1][:, None, None])
    ok &= (ii < grid)[:, :, None] & (jj < grid)[:, None, :]
    return ok


def find_corridor(positions, axis, grid=CORRIDOR_GRID, cancel=None, deadline=CORRIDOR_SECONDS):
    """The open corridor of a segment flown along model axis `axis` (0 x, 1 y, 2 z): the largest axis-aligned rectangle
    across the section that a ray travelling along the axis passes through without meeting a triangle, among those
    holding the clear cell nearest the middle of the section. Returns ((a0, b0), (a1, b1)), the corners on the two other
    axes in order, in the same units as `positions`; None when nothing is clear (a solid block). `cancel` and `deadline`
    as in `coverage`: CorridorGaveUp."""
    pos = np.asarray(positions, np.float64).reshape(-1, 3, 3)
    ci = [i for i in range(3) if i != axis]
    p2 = pos[:, :, ci]
    lo, hi = p2.reshape(-1, 2).min(0), p2.reshape(-1, 2).max(0)
    size = hi - lo
    if len(pos) == 0 or not (size > 1e-9).all() or not np.isfinite(size).all():
        return None
    cell = size / grid
    blocked = coverage(pos, axis, grid, cancel, deadline)
    clear = ~blocked
    if not clear.any():
        return None
    gx, gy = np.nonzero(clear)
    mid = grid / 2.0
    d = ((gx + 0.5 - mid) * cell[0]) ** 2 + ((gy + 0.5 - mid) * cell[1]) ** 2
    k = int(np.argmin(d))
    cx, cy = int(gx[k]), int(gy[k])
    up, dn = np.zeros(grid, np.int64), np.zeros(grid, np.int64)
    for x in range(grid):
        if clear[x, cy]:
            y = cy + 1
            while y < grid and clear[x, y]:
                y += 1
            up[x] = y - cy - 1
            y = cy - 1
            while y >= 0 and clear[x, y]:
                y -= 1
            dn[x] = cy - y - 1
    best, rect = -1.0, None
    x0 = cx
    while x0 >= 0 and clear[x0, cy]:
        mu, md = up[x0], dn[x0]
        x1 = x0
        while x1 < grid and clear[x1, cy]:
            if x1 >= cx:
                mu, md = min(mu, up[x0:x1 + 1].min()), min(md, dn[x0:x1 + 1].min())
                area = (x1 - x0 + 1) * cell[0] * (mu + md + 1) * cell[1]
                if area > best:
                    best, rect = area, (x0, x1, cy - md, cy + mu)
            x1 += 1
        x0 -= 1
    x0, x1, y0, y1 = rect
    a = lo + np.array([x0, y0]) * cell
    b = lo + np.array([x1 + 1, y1 + 1]) * cell
    return (float(a[0]), float(a[1])), (float(b[0]), float(b[1]))


SPACE_GRID = (96, 96, 128)            # cells across, across and along the segment for `occupancy`
SPACE_SECONDS = 20.0
SPACE_SAMPLES = 2_000_000             # points of the surface marked per step


def occupancy(positions, axis, grid=SPACE_GRID, cancel=None, deadline=SPACE_SECONDS):
    """Where a segment flown along model axis `axis` (0 x, 1 y, 2 z) has surface: dict(occ, lo, cell, a0, length) with
    `occ` a (ga, gb, gl) bool array over the model's box (the two other axes in order, then along), `lo` and `cell` the
    corner and cell size on the two other axes, `a0` and `length` where the box starts along the axis and how long it
    is. A cell is taken when a triangle passes through it or through a cell next to it (every triangle is marked at
    points at most half a cell apart, then the result is grown by one cell): the growth closes what the sampling
    could miss and is the room a camera keeps from a wall. None for no triangles or a flat or broken box. `cancel` and
    `deadline` as in `coverage`: CorridorGaveUp."""
    pos = np.asarray(positions, np.float64).reshape(-1, 3, 3)
    ci = [i for i in range(3) if i != axis] + [axis]
    q = pos[:, :, ci]
    if len(q) == 0 or not np.isfinite(q).all():
        return None
    lo, hi = q.reshape(-1, 3).min(0), q.reshape(-1, 3).max(0)
    size = hi - lo
    if not (size > 1e-9).all():
        return None
    g = np.array([max(int(v), 2) for v in grid], np.int64)
    cell = size / g
    q = (q - lo) / cell                                       # cell units
    a, ab, ac = q[:, 0], q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    longest = np.sqrt(np.maximum(np.maximum((ab ** 2).sum(1), (ac ** 2).sum(1)), ((ac - ab) ** 2).sum(1)))
    steps = np.clip(np.ceil(longest / 0.5), 1, 4096).astype(np.int64)      # points half a cell apart along the longest side
    key = np.ceil(np.log2(steps)).astype(np.int64)
    occ = np.zeros(tuple(g), bool)
    t_end = None if deadline is None else time.monotonic() + float(deadline)
    for k in np.unique(key):
        n = 1 << int(k)
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = i + j <= n
        u, v = i[keep] / n, j[keep] / n                       # the same points for every triangle of this size
        idx = np.nonzero(key == k)[0]
        per = max(SPACE_SAMPLES // len(u), 1)
        for s in range(0, len(idx), per):
            if (cancel is not None and cancel.is_set()) or (t_end is not None and time.monotonic() > t_end):
                raise CorridorGaveUp("the search for open space was stopped")
            t = idx[s:s + per]
            p = a[t][:, None, :] + ab[t][:, None, :] * u[None, :, None] + ac[t][:, None, :] * v[None, :, None]
            c = np.clip(np.floor(p.reshape(-1, 3)).astype(np.int64), 0, g - 1)
            occ[c[:, 0], c[:, 1], c[:, 2]] = True
    grown = occ.copy()
    for ax in range(3):                                       # one cell every way; along the segment it wraps (the next repeat)
        src = grown.copy()
        if ax == 2:
            grown |= np.roll(src, 1, 2) | np.roll(src, -1, 2)
        else:
            sl = [slice(None)] * 3
            a_, b_ = list(sl), list(sl)
            a_[ax], b_[ax] = slice(1, None), slice(None, -1)
            grown[tuple(a_)] |= src[tuple(b_)]
            grown[tuple(b_)] |= src[tuple(a_)]
    return dict(occ=grown, lo=lo[:2].copy(), cell=cell[:2].copy(), a0=float(lo[2]), length=float(size[2]))


def reachable(space, start, want, at, ahead=0.0, period=None):
    """How far a camera may go from `start` towards `want` (points of the section, on the two axes other than the one
    flown, as in `occupancy`) before it meets surface: the share 0..1 of the way that is clear. `at` is where along
    the segment it is and `ahead` how much further it will soon be (both in the units of the axis, `at` measured from
    the start of the box; `ahead` may be negative, flying backwards): the way must be clear in every slice between, and
    one more each side. The segment repeats every `period` (its own length by default; longer with a gap between
    repeats, where there is nothing). Outside the box across is
    open too. A `start` that is itself taken gives 0 (it is in or against a surface, as when no corridor was found: the
    caller keeps to what it knows). Only the cells on the way are read, in the slices asked for."""
    if space is None:
        return 1.0
    occ, lo, cell = space["occ"], space["lo"], space["cell"]
    ga, gb, gl = occ.shape
    start, want = np.asarray(start, np.float64), np.asarray(want, np.float64)
    if not (np.isfinite(start).all() and np.isfinite(want).all() and math.isfinite(at) and math.isfinite(ahead)):
        return 0.0
    length = space["length"]
    period = max(float(period), length) if period else length
    step = length / gl
    a, b = sorted((float(at), float(at) + float(ahead)))
    a, b = a - step, min(b + step, a - step + period)             # one slice more each side; never more than a whole repeat
    y = (a + np.arange(int(math.ceil((b - a) / (0.5 * step))) + 1) * 0.5 * step) % period
    ks = np.unique(np.floor(y[y < length] / step).astype(np.int64).clip(0, gl - 1))
    if len(ks) == 0:
        return 1.0
    d = (want - start) / cell
    n = int(math.ceil(float(np.abs(d).max()) * 2.0)) + 1          # steps of at most half a cell
    t = np.linspace(0.0, 1.0, n + 1)
    c = np.floor((start[None, :] + (want - start)[None, :] * t[:, None] - lo) / cell).astype(np.int64)
    inside = (c[:, 0] >= 0) & (c[:, 0] < ga) & (c[:, 1] >= 0) & (c[:, 1] < gb)
    hit = np.zeros(len(t), bool)
    c = c[inside]
    hit[inside] = occ[c[:, 0][:, None], c[:, 1][:, None], ks[None, :]].any(1)     # the way's cells only, never the whole map
    if hit[0]:
        return 0.0
    if not hit.any():
        return 1.0
    return float(t[max(int(np.argmax(hit)) - 1, 0)])


def load_glb(src, max_triangles=None, decimate=False):
    """Read a .glb (a path or its bytes) into a `Mesh`. ModelError says what is wrong with a file it cannot use.
    When `max_triangles` is given (Lean Mode), a model over that budget is either decimated (`decimate=True`) or
    refused with a clear reason (`decimate=False`)."""
    load_cap = max_triangles
    if decimate and max_triangles is not None:
        from .lean import gate as _lean_gate
        load_cap = max(int(max_triangles), int(_lean_gate.MAX_DECIMATE_SOURCE_TRIANGLES))
    try:
        mesh = _load(src, max_triangles=load_cap)
    except ModelError:
        raise
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, RecursionError, OverflowError) as ex:
        raise ModelError(f"the model's description is broken ({type(ex).__name__})") from None
    if max_triangles is not None and mesh.triangles > int(max_triangles):
        from .lean.budgets import enforce_model_budget
        mesh, _ = enforce_model_budget(mesh, int(max_triangles), decimate=bool(decimate))
    if isinstance(src, (str, Path)) and Path(src).with_suffix(".json").exists():
        from .mapping import facing
        try:
            marked = bool(glb_landmarks(src))                  # points of a real object, measured in the file's own axes: it stays as it is
        except ModelError:
            marked = True
        if not marked:
            p, n = facing.upright(Path(src), mesh.positions, mesh.normals)
            mesh = mesh._replace(positions=p, normals=n)
    return mesh


def _load(src, max_triangles=None):
    if isinstance(src, (bytes, bytearray, memoryview)):
        data = memoryview(src)
    else:
        p = Path(src)
        try:
            if p.stat().st_size > MAX_BYTES:
                raise ModelError(f"the file is larger than {MAX_BYTES // (1024 * 1024)} MB")
            data = memoryview(p.read_bytes())
        except OSError as ex:
            raise ModelError(f"cannot read the file: {ex.strerror or ex}") from None
    js, bin_ = _chunks(data)
    exts = js.get("extensionsRequired") or ()
    if not isinstance(exts, (list, tuple)):
        raise ModelError("the model's description is broken (extensionsRequired)")
    for ext in exts:
        if ext in _REFUSED:
            raise ModelError(f"{_REFUSED[ext]} are not supported: export the model without compression")
    try:
        scenes, nodes, meshes_ = js.get("scenes") or [], js.get("nodes") or [], js.get("meshes") or []
        roots = scenes[js.get("scene", 0)]["nodes"] if scenes else [i for i in range(len(nodes))]
    except (IndexError, KeyError, TypeError):
        raise ModelError("the model's scene is broken") from None

    shaped = isinstance(js.get("extras"), dict) and "stage_shape" in js["extras"]
    tris, cols, vnorms, uvs, glows, total = [], [], [], [], [], 0
    tex_parts = []                                          # (image, factor, why not, corners) per part
    stack, seen = [(int(r), np.eye(4)) for r in roots], 0
    while stack:
        ni, parent = stack.pop()
        seen += 1
        if seen > 100_000:
            raise ModelError("the model's node tree is too deep or loops on itself")
        try:
            n = nodes[ni]
        except (IndexError, TypeError):
            raise ModelError("a node is missing") from None
        m = parent @ _node_matrix(n)
        for c in n.get("children") or ():
            stack.append((int(c), m))
        if "mesh" not in n:
            continue
        try:
            prims = meshes_[n["mesh"]]["primitives"]
        except (IndexError, KeyError, TypeError):
            raise ModelError("a mesh is missing") from None
        for prim in prims:
            if prim.get("mode", 4) != 4:                  # lines, points, strips and fans are not drawn
                continue
            pos = _accessor(js, bin_, prim["attributes"]["POSITION"], "VEC3").astype(np.float64)
            if "indices" in prim:
                idx = _accessor(js, bin_, prim["indices"], "SCALAR").astype(np.int64)
                if idx.size and (idx.min() < 0 or idx.max() >= len(pos)):
                    raise ModelError("a triangle index points past the end of its vertices")
            else:
                idx = np.arange(len(pos))
            idx = idx[: len(idx) - len(idx) % 3]
            total += len(idx) // 3
            if total > MAX_TRIANGLES:
                raise ModelError(f"the model has more than {MAX_TRIANGLES:,} triangles")
            if max_triangles is not None and total > int(max_triangles):
                from .lean.budgets import ModelBudgetError
                raise ModelBudgetError(
                    f"the model has more than {int(max_triangles):,} triangles (Lean budget; decimate the .glb or use a baked loop)"
                )
            p = pos @ m[:3, :3].T + m[:3, 3]
            nv = None
            if "NORMAL" in prim["attributes"]:            # the file's own normals: smooth where the model is curved
                nv = _accessor(js, bin_, prim["attributes"]["NORMAL"], "VEC3").astype(np.float64)
                if len(nv) != len(pos):
                    nv = None
                else:
                    try:
                        nv = nv @ np.linalg.inv(m[:3, :3])  # the inverse transpose, applied to row vectors
                    except np.linalg.LinAlgError:
                        nv = None
            uv = None
            if "TEXCOORD_0" in prim["attributes"]:        # for a skin mapped the model's own way
                uv = _accessor(js, bin_, prim["attributes"]["TEXCOORD_0"], "VEC2").astype(np.float64)
                if len(uv) != len(pos) or not np.isfinite(uv).all():
                    uv = None
            if np.linalg.det(m[:3, :3]) < 0:              # a mirroring transform flips the winding
                idx = idx.reshape(-1, 3)[:, ::-1].reshape(-1)
            tris.append(p[idx])
            vnorms.append(nv[idx] if nv is not None else np.full((len(idx), 3), np.nan))
            cols.append(np.broadcast_to(_material_colour(js, prim), (len(idx), 3)))
            glows.append(np.broadcast_to(_material_emissive(js, prim), (len(idx), 3)))
            uvs.append(uv[idx] if uv is not None else None)
            ref, factor, why = _texture_ref(js, prim, uv is not None)
            tex_parts.append((ref, factor, why, len(idx)))           # the picture is chosen once every part is read
    if not tris or total == 0:
        raise ModelError("the model has no triangles to draw")
    pos = np.concatenate(tris)
    if not np.isfinite(pos).all():
        raise ModelError("the model has vertices that are not numbers")
    lo, hi = pos.min(0), pos.max(0)
    pos = pos - (lo + hi) / 2.0
    r = float(np.linalg.norm(pos, axis=1).max())
    pos = pos / r if r > 1e-12 else pos
    cols = np.concatenate(cols)
    glow = np.concatenate(glows)
    own = np.concatenate(vnorms)
    uv = None
    if any(u is not None for u in uvs):
        uv = np.concatenate([u if u is not None else np.zeros((len(t_), 2)) for u, t_ in zip(uvs, tris)])
    tex_key, tex_img, tex_notes, texon = _choose_picture(js, bin_, tex_parts)
    texture = None
    if tex_img is not None and texon.any():
        pic = tex_img.astype(np.float32) * np.asarray(tex_key[1], np.float32)
        texture = np.clip(np.rint(pic), 0, 255).astype(np.uint8)
        if uv is None:                                                   # cannot happen (a textured part has uvs)
            texture = None
    if texture is None:
        texon = None
    elif texon.all():
        texon = None
    t = pos.reshape(-1, 3, 3)
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    if not shaped and np.einsum("ij,ij->i", fn, t[:, 0]).sum() < 0:      # a closed shape wound inside out: turn every face round (Stage's own shapes are wound right, and two walls are not closed)
        fn = -fn                                          # (the winding too: the renderer lights the side it faces)
        order = np.arange(len(pos)).reshape(-1, 3)[:, [0, 2, 1]].reshape(-1)
        pos, cols, own, glow = pos[order], cols[order], own[order], glow[order]
        uv = uv[order] if uv is not None else None
        texon = texon[order] if texon is not None else None
    ln = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.where(ln > 1e-20, fn / np.maximum(ln, 1e-30), np.array([0.0, 0.0, 1.0]))
    normals = np.repeat(fn, 3, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        lo_ = np.linalg.norm(own, axis=1, keepdims=True)
        own = own / lo_
    good = np.isfinite(own).all(1) & (lo_[:, 0] > 1e-12)
    normals[good] = own[good]
    return Mesh(pos.astype(np.float32), normals.astype(np.float32), cols.astype(np.float32), total,
                None if uv is None else uv.astype(np.float32), glow.astype(np.float32) if glow.any() else None,
                texture, texon, tuple(tex_notes), np.repeat(np.arange(len(tris), dtype=np.int32), [len(q) // 3 for q in tris]))


# ---------------------------------------------------------------------------------------------- points to pick from

POINTS_MAX = 4000            # points served for the Mapping view's point picker
LANDMARKS_MAX = 256
SHARP_DEG = 60.0             # three face normals further apart than this meet at a vertex: a corner, a landmark
EXTRA_LANDMARKS_MAX = 64     # landmarks a file may name itself ("extras": {"stage_landmarks": [[x, y, z], ...]})


def glb_extras(src):
    """The file's top-level "extras" (what stage.shapes writes about a shape), {} for none or an unreadable file: never raises."""
    try:
        data = memoryview(src) if isinstance(src, (bytes, bytearray, memoryview)) else memoryview(Path(src).read_bytes())
        out = _chunks(data)[0].get("extras")
        return out if isinstance(out, dict) else {}
    except Exception:
        return {}


def glb_landmarks(src):
    """The landmarks a .glb names itself: its top-level "extras": {"stage_landmarks": [[x, y, z], ...]}, in the
    model's NORMALISED space (bounding box centred, furthest vertex at radius 1), at most EXTRA_LANDMARKS_MAX. For
    places a person can find on the real object that are no corners of the mesh, like the marked centre of a box's
    face (tools/make_box_model.py writes them). [] for a file without them or one that cannot be read: never raises."""
    try:
        data = memoryview(src) if isinstance(src, (bytes, bytearray, memoryview)) else memoryview(Path(src).read_bytes())
        raw = (_chunks(data)[0].get("extras") or {}).get("stage_landmarks")
    except Exception:
        return []
    out = []
    for q in raw if isinstance(raw, list) else ():
        if (isinstance(q, list) and len(q) == 3
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) <= 2.0 for v in q)):
            out.append([float(v) for v in q])
            if len(out) >= EXTRA_LANDMARKS_MAX:
                break
    return out


def _is_corner(normals, cos_limit):
    """True when three of these unit normals are pairwise more than SHARP_DEG apart."""
    kept = []
    for n in normals:
        if all(float(n @ k) < cos_limit for k in kept):
            kept.append(n)
            if len(kept) >= 3:
                return True
    return False


def model_points(mesh, extra=()):
    """As `_model_points`, with the landmarks the file names itself (`glb_landmarks`) listed after the corners: each
    once, none that is a landmark already, with the normal of the face it lies nearest to."""
    out = _model_points(mesh)
    if not extra or not out["points"]:
        return out
    pos = np.asarray(mesh.positions, np.float64).reshape(-1, 3, 3)
    nrm = np.asarray(mesh.normals, np.float64).reshape(-1, 3, 3)
    mid = pos.mean(1)
    n = out["landmarks"]
    marks, normals = out["points"][:n], out["normals"][:n]
    for q in extra:
        q = np.round(np.asarray(q, np.float64), 5)
        if any(np.abs(q - np.asarray(m)).max() < 1.0e-4 for m in marks):
            continue
        face = nrm[int(np.argmin(((mid - q) ** 2).sum(1)))].mean(0)
        ln = float(np.linalg.norm(face))
        marks.append(q.tolist())
        normals.append(np.round(face / ln, 4).tolist() if ln > 1.0e-9 else [0.0, 0.0, 1.0])
    room = max(POINTS_MAX - len(marks), 0)
    return dict(points=marks + out["points"][n:][:room], normals=normals + out["normals"][n:][:room],
                landmarks=len(marks), total=out["total"])


def _model_points(mesh):
    """{points: [[x, y, z]], normals: [[x, y, z]], landmarks: n, total: vertices} of a loaded model, in its normalised
    space (what the vertex buffer holds): at most POINTS_MAX of its vertices, each once, with the mean of its faces'
    normals. The first `landmarks` are the points a person can find on the real object: the vertices where three or
    more faces meet at over SHARP_DEG to each other (a box's corners), then the vertices furthest out towards each of
    the box's eight corners; the rest are every k-th vertex. For calibrating a real object (stage.mapping.objects)."""
    pos = np.asarray(mesh.positions, np.float64).reshape(-1, 3)
    nrm = np.asarray(mesh.normals, np.float64).reshape(-1, 3)
    if not len(pos):
        return dict(points=[], normals=[], landmarks=0, total=0)
    key = np.round(pos, 5)
    uniq, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    n = len(uniq)
    pts = pos[first]
    total = np.zeros((n, 3))
    np.add.at(total, inv, nrm)
    count = np.bincount(inv, minlength=n).astype(np.float64)
    length = np.linalg.norm(total, axis=1)
    mean = np.where(length[:, None] > 1.0e-9, total / np.maximum(length, 1.0e-9)[:, None], [0.0, 0.0, 1.0])
    # corners: only where the faces' normals disagree at all (their sum is short); the exact test on those, sharpest first
    cos_limit = math.cos(math.radians(SHARP_DEG))
    spread = length / np.maximum(count, 1.0)
    cand = np.nonzero(spread < 0.95)[0]
    cand = cand[np.argsort(spread[cand], kind="stable")][:20000]
    order = np.argsort(inv, kind="stable")
    starts = np.concatenate([[0], np.cumsum(np.bincount(inv, minlength=n))])
    marks = []
    for v in cand:
        if len(marks) >= LANDMARKS_MAX:
            break
        if _is_corner(nrm[order[starts[v]:starts[v + 1]]], cos_limit):
            marks.append(int(v))
    seen = set(marks)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                v = int(np.argmax(pts @ np.array([sx, sy, sz])))
                if v not in seen and len(marks) < LANDMARKS_MAX + 8:
                    seen.add(v)
                    marks.append(v)
    rest = np.array([i for i in range(n) if i not in seen], np.int64) if n <= 4 * POINTS_MAX else np.setdiff1d(
        np.arange(n), np.array(marks, np.int64), assume_unique=True)
    room = max(POINTS_MAX - len(marks), 0)
    if len(rest) > room:
        rest = rest[:: int(math.ceil(len(rest) / max(room, 1)))][:room] if room else rest[:0]
    idx = np.concatenate([np.array(marks, np.int64), rest]).astype(np.int64)
    return dict(points=np.round(pts[idx], 5).tolist(), normals=np.round(mean[idx], 4).tolist(), landmarks=len(marks),
                total=int(n))


def points_stamp(pts):
    """A number for a model's shape as `model_points` gives it: it changes when the landmarks or the point count do
    (a saved calibration keeps it, to notice a file that was replaced by another shape)."""
    marks = (pts.get("points") or [])[:LANDMARKS_MAX]
    text = repr([[round(float(v), 4) for v in p[:3]] for p in marks]) + f"|{pts.get('total')}|{len(pts.get('points') or [])}"
    return zlib.crc32(text.encode())


def _about(mesh, extras):
    """What the Mapping view also wants to know of a model: its faces, the lines between them, and (for a shape) its radius in
    millimetres and its measurements."""
    from . import faces as _faces
    lines, sides = _faces.edges(mesh, sides=True)
    out = dict(faces=_faces.read(mesh, extras)["faces"], edges=lines, edge_sides=sides)
    mm = extras.get("stage_radius_mm")
    if isinstance(mm, (int, float)) and not isinstance(mm, bool) and math.isfinite(mm) and mm > 0:
        out["radius_mm"] = float(mm)
    if isinstance(extras.get("stage_shape"), dict):
        out["shape"] = extras["stage_shape"]
    return out


class PointsCache:
    """`model_points` of the models in a folder, read once a file (again when it changes), with a `stamp` of the
    shape (a number that changes when the points do). A file that cannot be read is remembered too, so it is not
    read again until it changes. `get` reads (never call it on the render thread); `peek` and `wanted` only look."""

    def __init__(self, models_dir):
        self.models_dir = models_dir
        self._lock = threading.Lock()
        self._have = {}                  # model id -> (file time, data)
        self._bad = {}                   # model id -> (file time, the reason it could not be read)
        self._asked = set()              # ids a background read is out for

    def peek(self, clip_id):
        got = self._have.get(clip_id)
        return got[1] if got is not None else None

    @staticmethod
    def _mtime(path):
        try:
            return path.stat().st_mtime_ns
        except OSError:
            return None

    def wanted(self, clip_id):
        """True when an id that names a file should be read: the first time it is asked for, and again after the
        file changed if it could not be read (the caller then starts a read). One stat for a file known to be bad,
        nothing else."""
        if clip_id in self._asked:
            return False
        path = path_of(self.models_dir, clip_id)
        if path is None:
            return False
        bad = self._bad.get(clip_id)
        if bad is not None and bad[0] == self._mtime(path):
            return False
        self._asked.add(clip_id)
        return True

    def load_quietly(self, clip_id):
        try:
            self.get(clip_id)
        except Exception:
            pass
        finally:
            self._asked.discard(clip_id)

    def get(self, clip_id):
        """The points of a model id, or None when it names no file. Raises ModelError for an unreadable file (from
        memory when the file has not changed since it failed)."""
        path = path_of(self.models_dir, clip_id)
        if path is None:
            return None
        mtime = self._mtime(path)
        if mtime is None:
            return None
        got = self._have.get(clip_id)
        if got is not None and got[0] == mtime:
            return got[1]
        with self._lock:
            got = self._have.get(clip_id)
            if got is not None and got[0] == mtime:
                return got[1]
            bad = self._bad.get(clip_id)
            if bad is not None and bad[0] == mtime:
                raise ModelError(bad[1])
            try:
                mesh, extras = load_glb(path), glb_extras(path)
                pts = model_points(mesh, glb_landmarks(path))
                about = _about(mesh, extras)
            except Exception as ex:
                if len(self._bad) >= 64:
                    self._bad.pop(next(iter(self._bad)))
                self._bad[clip_id] = (mtime, str(ex) or type(ex).__name__)
                self._have.pop(clip_id, None)
                if isinstance(ex, ModelError):
                    raise
                raise ModelError(f"could not read the model ({type(ex).__name__})") from ex
            self._bad.pop(clip_id, None)
            data = dict(model=clip_id, stamp=points_stamp(pts), **pts, **about)
            if len(self._have) >= 32:
                self._have.pop(next(iter(self._have)))
            self._have[clip_id] = (mtime, data)
            return data
