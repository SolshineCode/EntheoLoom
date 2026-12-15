"""Signed distance fields of 3D models, for the 3D morphs (stage/render/morphs.py; DESIGN.md "3D morphs").

A model's triangles become a cube of RES x RES x RES distances (negative inside) and a cube of surface colours, both
covering -EXT..EXT in the model's own space (stage.meshes fits every model to a sphere of radius 1). Pure numpy; it
takes seconds, so it runs on a worker thread and the result is kept on disk beside the models (CACHE_DIR).

How the sign is found, and why it copes with scans that are open or leak:
- points are scattered over every triangle and each voxel near the surface learns its nearest point (so the distance
  there is better than a voxel), then the distance spreads to the whole cube (a separable transform);
- the outside is flooded from the cube's faces through every voxel that is not near the surface. The flood is made
  through a thick wall first (so a crack a few voxels wide does not let it in) and then brought up to the surface;
- what the flood never reached is inside. Next to the surface the triangle's own facing decides the side (checked
  against the flood, so inward-facing files work too);
- a surface with no inside behind it (an open bowl, a relief with no back, a sheet) gets a skin one voxel thick each
  way, so it is still there, as a thin shell. A model that is nearly all like that is reported `open`.
"""
import math
import os
from collections import namedtuple
from pathlib import Path

import numpy as np

RES = 96                        # voxels each way (a multiple of 16, 32 to 128)
EXT = 1.15                      # the cube reaches this far each way: the model (radius 1) and room for the field round it
SHELL = 1.0                     # voxels each way of the skin an open surface gets
THICK = 2.0                     # voxels: the wall the first flood cannot pass (cracks up to about twice this are closed)
MAX_SAMPLES = 3_000_000
CACHE_DIR = ".morph-cache"      # in the models folder
VERSION = 2                     # part of the cache file's name: raise it when the fields change
_BIG = np.float32(1.0e10)

# dist: float16 [z, y, x] (the order a GL 3D texture takes); color: uint8 [z, y, x, 3]; open: nearly nothing is inside.
FLOOD_ROUNDS = 256           # rounds of four steps the inside/outside flood may take (see _flood)
NOTES_MAX, NOTE_LEN = 4, 200  # what a cache file's notes may be at most (see _read)
Field = namedtuple("Field", "dist color res ext open notes")


class Cancelled(Exception):
    """The build was stopped (the model was let go, or the program is closing)."""


def _check(cancel):
    if cancel is not None and cancel.is_set():
        raise Cancelled()


def _scatter(tri, h, cap=MAX_SAMPLES):
    """Points over the triangles (T, 3, 3): about one per (h / 2) squared of area and at least one each (its middle).
    Returns (points, triangle index of each, barycentric weights (n, 3))."""
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    want = np.maximum(np.ceil(area / (0.25 * h * h)), 1.0)
    total = float(want.sum())
    if total > cap:
        want = np.maximum(np.floor(want * (max(cap - len(tri), 1) / total)), 1.0)
    n = want.astype(np.int64)
    tid = np.repeat(np.arange(len(tri)), n)
    rng = np.random.default_rng(12345)
    s = np.sqrt(rng.random(len(tid), dtype=np.float32))
    r = rng.random(len(tid), dtype=np.float32)
    w = np.stack([1.0 - s, s * (1.0 - r), s * r], axis=1)
    w[n[tid] == 1] = 1.0 / 3.0
    pts = (tri[tid] * w[:, :, None]).sum(1)
    return pts.astype(np.float32), tid, w.astype(np.float32)


def _nearest(pts, res, ext):
    """For the voxels round each point: the distance to the nearest point and which point it is (-1: none near)."""
    h = 2.0 * ext / res
    cur = np.full(res ** 3, _BIG, np.float32)
    arg = np.full(res ** 3, -1, np.int64)
    g = (pts + ext) / h - 0.5
    base = np.floor(g).astype(np.int64)
    for corner in range(8):
        off = np.array([corner & 1, (corner >> 1) & 1, (corner >> 2) & 1], np.int64)
        ix = base + off
        ok = ((ix >= 0) & (ix < res)).all(1)
        d = np.linalg.norm((ix - g) * h, axis=1).astype(np.float32)
        flat = (ix[:, 2] * res + ix[:, 1]) * res + ix[:, 0]
        order = np.argsort(-d, kind="stable")                    # the nearest is written last, so it is the one that stays
        order = order[ok[order]]
        f, dd = flat[order], d[order]
        better = dd < cur[f]
        cur[f[better]] = dd[better]
        arg[f[better]] = order[better]
    return cur.reshape(res, res, res), arg.reshape(res, res, res)


def _spread(sq, h, cancel=None):
    """Squared distances spread to every voxel: out[p] = min over q of sq[q] + |p - q| squared (one axis at a time)."""
    n = sq.shape[0]
    for axis in range(3):
        _check(cancel)
        f = np.moveaxis(sq, axis, 0)
        out = f.copy()
        top = float(out.max())
        for s in range(1, n):
            c = np.float32(s * s * h * h)
            if c >= top:
                break
            np.minimum(out[s:], f[:-s] + c, out=out[s:])
            np.minimum(out[:-s], f[s:] + c, out=out[:-s])
            if s % 8 == 0:
                top = float(out.max())
                _check(cancel)
        sq = np.moveaxis(out, 0, axis)
    return np.ascontiguousarray(sq)


def _grow(m):
    """The voxels of `m` and their six neighbours."""
    out = m.copy()
    for axis in range(3):
        a = np.moveaxis(m, axis, 0)
        o = np.moveaxis(out, axis, 0)
        o[1:] |= a[:-1]
        o[:-1] |= a[1:]
    return out


def _flood(passable, cancel=None, rounds=None):
    """The voxels reached from the cube's faces through `passable` ones, and whether the flood finished. It stops
    after `rounds` rounds of four steps (FLOOD_ROUNDS: over a thousand steps, ten times across a 96 cube; a real model needs
    a few dozen), so a file made to wind a passage through the whole cube cannot hold a worker for minutes. What it
    had not reached then counts as inside, which only makes that part of the form solid."""
    rounds = FLOOD_ROUNDS if rounds is None else rounds
    seen = np.zeros_like(passable)
    for axis in range(3):
        s = np.moveaxis(seen, axis, 0)
        p = np.moveaxis(passable, axis, 0)
        s[0], s[-1] = p[0], p[-1]
    count = int(seen.sum())
    for _ in range(max(1, int(rounds))):
        _check(cancel)
        for _ in range(4):
            seen = _grow(seen) & passable
        now = int(seen.sum())
        if now == count:
            return seen, True
        count = now
    return seen, False


def _blur(a):
    """A light 1-2-1 blur each way, the edges held."""
    for axis in range(3):
        m = np.moveaxis(a, axis, 0)
        out = 2.0 * m
        out[1:] += m[:-1]
        out[:-1] += m[1:]
        out[0] += m[0]
        out[-1] += m[-1]
        a = np.moveaxis(out * 0.25, 0, axis)
    return np.ascontiguousarray(a)


def _fill_colours(col, known):
    """Give every voxel a colour: the known ones keep theirs, the rest take it from the nearest known ones (a pyramid:
    each level is the mean of the known voxels under it; empty voxels take the level above)."""
    levels = []
    c = col * known[..., None]
    w = known.astype(np.float32)
    while True:
        levels.append((c, w))
        n = c.shape[0]
        if n % 2 or n <= 2:
            break
        c = c.reshape(n // 2, 2, n // 2, 2, n // 2, 2, 3).sum((1, 3, 5))
        w = w.reshape(n // 2, 2, n // 2, 2, n // 2, 2).sum((1, 3, 5))
    c, w = levels[-1]
    total = float(w.sum())
    mean = c.reshape(-1, 3).sum(0) / total if total > 0 else np.full(3, 0.8, np.float32)
    up = np.where(w[..., None] > 0, c / np.maximum(w, 1.0e-9)[..., None], mean)
    for c, w in levels[-2::-1]:
        up = up.repeat(2, 0).repeat(2, 1).repeat(2, 2)
        up = np.where(w[..., None] > 0, c / np.maximum(w, 1.0e-9)[..., None], up)
    soft = np.stack([_blur(up[..., i]) for i in range(3)], axis=-1)
    return np.where(known[..., None], col, soft)


def _sample_colours(tid, w, colors, uvs, texture, tex_on):
    n = len(tid)
    if colors is None or len(colors) < 3 * (int(tid.max()) + 1):
        col = np.full((n, 3), 0.8, np.float32)
    else:
        cc = np.asarray(colors, np.float32).reshape(-1, 3, 3)[tid]
        col = (cc * w[:, :, None]).sum(1)
    if texture is not None and uvs is not None and len(uvs) >= 3 * (int(tid.max()) + 1):
        try:
            tex = np.asarray(texture)
            uv = (np.asarray(uvs, np.float32).reshape(-1, 3, 2)[tid] * w[:, :, None]).sum(1)
            hh, ww = tex.shape[:2]
            px = tex[np.floor((uv[:, 1] % 1.0) * hh).astype(np.int64) % hh, np.floor((uv[:, 0] % 1.0) * ww).astype(np.int64) % ww, :3]
            px = px.astype(np.float32) / 255.0
            on = np.ones(n, bool)
            if tex_on is not None and len(tex_on) >= 3 * (int(tid.max()) + 1):
                on = np.asarray(tex_on, np.float32).reshape(-1, 3)[tid, 0] > 0.5
            col = np.where(on[:, None], px, col)
        except Exception:                                         # an odd picture: the flat colours do
            pass
    return np.clip(col, 0.0, 1.0)


def build(positions, colors=None, res=RES, uvs=None, texture=None, tex_on=None, cancel=None, ext=EXT):
    """The field of a triangle soup (`positions` (T * 3, 3), fitted to radius 1 as stage.meshes does). `colors` (one per
    corner, 0..1), and optionally `uvs` with the `texture` picture (uint8 rows) and `tex_on` (which corners use it),
    give the colour cube. `cancel` (a threading.Event) stops it with Cancelled."""
    if not isinstance(res, int) or res % 16 or not 32 <= res <= 128:
        raise ValueError("sdf: res is a multiple of 16 from 32 to 128")
    pos = np.asarray(positions, np.float32)
    if pos.ndim != 2 or pos.shape[1] != 3 or len(pos) < 3:
        raise ValueError("sdf: no triangles")
    tri = pos[: len(pos) // 3 * 3].reshape(-1, 3, 3)
    tri = tri[np.isfinite(tri).all((1, 2))]
    if not len(tri):
        raise ValueError("sdf: no triangles")
    h = 2.0 * ext / res
    _check(cancel)
    pts, tid, w = _scatter(tri, h)
    near, arg = _nearest(pts, res, ext)
    _check(cancel)
    band = arg >= 0
    ud = np.sqrt(_spread(np.where(band, near * near, _BIG).astype(np.float32), h, cancel))
    thin = ud < 0.9 * h
    outside, flooded = _flood(ud >= THICK * h, cancel)
    for _ in range(int(math.ceil(THICK)) + 2):                    # up to the surface, and at most a little way through a crack
        outside = (_grow(outside) & ~thin) | outside
    inside = ~outside & ~thin
    _check(cancel)
    # Beside the surface: which side of its nearest triangle is the voxel on?
    c = -ext + (np.arange(res, dtype=np.float32) + 0.5) * h
    a = np.where(band, arg, 0)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nb = nrm[tid[a]]
    sp = pts[a]
    side = (nb[..., 0] * (c[None, None, :] - sp[..., 0]) + nb[..., 1] * (c[None, :, None] - sp[..., 1])
            + nb[..., 2] * (c[:, None, None] - sp[..., 2]))
    front = side > 0
    known = band & ~thin & (ud < 1.9 * h)
    agree = float((front[known] == outside[known]).mean()) if known.any() and inside.any() else 0.5
    if agree >= 0.8 or agree <= 0.2:                              # the facing is to be trusted: it decides wherever a
        is_out = np.where(band, front if agree >= 0.8 else ~front, outside)     # triangle is near (the flood, further off)
    else:                                                         # the triangles' facing says nothing: ask the neighbours
        is_out = np.where(thin, ~_grow(inside), outside)
    signed = _blur(np.where(is_out, ud, -ud))
    reach = inside                                                # a surface with no inside within a few voxels is open
    for _ in range(5):                                            # (five steps: the far side of a slanting wall is three off)
        reach = _grow(reach)
    zone = thin & ~reach
    if zone.any():                                                # its skin: SHELL voxels each way, fading out further off
        for _ in range(6):
            zone = _grow(zone)
        skin = SHELL * h * np.clip((3.5 * h - ud) / (2.0 * h), 0.0, 1.0)
        dist = np.where(zone, np.minimum(signed, ud - skin), signed)
    else:
        dist = signed
    n_thin, n_in = int(thin.sum()), int(inside.sum())
    is_open = n_in < 0.02 * max(n_thin, 1)
    notes = ("open or leaky surface: drawn as a thin shell in a morph",) if is_open else ()
    if not flooded:
        notes += ("the flood for inside and outside gave up early: parts of the form may be solid",)
    _check(cancel)
    col = _sample_colours(tid, w, colors, uvs, texture, tex_on)
    vol = np.zeros((res, res, res, 3), np.float32)
    vol[band] = col[arg[band]]
    vol = _fill_colours(vol, band)
    return Field(np.clip(dist, -ext, ext).astype(np.float16), np.clip(np.rint(vol * 255.0), 0, 255).astype(np.uint8),
                 res, float(ext), bool(is_open), notes)


def from_mesh(mesh, res=RES, cancel=None):
    """The field of a stage.meshes.Mesh."""
    return build(mesh.positions, colors=getattr(mesh, "colors", None), res=res, uvs=getattr(mesh, "uvs", None),
                 texture=getattr(mesh, "texture", None), tex_on=getattr(mesh, "tex_on", None), cancel=cancel)


def _trilinear(vol, pts, ext):
    res = vol.shape[0]
    g = (np.asarray(pts, np.float64).reshape(-1, 3) + ext) / (2.0 * ext / res) - 0.5
    g = np.clip(g, 0.0, res - 1.0)
    i0 = np.minimum(np.floor(g).astype(np.int64), res - 2)
    t = g - i0
    out = 0.0
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                wt = ((t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) * (t[:, 2] if dz else 1 - t[:, 2]))
                v = vol[i0[:, 2] + dz, i0[:, 1] + dy, i0[:, 0] + dx].astype(np.float64)
                out = out + (wt[:, None] * v if v.ndim == 2 else wt * v)
    return out


def sample(field, pts):
    """The distance at points (n, 3) in the model's space, as the graphics card reads it (between the voxels)."""
    return _trilinear(field.dist, pts, field.ext)


def sample_color(field, pts):
    return _trilinear(field.color, pts, field.ext)


def cache_path(path, res=RES, cache_dir=None):
    """Where the field of the model file `path` is kept: its name carries the file's time and size, so a model written
    again gets a new one."""
    path = Path(path)
    st = path.stat()
    folder = Path(cache_dir) if cache_dir is not None else path.parent / CACHE_DIR
    return folder / f"{path.stem}@v{VERSION}-{res}-{st.st_mtime_ns:x}-{st.st_size:x}.npz"


def _save(target, field):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + f".{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, dist=field.dist, color=field.color, ext=np.float64(field.ext),
                                open=np.bool_(field.open), notes=np.array(list(field.notes), dtype=str))
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _read(target, res):
    with np.load(target, allow_pickle=False) as z:
        dist, color = z["dist"], z["color"]
        if dist.shape != (res, res, res) or dist.dtype != np.float16 or color.shape != (res, res, res, 3) or color.dtype != np.uint8:
            raise ValueError("not this field")
        ext, notes = z["ext"], z["notes"]
        if ext.shape != () or ext.dtype.kind != "f" or not np.isfinite(ext) or abs(float(ext) - EXT) > 1e-6:
            raise ValueError("not this builder's extent")
        if not np.isfinite(dist).all():
            raise ValueError("distances that are not numbers")
        if notes.ndim != 1 or notes.dtype.kind != "U" or len(notes) > NOTES_MAX or any(len(n) > NOTE_LEN for n in notes):
            raise ValueError("not this builder's notes")
        return Field(dist, color, res, float(ext), bool(z["open"]), tuple(str(n) for n in notes))


def load(path, res=RES, cache_dir=None, cancel=None):
    """The field of a `.glb` file: read from the cache when the file has not changed, else built (stage.meshes.load_glb,
    then `build`) and kept. A cache that cannot be read or written is never an error: the field is built."""
    from . import meshes
    path = Path(path)
    target = cache_path(path, res, cache_dir)
    if target.is_file():
        try:
            return _read(target, res)
        except Exception:
            pass
    _check(cancel)
    field = from_mesh(meshes.load_glb(path), res, cancel)
    try:
        for old in target.parent.glob(f"{path.stem}@v*-{res}-*.npz") if target.parent.is_dir() else ():
            if old != target:
                old.unlink()
        _save(target, field)
    except Exception:
        pass
    return field
