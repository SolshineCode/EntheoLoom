"""Model decimation helper for Lean Mode and Lean Pack: reduce .glb triangle count and embedded texture sizes.

Mesh decimation uses pure numpy (isotropic 3D vertex clustering with binary search over grid resolution to meet the
triangle budget) and preserves skin UVs (TEXCOORD_0), material colours, normals, and emissive glows. Embedded glTF
textures (PNG, JPEG, WebP) larger than `max_texture_px` are downscaled proportionally using Pillow (already a core
requirement of EntheoLoom; no new dependencies).
"""
import io
import json
import os
import struct
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from stage import meshes

DEFAULT_MAX_TRIANGLES = 50_000
DEFAULT_MAX_TEXTURE_PX = 1024
_MAGIC, _JSON, _BIN = 0x46546C67, 0x4E4F534A, 0x004E4942
_MAX_GRID = 512


@dataclass(frozen=True)
class DecimateResult:
    data: bytes
    original_triangles: int
    final_triangles: int
    original_textures: int
    resized_textures: int
    original_bytes: int
    final_bytes: int
    uvs_preserved: bool
    decimated: bool

    def summary(self) -> dict:
        return {
            "original_triangles": self.original_triangles,
            "final_triangles": self.final_triangles,
            "original_textures": self.original_textures,
            "resized_textures": self.resized_textures,
            "original_bytes": self.original_bytes,
            "final_bytes": self.final_bytes,
            "uvs_preserved": self.uvs_preserved,
            "decimated": self.decimated,
        }


def _check_budgets(max_triangles: int, max_texture_px: int) -> Tuple[int, int]:
    if isinstance(max_triangles, bool) or not isinstance(max_triangles, int) or max_triangles < 1:
        raise ValueError(f"max_triangles must be a positive whole number, got {max_triangles!r}")
    if isinstance(max_texture_px, bool) or not isinstance(max_texture_px, int) or max_texture_px < 1:
        raise ValueError(f"max_texture_px must be a positive whole number, got {max_texture_px!r}")
    return max_triangles, max_texture_px


def _cluster_triangles(pos3: np.ndarray, grid: int, lo: np.ndarray, scale: float):
    """Assign each triangle corner in `pos3` (N, 3, 3) to an isotropic 3D grid cell and return surviving triangle
    indices, their cluster IDs (K, 3), and cluster centroids (C, 3). Degenerate and duplicate cluster triangles are
    dropped, keeping the largest-area original triangle per unique cluster triple."""
    n = len(pos3)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty((0, 3), dtype=np.int64), np.empty((0, 3), dtype=np.float64)
    flat = pos3.reshape(-1, 3)
    cell = np.floor((flat - lo) / scale * grid).astype(np.int64)
    cell = np.clip(cell, 0, grid - 1)
    g1 = grid
    cid_flat = (cell[:, 0] * g1 + cell[:, 1]) * g1 + cell[:, 2]

    # Map sparse cell keys to compact 0..C-1 cluster indices
    uniq_keys, inv = np.unique(cid_flat, return_inverse=True)
    num_c = len(uniq_keys)
    counts = np.bincount(inv, minlength=num_c).astype(np.float64)
    centroids = np.empty((num_c, 3), dtype=np.float64)
    for ax in range(3):
        centroids[:, ax] = np.bincount(inv, weights=flat[:, ax], minlength=num_c) / counts

    tri_c = inv.reshape(n, 3)
    non_deg = (tri_c[:, 0] != tri_c[:, 1]) & (tri_c[:, 1] != tri_c[:, 2]) & (tri_c[:, 0] != tri_c[:, 2])
    cand_idx = np.nonzero(non_deg)[0]
    if len(cand_idx) == 0:
        return cand_idx, np.empty((0, 3), dtype=np.int64), centroids

    # Keep the largest original triangle when multiple triangles collapse to the same 3 clusters
    cand_pos = pos3[cand_idx]
    areas = 0.5 * np.linalg.norm(
        np.cross(cand_pos[:, 1] - cand_pos[:, 0], cand_pos[:, 2] - cand_pos[:, 0]), axis=1
    )
    order = np.argsort(-areas, kind="stable")
    cand_idx = cand_idx[order]
    cand_c = tri_c[cand_idx]

    sorted_c = np.sort(cand_c, axis=1)
    _, first = np.unique(sorted_c, axis=0, return_index=True)
    first.sort()
    keep_idx = cand_idx[first]
    keep_c = cand_c[first]

    # Drop triangles whose centroids became collinear
    cp = centroids[keep_c]
    fn = np.cross(cp[:, 1] - cp[:, 0], cp[:, 2] - cp[:, 0])
    good = np.linalg.norm(fn, axis=1) > 1e-12
    return keep_idx[good], keep_c[good], centroids


def _decimate_arrays(
    positions: np.ndarray,
    normals: Optional[np.ndarray],
    colors: Optional[np.ndarray],
    uvs: Optional[np.ndarray],
    glows: Optional[np.ndarray],
    max_triangles: int,
):
    """Core pure-numpy triangle decimation on flat triangle-corner arrays of shape (T*3, ...)."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3, 3)
    n_tris = len(pos)
    if n_tris <= max_triangles:
        return (
            pos.reshape(-1, 3).astype(np.float32),
            None if normals is None else np.asarray(normals, dtype=np.float32),
            None if colors is None else np.asarray(colors, dtype=np.float32),
            None if uvs is None else np.asarray(uvs, dtype=np.float32),
            None if glows is None else np.asarray(glows, dtype=np.float32),
            n_tris,
        )

    flat = pos.reshape(-1, 3)
    lo = flat.min(axis=0)
    hi = flat.max(axis=0)
    scale = float(max((hi - lo).max(), 1e-9))

    # Binary search highest grid resolution G in [2, _MAX_GRID] that yields <= max_triangles
    best = None
    g_lo, g_hi = 2, _MAX_GRID
    while g_lo <= g_hi:
        g_mid = (g_lo + g_hi) // 2
        keep_idx, keep_c, centroids = _cluster_triangles(pos, g_mid, lo, scale)
        count = len(keep_idx)
        if count <= max_triangles:
            if count > 0:
                best = (keep_idx, keep_c, centroids)
            g_lo = g_mid + 1
        else:
            g_hi = g_mid - 1

    if best is None:
        # Either even G=2 exceeded max_triangles (very small budget) or every G<=_MAX_GRID collapsed everything
        keep_idx, keep_c, centroids = _cluster_triangles(pos, 2, lo, scale)
        if len(keep_idx) == 0:
            # Extremely tiny or flat degenerate input: keep largest original triangles directly
            areas = 0.5 * np.linalg.norm(np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0]), axis=1)
            take = np.argsort(-areas, kind="stable")[:max_triangles]
            out_pos = pos[take].reshape(-1, 3).astype(np.float32)
            out_nrm = _recompute_normals(out_pos, None if normals is None else normals.reshape(-1, 3, 3)[take])
            out_col = None if colors is None else colors.reshape(-1, 3, 3)[take].reshape(-1, 3).astype(np.float32)
            out_uv = None if uvs is None else uvs.reshape(-1, 3, 2)[take].reshape(-1, 2).astype(np.float32)
            out_glow = None if glows is None else glows.reshape(-1, 3, 3)[take].reshape(-1, 3).astype(np.float32)
            return out_pos, out_nrm, out_col, out_uv, out_glow, len(take)
        if len(keep_idx) > max_triangles:
            keep_idx = keep_idx[:max_triangles]
            keep_c = keep_c[:max_triangles]
        best = (keep_idx, keep_c, centroids)

    keep_idx, keep_c, centroids = best
    new_pos3 = centroids[keep_c]  # (K, 3, 3)
    new_pos = new_pos3.reshape(-1, 3).astype(np.float32)

    # Preserve original corner normals averaged per cluster when available, falling back to face normals
    out_nrm = None
    if normals is not None:
        orig_n3 = np.asarray(normals, dtype=np.float64).reshape(-1, 3, 3)[keep_idx]
        num_c = len(centroids)
        c_flat = keep_c.reshape(-1)
        n_flat = orig_n3.reshape(-1, 3)
        c_nrm = np.empty((num_c, 3), dtype=np.float64)
        for ax in range(3):
            c_nrm[:, ax] = np.bincount(c_flat, weights=n_flat[:, ax], minlength=num_c)
        n_len = np.linalg.norm(c_nrm, axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            c_nrm = c_nrm / np.maximum(n_len, 1e-30)
        cand_n = c_nrm[keep_c]
        out_nrm = _recompute_normals(new_pos, cand_n)
    else:
        out_nrm = _recompute_normals(new_pos, None)

    out_col = None if colors is None else np.asarray(colors, dtype=np.float32).reshape(-1, 3, 3)[keep_idx].reshape(-1, 3)
    out_uv = None if uvs is None else np.asarray(uvs, dtype=np.float32).reshape(-1, 3, 2)[keep_idx].reshape(-1, 2)
    out_glow = None if glows is None else np.asarray(glows, dtype=np.float32).reshape(-1, 3, 3)[keep_idx].reshape(-1, 3)
    return new_pos, out_nrm, out_col, out_uv, out_glow, len(keep_idx)


def _recompute_normals(pos_flat: np.ndarray, candidate_n3: Optional[np.ndarray]) -> np.ndarray:
    """Compute valid unit normals for flat triangles (T*3, 3), using `candidate_n3` where finite and non-zero."""
    t = np.asarray(pos_flat, dtype=np.float64).reshape(-1, 3, 3)
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    ln = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.where(ln > 1e-20, fn / np.maximum(ln, 1e-30), np.array([0.0, 0.0, 1.0]))
    out = np.repeat(fn, 3, axis=0)
    if candidate_n3 is not None:
        cn = np.asarray(candidate_n3, dtype=np.float64).reshape(-1, 3)
        cl = np.linalg.norm(cn, axis=1, keepdims=True)
        good = np.isfinite(cn).all(axis=1) & (cl[:, 0] > 1e-6)
        # Ensure cluster normal points in the same hemisphere as the face normal
        dot = np.einsum("ij,ij->i", cn, out)
        good &= dot > 0.0
        out[good] = cn[good] / cl[good]
    return out.astype(np.float32)


def decimate_mesh(mesh: meshes.Mesh, max_triangles: int = DEFAULT_MAX_TRIANGLES) -> meshes.Mesh:
    """Reduce an in-memory `stage.meshes.Mesh` to at most `max_triangles` triangles, keeping UVs and glows."""
    _check_budgets(max_triangles, 1)
    if mesh.triangles <= max_triangles:
        return mesh
    pos, nrm, col, uv, glow, count = _decimate_arrays(
        mesh.positions, mesh.normals, mesh.colors, mesh.uvs, mesh.glows, max_triangles
    )
    return meshes.Mesh(pos, nrm, col, count, uv, glow)


def _resize_image_bytes(raw: bytes, mime: str, max_px: int) -> Tuple[bytes, bool]:
    """Downscale PNG/JPEG/WebP bytes so max(w, h) <= max_px, preserving aspect ratio. Returns (bytes, resized)."""
    try:
        from PIL import Image
    except ImportError:
        return raw, False
    try:
        img = Image.open(io.BytesIO(raw))
        w, h = img.size
        if max(w, h) <= max_px:
            return raw, False
        scale = max_px / float(max(w, h))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        resized = img.resize((nw, nh), Image.LANCZOS)
        fmt_map = {"image/png": "PNG", "image/jpeg": "JPEG", "image/jpg": "JPEG", "image/webp": "WEBP"}
        fmt = fmt_map.get((mime or "").lower(), img.format or "PNG")
        if fmt == "JPEG" and resized.mode not in ("RGB", "L"):
            resized = resized.convert("RGB")
        buf = io.BytesIO()
        save_kw = {"quality": 90} if fmt in ("JPEG", "WEBP") else {}
        resized.save(buf, format=fmt, **save_kw)
        return buf.getvalue(), True
    except Exception:
        return raw, False


def _extract_scene_primitives(js: dict, bin_: Optional[memoryview]) -> List[dict]:
    """Read every triangle primitive from the default glTF scene, grouped with transformed vertices and material id."""
    scenes, nodes, meshes_ = js.get("scenes") or [], js.get("nodes") or [], js.get("meshes") or []
    roots = scenes[js.get("scene", 0)]["nodes"] if scenes else list(range(len(nodes)))
    stack = [(int(r), np.eye(4)) for r in roots]
    seen = 0
    out: List[dict] = []
    while stack:
        ni, parent = stack.pop()
        seen += 1
        if seen > 100_000:
            raise meshes.ModelError("the model's node tree is too deep or loops on itself")
        n = nodes[ni]
        m = parent @ meshes._node_matrix(n)
        for c in n.get("children") or ():
            stack.append((int(c), m))
        if "mesh" not in n:
            continue
        for prim in meshes_[n["mesh"]].get("primitives") or ():
            if prim.get("mode", 4) != 4:
                continue
            pos = meshes._accessor(js, bin_, prim["attributes"]["POSITION"], "VEC3").astype(np.float64)
            if "indices" in prim:
                idx = meshes._accessor(js, bin_, prim["indices"], "SCALAR").astype(np.int64)
                if idx.size and (idx.min() < 0 or idx.max() >= len(pos)):
                    raise meshes.ModelError("a triangle index points past the end of its vertices")
            else:
                idx = np.arange(len(pos), dtype=np.int64)
            idx = idx[: len(idx) - len(idx) % 3]
            if len(idx) == 0:
                continue
            p = pos @ m[:3, :3].T + m[:3, 3]
            nv = None
            if "NORMAL" in prim["attributes"]:
                nv = meshes._accessor(js, bin_, prim["attributes"]["NORMAL"], "VEC3").astype(np.float64)
                if len(nv) != len(pos):
                    nv = None
                else:
                    try:
                        nv = nv @ np.linalg.inv(m[:3, :3])
                    except np.linalg.LinAlgError:
                        nv = None
            uv = None
            if "TEXCOORD_0" in prim["attributes"]:
                uv = meshes._accessor(js, bin_, prim["attributes"]["TEXCOORD_0"], "VEC2").astype(np.float64)
                if len(uv) != len(pos) or not np.isfinite(uv).all():
                    uv = None
            if np.linalg.det(m[:3, :3]) < 0:
                idx = idx.reshape(-1, 3)[:, ::-1].reshape(-1)
            out.append({
                "material": prim.get("material"),
                "positions": p[idx].astype(np.float32),
                "normals": nv[idx].astype(np.float32) if nv is not None else None,
                "uvs": uv[idx].astype(np.float32) if uv is not None else None,
                "triangles": len(idx) // 3,
            })
    return out


def _pack_glb(js: dict, blob: bytearray) -> bytes:
    js["buffers"] = [{"byteLength": len(blob)}]
    jb = json.dumps(js, separators=(",", ":")).encode("utf-8")
    jb += b" " * (-len(jb) % 4)
    blob_padded = bytes(blob) + b"\0" * (-len(blob) % 4)
    body = (
        struct.pack("<II", len(jb), _JSON)
        + jb
        + struct.pack("<II", len(blob_padded), _BIN)
        + blob_padded
    )
    return struct.pack("<III", _MAGIC, 2, 12 + len(body)) + body


def _rewrite_textures_only(js: dict, bin_: memoryview, resized_images: Dict[int, bytes]) -> bytes:
    """Keep all geometry untouched, replacing only the resized image bufferViews in the BIN chunk."""
    new_js = json.loads(json.dumps(js))
    old_views = new_js.get("bufferViews") or []
    img_views = {img["bufferView"]: idx for idx, img in enumerate(new_js.get("images") or []) if "bufferView" in img}

    blob = bytearray()
    for vi, bv in enumerate(old_views):
        if bv.get("buffer", 0) != 0:
            continue
        while len(blob) % 4:
            blob.append(0)
        off = int(bv.get("byteOffset", 0))
        length = int(bv["byteLength"])
        img_idx = img_views.get(vi)
        if img_idx is not None and img_idx in resized_images:
            chunk = resized_images[img_idx]
        else:
            chunk = bytes(bin_[off: off + length])
        bv["byteOffset"] = len(blob)
        bv["byteLength"] = len(chunk)
        blob.extend(chunk)
    return _pack_glb(new_js, blob)


def _dedup_vertices(pos: np.ndarray, nrm: np.ndarray, uv: Optional[np.ndarray]):
    """Deduplicate identical (pos, nrm, uv) corners into compact indexed arrays."""
    if uv is not None:
        packed = np.hstack([pos, nrm, uv])
    else:
        packed = np.hstack([pos, nrm])
    # Quantize slightly only for exact byte equality; numpy unique on contiguous float32 rows
    uniq, inv = np.unique(packed, axis=0, return_inverse=True)
    u_pos = np.ascontiguousarray(uniq[:, :3], dtype=np.float32)
    u_nrm = np.ascontiguousarray(uniq[:, 3:6], dtype=np.float32)
    u_uv = np.ascontiguousarray(uniq[:, 6:8], dtype=np.float32) if uv is not None else None
    idx_dtype = np.uint16 if len(u_pos) <= 65535 else np.uint32
    idx = np.ascontiguousarray(inv.astype(idx_dtype))
    return u_pos, u_nrm, u_uv, idx


def _allocate_budgets(counts: List[int], total_budget: int) -> List[int]:
    """Split `total_budget` across material groups proportionally, guaranteeing at least 1 triangle per group when
    possible and summing to at most `total_budget`."""
    total = sum(counts)
    if total <= total_budget:
        return list(counts)
    alloc = [max(1, int(total_budget * c / total)) for c in counts]
    # Trim excess from largest groups if rounding pushed sum above total_budget
    while sum(alloc) > total_budget:
        idx = max(range(len(alloc)), key=lambda i: alloc[i])
        if alloc[idx] <= 1:
            break
        alloc[idx] -= 1
    return alloc


def decimate_glb(
    src,
    max_triangles: int = DEFAULT_MAX_TRIANGLES,
    max_texture_px: int = DEFAULT_MAX_TEXTURE_PX,
) -> DecimateResult:
    """Decimate a .glb (bytes or file path) to at most `max_triangles` and `max_texture_px`, keeping skin UVs."""
    max_triangles, max_texture_px = _check_budgets(max_triangles, max_texture_px)
    if isinstance(src, (bytes, bytearray, memoryview)):
        raw = bytes(src)
    else:
        raw = Path(src).read_bytes()

    # Validate via stage.meshes first so malformed / Draco / meshopt files raise ModelError consistently
    parsed = meshes.load_glb(raw)
    js, bin_ = meshes._chunks(memoryview(raw))

    images = js.get("images") or []
    resized_images: Dict[int, bytes] = {}
    for idx, img in enumerate(images):
        if "bufferView" in img and bin_ is not None:
            bv = js["bufferViews"][img["bufferView"]]
            if bv.get("buffer", 0) == 0:
                off = int(bv.get("byteOffset", 0))
                length = int(bv["byteLength"])
                img_bytes = bytes(bin_[off: off + length])
                new_bytes, changed = _resize_image_bytes(img_bytes, img.get("mimeType", ""), max_texture_px)
                if changed:
                    resized_images[idx] = new_bytes

    orig_tris = parsed.triangles
    has_uvs = parsed.uvs is not None
    need_mesh = orig_tris > max_triangles
    need_tex = bool(resized_images)

    if not need_mesh and not need_tex:
        return DecimateResult(
            data=raw,
            original_triangles=orig_tris,
            final_triangles=orig_tris,
            original_textures=len(images),
            resized_textures=0,
            original_bytes=len(raw),
            final_bytes=len(raw),
            uvs_preserved=has_uvs,
            decimated=False,
        )

    if not need_mesh and need_tex:
        out_bytes = _rewrite_textures_only(js, bin_, resized_images)
        return DecimateResult(
            data=out_bytes,
            original_triangles=orig_tris,
            final_triangles=orig_tris,
            original_textures=len(images),
            resized_textures=len(resized_images),
            original_bytes=len(raw),
            final_bytes=len(out_bytes),
            uvs_preserved=has_uvs,
            decimated=True,
        )

    # Group primitives by material so per-material colours, emissive factors, and textures stay intact
    prims = _extract_scene_primitives(js, bin_)
    groups: Dict[Optional[int], List[dict]] = {}
    for p in prims:
        groups.setdefault(p["material"], []).append(p)
    mat_keys = list(groups.keys())
    group_counts = [sum(p["triangles"] for p in groups[k]) for k in mat_keys]
    budgets = _allocate_budgets(group_counts, max_triangles)

    blob = bytearray()
    views: List[dict] = []
    accs: List[dict] = []
    mesh_prims: List[dict] = []

    def add_view(data_bytes: bytes, target: Optional[int] = None) -> int:
        while len(blob) % 4:
            blob.append(0)
        off = len(blob)
        blob.extend(data_bytes)
        v = {"buffer": 0, "byteOffset": off, "byteLength": len(data_bytes)}
        if target is not None:
            v["target"] = target
        views.append(v)
        return len(views) - 1

    def add_acc(arr: np.ndarray, target: int, comp: int, typ: str, mn=None, mx=None) -> int:
        vi = add_view(arr.tobytes(), target)
        a = {"bufferView": vi, "componentType": comp, "count": len(arr), "type": typ}
        if mn is not None:
            a["min"] = mn
            a["max"] = mx
        accs.append(a)
        return len(accs) - 1

    final_tris = 0
    uvs_out = False
    for mat_id, budget in zip(mat_keys, budgets):
        g = groups[mat_id]
        pos_cat = np.concatenate([p["positions"] for p in g], axis=0)
        nrm_cat = None
        if all(p["normals"] is not None for p in g):
            nrm_cat = np.concatenate([p["normals"] for p in g], axis=0)
        uv_cat = None
        if any(p["uvs"] is not None for p in g):
            uv_cat = np.concatenate(
                [p["uvs"] if p["uvs"] is not None else np.zeros((len(p["positions"]), 2), np.float32) for p in g],
                axis=0,
            )

        d_pos, d_nrm, _, d_uv, _, count = _decimate_arrays(pos_cat, nrm_cat, None, uv_cat, None, budget)
        if count == 0:
            continue
        final_tris += count
        u_pos, u_nrm, u_uv, idx = _dedup_vertices(d_pos, d_nrm, d_uv)
        pa = add_acc(u_pos, 34962, 5126, "VEC3", u_pos.min(0).tolist(), u_pos.max(0).tolist())
        na = add_acc(u_nrm, 34962, 5126, "VEC3")
        attrs = {"POSITION": pa, "NORMAL": na}
        if u_uv is not None:
            attrs["TEXCOORD_0"] = add_acc(u_uv, 34962, 5126, "VEC2")
            uvs_out = True
        idx_comp = 5123 if idx.dtype == np.uint16 else 5125
        ia = add_acc(idx, 34963, idx_comp, "SCALAR")
        prim_entry = {"attributes": attrs, "indices": ia, "mode": 4}
        if mat_id is not None:
            prim_entry["material"] = mat_id
        mesh_prims.append(prim_entry)

    out_js: dict = {
        "asset": {"version": "2.0", "generator": "stage.bake.decimate"},
        "buffers": [{"byteLength": 0}],
        "bufferViews": views,
        "accessors": accs,
        "meshes": [{"primitives": mesh_prims}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
    }
    if js.get("materials"):
        out_js["materials"] = json.loads(json.dumps(js["materials"]))
    if js.get("samplers"):
        out_js["samplers"] = json.loads(json.dumps(js["samplers"]))
    if js.get("textures"):
        out_js["textures"] = json.loads(json.dumps(js["textures"]))
    if images:
        new_imgs = []
        for idx, img in enumerate(images):
            entry = json.loads(json.dumps(img))
            if "bufferView" in img and bin_ is not None:
                bv = js["bufferViews"][img["bufferView"]]
                off = int(bv.get("byteOffset", 0))
                length = int(bv["byteLength"])
                img_bytes = resized_images.get(idx, bytes(bin_[off: off + length]))
                entry["bufferView"] = add_view(img_bytes)
            new_imgs.append(entry)
        out_js["images"] = new_imgs

    out_bytes = _pack_glb(out_js, blob)
    return DecimateResult(
        data=out_bytes,
        original_triangles=orig_tris,
        final_triangles=final_tris,
        original_textures=len(images),
        resized_textures=len(resized_images),
        original_bytes=len(raw),
        final_bytes=len(out_bytes),
        uvs_preserved=uvs_out if has_uvs else True,
        decimated=True,
    )


def decimate_glb_file(
    src_path,
    dst_path,
    max_triangles: int = DEFAULT_MAX_TRIANGLES,
    max_texture_px: int = DEFAULT_MAX_TEXTURE_PX,
) -> DecimateResult:
    """Decimate `src_path` and write atomically to `dst_path`."""
    res = decimate_glb(Path(src_path), max_triangles=max_triangles, max_texture_px=max_texture_px)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_bytes(res.data)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return res
