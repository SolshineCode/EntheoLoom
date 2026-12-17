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
from stage.lean.budgets import (
    DEFAULT_MAX_TEXTURE_PX,
    DEFAULT_MAX_TRIANGLES,
    clamp_texture_size,
    decimate_arrays,
    decimate_mesh,
)

_MAGIC, _JSON, _BIN = 0x46546C67, 0x4E4F534A, 0x004E4942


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


def _resize_image_bytes(raw: bytes, mime: str, max_px: int) -> Tuple[bytes, bool]:
    """Downscale PNG/JPEG/WebP bytes so max(w, h) <= max_px using stage.lean.budgets.clamp_texture_size."""
    try:
        from PIL import Image
    except ImportError:
        return raw, False
    try:
        img = Image.open(io.BytesIO(raw))
        w, h = img.size
        if max(w, h) <= max_px:
            return raw, False
        nw, nh = (1, 1) if max_px <= 1 else clamp_texture_size(w, h, max_px)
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
    if not counts:
        return []
    if total_budget <= 0:
        return [0] * len(counts)
    total = sum(counts)
    if total <= total_budget:
        return list(counts)
    nonzero = [i for i, c in enumerate(counts) if c > 0]
    if len(nonzero) > total_budget:
        alloc = [0] * len(counts)
        for i in sorted(nonzero, key=lambda idx: (-counts[idx], idx))[:total_budget]:
            alloc[i] = 1
        return alloc
    alloc = [min(c, max(1, int(total_budget * c / total))) if c > 0 else 0 for c in counts]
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
        if budget <= 0:
            continue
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

        d_pos, d_nrm, _, d_uv, _, count = decimate_arrays(pos_cat, nrm_cat, None, uv_cat, None, budget)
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
