"""Baked library entries: loopkit sidecars, thumbnails, credits sidecars, and lookup helpers.

A baked clip lives inside the ordinary loop library (`<library>/clips/<slug>/`) so `loopkit.library.scan`,
`stage.library.Library`, and `stage.showpilot.ShowPilot` treat it like any other clip. Extra bake metadata
(title, BAKED badge, bake_version, source_recipe, source_live_id, licence flags, credits sidecar name) lives in
`provenance.extra`, and attribution/credits live in `<slug>.credits.json` beside the clip (never burned into the
video pixels).
"""
import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from loopkit import library as _lk_lib
from loopkit import sidecar as _lk_sc

from . import recipe as _rec

PROGRAM = "stage.bake"
CREDITS_FORMAT = "entheoloom-credits"
CREDITS_VERSION = 1
THUMB_W = 320


def _write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def extract_palette(frame: Optional[np.ndarray], count: int = 4) -> List[str]:
    """Extract up to `count` representative `#rrggbb` hex colours from a uint8 RGB/RGBA frame."""
    if frame is None:
        return []
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4) or arr.size == 0:
        return []
    rgb = arr[..., :3].reshape(-1, 3)
    if arr.shape[2] == 4:
        mask = arr[..., 3].reshape(-1) >= 128
        if mask.any():
            rgb = rgb[mask]
    # Subsample deterministically for speed on large frames
    step = max(1, len(rgb) // 4096)
    sample = rgb[::step].astype(np.int32)
    # 4-bit per channel histogram buckets
    q = (sample >> 4)
    keys = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]
    uniq, counts = np.unique(keys, return_counts=True)
    order = np.argsort(-counts)
    out: List[str] = []
    for idx in order[:count]:
        k = int(uniq[idx])
        bucket = sample[keys == k]
        mean = np.clip(np.round(bucket.mean(axis=0)), 0, 255).astype(np.uint8)
        hx = f"#{int(mean[0]):02x}{int(mean[1]):02x}{int(mean[2]):02x}"
        if hx not in out:
            out.append(hx)
    return out


def write_thumbnail(dest: Path, frame: Optional[np.ndarray], thumb_source: Optional[Path] = None) -> None:
    """Write a 320 px wide JPEG thumbnail from `thumb_source` (if readable) else from `frame`."""
    img = None
    if thumb_source is not None:
        p = Path(thumb_source)
        if p.is_file():
            img = Image.open(p).convert("RGB")
    if img is None:
        if frame is None:
            img = Image.new("RGB", (THUMB_W, 180), (24, 24, 28))
        else:
            arr = np.asarray(frame)
            rgb = arr[..., :3].astype(np.float32)
            if arr.ndim == 3 and arr.shape[2] == 4:
                rgb = rgb * (arr[..., 3:4].astype(np.float32) / 255.0)
            img = Image.fromarray(np.clip(rgb + 0.5, 0, 255).astype(np.uint8), mode="RGB")
    w, h = img.size
    nh = max(1, int(round(h * THUMB_W / max(w, 1))))
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        img.resize((THUMB_W, nh), Image.LANCZOS).save(tmp, format="JPEG", quality=90)
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def credits_filename(slug: str) -> str:
    return f"{slug}.credits.json"


def build_credits_document(slug: str, rec: _rec.BakeRecipe) -> dict:
    """Build the structured credits sidecar JSON written beside the baked clip (never burned into pixels)."""
    flags = _rec.licence_flags(rec.licence, rec.commercial)
    entries = [dict(c) for c in rec.credits]
    return {
        "format": CREDITS_FORMAT,
        "version": CREDITS_VERSION,
        "slug": slug,
        "title": rec.title,
        "baked": True,
        "source_live_id": rec.source_live_id,
        "bake_version": rec.bake_version,
        "licence": flags["licence"],
        "licence_notes": rec.licence_notes,
        "cc0": flags["cc0"],
        "non_cc0": flags["non_cc0"],
        "commercial": flags["commercial"],
        "non_commercial": flags["non_commercial"],
        "origin": rec.origin,
        "private": rec.private,
        "entries": entries,
    }


def _credit_summary(rec: _rec.BakeRecipe) -> Optional[str]:
    parts: List[str] = []
    for c in rec.credits:
        who = c.get("author") or c.get("source") or c.get("asset") or ""
        lic = c.get("licence") or ""
        if who and lic:
            parts.append(f"{who} ({lic})")
        elif who:
            parts.append(who)
    if not parts and rec.licence:
        parts.append(rec.licence)
    if not parts:
        return None
    return _lk_sc.clean_credit("; ".join(parts)) or None


def write_baked_sidecars(
    paths: _lk_lib.ClipPaths,
    rec: _rec.BakeRecipe,
    *,
    size: Tuple[int, int],
    codec: str,
    frames: int,
    seam_info: Optional[dict] = None,
    palette: Optional[List[str]] = None,
    thumb_frame: Optional[np.ndarray] = None,
    thumb_source: Optional[Path] = None,
    loop_closure: Optional[str] = None,
) -> Tuple[dict, Path]:
    """Write `<slug>.jpg`, `<slug>.credits.json`, and `<slug>.loop.json` for a baked clip.

    Returns `(validated_sidecar_dict, credits_path)`.
    """
    slug = paths.dir.name
    write_thumbnail(paths.thumbnail, thumb_frame, thumb_source=thumb_source)
    pal = list(palette) if palette else extract_palette(thumb_frame)
    sha, nbytes = _lk_sc.fingerprint(paths.video) if paths.video.is_file() else (None, None)

    cr_name = credits_filename(slug)
    cr_path = paths.dir / cr_name
    cr_doc = build_credits_document(slug, rec)
    _write_json_atomic(cr_path, cr_doc)

    flags = _rec.licence_flags(rec.licence, rec.commercial)
    extra = {
        "baked": True,
        "badge": "BAKED",
        "title": rec.title,
        "bake_version": rec.bake_version,
        "recipe_key": rec.recipe_key(),
        "source_recipe": rec.to_dict(),
        "source_live_id": rec.source_live_id,
        "requested_size": list(rec.size),
        "licence": flags["licence"],
        "licence_notes": rec.licence_notes,
        "cc0": flags["cc0"],
        "non_cc0": flags["non_cc0"],
        "commercial": flags["commercial"],
        "non_commercial": flags["non_commercial"],
        "credits_sidecar": cr_name,
        "credits": cr_doc["entries"],
        "private": rec.private,
    }
    prov: Dict[str, Any] = {
        "program": PROGRAM,
        "preset": rec.kind,
        "code_version": str(rec.bake_version),
        "source_name": rec.title,
        "closure_detail": f"baked {rec.kind} scene at {size[0]}x{size[1]} {rec.fps}fps ({codec})",
        "extra": extra,
    }
    prov.update(_lk_sc.origin_fields(rec.origin, _credit_summary(rec)))

    if loop_closure is None:
        if rec.kind == "morph" and rec.params.get("mode") == "ab":
            loop_closure = "none"
        else:
            loop_closure = "exact"

    alpha_mode = "channel" if (rec.alpha and codec == "hap_alpha") else "none"
    tags = list(rec.tags)
    if "baked" not in tags:
        tags.insert(0, "baked")
    if rec.private and "private" not in tags:
        tags.append("private")
    if rec.origin is not None:
        tags = _lk_sc.with_origin_tag(tags, rec.origin)

    sidecar_data = _lk_sc.new_sidecar(
        video=paths.video_name,
        width=size[0],
        height=size[1],
        fps=rec.fps,
        frames=frames,
        beats=rec.beats,
        codec=codec,
        loop_closure=loop_closure,
        alpha=alpha_mode,
        alpha_premultiplied=False,
        seam=seam_info,
        video_sha256=sha,
        video_bytes=nbytes,
        tags=tags,
        palette=pal,
        thumbnail=paths.thumbnail_name,
        provenance=prov,
    )
    saved = _lk_sc.save(paths.sidecar, sidecar_data)
    return saved, cr_path


def is_baked(sidecar_data: dict) -> bool:
    """True when a loopkit sidecar represents a clip baked by `stage.bake`."""
    if not isinstance(sidecar_data, dict):
        return False
    prov = sidecar_data.get("provenance")
    if not isinstance(prov, dict):
        return False
    extra = prov.get("extra")
    if isinstance(extra, dict) and extra.get("baked") is True:
        return True
    return prov.get("program") == PROGRAM


def baked_metadata(sidecar_data: dict, clip_dir: Optional[Path] = None) -> Optional[dict]:
    """Read structured display & provenance metadata for a baked clip, or None if not baked."""
    if not is_baked(sidecar_data):
        return None
    prov = sidecar_data.get("provenance") or {}
    extra = prov.get("extra") if isinstance(prov.get("extra"), dict) else {}
    flags = _rec.licence_flags(extra.get("licence"), extra.get("commercial"))
    cr_name = extra.get("credits_sidecar")
    cr_path = None
    if (
        clip_dir is not None
        and isinstance(cr_name, str)
        and cr_name
        and "\x00" not in cr_name
        and "/" not in cr_name
        and "\\" not in cr_name
        and cr_name not in (".", "..")
        and Path(cr_name).name == cr_name
    ):
        try:
            clip_root = Path(clip_dir).resolve()
            cand = (clip_root / cr_name).resolve()
            if cand != clip_root and cand.is_relative_to(clip_root):
                cr_path = cand
        except (OSError, ValueError):
            cr_path = None
    credits_list = extra.get("credits") if isinstance(extra.get("credits"), list) else []
    if cr_path is not None and cr_path.is_file():
        try:
            doc = json.loads(cr_path.read_text(encoding="utf-8"))
            if isinstance(doc, dict) and isinstance(doc.get("entries"), list):
                credits_list = doc["entries"]
        except (OSError, ValueError):
            pass
    return {
        "baked": True,
        "badge": extra.get("badge") or "BAKED",
        "title": extra.get("title") or prov.get("source_name") or "",
        "bake_version": extra.get("bake_version", _rec.BAKE_VERSION),
        "recipe_key": extra.get("recipe_key"),
        "source_recipe": extra.get("source_recipe"),
        "source_live_id": extra.get("source_live_id"),
        "licence": flags["licence"],
        "licence_notes": extra.get("licence_notes", ""),
        "cc0": flags["cc0"],
        "non_cc0": flags["non_cc0"],
        "commercial": flags["commercial"],
        "non_commercial": flags["non_commercial"],
        "credits_sidecar": cr_name,
        "credits": credits_list,
        "private": bool(extra.get("private") or ("private" in (sidecar_data.get("tags") or ()))),
    }


def find_existing_by_key(library_root, recipe_key: str) -> Optional[str]:
    """Return the slug of an already-baked clip in `library_root` matching `recipe_key` whose video exists."""
    clips_dir = Path(library_root) / _lk_lib.CLIPS_DIR
    if not clips_dir.is_dir() or not recipe_key:
        return None
    for d in sorted(clips_dir.iterdir()):
        if not d.is_dir():
            continue
        sc = d / f"{d.name}.loop.json"
        if not sc.is_file():
            continue
        try:
            data = _lk_sc.load(sc)
        except ValueError:
            continue
        if not is_baked(data):
            continue
        extra = (data.get("provenance") or {}).get("extra") or {}
        if extra.get("recipe_key") == recipe_key and (d / data["video"]).is_file():
            return d.name
    return None
