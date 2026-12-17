"""Lean Pack bundler and verifier: package chosen scenes for a Lean target machine within a size budget.

Bundles baked clips, skins, ordinary loops, decimated `.glb` models (reduced to triangle and texture budgets while
keeping skin UVs), credits sidecars, and show/theme files into a portable folder with `manifest.json`, SHA-256
checksums, `CREDITS.json`, and `CREDITS.txt`.

Non-commercial and non-CC0 assets are explicitly flagged in the manifest and their credits sidecars always travel
with them. Files marked private by the user (by tag, user tag, sidecar field, `.private` marker file, `privacy.json`,
or explicit exclusion list) are never copied into the pack and never listed in the manifest.
"""
import hashlib
import json
import shutil
import sqlite3
import tempfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from loopkit import library as _lk_lib
from loopkit import sidecar as _lk_sc
from stage import meshes as _meshes
from stage.lean import budgets as _lean_budgets

from . import decimate as _dec
from . import library_entry as _entry
from . import recipe as _rec

PACK_FORMAT = "entheoloom-lean-pack"
PACK_VERSION = 1
DEFAULT_PACK_BUDGET_BYTES = 2 * 1024 ** 3  # 2 GB default pack budget


class PackBudgetError(RuntimeError):
    """Raised when the chosen assets exceed the Lean Pack size budget."""


@dataclass(frozen=True)
class PackResult:
    ok: bool
    out_dir: Path
    total_bytes: int
    budget_bytes: int
    files_written: int
    assets_count: int
    decimated_models: int
    excluded_private: Tuple[str, ...] = ()
    warnings: Tuple[str, ...] = ()
    manifest_path: Optional[Path] = None

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "total_bytes": self.total_bytes,
            "budget_bytes": self.budget_bytes,
            "files_written": self.files_written,
            "assets_count": self.assets_count,
            "decimated_models": self.decimated_models,
            "excluded_private": list(self.excluded_private),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    checked_files: int
    total_bytes: int
    errors: Tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "checked_files": self.checked_files,
            "total_bytes": self.total_bytes,
            "errors": list(self.errors),
        }


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path, chunk: int = 1 << 20) -> Tuple[str, int]:
    h, n = hashlib.sha256(), 0
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
            n += len(b)
    return h.hexdigest(), n


def _fmt_mb(nbytes: int) -> str:
    return f"{nbytes / (1024 ** 2):.2f} MB"


def _load_privacy_list(library_root: Path) -> Set[str]:
    """Read optional `privacy.json` or `.private.json` in `library_root` (no regex, exact string set)."""
    found: Set[str] = set()
    for fname in ("privacy.json", ".private.json"):
        p = library_root / fname
        if not p.is_file():
            continue
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        items = raw if isinstance(raw, list) else (raw.get("private") if isinstance(raw, dict) else [])
        if isinstance(items, list):
            for x in items:
                if isinstance(x, str) and x.strip():
                    found.add(x.strip().lower())
    return found


def _load_db_private_ids(library_root: Path) -> Set[str]:
    """Read clip IDs tagged `private` in `<library>/.stage/index.sqlite` user tags, if that DB exists."""
    db = library_root / ".stage" / "index.sqlite"
    if not db.is_file():
        return set()
    con = None
    try:
        con = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True, timeout=2)
        rows = con.execute("SELECT clip_id FROM user_tag WHERE LOWER(tag) = 'private'").fetchall()
        return {str(r[0]).lower() for r in rows if r and r[0]}
    except sqlite3.Error:
        return set()
    finally:
        if con is not None:
            try:
                con.close()
            except sqlite3.Error:
                pass


def _clip_is_private(clip: _lk_lib.Clip, clip_dir: Path, priv_set: Set[str]) -> bool:
    slug_l = clip.slug.lower()
    cid_l = str(clip.data.get("id") or "").lower()
    if slug_l in priv_set or cid_l in priv_set:
        return True
    if (clip_dir / ".private").exists():
        return True
    if clip.data.get("private") is True:
        return True
    tags = [str(t).lower() for t in (clip.data.get("tags") or ())]
    if "private" in tags:
        return True
    extra = (clip.data.get("provenance") or {}).get("extra")
    if isinstance(extra, dict) and extra.get("private") is True:
        return True
    cr_file = clip_dir / _entry.credits_filename(clip.slug)
    if cr_file.is_file():
        try:
            cr = json.loads(cr_file.read_text(encoding="utf-8"))
            if isinstance(cr, dict) and cr.get("private") is True:
                return True
        except (OSError, ValueError):
            pass
    return False


def _is_within(path: Path, root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root.resolve())
    except (OSError, RuntimeError, ValueError):
        return False


def _model_meta_and_private(models_dir: Path, name: str, priv_set: Set[str]) -> Tuple[dict, bool]:
    low = name.lower()
    is_priv = low in priv_set or f"model:{low}" in priv_set
    if (models_dir / f"{name}.private").exists() or (models_dir / f"{name}.glb.private").exists():
        is_priv = True
    meta: dict = {}
    for suffix in (".credits.json", ".meta.json"):
        p = models_dir / f"{name}{suffix}"
        if p.is_file() and _is_within(p, models_dir):
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    if raw.get("private") is True:
                        is_priv = True
                    if not meta:
                        meta = raw
            except (OSError, ValueError):
                pass
    return meta, is_priv


def _json_file_is_private(path: Path, data: Any, priv_set: Set[str]) -> bool:
    if path.name.lower() in priv_set or path.stem.lower() in priv_set:
        return True
    if path.with_suffix(".private").exists() or path.with_name(path.name + ".private").exists():
        return True
    if isinstance(data, dict) and data.get("private") is True:
        return True
    return False


def _extract_json_deps(data: Any) -> Tuple[List[str], List[str]]:
    """Return `(clip_refs, model_names)` referenced by a Stage show JSON or themed-show JSON."""
    clips: List[str] = []
    models: List[str] = []

    def _add_ref(ref):
        if not isinstance(ref, str) or not ref.strip():
            return
        r = ref.strip()
        if r.startswith(_meshes.PREFIX):
            name = _meshes.model_name(r)
            if name and name not in models:
                models.append(name)
        elif not r.startswith(("gen:", "live:")):
            if r not in clips:
                clips.append(r)

    if not isinstance(data, dict):
        return clips, models

    # Stage show JSON (`decks[].slots{}`)
    for deck in data.get("decks") or ():
        if not isinstance(deck, dict):
            continue
        slots = deck.get("slots") or {}
        if isinstance(slots, dict):
            for slot in slots.values():
                if not isinstance(slot, dict):
                    continue
                clip = slot.get("clip")
                if isinstance(clip, dict):
                    _add_ref(clip.get("id"))
                skin = slot.get("skin")
                if isinstance(skin, dict):
                    _add_ref(skin.get("id"))
                elif isinstance(skin, str):
                    _add_ref(skin)

    # Themed-show JSON (`chapters[].scenes[]`)
    for ch in data.get("chapters") or ():
        if not isinstance(ch, dict):
            continue
        for sc in ch.get("scenes") or ():
            if not isinstance(sc, dict):
                continue
            for cid in sc.get("clips") or ():
                _add_ref(cid)
            for lyr in sc.get("layers") or ():
                if isinstance(lyr, dict):
                    _add_ref(lyr.get("clip_id"))
                    _add_ref(lyr.get("skin"))

    return clips, models


def _clip_licence_and_credits(clip: _lk_lib.Clip, clip_dir: Path) -> Tuple[dict, List[dict], Optional[dict]]:
    """Read licence flags, normalized credit entries, and raw credits doc (if on disk) for a library clip."""
    cr_path = clip_dir / _entry.credits_filename(clip.slug)
    cr_doc = None
    if cr_path.is_file() and _is_within(cr_path, clip_dir):
        try:
            raw = json.loads(cr_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cr_doc = raw
        except (OSError, ValueError):
            cr_doc = None

    prov = clip.data.get("provenance") or {}
    extra = prov.get("extra") if isinstance(prov.get("extra"), dict) else {}

    lic = ""
    comm = None
    notes = ""
    entries: List[dict] = []

    if cr_doc is not None:
        lic = str(cr_doc.get("licence") or cr_doc.get("license") or "")
        comm = cr_doc.get("commercial") if isinstance(cr_doc.get("commercial"), bool) else None
        notes = str(cr_doc.get("licence_notes") or "")
        entries = _rec.normalize_credits(cr_doc.get("entries"))
    else:
        lic = str(extra.get("licence") or extra.get("license") or "")
        comm = extra.get("commercial") if isinstance(extra.get("commercial"), bool) else None
        notes = str(extra.get("licence_notes") or "")
        entries = _rec.normalize_credits(extra.get("credits"))
        if not entries and prov.get("credit"):
            entries = _rec.normalize_credits([{
                "asset": f"clip:{clip.slug}",
                "author": prov["credit"],
                "licence": lic,
                "commercial": comm,
            }])

    flags = _rec.licence_flags(lic, comm)
    flags["licence_notes"] = notes
    return flags, entries, cr_doc


def _render_credits_txt(assets: List[dict]) -> str:
    lines = [
        "EntheoLoom Lean Pack - Asset Credits & Licences",
        "",
    ]
    for a in assets:
        if not (a.get("non_cc0") or a.get("non_commercial") or a.get("credits")):
            continue
        markers = []
        if a.get("non_commercial"):
            markers.append("NON-COMMERCIAL")
        if a.get("non_cc0"):
            markers.append("NON-CC0")
        tag_str = f" [{', '.join(markers)}]" if markers else ""
        lines.append(f"- {a['id']} ({a['kind']}): licence={a['licence']}{tag_str}")
        if a.get("licence_notes"):
            lines.append(f"  notes: {a['licence_notes']}")
        for c in a.get("credits") or ():
            parts = [p for p in (c.get("author"), c.get("source"), c.get("licence"), c.get("notes")) if p]
            if parts:
                lines.append("  credit: " + " | ".join(parts))
        if a.get("credits_file"):
            lines.append(f"  sidecar: {a['credits_file']}")
    lines.append("")
    return "\n".join(lines)


def build_pack(
    library_root,
    out_dir,
    *,
    clips: Sequence[str] = (),
    models: Sequence[str] = (),
    shows: Sequence[Any] = (),
    themes: Sequence[Any] = (),
    preset: str = "venue11",
    budget_bytes: int = DEFAULT_PACK_BUDGET_BYTES,
    max_triangles: Optional[int] = None,
    max_texture_px: Optional[int] = None,
    include_show_deps: bool = True,
    private_ids: Iterable[str] = (),
) -> PackResult:
    """Bundle chosen scenes into `out_dir` with manifest, checksums, decimated models, and credits sidecars.

    Uses `stage.lean.budgets.profile_model_budgets(preset)` when `max_triangles` / `max_texture_px` are omitted.
    Raises `PackBudgetError` if the pack exceeds `budget_bytes`, leaving no partial manifest behind.
    """
    if isinstance(budget_bytes, bool) or not isinstance(budget_bytes, int) or budget_bytes <= 0:
        raise ValueError(f"budget_bytes must be a positive whole number, got {budget_bytes!r}")
    def_tris, def_tex = _lean_budgets.profile_model_budgets(preset)
    max_triangles = def_tris if max_triangles is None else max_triangles
    max_texture_px = def_tex if max_texture_px is None else max_texture_px

    lib_root = Path(library_root)
    dest_dir = Path(out_dir)
    lib_real = lib_root.resolve()
    dest_real = dest_dir.resolve()
    if dest_real == dest_real.parent:
        raise ValueError(f"out_dir cannot be a filesystem root: {out_dir!r}")
    if dest_real == lib_real or lib_real.is_relative_to(dest_real):
        raise ValueError(f"out_dir cannot equal or contain library_root: {out_dir!r}")
    models_dir = lib_root / "models"

    priv_set = _load_privacy_list(lib_root) | _load_db_private_ids(lib_root)
    for pid in private_ids or ():
        if isinstance(pid, str) and pid.strip():
            priv_set.add(pid.strip().lower())

    scan = _lk_lib.scan(lib_root)
    by_slug: Dict[str, _lk_lib.Clip] = {c.slug: c for c in scan.clips}
    by_id: Dict[str, _lk_lib.Clip] = {c.data["id"]: c for c in scan.clips}

    want_clips: List[str] = list(clips or ())
    want_models: List[str] = []
    for m in models or ():
        if isinstance(m, str) and m.strip():
            try:
                name = _rec._clean_model_name(m)
            except ValueError as ex:
                raise ValueError(f"invalid model name {m!r}: {ex}") from None
            if name not in want_models:
                want_models.append(name)

    excluded_private: List[str] = []
    warnings: List[str] = []

    # Parse show & theme files first, filtering private ones and gathering referenced dependencies
    parsed_shows: List[Tuple[Path, bytes]] = []
    for sp in shows or ():
        p = Path(sp)
        if not p.is_file():
            warnings.append(f"show not found: {p.name}")
            continue
        raw_bytes = p.read_bytes()
        try:
            data = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            warnings.append(f"show unreadable: {p.name}")
            continue
        if _json_file_is_private(p, data, priv_set):
            excluded_private.append(f"show:{p.name}")
            continue
        parsed_shows.append((p, raw_bytes))
        if include_show_deps:
            c_refs, m_refs = _extract_json_deps(data)
            for cr in c_refs:
                if cr not in want_clips:
                    want_clips.append(cr)
            for mr in m_refs:
                if mr not in want_models:
                    want_models.append(mr)

    parsed_themes: List[Tuple[Path, bytes]] = []
    for tp in themes or ():
        p = Path(tp)
        if not p.is_file():
            warnings.append(f"theme not found: {p.name}")
            continue
        raw_bytes = p.read_bytes()
        try:
            data = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            warnings.append(f"theme unreadable: {p.name}")
            continue
        if _json_file_is_private(p, data, priv_set):
            excluded_private.append(f"theme:{p.name}")
            continue
        parsed_themes.append((p, raw_bytes))
        if include_show_deps:
            c_refs, m_refs = _extract_json_deps(data)
            for cr in c_refs:
                if cr not in want_clips:
                    want_clips.append(cr)
            for mr in m_refs:
                if mr not in want_models:
                    want_models.append(mr)

    # Resolve clips (including skin references of baked clips)
    resolved_clips: Dict[str, _lk_lib.Clip] = {}
    queue_refs = list(want_clips)
    seen_refs: Set[str] = set()
    while queue_refs:
        ref = queue_refs.pop(0)
        if not isinstance(ref, str) or not ref.strip() or ref in seen_refs:
            continue
        seen_refs.add(ref)
        clip = by_slug.get(ref) or by_id.get(ref)
        if clip is None:
            warnings.append(f"clip not found: {ref}")
            continue
        clip_dir = lib_root / _lk_lib.CLIPS_DIR / clip.slug
        if _clip_is_private(clip, clip_dir, priv_set):
            tag = f"clip:{clip.slug}"
            if tag not in excluded_private:
                excluded_private.append(tag)
            continue
        if clip.slug in resolved_clips:
            continue
        resolved_clips[clip.slug] = clip
        # Pull skin dependency from baked recipe if present
        extra = (clip.data.get("provenance") or {}).get("extra")
        if isinstance(extra, dict) and isinstance(extra.get("source_recipe"), dict):
            sk = (extra["source_recipe"].get("params") or {}).get("skin")
            if isinstance(sk, str) and sk and sk not in seen_refs:
                queue_refs.append(sk)

    # Build in a staging directory beside dest_dir so budget failures leave nothing corrupt
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=".lean-pack-", dir=dest_dir.parent))
    files_meta: List[dict] = []
    assets_meta: List[dict] = []
    running_bytes = 0
    decimated_models = 0

    def _add_bytes(rel_posix: str, data: bytes, kind: str) -> dict:
        nonlocal running_bytes
        target = _safe_rel(stage_dir, rel_posix)
        if target is None:
            raise ValueError(f"unsafe pack destination path: {rel_posix!r}")
        n = len(data)
        if running_bytes + n > budget_bytes:
            raise PackBudgetError(
                f"lean pack budget exceeded at {rel_posix}: "
                f"{_fmt_mb(running_bytes + n)} exceeds budget {_fmt_mb(budget_bytes)}"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        running_bytes += n
        rec = {"path": rel_posix, "sha256": _sha256_bytes(data), "bytes": n, "kind": kind}
        files_meta.append(rec)
        return rec

    def _add_file(rel_posix: str, src: Path, kind: str) -> dict:
        nonlocal running_bytes
        target = _safe_rel(stage_dir, rel_posix)
        if target is None:
            raise ValueError(f"unsafe pack destination path: {rel_posix!r}")
        n = src.stat().st_size
        if running_bytes + n > budget_bytes:
            raise PackBudgetError(
                f"lean pack budget exceeded at {rel_posix}: "
                f"{_fmt_mb(running_bytes + n)} exceeds budget {_fmt_mb(budget_bytes)}"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
        sha, actual = _sha256_file(target)
        running_bytes += actual
        rec = {"path": rel_posix, "sha256": sha, "bytes": actual, "kind": kind}
        files_meta.append(rec)
        return rec

    try:
        # 1. Clips (baked clips, skins, ordinary loops) + sidecars + thumbnails + credits
        for slug in sorted(resolved_clips):
            clip = resolved_clips[slug]
            clip_dir = lib_root / _lk_lib.CLIPS_DIR / slug
            rel_base = f"library/clips/{slug}"
            baked = _entry.is_baked(clip.data)
            v_kind = "baked_clip" if baked else "clip"

            _add_file(f"{rel_base}/{clip.data['video']}", clip_dir / clip.data["video"], v_kind)
            _add_file(f"{rel_base}/{slug}.loop.json", clip_dir / f"{slug}.loop.json", "sidecar")
            thumb_name = clip.data.get("thumbnail")
            if isinstance(thumb_name, str) and thumb_name and "/" not in thumb_name and "\\" not in thumb_name and "\x00" not in thumb_name:
                thumb_path = clip_dir / thumb_name
                if thumb_path.is_file():
                    if _is_within(thumb_path, clip_dir):
                        _add_file(f"{rel_base}/{thumb_name}", thumb_path, "thumbnail")
                    else:
                        warnings.append(f"thumbnail resolves outside clip directory, skipped: {slug}/{thumb_name}")

            flags, entries, cr_doc = _clip_licence_and_credits(clip, clip_dir)
            cr_rel: Optional[str] = None
            cr_name = _entry.credits_filename(slug)
            cr_src = clip_dir / cr_name
            if cr_src.is_file() and _is_within(cr_src, clip_dir):
                _add_file(f"{rel_base}/{cr_name}", cr_src, "credits")
                cr_rel = f"{rel_base}/{cr_name}"
            elif flags["non_cc0"] or flags["non_commercial"] or entries:
                synth = {
                    "format": _entry.CREDITS_FORMAT,
                    "version": _entry.CREDITS_VERSION,
                    "slug": slug,
                    "title": (clip.data.get("provenance") or {}).get("source_name") or slug,
                    "baked": baked,
                    "licence": flags["licence"],
                    "licence_notes": flags["licence_notes"],
                    "cc0": flags["cc0"],
                    "non_cc0": flags["non_cc0"],
                    "commercial": flags["commercial"],
                    "non_commercial": flags["non_commercial"],
                    "entries": entries,
                }
                _add_bytes(f"{rel_base}/{cr_name}", (json.dumps(synth, indent=2) + "\n").encode("utf-8"), "credits")
                cr_rel = f"{rel_base}/{cr_name}"

            assets_meta.append({
                "id": clip.data["id"],
                "slug": slug,
                "kind": v_kind,
                "path": f"{rel_base}/{clip.data['video']}",
                "baked": baked,
                "licence": flags["licence"],
                "licence_notes": flags["licence_notes"],
                "cc0": flags["cc0"],
                "non_cc0": flags["non_cc0"],
                "commercial": flags["commercial"],
                "non_commercial": flags["non_commercial"],
                "credits_file": cr_rel,
                "credits": entries,
            })

        # 2. 3D Models (decimated to triangle & texture budgets, keeping skin UVs)
        for name in sorted(set(want_models)):
            glb_path = models_dir / f"{name}.glb"
            if not glb_path.is_file():
                warnings.append(f"model not found: {name}")
                continue
            if not _is_within(glb_path, models_dir):
                raise ValueError(f"model source resolves outside models directory: {name!r}")
            m_meta, is_priv = _model_meta_and_private(models_dir, name, priv_set)
            if is_priv:
                excluded_private.append(f"model:{name}")
                continue
            dec_res = _dec.decimate_glb(glb_path, max_triangles=max_triangles, max_texture_px=max_texture_px)
            if dec_res.decimated:
                decimated_models += 1
            rel_glb = f"library/models/{name}.glb"
            _add_bytes(rel_glb, dec_res.data, "model")

            lic = str(m_meta.get("licence") or m_meta.get("license") or "")
            comm = m_meta.get("commercial") if isinstance(m_meta.get("commercial"), bool) else None
            flags = _rec.licence_flags(lic, comm)
            flags["licence_notes"] = str(m_meta.get("licence_notes") or "")
            entries = _rec.normalize_credits(m_meta.get("entries") or m_meta.get("credits"))
            cr_rel = None
            src_cr = models_dir / f"{name}.credits.json"
            if src_cr.is_file() and _is_within(src_cr, models_dir):
                cr_rel = f"library/models/{name}.credits.json"
                _add_file(cr_rel, src_cr, "credits")
            elif flags["non_cc0"] or flags["non_commercial"] or entries:
                cr_rel = f"library/models/{name}.credits.json"
                synth = {
                    "format": _entry.CREDITS_FORMAT,
                    "version": _entry.CREDITS_VERSION,
                    "asset": f"model:{name}",
                    "licence": flags["licence"],
                    "licence_notes": flags["licence_notes"],
                    "cc0": flags["cc0"],
                    "non_cc0": flags["non_cc0"],
                    "commercial": flags["commercial"],
                    "non_commercial": flags["non_commercial"],
                    "entries": entries,
                }
                _add_bytes(cr_rel, (json.dumps(synth, indent=2) + "\n").encode("utf-8"), "credits")

            assets_meta.append({
                "id": f"model:{name}",
                "slug": name,
                "kind": "model",
                "path": rel_glb,
                "baked": False,
                "licence": flags["licence"],
                "licence_notes": flags["licence_notes"],
                "cc0": flags["cc0"],
                "non_cc0": flags["non_cc0"],
                "commercial": flags["commercial"],
                "non_commercial": flags["non_commercial"],
                "credits_file": cr_rel,
                "credits": entries,
                "decimation": dec_res.summary(),
            })

        # 3. Show and theme files (disambiguate colliding basenames case-insensitively)
        def _unique_rel(folder: str, name: str, used: Set[str]) -> str:
            stem, suffix = Path(name).stem, Path(name).suffix
            cand, idx = name, 2
            while cand.lower() in used:
                cand = f"{stem}-{idx}{suffix}"
                idx += 1
            used.add(cand.lower())
            return f"{folder}/{cand}"

        used_shows: Set[str] = set()
        for p, raw_bytes in parsed_shows:
            _add_bytes(_unique_rel("shows", p.name, used_shows), raw_bytes, "show")
        used_themes: Set[str] = set()
        for p, raw_bytes in parsed_themes:
            _add_bytes(_unique_rel("themes", p.name, used_themes), raw_bytes, "theme")

        # 4. Pack-level CREDITS.json & CREDITS.txt
        credits_doc = {
            "format": _entry.CREDITS_FORMAT,
            "version": _entry.CREDITS_VERSION,
            "pack_format": PACK_FORMAT,
            "assets": [
                {
                    "id": a["id"],
                    "kind": a["kind"],
                    "licence": a["licence"],
                    "licence_notes": a["licence_notes"],
                    "cc0": a["cc0"],
                    "non_cc0": a["non_cc0"],
                    "commercial": a["commercial"],
                    "non_commercial": a["non_commercial"],
                    "credits_file": a["credits_file"],
                    "credits": a["credits"],
                }
                for a in assets_meta
            ],
        }
        _add_bytes("CREDITS.json", (json.dumps(credits_doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8"), "credits")
        _add_bytes("CREDITS.txt", _render_credits_txt(assets_meta).encode("utf-8"), "credits")

        # 5. manifest.json (check total including manifest itself)
        manifest = {
            "format": PACK_FORMAT,
            "version": PACK_VERSION,
            "preset": preset,
            "budget_bytes": budget_bytes,
            "total_bytes": running_bytes,
            "max_triangles": max_triangles,
            "max_texture_px": max_texture_px,
            "summary": {
                "assets": len(assets_meta),
                "files": len(files_meta),
                "decimated_models": decimated_models,
                "non_cc0_assets": sum(1 for a in assets_meta if a["non_cc0"]),
                "non_commercial_assets": sum(1 for a in assets_meta if a["non_commercial"]),
            },
            "assets": assets_meta,
            "files": files_meta,
            "warnings": warnings,
        }
        m_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        if running_bytes + len(m_bytes) > budget_bytes:
            raise PackBudgetError(
                f"lean pack budget exceeded by manifest: "
                f"{_fmt_mb(running_bytes + len(m_bytes))} exceeds budget {_fmt_mb(budget_bytes)}"
            )
        manifest["total_bytes"] = running_bytes + len(m_bytes)
        m_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        (stage_dir / "manifest.json").write_bytes(m_bytes)
        total_bytes = running_bytes + len(m_bytes)

        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        shutil.move(str(stage_dir), str(dest_dir))
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    return PackResult(
        ok=True,
        out_dir=dest_dir,
        total_bytes=total_bytes,
        budget_bytes=budget_bytes,
        files_written=len(files_meta),
        assets_count=len(assets_meta),
        decimated_models=decimated_models,
        excluded_private=tuple(excluded_private),
        warnings=tuple(warnings),
        manifest_path=dest_dir / "manifest.json",
    )


def _safe_rel(pack_root: Path, rel: str) -> Optional[Path]:
    if not isinstance(rel, str) or not rel or "\x00" in rel or rel.startswith(("/", "\\")) or "\\" in rel or ":" in rel:
        return None
    p = PurePosixPath(rel)
    if not p.parts or any(part in ("..", ".", "") for part in p.parts):
        return None
    try:
        full = (pack_root / Path(*p.parts)).resolve()
        if not full.is_relative_to(pack_root.resolve()):
            return None
    except (OSError, RuntimeError, ValueError):
        return None
    return full


def verify_pack(pack_dir) -> VerifyResult:
    """Verify every file listed in `<pack_dir>/manifest.json` against its size and SHA-256 checksum."""
    root = Path(pack_dir)
    m_path = root / "manifest.json"
    if not m_path.is_file():
        return VerifyResult(False, 0, 0, ("manifest.json is missing",))
    try:
        m = json.loads(m_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as ex:
        return VerifyResult(False, 0, 0, (f"manifest.json unreadable: {ex}",))
    if not isinstance(m, dict) or m.get("format") != PACK_FORMAT or not isinstance(m.get("files"), list):
        return VerifyResult(False, 0, 0, ("not a valid EntheoLoom Lean Pack manifest",))

    errors: List[str] = []
    checked = 0
    total = m_path.stat().st_size
    seen_paths: Set[str] = set()
    for entry in m["files"]:
        if not isinstance(entry, dict):
            errors.append("malformed file entry in manifest")
            continue
        rel = entry.get("path")
        full = _safe_rel(root, rel)
        if full is None:
            errors.append(f"unsafe file path in manifest: {rel!r}")
            continue
        key = rel.lower()
        if key in seen_paths:
            errors.append(f"duplicate file path in manifest: {rel}")
            continue
        seen_paths.add(key)
        if not full.is_file():
            errors.append(f"missing file: {rel}")
            continue
        sha, nbytes = _sha256_file(full)
        total += nbytes
        if nbytes != entry.get("bytes"):
            errors.append(f"size mismatch for {rel}: expected {entry.get('bytes')}, got {nbytes}")
        elif sha != entry.get("sha256"):
            errors.append(f"checksum mismatch for {rel}")
        else:
            checked += 1

    budget = m.get("budget_bytes")
    if budget is not None:
        if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
            errors.append(f"invalid budget_bytes in manifest: {budget!r}")
        elif total > budget:
            errors.append(f"pack exceeds its own budget ({total} > {budget} bytes)")

    return VerifyResult(not errors, checked, total, tuple(errors))
