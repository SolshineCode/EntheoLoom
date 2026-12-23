"""CLI and Stage engine command validation for `stage.bake` and `entheoloom bake` / `entheoloom lean-pack`.

Subcommands:
  model <name>              bake a 3D model (or camera-move x skin variants) into the library
  fly <name>                bake a fly-through 3D world into the library
  morph <a> <b>             bake A-to-B morph clip(s) into the library
  chapter <show_or_theme>   bake chapter(s) from a themed-show or Stage show JSON
  status                    inspect the persistent bake queue progress
  decimate <in> <out>       decimate a .glb to triangle and texture pixel budgets (pure numpy)
  pack                      build a Lean Pack folder with manifest, checksums, and credits
  verify-pack <dir>         verify a Lean Pack's manifest and SHA-256 checksums
"""
import argparse
import functools
import json
import math
import sys
from pathlib import Path, PureWindowsPath
from typing import List, Optional, Sequence, Tuple

from . import decimate as _dec
from . import pack as _pack
from . import queue as _queue
from . import recipe as _rec
from . import runner as _runner

ENGINE_OPS = ("enqueue", "start", "cancel", "status", "pack", "harvest")


def _validate_safe_rel_path(value, label: str) -> str:
    """Validate that `value` is a safe relative path (no absolute path, drive, null byte, or '..')."""
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"bake pack '{label}' must be a non-empty relative path")
    s = value.strip()
    if s.startswith(("/", "\\")) or ":" in s or Path(s).is_absolute() or PureWindowsPath(s).is_absolute():
        raise ValueError(f"bake pack '{label}' must be a relative path without drive or leading slash: {value!r}")
    parts = [p for p in s.replace("\\", "/").split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"bake pack '{label}' must not contain path traversal: {value!r}")
    return "/".join(parts)


def validate_cmd(c) -> dict:
    """Validate an engine `{"cmd": "bake", "op": ...}` command dict. Raises ValueError on bad input."""
    if not isinstance(c, dict) or c.get("cmd") != "bake":
        raise ValueError("not a bake command")
    op = c.get("op")
    if op not in ENGINE_OPS:
        raise ValueError(f"unknown bake op {op!r}, expected one of {ENGINE_OPS}")
    out: dict = {"cmd": "bake", "op": op}
    if op == "enqueue":
        raw_list = c.get("recipes")
        if raw_list is None and "recipe" in c:
            raw_list = [c["recipe"]]
        if not isinstance(raw_list, list) or not raw_list:
            raise ValueError("bake enqueue requires 'recipe' or a non-empty 'recipes' list")
        out["recipes"] = [_rec.BakeRecipe.from_dict(r).to_dict() for r in raw_list]
        if "budget_bytes" in c:
            b = c["budget_bytes"]
            if isinstance(b, bool) or not isinstance(b, int) or b <= 0:
                raise ValueError("budget_bytes must be a positive whole number")
            out["budget_bytes"] = b
    elif op == "harvest":
        from .job import clean
        out.update(clean(c))
    elif op == "pack":
        out["out"] = _validate_safe_rel_path(c.get("out"), "out")
        for key in ("clips", "models", "shows", "themes"):
            v = c.get(key)
            if v is not None:
                if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                    raise ValueError(f"bake pack '{key}' must be a list of strings")
                if key == "models":
                    out[key] = [_rec._clean_model_name(x) for x in v]
                elif key in ("shows", "themes"):
                    out[key] = [_validate_safe_rel_path(x, key) for x in v]
                else:
                    cleaned = []
                    for x in v:
                        s = x.strip()
                        if not s or "\x00" in s or "/" in s or "\\" in s or ".." in s:
                            raise ValueError(f"bake pack 'clips' contains invalid clip id {x!r}")
                        cleaned.append(s)
                    out[key] = cleaned
        for key in ("budget_bytes", "max_triangles", "max_texture_px"):
            if key in c:
                v = c[key]
                if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                    raise ValueError(f"bake pack '{key}' must be a positive whole number")
                out[key] = v
    return out


def _default_bake_fn():
    """Indirection so tests can substitute a GPU-free fake bake function cleanly."""
    return _runner.bake_one


def _parse_size(text: Optional[str]) -> Optional[Tuple[int, int]]:
    if text is None:
        return None
    parts = str(text).lower().replace(" ", "").split("x")
    if len(parts) != 2:
        raise ValueError(f"size must look like 854x480, got {text!r}")
    try:
        w, h = int(parts[0]), int(parts[1])
    except ValueError:
        raise ValueError(f"size must look like 854x480, got {text!r}") from None
    if w < 4 or h < 4:
        raise ValueError(f"size too small: {w}x{h}")
    return w, h


def _csv(text: Optional[str]) -> List[str]:
    if not text:
        return []
    return [t.strip() for t in str(text).split(",") if t.strip()]


def _parse_skins(text: Optional[str], single: Optional[str]) -> List[Optional[str]]:
    if text:
        out: List[Optional[str]] = []
        for item in str(text).split(","):
            s = item.strip()
            out.append(None if s.lower() in ("", "none", "-") else s)
        return out or [None]
    if single:
        return [single.strip()]
    return [None]


def _common_parent() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--library", default="library", help="loop library folder")
    p.add_argument("--queue", default=None, help="path to persistent bake queue JSON")
    p.add_argument("--json", action="store_true", help="print machine-readable JSON output")
    return p


def _bake_opts_parent() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--preset", default="venue11", choices=sorted(_rec.PRESETS), help="target hardware preset")
    p.add_argument("--size", default=None, help="output size WxH (default from preset)")
    p.add_argument("--fps", type=int, default=None, help="output frame rate (default 30)")
    p.add_argument("--beats", type=float, default=None, help="loop length in beats (default 8)")
    p.add_argument("--bpm", type=float, default=None, help="tempo in BPM (default 120)")
    p.add_argument("--codec", default=None, help="codec: auto, hap, hap_q, hap_alpha, h264_intra")
    p.add_argument("--alpha", action="store_true", help="preserve alpha channel (Hap Alpha)")
    p.add_argument("--tags", default="", help="comma-separated extra tags")
    p.add_argument("--licence", default="", help="licence identifier, e.g. CC0-1.0, CC-BY-4.0, CC-BY-NC-4.0")
    p.add_argument("--licence-notes", default="", help="additional licence notes for credits sidecar")
    p.add_argument("--credit", default="", help="credit/attribution line (written to credits sidecar only)")
    p.add_argument("--origin", default=None, choices=("made", "owned", "external"), help="clip origin")
    p.add_argument("--private", action="store_true", help="mark baked clip private (excluded from Lean Packs)")
    p.add_argument("--budget-gb", type=float, default=4.0, help="library size budget in GB (default 4.0)")
    p.add_argument("--flash-limit", dest="flash_limit", action="store_true", default=False,
                   help="turn the output flash limiter on for the bake (opt-in, as in a live show; default off)")
    p.add_argument("--enqueue-only", action="store_true", help="add items to queue without rendering yet")
    return p


def _build_parser() -> argparse.ArgumentParser:
    common = _common_parent()
    bopts = _bake_opts_parent()
    ap = argparse.ArgumentParser(prog="stage.bake", description="Offline scene baking and Lean Pack bundler")
    sub = ap.add_subparsers(dest="subcmd")

    p_mod = sub.add_parser("model", parents=[common, bopts], help="bake a 3D model (with optional skin/camera variants)")
    p_mod.add_argument("model", help="model name or model:<name>")
    p_mod.add_argument("--skin", default=None, help="single skin clip slug or UUID")
    p_mod.add_argument("--skins", default=None, help="comma-separated skin variants (use 'none' for bare model)")
    p_mod.add_argument("--move", default="orbit", choices=_rec.CAMERA_MOVES, help="single camera move")
    p_mod.add_argument("--moves", default=None, help="comma-separated camera move variants")

    p_fly = sub.add_parser("fly", parents=[common, bopts], help="bake a 3D fly-through world")
    p_fly.add_argument("model", help="model name or model:<name>")
    p_fly.add_argument("--axis", type=int, default=0, choices=(0, 1, 2), help="travel axis: 0=Z, 1=X, 2=Y")
    p_fly.add_argument("--cycles", type=int, default=1, help="segment repeats per loop")
    p_fly.add_argument("--skin", default=None, help="single skin clip slug or UUID")
    p_fly.add_argument("--skins", default=None, help="comma-separated skin variants")
    p_fly.add_argument("--move", default="cruise", choices=_rec.FLY_MOVES, help="single flight move")
    p_fly.add_argument("--moves", default=None, help="comma-separated flight move variants")

    p_morph = sub.add_parser("morph", parents=[common, bopts], help="bake A-to-B morph clip(s)")
    p_morph.add_argument("source_a", nargs="?", default=None, help="first clip/model id")
    p_morph.add_argument("source_b", nargs="?", default=None, help="second clip/model id")
    p_morph.add_argument("--pairs", default=None, help="comma-separated a:b pairs (use a|b if ids contain ':')")
    p_morph.add_argument("--mode", default="roundtrip", choices=_rec.MORPH_MODES, help="roundtrip loop or one-way ab")

    p_ch = sub.add_parser("chapter", parents=[common, bopts], help="bake themed-show or Stage-show chapter(s)")
    p_ch.add_argument("show_file", help="path to themed-show or Stage show JSON file")
    p_ch.add_argument("--chapter", default=None, help="bake only the named chapter/deck")
    p_ch.add_argument("--theme", default=None, help="theme tag/name override")

    p_sc = sub.add_parser("scene", parents=[common], help="captured scenes with depth, full screen: moving blocks, the jaguar in them, the brick transition, neon hands")
    p_sc.add_argument("names", nargs="*", help="which ones (none: list them)")
    p_sc.add_argument("--size", default="small", choices=("small", "hd", "full", "both"), help="small: 852x480 at 30 fps, for Lean Mode, with a set that listens; hd: 1280x720 at 30 fps; full: 1920x1080 at 60 fps; both: small and full")
    p_sc.add_argument("--bpm", type=float, default=120.0)
    p_sc.add_argument("--beats", type=int, default=None, help="whole bars: 4, 8, 16, 32 (default: as each scene is meant)")
    p_sc.add_argument("--models", default=None, help="folder with the 3D models (default: the library's own)")
    p_sc.add_argument("--private", action="store_true", help="never goes into a Lean Pack")
    p_sc.add_argument("--look", default=None, help="for the scene 'look': the Room look's controls as JSON, {\"room_kind\": 2, ...}")

    sub.add_parser("status", parents=[common], help="show bake queue status and progress")

    p_dec = sub.add_parser("decimate", parents=[common], help="decimate a .glb to triangle and texture budgets")
    p_dec.add_argument("src", help="input .glb file")
    p_dec.add_argument("dst", help="output .glb file")
    p_dec.add_argument("--max-triangles", type=int, default=_dec.DEFAULT_MAX_TRIANGLES)
    p_dec.add_argument("--max-texture", type=int, default=_dec.DEFAULT_MAX_TEXTURE_PX)

    p_pack = sub.add_parser("pack", parents=[common], help="bundle chosen scenes into a Lean Pack folder")
    p_pack.add_argument("--out", required=True, help="destination pack folder")
    p_pack.add_argument("--clips", default="", help="comma-separated clip slugs or UUIDs")
    p_pack.add_argument("--models", default="", help="comma-separated model names or model:<name>")
    p_pack.add_argument("--shows", default="", help="comma-separated show JSON paths")
    p_pack.add_argument("--themes", default="", help="comma-separated theme JSON paths")
    p_pack.add_argument("--preset", default="venue11", choices=sorted(_rec.PRESETS),
                        help="target preset (controls default model triangle and texture budgets)")
    p_pack.add_argument("--budget-mb", type=float, default=2048.0, help="pack size budget in MB (default 2048)")
    p_pack.add_argument("--max-triangles", type=int, default=None,
                        help="3D model triangle budget (default from --preset, e.g. 50000 for venue11)")
    p_pack.add_argument("--max-texture", type=int, default=None,
                        help="embedded model texture pixel cap (default from --preset, e.g. 1024 for venue11)")
    p_pack.add_argument("--no-show-deps", action="store_true", help="do not auto-include clips/models referenced by shows")

    p_ver = sub.add_parser("verify-pack", parents=[common], help="verify a Lean Pack's manifest and checksums")
    p_ver.add_argument("pack_dir", help="Lean Pack folder containing manifest.json")
    return ap


def _shared_recipe_kwargs(args) -> dict:
    return {
        "preset": args.preset,
        "size": _parse_size(args.size),
        "fps": args.fps,
        "beats": args.beats,
        "bpm": args.bpm,
        "codec": args.codec,
        "alpha": bool(args.alpha),
        "tags": _csv(args.tags),
        "licence": args.licence,
        "licence_notes": args.licence_notes,
        "credits": [args.credit] if args.credit else None,
        "origin": args.origin,
        "private": bool(args.private),
    }


def _positive_budget_bytes(value: float, unit_bytes: int, flag: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{flag} must be a finite positive number, got {value!r}")
    b = int(round(float(value) * unit_bytes))
    if b <= 0:
        raise ValueError(f"{flag} must be at least 1 byte, got {value!r}")
    return b


def _run_recipes(args, recipes: Sequence[_rec.BakeRecipe]) -> int:
    from stage.lean import profile as _lean_profile

    budget_bytes = _positive_budget_bytes(args.budget_gb, 1024 ** 3, "--budget-gb")
    prof = _lean_profile.PRESETS.get(getattr(args, "preset", ""))
    q = _queue.BakeQueue(args.library, queue_path=args.queue, budget_bytes=budget_bytes, profile=prof)
    q.add(recipes)
    if args.enqueue_only:
        prog = q.progress()
        if args.json:
            print(json.dumps(prog, indent=2))
        else:
            print(f"Queued {len(recipes)} item(s); {prog['pending']} pending in queue.")
        return 0

    def _on_prog(p):
        if not args.json and p.get("current"):
            print(f"[bake] {p['done'] + p['skipped']}/{p['total']} ({p['pct']:.0f}%) rendering {p['current']} ...", flush=True)

    try:
        bake_fn = _default_bake_fn()
        if getattr(args, "flash_limit", False):
            bake_fn = functools.partial(bake_fn, flash_limit=True)   # opt-in only; never forced
        summary = q.run(bake_fn=bake_fn, on_progress=_on_prog, raise_on_budget=True)
    except _queue.BudgetExceededError as ex:
        if args.json:
            print(json.dumps({"error": str(ex), **q.progress()}, indent=2))
        else:
            print(f"Refused (over budget): {ex}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Bake complete: {summary['done']} written, {summary['skipped']} skipped, "
            f"{summary['failed']} failed ({summary['library_bytes'] / (1024 ** 2):.1f} MB / "
            f"{summary['budget_bytes'] / (1024 ** 2):.1f} MB budget)."
        )
    return 1 if summary["failed"] or summary["refused_budget"] else 0


def _parse_morph_pairs(args) -> List[Tuple[str, str]]:
    if args.pairs:
        pairs = []
        for token in _csv(args.pairs):
            if "|" in token:
                a, b = token.split("|", 1)
            elif "->" in token:
                a, b = token.split("->", 1)
            elif ":" in token:
                a, b = token.split(":", 1)
            else:
                raise ValueError(f"bad morph pair {token!r}: use 'a->b' or 'a|b'")
            pairs.append((a.strip(), b.strip()))
        return pairs
    if args.source_a and args.source_b:
        return [(args.source_a, args.source_b)]
    raise ValueError("morph needs two sources (source_a source_b) or --pairs")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    if not args.subcmd:
        ap.print_help()
        return 2

    try:
        if args.subcmd == "model":
            moves = _csv(args.moves) if args.moves else [args.move]
            skins = _parse_skins(args.skins, args.skin)
            recipes = _rec.expand_model_variants(args.model, camera_moves=moves, skins=skins, **_shared_recipe_kwargs(args))
            return _run_recipes(args, recipes)

        if args.subcmd == "fly":
            moves = _csv(args.moves) if args.moves else [args.move]
            skins = _parse_skins(args.skins, args.skin)
            recipes = _rec.expand_fly_variants(
                args.model, axis=args.axis, fly_moves=moves, skins=skins, cycles=args.cycles, **_shared_recipe_kwargs(args)
            )
            return _run_recipes(args, recipes)

        if args.subcmd == "morph":
            pairs = _parse_morph_pairs(args)
            recipes = _rec.expand_morph_pairs(pairs, mode=args.mode, **_shared_recipe_kwargs(args))
            return _run_recipes(args, recipes)

        if args.subcmd == "chapter":
            data = json.loads(Path(args.show_file).read_text(encoding="utf-8"))
            recipes = _rec.chapters_from_show(data, chapter_name=args.chapter, theme=args.theme, **_shared_recipe_kwargs(args))
            if not recipes:
                print("No matching chapters found.", file=sys.stderr)
                return 2
            return _run_recipes(args, recipes)

        if args.subcmd == "scene":
            from . import harvest as _hv
            if not args.names:
                for k, s in _hv.SCENES.items():
                    print(f"{k:22s} {s['title']}, {s['beats']} beats")
                return 0
            look = json.loads(args.look) if args.look else None
            wrong = [n for n in args.names if n not in _hv.SCENES and not (n == _hv.LOOK and look)]
            if wrong:
                print(f"there is no scene {wrong[0]!r}; without a name they are listed", file=sys.stderr)
                return 2
            for n in args.names:
                _hv.harvest(n, args.library, sizes=("small", "full") if args.size == "both" else (args.size,), bpm=args.bpm, beats=args.beats, models_dir=args.models, private=args.private, look=look)
            return 0

        if args.subcmd == "status":
            q = _queue.BakeQueue(args.library, queue_path=args.queue)
            prog = q.progress()
            if args.json:
                print(json.dumps(prog, indent=2))
            else:
                print(
                    f"Queue: {prog['done']} done, {prog['skipped']} skipped, {prog['pending']} pending, "
                    f"{prog['failed']} failed, {prog['refused_budget']} over-budget ({prog['total']} total)."
                )
            return 0

        if args.subcmd == "decimate":
            res = _dec.decimate_glb_file(args.src, args.dst, max_triangles=args.max_triangles, max_texture_px=args.max_texture)
            if args.json:
                print(json.dumps(res.summary(), indent=2))
            else:
                print(
                    f"Decimated {res.original_triangles:,} -> {res.final_triangles:,} triangles, "
                    f"{res.resized_textures}/{res.original_textures} textures resized, "
                    f"{res.original_bytes // 1024} KB -> {res.final_bytes // 1024} KB."
                )
            return 0

        if args.subcmd == "pack":
            budget_bytes = _positive_budget_bytes(args.budget_mb, 1024 ** 2, "--budget-mb")
            res = _pack.build_pack(
                args.library,
                args.out,
                clips=_csv(args.clips),
                models=_csv(args.models),
                shows=_csv(args.shows),
                themes=_csv(args.themes),
                preset=args.preset,
                budget_bytes=budget_bytes,
                max_triangles=args.max_triangles,
                max_texture_px=args.max_texture,
                include_show_deps=not args.no_show_deps,
            )
            if args.json:
                print(json.dumps(res.as_dict(), indent=2))
            else:
                print(
                    f"Lean Pack ready: {res.assets_count} asset(s), {res.files_written} file(s), "
                    f"{res.total_bytes / (1024 ** 2):.2f} MB / {res.budget_bytes / (1024 ** 2):.2f} MB budget."
                )
                if res.excluded_private:
                    print(f"Excluded {len(res.excluded_private)} private item(s).")
            return 0

        if args.subcmd == "verify-pack":
            ver = _pack.verify_pack(args.pack_dir)
            if args.json:
                print(json.dumps(ver.as_dict(), indent=2))
            else:
                if ver.ok:
                    print(f"OK: {ver.checked_files} file(s) verified ({ver.total_bytes / (1024 ** 2):.2f} MB).")
                else:
                    print("FAILED:", file=sys.stderr)
                    for e in ver.errors:
                        print(f"  - {e}", file=sys.stderr)
            return 0 if ver.ok else 1

    except (_pack.PackBudgetError, _queue.BudgetExceededError, ValueError, OSError) as ex:
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "error": str(ex)}, indent=2))
        else:
            print(f"Error: {ex}", file=sys.stderr)
        return 1

    return 2
