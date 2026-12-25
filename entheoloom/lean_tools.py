"""`entheoloom lean status` and `entheoloom lean check`: what Lean Mode allows, read from the same profile and capability
gate Stage uses (stage.lean), for the library on disk and for a Lean pack. Read-only: no setting is written, no window
or GPU is opened, and nothing about Lean behaviour changes here.

    lean status [--preset NAME] [--library FOLDER] [--state FOLDER] [--json]
        the saved Lean setting, the preset's budgets, which features are ON / DEGRADED / OFF and why, and each clip and
        3D model's cost class (live-ok / baked-only / unavailable) with the reason. Exit 0.
    lean check [--preset NAME] [--library FOLDER | --pack DIR] [--json]
        the same verdicts as a pass or fail: exit 1 when a clip or model needs baking first, or the pack does not
        verify (manifest and checksums); 0 when everything fits.
"""
import json
from pathlib import Path

USAGE = "entheoloom lean status|check [--preset venue11|lean-generic] [--library FOLDER] [--pack DIR] [--state FOLDER] [--json]"


def _opt(argv, name, default=None):
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default


def library_items(root):
    """(clips, models) of a library folder as the gate reads them, from the sidecars and the models folder."""
    from loopkit import library as _lib
    from stage.meshes import list_models
    root = Path(root)
    clips = []
    if root.is_dir():
        for c in _lib.scan(root).clips:
            d = c.data
            clips.append(dict(id=c.slug, slug=c.slug, width=d.get("width"), height=d.get("height"),
                              frames=d.get("frames"), codec=d.get("codec") or "hap", tags=list(d.get("tags") or []),
                              missing=not (root / c.rel_video).is_file()))
    return clips, list_models(root / "models")


def _saved(state):
    from stage.settings import Settings
    return Settings(Path(state) / "settings.json", log=lambda m: None).get("lean")


def _preset_name(argv, saved):
    name = _opt(argv, "--preset")
    if name:
        return name
    if saved and saved.get("mode") != "off" and saved.get("preset") not in (None, "off"):
        return saved["preset"]
    return "venue11"


def report(argv, default_library, default_state):
    """The status / check data, or raises ValueError for a bad preset."""
    from stage.lean.gate import LIVE_OK, CapabilityGate
    from stage.lean.profile import get_preset
    pack = _opt(argv, "--pack")
    state = Path(_opt(argv, "--state", str(default_state)))
    saved = _saved(state) if state.is_dir() else None
    name = _preset_name(argv, saved)
    profile = get_preset(name)
    lib = Path(pack) / "library" if pack else Path(_opt(argv, "--library", str(default_library)))
    clips, models = library_items(lib)
    gate = CapabilityGate(profile)
    clip_rows = []
    for c in clips:
        e = gate.classify_clip(c, clips).as_dict()
        clip_rows.append(dict(slug=c["slug"], cost=e["cost"], state=e["state"], reason=e.get("reason", ""),
                              baked_alternative=e.get("baked_alternative")))
    model_rows = []
    for m in models:
        e = gate.classify_model(m, clips).as_dict()
        model_rows.append(dict(name=m["name"], cost=e["cost"], state=e["state"], reason=e.get("reason", "")))
    p = profile
    out = dict(saved=saved, checked_preset=p.name, label=p.label, library=str(lib),
               budgets=dict(output_size=list(p.output_size) if p.output_size else None, render_scale=p.render_scale,
                            fps_cap=p.fps_cap, vram_budget_mb=p.vram_budget_mb, max_layers=p.max_layers,
                            max_effects=p.max_effects_per_owner, model_max_triangles=p.model_max_triangles,
                            model_max_texture_px=p.model_max_texture_px, process_memory_mb=p.process_memory_mb),
               features=gate.features(), clips=clip_rows, models=model_rows,
               blocked_effects=sorted(gate.blocked_effects()), blocked_generators=sorted(gate.blocked_generators()))
    if pack:
        from stage.bake import pack as _pack
        out["pack"] = _pack.verify_pack(pack).as_dict()
    out["fits"] = all(r["cost"] == LIVE_OK for r in clip_rows + model_rows) and out.get("pack", {}).get("ok", True)
    return out


def _count(rows):
    n = {}
    for r in rows:
        n[r["cost"]] = n.get(r["cost"], 0) + 1
    return ", ".join(f"{v} {k}" for k, v in sorted(n.items())) or "none"


def _print(d, say, check):
    s = d["saved"]
    say("Saved Lean setting: " + (f"mode {s.get('mode')}, preset {s.get('preset') or 'chosen at start'}" if s
                                  else "none (auto: Stage probes the machine at start)"))
    b = d["budgets"]
    size = "x".join(str(v) for v in b["output_size"]) if b["output_size"] else "unchanged"
    say(f"Checked against: {d['checked_preset']} ({d['label']})")
    say(f"  output {size}, {b['fps_cap'] or 'uncapped'} fps, clip cache {b['vram_budget_mb']} MB, {b['max_layers']} layers, "
        f"{b['max_effects']} effects each, models {b['model_max_triangles']:,} triangles / {b['model_max_texture_px']} px")
    if not check:
        say("Features:")
        for k, v in d["features"].items():
            say(f"  {v['state']:<8} {k:<17} {v.get('reason', '')}")
        if d["blocked_effects"] or d["blocked_generators"]:
            say("  Effects that need baking: " + (", ".join(d["blocked_effects"]) or "none"))
            say("  Generators that need baking: " + (", ".join(d["blocked_generators"]) or "none"))
    say(f"Clips in {d['library']}: {_count(d['clips'])}")
    for r in d["clips"]:
        if r["cost"] != "live-ok":
            alt = f"  -> {r['baked_alternative']}" if r.get("baked_alternative") else ""
            say(f"  {r['cost']:<11} {r['slug']}: {r['reason']}{alt}")
    say(f"3D models: {_count(d['models'])}")
    for r in d["models"]:
        if r["cost"] != "live-ok" or r["state"] != "ON":
            say(f"  {r['cost']:<11} {r['name']}: {r['reason']}")
    if "pack" in d:
        pk = d["pack"]
        say(f"Pack: {'verified' if pk['ok'] else 'FAILED'} ({pk['checked_files']} files, {pk['total_bytes'] / 2 ** 20:.1f} MB)")
        for e in pk["errors"]:
            say(f"  - {e}")
    if check:
        if d["fits"]:
            empty = " (nothing to check: no clips or models found)" if not (d["clips"] or d["models"]) else ""
            say(f"Everything fits {d['checked_preset']}.{empty}")
        else:
            say("Not everything fits. Bake the baked-only items into Lean loops first, e.g.  entheoloom bake model NAME"
                "  or re-import big clips at 480p, then  entheoloom lean-pack --out DIR.")


def main(argv, default_library, default_state, say=print, err=print):
    argv = list(argv)
    if not argv or argv[0] not in ("status", "check"):
        err("Say what to do:  " + USAGE)
        return 2
    sub, rest = argv[0], argv[1:]
    try:
        d = report(rest, default_library, default_state)
    except ValueError as ex:
        err(str(ex))
        return 2
    if "--json" in rest:
        say(json.dumps(d, indent=2))
    else:
        _print(d, say, check=sub == "check")
    if sub == "check":
        return 0 if d["fits"] else 1
    return 0
