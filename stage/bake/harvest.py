"""The captured scenes: whole pictures with depth, for any flat screen or projector, as loops in the library (stage.bake.scene draws them).

    entheoloom bake scene blocks-front hands ... --size full|small|both

A scene is kept as one clip (`whole`), and in the small size also as a set (stage.loopsets): a calm base, and a layer of light that follows the bass of
the live music. What moves in the pictures is on the beat; what gets brighter really listens. Nothing measured in a real room is in them."""
import json
from pathlib import Path

from .. import loopsets as LS
from . import recipe as R
from . import runner
from .flashes import Meter

JAGUAR = "jaguar_painted"
CREDIT = dict(name="EntheoLoom", role="scene, made with EntheoLoom's own shaders and models", licence="CC BY-SA 4.0")
SIZES = dict(full=((1920, 1080), 60), hd=((1280, 720), 30), small=((852, 480), 30))
END = dict(full="", hd="-hd", small="-small")
_B = ("blocks", "depth", "3d")


def _blocks(title, room, model="", colours=0.0, beats=16, tags=()):
    return dict(title=title, beats=beats, scene=dict(scene="blocks", room=room, model=model, colours=colours), tags=_B + tuple(tags), parts=("base", "accent"))


def _bricks(title, model="", colours=0.0, tags=(), calm=False):
    """calm: twice as long, fewer and larger blocks, which keep near the wall's own light while they fly: the one to use."""
    return dict(title=title, beats=16 if calm else 8, scene=dict(scene="wipe", model=model, colours=colours, calm=calm), tags=_B + ("transition",) + tuple(tags) + (("calm",) if calm else ("fast",)), parts=())


def _turning(title, model="", colours=0.0, tags=(), way="front"):
    """Every point of the picture changes once in and once out: the transition that does not flicker."""
    return dict(title=title, beats=16, scene=dict(scene="turn", model=model, colours=colours, calm=True, way=way), tags=_B + ("transition", "calm") + tuple(tags), parts=())


def _facing(scene):
    """The same with a head that keeps looking at the viewer: the ones to use."""
    return dict(scene, title=scene["title"] + ", Faces You", scene=dict(scene["scene"], facing=True), tags=scene["tags"] + ("facing",))


SCENES = {
    "blocks-front": _blocks("Moving Blocks, Wall", "front", beats=8),
    "blocks-corner": _blocks("Moving Blocks, Room Corner", "corner", beats=8),
    "blocks-corner-calm": dict(_blocks("Moving Blocks, Room Corner, Calm", "corner", beats=8, tags=("calm",)), scene=dict(scene="blocks", room="corner", calm=True)),
    "jaguar-pixel-front": _blocks("Jaguar in the Blocks, Pixel Art, Wall", "front", JAGUAR, 1.0, tags=("jaguar", "pixel-art")),
    "jaguar-pixel-corner": _blocks("Jaguar in the Blocks, Pixel Art, Corner", "corner", JAGUAR, 1.0, tags=("jaguar", "pixel-art")),
    "jaguar-pixel-corner-facing": _facing(_blocks("Jaguar in the Blocks, Pixel Art, Corner", "corner", JAGUAR, 1.0, tags=("jaguar", "pixel-art"))),
    "jaguar-stone-corner-facing": _facing(_blocks("Jaguar in the Blocks, Stone, Corner", "corner", JAGUAR, 0.0, tags=("jaguar", "stone"))),
    "jaguar-stone-front": _blocks("Jaguar in the Blocks, Stone, Wall", "front", JAGUAR, 0.0, tags=("jaguar", "stone")),
    "jaguar-stone-corner": _blocks("Jaguar in the Blocks, Stone, Corner", "corner", JAGUAR, 0.0, tags=("jaguar", "stone")),
    "bricks-plain-calm": _bricks("Brick Transition, Calm", calm=True),
    "bricks-jaguar-pixel-calm": _bricks("Brick Transition, Jaguar, Pixel Art, Calm", JAGUAR, 1.0, ("jaguar", "pixel-art"), True),
    "bricks-jaguar-pixel-calm-facing": _facing(_bricks("Brick Transition, Jaguar, Pixel Art, Calm", JAGUAR, 1.0, ("jaguar", "pixel-art"), True)),
    "bricks-jaguar-stone-calm": _bricks("Brick Transition, Jaguar, Stone, Calm", JAGUAR, 0.0, ("jaguar", "stone"), True),
    "turning-plain": _turning("Turning Blocks Transition"),
    "turning-jaguar": _turning("Turning Blocks Transition, Jaguar", JAGUAR, 1.0, ("jaguar", "pixel-art"), "ring"),
    "bricks-plain": _bricks("Brick Transition, Fast"),
    "bricks-jaguar-pixel": _bricks("Brick Transition, Jaguar, Pixel Art, Fast", JAGUAR, 1.0, ("jaguar", "pixel-art")),
    "bricks-jaguar-stone": _bricks("Brick Transition, Jaguar, Stone, Fast", JAGUAR, 0.0, ("jaguar", "stone")),
    "hands-gentle": dict(title="Gentle Neon Hands, Glowing", beats=16, scene=dict(scene="hands", glow=True, edition=2), tags=("hands", "neon", "glow", "depth", "3d"), parts=()),
    "hands": dict(title="Neon Hands on the Beat", beats=16, scene=dict(scene="hands"), tags=("hands", "neon", "depth", "3d"), parts=("base", "accent", "hands")),
}
NOTE = "A gesture of living traditions, not decoration: show it whole and calmly, long enough to be read, and lay nothing over it. Sources: docs/MUDRAS.md"


def _mudra(name, before):
    from ..mapping.mudras import MUDRAS
    m = MUDRAS[name]
    where = [t for t in ("yoga", "buddhist", "hindu") if t in m.tradition.lower()]
    label = m.label.split(" (")[0]
    return dict(title=f"{label} Mudra" + (", Quiet Set" if before else ""), beats=64, scene=dict(scene="mudra", gesture=name, layer="whole" if before else "hands"), parts=(), note=NOTE,
                tags=("mudra", name, *where, "hands", "neon", "calm"), credit=dict(name=f"{label} mudra", role=f"{m.what[0].upper()}{m.what[1:]}. Tradition: {m.tradition}", licence="CC BY-SA 4.0"))


MUDRA_NAMES = ("gyan", "chin", "prana", "apana", "surya", "karana", "abhaya", "varada", "dhyana", "anjali", "dharmachakra")
SCENES.update({f"mudra-{n}{end}": _mudra(n, bool(end)) for n in MUDRA_NAMES for end in ("", "-set")})
for _n in MUDRA_NAMES:                                                 # drawn anew with the soft hands; the older clips keep their names and stay
    for _end in ("", "-set"):
        _s = _mudra(_n, bool(_end))
        SCENES[f"mudra-{_n}-soft{_end}"] = dict(_s, title=_s["title"].replace(" Mudra", " Mudra, Soft Hands"), scene=dict(_s["scene"], edition=3))
for _end in ("", "-set"):                                              # the thumbs meet tip to tip since then; the first one keeps its name
    SCENES[f"mudra-dhyana-oval{_end}"] = dict(_mudra("dhyana", bool(_end)), title="Dhyana Mudra, Thumbs Meeting" + (", Quiet Set" if _end else ""))
    SCENES[f"mudra-dhyana-oval{_end}"]["scene"] = dict(SCENES[f"mudra-dhyana-oval{_end}"]["scene"], edition=2)
PART = dict(base="Calm", accent="Light", hands="Hands Alone")


LOOK = "look"                  # the name of a scene made of the Room look as it is set now
NOT_KEPT = ("room_on", "room_act", "room_kind", "room_px", "room_py", "room_mix", "room_film", "room_rise_s", "room_rise_hold", "room_rise_again")      # these belong to the show or to its wall


def of_look(look):
    """The scene for the Room look of a show: {room_...: number, model}. It stands in our own room, not in the one that was mapped. ValueError for looks that only
    exist on mapped things."""
    from ..mapping.room import KINDS, clean_look
    look = clean_look(look)
    kind = KINDS[int(round(look.get("room_kind", 0.0)))]
    values = {k: round(v, 4) for k, v in look.items() if k not in NOT_KEPT and k not in ("model", "room_colours")}
    if kind == "neon":
        return dict(title="Neon Look", beats=16, scene=dict(scene="hands", values=values), tags=("neon", "depth", "3d", "look"), parts=("base", "accent", "hands") if values.get("room_hands", 0) >= 0.5 else ("base", "accent"))
    if kind != "blocks":
        raise ValueError(f"the look '{kind}' flows round the outlines of the mapped things, so without them there is nothing to draw. Blocks and neon can be harvested")
    shape = int(round(values.get("room_shape", 0.0)))
    model = look.get("model", "") if shape == 2 else ""
    if shape == 3 or shape == 2 and not model:
        values["room_shape"] = 0.0                                         # the show's picture is not there in a bake
    return dict(_blocks("Block Look", "corner", tags=("look",)), scene=dict(scene="blocks", room="corner", model=model, colours=round(look.get("room_colours", 0.0), 4), values=values))


def _scene(name, look):
    return of_look(look) if name == LOOK else SCENES[name]


def recipes(name, size, bpm=120.0, beats=None, private=False, look=None):
    """[(part, BakeRecipe), ...] of one scene in one size. `look`: for the scene LOOK."""
    s = _scene(name, look)
    model = s["scene"].get("model", "")
    own = model in ("", JAGUAR)
    credits = (CREDIT, s["credit"]) if "credit" in s else (CREDIT,) if own else (CREDIT, dict(name=model.replace("_", " "), role="3D model from the library; its licence is not known here, look it up before you share this", licence="unknown"))
    (w, h), fps = SIZES[size]
    out = []
    parts = ("whole",) + (s["parts"] if size == "small" else tuple(p for p in s["parts"] if p == "hands"))
    for part in parts:
        params = dict(s["scene"], layer=s["scene"].get("layer", part))
        alpha = params["scene"] in ("wipe", "turn") or params["layer"] == "hands"
        title = s["title"] + (f", {PART[part]}" if part in PART else "") + dict(full=" (1080p60)" if s["scene"].get("edition") == 3 else "", hd=" (720p)", small=" (small)")[size]
        out.append((part, R.BakeRecipe(kind="scene", title=title, params=params, size=(w, h), fps=fps, beats=beats or s["beats"], bpm=bpm, codec="hap_alpha" if alpha else "hap", alpha=alpha,
                                       tags=("baked", *s["tags"], *(("lean",) if size == "small" else ()), *(("layer",) if part not in ("whole", "hands") else ())), credits=credits, licence=CREDIT["licence"] if own else "unknown", commercial=own, licence_notes=s.get("note", ""),
                                       private=private, slug_hint=f"{name}{'' if part == 'whole' else '-' + part}-{int(bpm)}{'-1080p60' if size == 'full' and s['scene'].get('edition') == 3 else END[size]}")))      # these came in 720p first: the name tells them apart
    return out


def the_set(name, clips, bpm=120.0, beats=None, private=False, look=None):
    """The set for a small scene from {part: clip id}, or None when it is a single clip."""
    s = _scene(name, look)
    if not s["parts"]:
        return None
    layers = [dict(role="base", clip_id=clips["base"], blend="alpha", opacity=1.0), dict(role="accent", clip_id=clips["accent"], blend="add", opacity=1.0, listens=LS.KICK)]
    if "hands" in clips:
        layers.append(dict(role="hands", clip_id=clips["hands"], blend="alpha", opacity=1.0))
    return dict(format=LS.FORMAT, version=LS.VERSION, id=f"{name}-{int(bpm)}" + (f"-{clips['base'][:6]}" if name == LOOK else ""), name=s["title"], bpm=bpm, beats=beats or s["beats"], tags=list(s["tags"]), size="small", private=private, layers=layers)


FLICKERS = "It flickers. A quarter of the picture or more turns brighter or darker {swings} times in its worst second, by a cautious count, and {share} percent of the picture flickers spot by spot; this can harm people who are sensitive to it."


def mark(folder, measured):
    """What the flash measure said goes into the clip's own description; one over the limit is tagged and says so in its credits, and a pack refuses it (tools/starter_group.py)."""
    folder = Path(folder)
    side, cred = folder / f"{folder.name}.loop.json", folder / f"{folder.name}.credits.json"
    d, c = json.loads(side.read_text(encoding="utf-8")), json.loads(cred.read_text(encoding="utf-8"))
    d["provenance"]["extra"]["flashing"] = {k: measured[k] for k in ("swings", "flashes", "area", "most", "safe")}
    if not measured["safe"]:
        d["tags"] = list(dict.fromkeys([*d["tags"], "flickers"]))
        note = FLICKERS.format(share=round(100 * measured["area"]), **measured)
        c["licence_notes"] = " ".join(x for x in (note, c.get("licence_notes", "")) if x)
        d["provenance"]["extra"]["warning"] = note
    if "changes" in measured:                                             # a transition whose points change once in and once out
        n = measured["changes"]
        d["provenance"]["extra"]["flashing"]["changes"] = n
        note = f"No point of the picture changes more than {max(n.values())} times in the whole transition: {n['black']} over black, {n['white']} over white. Large changes of light in its worst second: {measured['swings']}."
        c["licence_notes"] = " ".join(x for x in (note, c.get("licence_notes", "")) if x)
        d["provenance"]["extra"]["description"] = note
    for path, what in ((side, d), (cred, c)):
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(what, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)


def harvest(name, library_root, sizes=("small",), bpm=120.0, beats=None, models_dir=None, private=False, say=print, only=None, keep=None, seconds=None, look=None):
    """Bakes what is missing of one scene into a library and writes its set. Gives {(size, part): slug}. `only`: parts to make. `keep`, `seconds`: draw in pieces (stage.bake.runner.render_scene); runner.Unfinished says that there is more to do."""
    from loopkit import library as L
    from .library_entry import find_existing_by_key
    got, root = {}, Path(library_root)
    for size in sizes:
        ids = {}
        for part, rec in recipes(name, size, bpm, beats, private, look):
            if only and part not in only:
                continue
            slug = find_existing_by_key(root, rec.recipe_key())
            if slug is None:
                meter, draw = Meter(), runner.render_scene(root, models_dir, keep, seconds)

                def watched(*a):
                    for f in draw(*a):
                        meter.add(f)
                        yield f
                res = runner.bake_one(rec, root, frame_renderer=watched)
                slug, m = res.slug, meter.result(rec.fps, loops=rec.params["scene"] not in ("wipe", "turn"))
                if rec.params["scene"] == "turn":
                    m["changes"] = meter.changes()
                mark(root / "clips" / slug, m)
                if not m["safe"]:
                    say(f"WARNING {slug}: {FLICKERS.format(share=round(100 * m['area']), **m)}")
                say(f"{slug}: {res.frames} pictures, {res.video_bytes / 1e6:.0f} MB, {res.seconds:.0f} s; seam {res.seam}; flashes: {m}")
            got[(size, part)] = slug
            ids[part] = next(c.data["id"] for c in L.scan(root).clips if c.slug == slug)
        if size == "small" and {"base", "accent"} <= set(ids) and not any({x["clip_id"] for x in d["layers"]} >= {ids["base"], ids["accent"]} for d in LS.listed(root)):
            say(f"set: {LS.write(root, the_set(name, ids, bpm, beats, private, look))}")
    return got
