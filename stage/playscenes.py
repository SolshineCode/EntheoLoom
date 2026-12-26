"""The ready scenes of "Play along": stage/play_scenes.json read, checked and turned into a cell of the grid. Pure Python.

A scene is data: a clip or generator, the values it starts with, and which signal of the player (stage.player) moves which control between
which two values. docs/PLAY_ALONG.md, "Add a scene", describes the format. Two rules are checked here and not left to taste:

- a control that makes the picture brighter or darker (LIGHT) follows `play.light` only, which never rises more than 2.5 times a second;
- a signal that jumps with every hit (stage.player.JUMPS) reaches any other control softened: it falls back over FALL_MS or more."""
import json
from pathlib import Path

from . import drivers as _dr
from . import effects as _fx
from . import player as _pl

FILE = Path(__file__).with_name("play_scenes.json")
LAYER = "Play along"
LIGHT = frozenset(("opacity", "brightness", "gamma", "fill", "edges", "rim", "glow", "lift", "gain", "master", "level", "xray", "echo", "scan", "skin_gain",
                   "r", "g", "b", "r1", "g1", "b1", "r2", "g2", "b2", "saturation", "duty", "density", "mix",
                   "room_strength", "room_walls", "room_edge", "room_width", "room_fine", "room_near", "room_far", "room_pass", "room_mix", "room_film", "room_music", "room_lift",
                   "room_cloth_light", "room_rest_light", "room_blink"))
FALL_MS, RISE_MS = 250.0, 60.0
FLOW_FALL = dict(hit=60.0, where=0.0)  # the live fluids (stage.flow) keep calm by themselves: a roll stays single hits, and a drop lands where its own note is
STEPS = frozenset(("play.held",) + _pl.TRIGGERS)
FX_MAX = 4
LEAN_WALL = ("eye",)                   # what Lean Mode draws of the ready-made wall looks; the neon ones would be plain lines there (stage.mapping.output_pass)
_KEYS = {"id", "name", "words", "clip", "set", "follow", "effects", "rich", "beats"}


def wall_name(clip):
    """"eye" of "wall:eye", a ready-made wall look (stage.mapping.wall_looks) in place of a clip, or None."""
    return clip[5:] if isinstance(clip, str) and clip.startswith("wall:") else None


def _params(clip):
    """The controls of a cell that holds `clip`: {"gen/x": Param, "scale": Param}; those of the Room look for a wall look."""
    if wall_name(clip) is not None:
        from .mapping import room, wall_looks
        from .params import Param
        if wall_name(clip) not in wall_looks.NAMES[:-1]:
            raise ValueError(f"there is no wall look {wall_name(clip)!r}")
        return {c[0]: Param(*c[:4]) for c in room.CONTROLS if c[0] not in room.PLACE + ("room_on", "room_kind")}
    from .model import CLIP_PARAMS
    out = {p.name: p for p in CLIP_PARAMS}
    name = _fx.MODEL_BANK if clip.startswith("model:") else clip[4:] if clip.startswith("gen:") else None
    if name is not None:
        if name not in _fx.GEN_SPECS:
            raise ValueError(f"there is no generator {name!r}")
        out.update({"gen/" + p.name: p for p in _fx.GEN_SPECS[name]["params"]})
    return out


def _num(v, what):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or abs(v) > 1e9:
        raise ValueError(f"{what} must be a number")
    return float(v)


def _values(raw, params):
    if not isinstance(raw, dict):
        raise ValueError("set must be an object of controls and numbers")
    for k, v in raw.items():
        if k not in params:
            raise ValueError(f"there is no control {k!r}")
        _num(v, k)
    return {k: params[k].clean(v) for k, v in raw.items()}


def _driver(row, params, flow=False):
    """[control, signal, low, high, {rise_ms, fall_ms, curve}] -> (control, driver spec). The two values are in the control's own units."""
    if not isinstance(row, list) or len(row) not in (4, 5):
        raise ValueError("a follow line is [control, signal, value at 0, value at 1] and, if wanted, {rise_ms, fall_ms, curve}")
    control, signal, lo, hi = row[:4]
    more = row[4] if len(row) == 5 else {}
    if control not in params:
        raise ValueError(f"there is no control {control!r}")
    if signal not in _pl.SIGNALS:
        raise ValueError(f"there is no signal {signal!r}")
    if not isinstance(more, dict) or set(more) - {"rise_ms", "fall_ms", "curve"}:
        raise ValueError(f"{control}: only rise_ms, fall_ms and curve may follow the two values")
    p = params[control]
    lo, hi = _num(lo, control), _num(hi, control)
    if not (p.lo <= lo <= p.hi and p.lo <= hi <= p.hi):
        raise ValueError(f"{control}: its values go from {p.lo:g} to {p.hi:g}")
    jumps = signal in _pl.JUMPS
    rise = _num(more.get("rise_ms", RISE_MS if jumps else 0.0), "rise_ms")
    fall = _num(more.get("fall_ms", 2 * FALL_MS if jumps else 0.0), "fall_ms")
    if control.split("/")[-1] in LIGHT and signal != "play.light":
        soft = signal == "play.busy" or (jumps and signal not in STEPS and rise >= 400 and fall >= 400)
        if not soft:
            raise ValueError(f"{control} changes how bright the picture is: it may only follow play.light")
    least = FLOW_FALL.get(control.split("/")[-1], FALL_MS) if flow else FALL_MS
    if jumps and fall < least:
        raise ValueError(f"{control}: {signal} jumps with every hit, so fall_ms must be {least:g} or more")
    spec = dict(kind="audio", source=signal, mode="range", lo=(lo - p.lo) / p.span, hi=(hi - p.lo) / p.span, attack_ms=rise, release_ms=fall,
                curve=more.get("curve", "lin"))
    return control, _dr.validate(spec)


def _is_flow(entry):
    """A live fluid: its first control is `hit`, whose rises are the hits."""
    return bool(entry["params"]) and entry["params"][0].name == "hit"


def _effect(raw):
    if not isinstance(raw, dict) or set(raw) - {"type", "set", "follow"}:
        raise ValueError("an effect is {type, set, follow}")
    if raw.get("type") not in _fx.EFFECTS:
        raise ValueError(f"there is no effect {raw.get('type')!r}")
    if raw["type"] in ("strobe", "invert"):
        raise ValueError(f"{raw['type']} flashes the whole picture: not in a scene for playing")
    params = {p.name: p for p in _fx.EFFECTS[raw["type"]]["params"]}
    return dict(type=raw["type"], set=_values(raw.get("set", {}), params), follow=[_driver(r, params, _is_flow(_fx.EFFECTS[raw["type"]])) for r in raw.get("follow", [])])


def check(raw):
    """One entry of the table, clean, or ValueError that says what is wrong in words a person can act on."""
    if not isinstance(raw, dict):
        raise ValueError("a scene is an object")
    sid = raw.get("id")
    if not isinstance(sid, str) or not sid.isidentifier():
        raise ValueError("a scene needs an id of letters, digits and _")
    try:
        if set(raw) - _KEYS:
            raise ValueError("unknown entry " + ", ".join(sorted(set(raw) - _KEYS)))
        for k in ("name", "words"):
            if not isinstance(raw.get(k), str) or not raw[k].strip():
                raise ValueError(f"{k} is missing")
        out = dict(id=sid, name=raw["name"], words=raw["words"], clip=raw.get("clip"))
        if out["clip"] is None:
            return out
        if not isinstance(out["clip"], str) or not out["clip"].startswith(("gen:", "model:", "loop:", "wall:")):
            raise ValueError('clip is "gen:<generator>", "model:any", "model:<name>", "loop:<tag>", "wall:<look>" or null')
        params, rich = _params(out["clip"]), raw.get("rich") or {}
        flow = out["clip"].startswith("gen:") and _is_flow(_fx.GENERATORS[out["clip"][4:]])
        if not isinstance(rich, dict) or set(rich) - {"set", "follow", "effects"}:
            raise ValueError("rich may hold set, follow and effects")
        for part, src in ((out, raw), (rich, rich)):
            got = dict(set=_values(src.get("set", {}), params), follow=[_driver(r, params, flow) for r in src.get("follow", [])],
                       effects=[_effect(e) for e in src.get("effects", [])])
            if part is out:
                out.update(got)
            else:
                out["rich"] = got
        for rows in (out["follow"] + out["rich"]["follow"],):
            seen = [c for c, _ in rows]
            if len(seen) != len(set(seen)):
                raise ValueError("a control follows one signal only")
        if wall_name(out["clip"]) is not None and out["effects"] + out["rich"]["effects"]:
            raise ValueError("a wall look has no effects: it is drawn on the mapped shapes, after the clips")
        if len(out["effects"]) + len(out["rich"]["effects"]) > FX_MAX:
            raise ValueError(f"at most {FX_MAX} effects")
        return out
    except ValueError as ex:
        raise ValueError(f"scene {sid}: {ex}") from None


def load(path=None):
    """(scenes, what is wrong with the entries that were left out). One bad entry never takes the others with it."""
    try:
        rows = json.loads(Path(path or FILE).read_text("utf-8"))["scenes"]
    except (OSError, ValueError, KeyError, TypeError) as ex:
        return [], [f"the list of scenes could not be read ({type(ex).__name__})"]
    good, bad = [], []
    for r in rows if isinstance(rows, list) else []:
        try:
            s = check(r)
            if any(g["id"] == s["id"] for g in good):
                raise ValueError(f"scene {s['id']}: there are two with this id")
            good.append(s)
        except (ValueError, TypeError, AttributeError) as ex:
            bad.append(str(ex))
    return good, bad


def why_not(scene, gate=None, mapped=False):
    """"" when this scene can be drawn here, else why not, in plain words. `gate`: stage.lean.gate.CapabilityGate, or None. mapped: are there mapped shapes?"""
    clip = scene["clip"]
    if clip is None:
        return "Not in this version yet."
    if wall_name(clip) is not None:
        if gate is not None and gate.profile.active and wall_name(clip) not in LEAN_WALL:
            return "Too heavy for this computer."
        return "" if mapped else "Map the wall first: it is drawn on the mapped shapes."
    if gate is not None and clip.startswith("gen:") and gate.classify_generator(clip[4:]).state == "OFF":
        return "Too heavy for this computer."
    return ""


def recipe(scene, clip, gate=None):
    """What stage.model puts into the cell: {clip, name, set, follow, effects}. On a full computer with the richer half added; in Lean
    Mode without it, and without any effect the gate does not run live."""
    lean = gate is not None and gate.profile.active
    parts = [scene] if lean else [scene, scene["rich"]]
    values, follow, effects = {}, [], []
    for p in parts:
        values.update(p["set"])
        follow += p["follow"]
        effects += p["effects"]
    if lean:
        effects = [e for e in effects if gate.classify_effect(e["type"]).state != "OFF"][:gate.profile.max_effects_per_owner]
    return dict(clip=clip, name=scene["name"], set=values, follow=follow, effects=effects)
