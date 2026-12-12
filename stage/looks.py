"""Saved looks and one-tap sound presets. Pure Python plus a small file store; no GL, no engine.

A LOOK is a named, reusable bundle captured from one owner (a clip slot, a layer or one effect), read from the
model's JSON shapes. Applying a look to a target owner produces an ordered list of ordinary model commands (`set`,
`driver_add`, `fx_add`, `fx_select`, `slot_motion`, `slot_opts`, `layer_set`, `layer_select`, ...) that the engine
runs as ONE `batch` (one undo step). The commands carry `adjust`, so a look can be applied to NEXT and previewed.

  kind "clip"    the slot's controls with their drivers, its effects (controls, drivers, selections), its motion, sync,
                 direction and onset actions. Not the clip itself: a look can be applied to a slot holding another clip.
  kind "layer"   blend, opacity with drivers, transition, the layer's selection, its effects. Not the name, bypass,
                 solo, crossfader side or the effect-layer flag.
  kind "effect"  one effect with its controls, drivers and selection. Applied to a clip or layer it is appended
                 (both modes); applied to an effect of the same type it sets that effect's controls.

  mode "replace" the target is made to read like the look (what the look carries; drivers are replaced).
  mode "add"     the look's effects are appended; a control the look drives gets the look's drivers (added where it
                 had none, replaced where it had some); nothing else is touched.

A SOUND PRESET is a recipe: a list of steps, each naming a control RELATIVE to what is selected ("the scale", "the
amount of a glow effect", "the radius of a ring selection") with the drivers to attach. Names are resolved when the
preset is applied, so one preset works on any clip or layer. A step says what to do when its effect is missing: add it
(`ensure`) or skip with a plain message. A preset only ADDS drivers (an identical driver is not added twice, a control
that already has four drivers is skipped) unless the performer chooses REPLACE; nothing is locked afterwards, the
drivers are ordinary and editable. A user preset is a saved look with role "preset": it carries only drivers and the
effects they need, so it is applied the same way (additive by default). A look has role "look" and carries values too.

Nothing here applies itself: the performer picks a look or a preset and the engine calls `plan_look` / `plan_preset`.
"""
import copy
import json
import math
import os
import re
import threading
import time
from pathlib import Path

from . import drivers as _dr
from . import effects as _fx
from . import model as _md
from .params import MAX_DRIVERS

FORMAT, VERSION = "stage-look", 1
INDEX_FORMAT = "stage-look-index"
KINDS = ("clip", "layer", "effect")
ROLES = ("look", "preset")
MODES = ("replace", "add")
MAX_LOOKS = 500
MAX_FILE_BYTES = 256 * 1024
NAME_MAX = 48
TAGS_MAX, TAG_MAX = 8, 24
STEPS_MAX, CANDIDATES_MAX = 32, 6
MIN_TRIGGER_DECAY_BEATS = 0.25     # starter presets that drive brightness keep at least this decay (flash safety)

_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,47}\Z")
_RESERVED = {"index", "con", "prn", "aux", "nul"} | {f"com{i}" for i in range(10)} | {f"lpt{i}" for i in range(10)}
_IDX = r"[0-9]{1,3}"
_OWNER = re.compile(rf"(?:layer/({_IDX})|clip/({_IDX})/({_IDX})/({_IDX}))(?:/fx/({_IDX}))?\Z")


class LookError(ValueError):
    """A look that cannot be found, read or applied; the message is plain words for the operator."""


# ---------------------------------------------------------------------------------------------- owners and state
def parse_owner(path):
    """ "layer/1", "layer/1/fx/0", "clip/0/1/2" or "clip/0/1/2/fx/0" -> dict(kind, layer | deck+layer+column, fx, owner)
    where `kind` is "layer", "clip" or "effect", `owner` the path of the layer or clip that holds it."""
    m = _OWNER.match(path) if isinstance(path, str) and len(path) <= 96 else None
    if m is None:
        raise LookError("that is not a layer, clip or effect (use layer/<i>, clip/<deck>/<layer>/<column> or .../fx/<j>)")
    g = m.groups()
    fx = int(g[4]) if g[4] is not None else None
    if g[0] is not None:
        out = dict(base="layer", layer=int(g[0]), owner=f"layer/{int(g[0])}")
    else:
        d, l, c = int(g[1]), int(g[2]), int(g[3])
        out = dict(base="clip", deck=d, layer=l, column=c, owner=f"clip/{d}/{l}/{c}")
    out["fx"] = fx
    out["kind"] = "effect" if fx is not None else out["base"]
    return out


def owner_object(comp, ref, adjust="live"):
    """The Layer or ClipSlot a path names: its pending (NEXT) copy when adjust is "next" and one exists."""
    if ref["base"] == "layer":
        if not 0 <= ref["layer"] < len(comp.layers):
            raise LookError("there is no such layer")
        o = comp.layers[ref["layer"]]
        return (comp.pending_layer(o.uid) or o) if adjust == "next" else o
    if not (0 <= ref["deck"] < len(comp.decks) and 0 <= ref["layer"] < len(comp.layers)):
        raise LookError("there is no such clip")
    o = comp.slot(ref["deck"], ref["layer"], ref["column"])
    if o is None:
        raise LookError("that cell is empty, so there is nothing to read or change")
    return (comp.pending_slot(o.uid) or o) if adjust == "next" else o


def owner_state(comp, path, adjust="live"):
    """(ref, json of the layer / slot, json of the effect or None) as it reads now (NEXT: with its pending copy)."""
    ref = parse_owner(path)
    o = owner_object(comp, ref, adjust)
    js = o.to_json()
    fxj = None
    if ref["fx"] is not None:
        if ref["fx"] >= len(js["effects"]):
            raise LookError("there is no such effect")
        fxj = js["effects"][ref["fx"]]
    return ref, js, fxj


# ---------------------------------------------------------------------------------------------- cleaning
def _bank_json(params, raw):
    b = _md._bank(params)
    b.load_json(raw)
    return b.to_json()


def _clean_selection(raw):
    return _md.Selection.from_json(raw if isinstance(raw, dict) else {}).to_json()


def _clean_effect(raw):
    return _md.Effect.from_json(raw).to_json()                       # ValueError for an unknown type


def _clean_effects(raw):
    out = []
    for r in (raw if isinstance(raw, list) else [])[:_md.MAX_EFFECTS]:
        try:
            out.append(_clean_effect(r))
        except (ValueError, AttributeError, TypeError):
            pass
    return out


def clean_data(kind, raw):
    """The `data` of a look of this kind, through the model's own loaders (unknown pieces drop, numbers clamp)."""
    raw = raw if isinstance(raw, dict) else {}
    if kind == "clip":
        try:
            actions = _md.clean_actions(raw.get("actions", []))
        except (ValueError, TypeError, OverflowError):
            actions = []
        sync = raw.get("sync") if raw.get("sync") in _md.SYNCS else "tempo"
        direction = raw.get("direction") if raw.get("direction") in _md.DIRECTIONS else "forward"
        out = dict(params=_bank_json(_md.CLIP_PARAMS, raw.get("params")), effects=_clean_effects(raw.get("effects")),
                   motion=_md.Motion.from_json(raw.get("motion") if isinstance(raw.get("motion"), dict) else {}).to_json(),
                   sync=sync, direction=direction, actions=actions)
        gt = raw.get("gen_type")
        if isinstance(gt, str) and gt in _fx.GENERATORS and isinstance(raw.get("gen"), dict):
            out["gen_type"] = gt
            out["gen"] = _bank_json(_fx.GENERATORS[gt]["params"], raw.get("gen"))
        return out
    if kind == "layer":
        try:
            transition = _md.clean_transition(raw.get("transition"))
        except (ValueError, TypeError, OverflowError):
            transition = _md.clean_transition(dict(kind="fade", beats=1.0))
        return dict(blend=raw.get("blend") if raw.get("blend") in _fx.BLENDS else _fx.BLENDS[0], transition=transition,
                    selection=_clean_selection(raw.get("selection")), effects=_clean_effects(raw.get("effects")),
                    params=_bank_json(_md.LAYER_PARAMS, raw.get("params")))
    if kind == "effect":
        return dict(effect=_clean_effect(raw.get("effect")))
    raise ValueError(f"unknown look kind {kind!r}")


_CTL = re.compile(r"[a-z][a-z0-9_]{0,23}\Z")


def _clean_candidate(raw):
    if not isinstance(raw, dict) or raw.get("on") not in ("owner", "effect", "motion", "owner_sel", "effect_sel"):
        raise ValueError("candidate")
    ctl = raw.get("control")
    if not isinstance(ctl, str) or not _CTL.match(ctl):
        raise ValueError("candidate control")
    out = dict(on=raw["on"], control=ctl)
    for key, table in (("type", _fx.EFFECTS), ("kind", _fx.SELECTIONS), ("select", _fx.SELECTIONS)):
        if raw.get(key) is not None:
            if raw[key] not in table:
                raise ValueError(key)
            out[key] = raw[key]
    if raw["on"] == "effect" and "type" not in out:
        raise ValueError("an effect candidate needs a type")
    if raw["on"] in ("owner_sel", "effect_sel") and "kind" not in out:
        raise ValueError("a selection candidate needs a kind")
    if raw.get("ensure") is True and raw["on"] in ("effect", "effect_sel") and "type" in out:
        out["ensure"] = True
    base = raw.get("base_on_add")
    if isinstance(base, (int, float)) and not isinstance(base, bool) and math.isfinite(base):
        out["base_on_add"] = float(base)
    return out


def _clean_step(raw):
    if not isinstance(raw, dict):
        raise ValueError("step")
    finds = [_clean_candidate(c) for c in (raw.get("find") if isinstance(raw.get("find"), list) else [])[:CANDIDATES_MAX]
             if isinstance(c, dict)]
    if not finds:
        raise ValueError("step without candidates")
    specs = []
    for d in (raw.get("drivers") if isinstance(raw.get("drivers"), list) else [])[:MAX_DRIVERS]:
        try:
            specs.append(_dr.validate(d))
        except (ValueError, TypeError, OverflowError):
            pass
    if not specs:
        raise ValueError("step without drivers")
    return dict(find=finds, drivers=specs)


def clean_recipe(raw):
    """A preset's `data`: {applies_to: [...], effects: [types] or [], steps: [...]}."""
    raw = raw if isinstance(raw, dict) else {}
    applies = [a for a in (raw.get("applies_to") if isinstance(raw.get("applies_to"), list) else []) if a in KINDS]
    steps = []
    for s in (raw.get("steps") if isinstance(raw.get("steps"), list) else [])[:STEPS_MAX]:
        try:
            steps.append(_clean_step(s))
        except (ValueError, TypeError, OverflowError, KeyError):
            pass
    effects = [e for e in (raw.get("effects") if isinstance(raw.get("effects"), list) else []) if e in _fx.EFFECTS]
    return dict(applies_to=applies or list(KINDS), effects=effects[:_md.MAX_EFFECTS], steps=steps)


def _clean_name(name, fallback=None):
    if not isinstance(name, str) or not name.strip():
        if fallback is not None:
            return fallback
        raise ValueError("a name is required")
    return "".join(ch for ch in name if ord(ch) >= 32 and ord(ch) != 127).strip()[:NAME_MAX] or (fallback or "Look")


def _clean_tags(raw):
    out = []
    for t in (raw if isinstance(raw, (list, tuple)) else [])[:TAGS_MAX * 2]:
        if isinstance(t, str):
            t = re.sub(r"[^a-z0-9 _-]+", "", t.lower()).strip()[:TAG_MAX]
            if t and t not in out:
                out.append(t)
    return out[:TAGS_MAX]


def clean_look(raw, lid=None):
    """A look dict from untrusted input (a file): a complete, valid look, or LookError. Never raises anything else."""
    try:
        if not isinstance(raw, dict) or raw.get("format") != FORMAT:
            raise LookError("this is not a Stage look file")
        v = raw.get("version")
        if isinstance(v, int) and not isinstance(v, bool) and v > VERSION:
            raise LookError(f"this look is from a newer Stage (version {v})")
        kind = raw.get("kind")
        if kind not in KINDS:
            raise LookError("this look has an unknown kind")
        role = raw.get("role") if raw.get("role") in ROLES else "look"
        if not isinstance(raw.get("data"), dict):
            raise LookError("this look has no content")
        data = clean_recipe(raw.get("data")) if role == "preset" else clean_data(kind, raw.get("data"))
        if role == "preset" and not data["steps"]:
            raise LookError("this preset has nothing in it")
        created = raw.get("created")
        created = float(created) if isinstance(created, (int, float)) and not isinstance(created, bool) and math.isfinite(created) else 0.0
        look = dict(format=FORMAT, version=VERSION, id=lid if lid is not None else str(raw.get("id", ""))[:48],
                    name=_clean_name(raw.get("name"), lid or "Look"), kind=kind, role=role, tags=_clean_tags(raw.get("tags")),
                    created=created, data=data)
        look["summary"] = summary(look)
        return look
    except LookError:
        raise
    except Exception as ex:                                            # hostile shapes must never leak out as anything else
        raise LookError(f"this look could not be read ({type(ex).__name__})") from None


# ---------------------------------------------------------------------------------------------- capture
def _drivers_in(bank):
    return {n: b["drivers"] for n, b in bank.items() if b["drivers"]}


def _steps_from_state(kind, js, fxj):
    """The recipe steps of a user preset captured from this owner: one step per driven control."""
    steps = []

    def step(find, specs):
        steps.append(dict(find=[find], drivers=copy.deepcopy(specs)))

    def effect_steps(e):
        sel = e["selection"]["kind"]
        for n, specs in _drivers_in(e["params"]).items():
            find = dict(on="effect", type=e["type"], control=n, ensure=True)
            if sel != "all":
                find["select"] = sel
            step(find, specs)
        for n, specs in _drivers_in(e["selection"]["params"]).items():
            step(dict(on="effect_sel", type=e["type"], kind=sel, control=n, ensure=True), specs)

    if kind == "effect":
        effect_steps(fxj)
        return steps
    for n, specs in _drivers_in(js["params"]).items():
        step(dict(on="owner", control=n), specs)
    if kind == "clip":
        for n, specs in _drivers_in(js["motion"]["params"]).items():
            step(dict(on="motion", control=n), specs)
    else:
        for n, specs in _drivers_in(js["selection"]["params"]).items():
            step(dict(on="owner_sel", kind=js["selection"]["kind"], control=n), specs)
    for e in js["effects"]:
        effect_steps(e)
    return steps[:STEPS_MAX]


def capture(comp, path, name, tags=(), role="look", kind=None, now=None):
    """Read the owner at `path` (LIVE state) into a look dict (no id yet). `role` "preset" keeps only the drivers and
    the effects they need. LookError when the path is not an owner of the look's kind or there is nothing to keep."""
    ref, js, fxj = owner_state(comp, path, "live")
    if kind is not None and kind != ref["kind"]:
        raise LookError(f"{path} is a {ref['kind']}, not a {kind}")
    kind = ref["kind"]
    name = _clean_name(name)
    if role == "preset":
        steps = _steps_from_state(kind, js, fxj)
        if not steps:
            raise LookError("nothing here follows the sound or the beat, so there is nothing to keep as a preset")
        data = dict(applies_to=[kind] if kind != "effect" else list(KINDS), steps=steps,
                    effects=[fxj["type"]] if kind == "effect" else [])
        data = clean_recipe(data)
    elif kind == "clip":
        raw_clip = {k: copy.deepcopy(js[k]) for k in ("params", "effects", "motion", "sync", "direction", "actions")}
        gname = _fx.gen_name(js.get("clip", {}).get("id"))
        if gname and isinstance(js.get("gen"), dict):
            raw_clip["gen_type"] = gname
            raw_clip["gen"] = copy.deepcopy(js["gen"])
        data = clean_data("clip", raw_clip)
    elif kind == "layer":
        data = clean_data("layer", {k: copy.deepcopy(js[k]) for k in ("blend", "transition", "selection", "effects", "params")})
    else:
        data = clean_data("effect", dict(effect=copy.deepcopy(fxj)))
    look = dict(format=FORMAT, version=VERSION, id="", name=name, kind=kind, role=role, tags=_clean_tags(tags),
                created=float(int(now if now is not None else time.time())), data=data)
    look["summary"] = summary(look)
    return look


# ---------------------------------------------------------------------------------------------- emission helpers
def _defaults(params):
    return {p.name: dict(base=p.default, drivers=[]) for p in params}


def _same(a, b):
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(float(a) - float(b)) < 1e-9


class _Out:
    def __init__(self, adjust):
        self.cmds, self.notes, self.adjust = [], [], adjust

    def add(self, **c):
        if self.adjust is not None:
            c["adjust"] = self.adjust
        self.cmds.append(c)


def _reconcile(out, prefix, cur, want, mode):
    """Make the controls of one bank (`cur`, as read; `want`, as the look carries it) agree. Path = prefix/<name>.
    replace: base value and drivers of every control. add: only the controls `want` drives (their base value and
    drivers; drivers are kept when `want`'s start with them)."""
    for name, w in want.items():
        c = cur.get(name)
        if c is None:
            continue
        wd, cd = w["drivers"], c["drivers"]
        if mode == "add" and not wd:
            continue
        path = f"{prefix}/{name}"
        if not _same(c["base"], w["base"]):
            out.add(cmd="set", path=path, value=w["base"])
        if cd == wd:
            continue
        keep = len(cd) if cd == wd[:len(cd)] else 0
        for i in range(len(cd) - 1, keep - 1, -1):
            out.add(cmd="driver_remove", path=path, index=i)
        for spec in wd[keep:]:
            out.add(cmd="driver_add", path=path, spec=copy.deepcopy(spec))


def _new_effect(out, owner, index, e):
    """Commands that create effect `e` (look shape) as effect number `index` of `owner`."""
    out.add(cmd="fx_add", target=owner, type=e["type"])
    if e["selection"]["kind"] != "all":
        out.add(cmd="fx_select", target=owner, index=index, kind=e["selection"]["kind"])
    if not e["enabled"]:
        out.add(cmd="fx_set", target=owner, index=index, enabled=False)
    pre = f"{owner}/fx/{index}"
    _reconcile(out, pre, _defaults(_fx.EFFECTS[e["type"]]["params"]), e["params"], "replace")
    _reconcile(out, pre + "/sel", _defaults(_fx.SELECTIONS[e["selection"]["kind"]]["params"]), e["selection"]["params"], "replace")


def _existing_effect(out, owner, index, cur, e, mode):
    """Make effect `index` of `owner` (read as `cur`) agree with `e` (same type)."""
    if mode == "replace":
        if cur["enabled"] != e["enabled"]:
            out.add(cmd="fx_set", target=owner, index=index, enabled=e["enabled"])
        cur_sel = cur["selection"]
        if cur_sel["kind"] != e["selection"]["kind"]:
            out.add(cmd="fx_select", target=owner, index=index, kind=e["selection"]["kind"])
            cur_sel = dict(kind=e["selection"]["kind"], params=_defaults(_fx.SELECTIONS[e["selection"]["kind"]]["params"]))
    else:
        cur_sel = cur["selection"]
        if cur_sel["kind"] != e["selection"]["kind"]:                  # add never changes where a control acts
            cur_sel = None
    pre = f"{owner}/fx/{index}"
    _reconcile(out, pre, cur["params"], e["params"], mode)
    if cur_sel is not None:
        _reconcile(out, pre + "/sel", cur_sel["params"], e["selection"]["params"], mode)


def _effects_replace(out, owner, cur_effects, want):
    m = 0
    while m < len(cur_effects) and m < len(want) and cur_effects[m]["type"] == want[m]["type"]:
        m += 1
    for i in range(m):
        _existing_effect(out, owner, i, cur_effects[i], want[i], "replace")
    for i in range(len(cur_effects) - 1, m - 1, -1):
        out.add(cmd="fx_remove", target=owner, index=i)
    for k, e in enumerate(want[m:]):
        _new_effect(out, owner, m + k, e)


def _effects_add(out, owner, cur_effects, want):
    room = _md.MAX_EFFECTS - len(cur_effects)
    if len(want) > room:
        out.notes.append(f"There is room for {max(room, 0)} more effect{'s' if room != 1 else ''} here, so "
                         f"{len(want) - max(room, 0)} from the look {'were' if len(want) - max(room, 0) != 1 else 'was'} left out.")
    for k, e in enumerate(want[:max(room, 0)]):
        _new_effect(out, owner, len(cur_effects) + k, e)


def _plan_clip(out, ref, js, data, mode):
    owner = ref["owner"]
    cell = dict(deck=ref["deck"], layer=ref["layer"], column=ref["column"])
    _reconcile(out, owner, js["params"], data["params"], mode)
    if isinstance(data.get("gen"), dict) and isinstance(js.get("gen"), dict):
        here = _fx.gen_name((js.get("clip") or {}).get("id"))
        if here == data.get("gen_type"):
            _reconcile(out, owner + "/gen", js["gen"], data["gen"], mode)
        else:                                              # the scenes share control names: never one's values on another
            made = _fx.GENERATORS.get(data.get("gen_type"), {}).get("label") or str(data.get("gen_type"))
            out.notes.append(f"The scene controls were left alone: the look was made on {made}.")
    # motion
    cur_m, want_m = js["motion"], data["motion"]
    if mode == "replace" or (cur_m["kind"] == "none" and want_m["kind"] != "none"):
        if cur_m["kind"] != want_m["kind"]:
            out.add(cmd="slot_motion", kind=want_m["kind"], **cell)
            cur_m = dict(kind=want_m["kind"], params=_defaults(_fx.MOTIONS[want_m["kind"]]["params"]))
        _reconcile(out, owner + "/motion", cur_m["params"], want_m["params"],
                   "replace" if (mode == "replace" or cur_m is not js["motion"]) else mode)
    elif cur_m["kind"] == want_m["kind"]:
        _reconcile(out, owner + "/motion", cur_m["params"], want_m["params"], "add")
    elif want_m["kind"] != "none":
        out.notes.append("The clip keeps its own motion.")
    # sync, direction, onset actions
    opts = {}
    if mode == "replace":
        for k in ("sync", "direction"):
            if js[k] != data[k]:
                opts[k] = data[k]
        if js["actions"] != data["actions"]:
            opts["actions"] = copy.deepcopy(data["actions"])
    else:
        extra = [a for a in data["actions"] if a not in js["actions"]]
        room = _md.MAX_ACTIONS - len(js["actions"])
        if extra and room > 0:
            opts["actions"] = copy.deepcopy(js["actions"]) + copy.deepcopy(extra[:room])
        if len(extra) > max(room, 0):
            out.notes.append("The clip has no room for all the look's onset actions.")
    if opts:
        out.add(cmd="slot_opts", **cell, **opts)
    (_effects_replace if mode == "replace" else _effects_add)(out, owner, js["effects"], data["effects"])


def _plan_layer(out, ref, js, data, mode):
    owner, i = ref["owner"], ref["layer"]
    _reconcile(out, owner, js["params"], data["params"], mode)
    if mode == "replace":
        sets = {}
        if js["blend"] != data["blend"]:
            sets["blend"] = data["blend"]
        if js["transition"] != data["transition"]:
            sets["transition"] = dict(data["transition"])
        if sets:
            out.add(cmd="layer_set", layer=i, **sets)
        cur_sel = js["selection"]
        if cur_sel["kind"] != data["selection"]["kind"]:
            out.add(cmd="layer_select", layer=i, kind=data["selection"]["kind"])
            cur_sel = dict(kind=data["selection"]["kind"], params=_defaults(_fx.SELECTIONS[data["selection"]["kind"]]["params"]))
        _reconcile(out, owner + "/sel", cur_sel["params"], data["selection"]["params"], "replace")
        _effects_replace(out, owner, js["effects"], data["effects"])
    else:
        if js["selection"]["kind"] == data["selection"]["kind"]:
            _reconcile(out, owner + "/sel", js["selection"]["params"], data["selection"]["params"], "add")
        _effects_add(out, owner, js["effects"], data["effects"])


def _plan_effect(out, ref, js, fxj, data, mode):
    e = data["effect"]
    owner = ref["owner"]
    if ref["fx"] is not None:
        if fxj["type"] != e["type"]:
            raise LookError(f"that effect is {_fx.EFFECTS[fxj['type']]['label']}, the look is {_fx.EFFECTS[e['type']]['label']}")
        _existing_effect(out, owner, ref["fx"], fxj, e, mode)
        return
    if len(js["effects"]) >= _md.MAX_EFFECTS:
        raise LookError("there is no room for another effect here")
    _new_effect(out, owner, len(js["effects"]), e)


def plan_look(look, comp, to, mode="replace", adjust="live"):
    """(commands, notes) that apply `look` (a role "look" look, or a preset: then see plan_preset) to the owner at
    path `to`. LookError for a mismatch (a layer look on a clip, an empty cell, a different effect type). Reads
    `comp` only. The commands are ordinary model commands, in order, for one `batch` of owner `ref['owner']`."""
    if look["role"] == "preset":
        return plan_preset(look, comp, to, mode if mode in MODES else "add", adjust)
    if mode not in MODES:
        raise LookError("mode must be replace or add")
    ref, js, fxj = owner_state(comp, to, adjust)
    kind = look["kind"]
    if kind in ("clip", "layer") and ref["kind"] != kind:
        raise LookError(f"this is a {kind} look and {to} is a {ref['kind']}")
    if kind == "effect" and ref["kind"] not in ("clip", "layer", "effect"):
        raise LookError("an effect look goes onto a clip, a layer or one effect")
    out = _Out(adjust)
    if kind == "clip":
        _plan_clip(out, ref, js, look["data"], mode)
    elif kind == "layer":
        _plan_layer(out, ref, js, look["data"], mode)
    else:
        _plan_effect(out, ref, js, fxj, look["data"], mode)
    return out.cmds, out.notes


# ---------------------------------------------------------------------------------------------- sound presets
def _trig(source, decay, amount, **kw):
    return dict(kind="trigger", source=source, decay_beats=decay, mode="add", amount=amount, **kw)


def _preset(pid, label, description, applies_to, steps, effects=()):
    return dict(id=pid, label=label, description=description, applies_to=list(applies_to), effects=list(effects), steps=steps)


def _own(ctl, specs, **kw):
    return dict(find=[dict(on="owner", control=ctl)], drivers=specs, **kw)


def _fxstep(etype, ctl, specs, ensure=True, **kw):
    cand = dict(on="effect", type=etype, control=ctl)
    if ensure:
        cand["ensure"] = True
    cand.update(kw)
    return dict(find=[cand], drivers=specs)


STARTER_PRESETS = [
    _preset("pulse_kick", "Pulse on the kick",
            "The clip swells a little on every kick and settles back over half a beat.", ["clip"],
            [_own("scale", [_trig("kick", 0.5, 0.04)])]),
    _preset("breathe_bass", "Breathe with the bass",
            "Opacity follows the low end: louder bass, brighter picture, with a slow fade when it drops.", ["clip", "layer"],
            [_own("opacity", [dict(kind="audio", source="low", mode="scale", depth=0.35, attack_ms=40, release_ms=700)])]),
    _preset("shimmer_highs", "Shimmer on the highs",
            "A glow that swells with the high end (hats, cymbals, air). Adds a Glow effect if there is none.",
            ["clip", "layer", "effect"],
            [_fxstep("glow", "amount", [dict(kind="audio", source="high", mode="add", amount=0.4, attack_ms=10, release_ms=250)],
                     base_on_add=0.15)], effects=["glow"]),
    _preset("sway_bar", "Sway on the bar",
            "The clip turns a little and back, once every bar (4 beats).", ["clip"],
            [_own("rotate", [dict(kind="lfo", shape="sine", sync="beat", rate_beats=4.0, mode="add", amount=0.03)])]),
    _preset("snare_accent", "Flash on the snare",
            "A gentle brightness lift on each snare hit, easing off over a third of a beat. Kept modest on purpose "
            "(the output flash limiter still applies). Adds a Brightness and contrast effect if there is none.",
            ["clip", "layer", "effect"],
            [_fxstep("levels", "brightness", [_trig("snare", 0.35, 0.12)])], effects=["levels"]),
    _preset("ride_beat", "Ride the beat",
            "Playback speed pushes forward through each beat and snaps back (it owns the speed control while on).", ["clip"],
            [_own("speed", [dict(kind="lfo", shape="saw", sync="beat", rate_beats=1.0, mode="range", lo=0.5625, hi=0.75)])]),
    _preset("zoom_drop", "Zoom on the drop",
            "A zoom push you control with Macro 1: turn the dial up for the drop. Adds a Zoom pulse effect if there is none.",
            ["clip", "layer", "effect"],
            [_fxstep("zoom", "amount", [dict(kind="macro", index=0, mode="add", amount=0.35)])], effects=["zoom"]),
    _preset("tunnel_bass", "Tunnel speed from bass",
            "The flight through a tunnel speeds up with the bass. Needs a Fly: tunnel effect already on the selection.",
            ["clip", "layer", "effect"],
            [_fxstep("fly_tunnel", "travel", [dict(kind="audio", source="low", mode="add", amount=0.25, release_ms=400)], ensure=False)]),
    _preset("hue_steps", "Step the hue",
            "The colours jump one step round the wheel on every beat, through an 8-step pattern. Adds a Hue shift effect "
            "if there is none.", ["clip", "layer", "effect"],
            [_fxstep("hue", "amount", [dict(kind="step", steps=[i / 8.0 for i in range(8)], rate_beats=1.0, mode="add", amount=0.5)])],
            effects=["hue"]),
    _preset("open_phrase", "Open with the phrase",
            "A ring selection grows (or a brightness threshold drops) over 16 beats, then starts again. Needs an effect "
            "or layer with a ring or brightness selection.", ["clip", "layer", "effect"],
            [dict(find=[dict(on="owner_sel", kind="radial", control="radius"), dict(on="effect_sel", kind="radial", control="radius"),
                        dict(on="owner_sel", kind="luma", control="lo"), dict(on="effect_sel", kind="luma", control="lo")],
                  drivers=[dict(kind="lfo", shape="saw", sync="beat", rate_beats=16.0, mode="range", lo=0.1, hi=0.7)],
                  by_kind=dict(luma=[dict(kind="lfo", shape="saw", sync="beat", rate_beats=16.0, mode="range", lo=0.9, hi=0.3)]))]),
]


def _prepare_builtin(p):
    steps = []
    for s in p["steps"]:
        ns = _clean_step(dict(find=s["find"], drivers=s["drivers"]))
        if "by_kind" in s:
            ns["by_kind"] = {k: [_dr.validate(d) for d in v] for k, v in s["by_kind"].items()}
        steps.append(ns)
    return dict(p, steps=steps)


STARTER_PRESETS = [_prepare_builtin(p) for p in STARTER_PRESETS]
BUILTIN = {p["id"]: p for p in STARTER_PRESETS}


def builtin_look(pid):
    """A starter preset in the shape of a look (role "preset"), or None."""
    p = BUILTIN.get(pid)
    if p is None:
        return None
    look = dict(format=FORMAT, version=VERSION, id=p["id"], name=p["label"], kind="effect" if p["applies_to"] == ["effect"] else "clip",
                role="preset", tags=[], created=0.0, builtin=True, description=p["description"],
                data=dict(applies_to=p["applies_to"], effects=p["effects"], steps=p["steps"]))
    look["summary"] = summary(look)
    return look


class _Ctx:
    """What a recipe resolves its relative names against: the target owner and the effects as they will be (a step
    that adds an effect makes it visible to the steps after it)."""

    def __init__(self, ref, js, fxj, out):
        self.ref, self.js, self.out = ref, js, out
        self.owner = ref["owner"]
        self.is_effect = ref["fx"] is not None
        if self.is_effect:
            self.effects = [dict(index=ref["fx"], e=fxj, new=False)]
        else:
            self.effects = [dict(index=i, e=e, new=False) for i, e in enumerate(js["effects"])]
        self.count = len(js["effects"])                      # effects the owner will have
        self.drivers = {}                                    # path -> drivers as they will be

    def current(self, path, bank_entry):
        return self.drivers.setdefault(path, copy.deepcopy(bank_entry["drivers"]))

    def find(self, cand):
        """Resolve a candidate to (path, bank entry, label) without changing anything, or None."""
        on, ctl = cand["on"], cand["control"]
        if on == "owner" and not self.is_effect:
            b = self.js["params"].get(ctl)
            return (f"{self.owner}/{ctl}", b, cand) if b is not None else None
        if on == "motion" and self.ref["base"] == "clip" and not self.is_effect:
            b = self.js["motion"]["params"].get(ctl)
            return (f"{self.owner}/motion/{ctl}", b, cand) if b is not None else None
        if on == "owner_sel" and self.ref["base"] == "layer" and not self.is_effect and self.js["selection"]["kind"] == cand["kind"]:
            b = self.js["selection"]["params"].get(ctl)
            return (f"{self.owner}/sel/{ctl}", b, cand) if b is not None else None
        if on in ("effect", "effect_sel"):
            for fe in self.effects:
                e = fe["e"]
                if "type" in cand and e["type"] != cand["type"]:
                    continue
                if on == "effect_sel":
                    if e["selection"]["kind"] != cand["kind"]:
                        continue
                    b = e["selection"]["params"].get(ctl)
                    sub = "/sel"
                else:
                    b, sub = e["params"].get(ctl), ""
                if b is not None:
                    return (f"{self.owner}/fx/{fe['index']}{sub}/{ctl}", b, cand)
        return None

    def ensure(self, cand):
        """Add the effect `cand` needs (commands go to `out`) and resolve it, or None when there is no room."""
        if self.is_effect or self.count >= _md.MAX_EFFECTS or "type" not in cand:
            return None
        t, idx = cand["type"], self.count
        e = dict(type=t, enabled=True, params=_defaults(_fx.EFFECTS[t]["params"]),
                 selection=dict(kind="all", params={}))
        sel = cand.get("select") or (cand.get("kind") if cand["on"] == "effect_sel" else None)
        self.out.add(cmd="fx_add", target=self.owner, type=t)
        if sel and sel != "all":
            self.out.add(cmd="fx_select", target=self.owner, index=idx, kind=sel)
            e["selection"] = dict(kind=sel, params=_defaults(_fx.SELECTIONS[sel]["params"]))
        else:
            e["selection"] = dict(kind="all", params=_defaults(()))
        self.out.notes.append(f"Added {_fx.EFFECTS[t]['label']}.")
        self.effects.append(dict(index=idx, e=e, new=True))
        self.count += 1
        if "base_on_add" in cand and cand["on"] == "effect" and cand["control"] in e["params"]:
            self.out.add(cmd="set", path=f"{self.owner}/fx/{idx}/{cand['control']}", value=cand["base_on_add"])
            e["params"][cand["control"]]["base"] = cand["base_on_add"]
        return self.find(cand)


def plan_preset(preset, comp, to, mode="add", adjust="live"):
    """(commands, notes) for a sound preset (a starter preset dict, or a look with role "preset") on the owner `to`.
    mode "add": the preset's drivers are appended (never replacing one; an identical driver is not added twice).
    mode "replace": the drivers of each control the preset drives become the preset's. Steps whose effect is missing
    add it (`ensure`) or are skipped with a note. LookError when nothing at all could be done."""
    if mode not in MODES:
        raise LookError("mode must be add or replace")
    data = preset["data"] if "data" in preset else preset
    name = preset.get("name") or preset.get("label") or "This preset"
    ref, js, fxj = owner_state(comp, to, adjust)
    if ref["kind"] not in data["applies_to"]:
        what = {"clip": "a clip", "layer": "a layer", "effect": "an effect"}
        ok = " or ".join(what[k] for k in data["applies_to"])
        raise LookError(f"{name} is for {ok}, and {to} is {what[ref['kind']]}")
    out = _Out(adjust)
    ctx = _Ctx(ref, js, fxj, out)
    unresolved, did = [], 0
    for step in data["steps"]:
        hit, cand = None, None
        for c in step["find"]:                                      # first look for what is already there
            hit = ctx.find(c)
            if hit:
                cand = c
                break
        if not hit:
            for c in step["find"]:                                  # then for something the preset may add
                if c.get("ensure"):
                    hit = ctx.ensure(c)
                    if hit:
                        cand = c
                        break
        if not hit:
            unresolved.append(_missing_text(step))
            continue
        path, entry, _ = hit
        specs = step.get("by_kind", {}).get(cand.get("kind"), step["drivers"])
        cur = ctx.current(path, entry)
        control = control_label(cand)
        if mode == "replace":
            for i in range(len(cur) - 1, -1, -1):
                out.add(cmd="driver_remove", path=path, index=i)
            cur[:] = []
        added = 0
        for spec in specs:
            if spec in cur:
                continue
            if len(cur) >= MAX_DRIVERS:
                out.notes.append(f"{control} already has {MAX_DRIVERS} drivers, so nothing was added to it.")
                break
            out.add(cmd="driver_add", path=path, spec=copy.deepcopy(spec))
            cur.append(copy.deepcopy(spec))
            added += 1
        if added:
            did += 1
        else:
            out.notes.append(f"{control} already does that.")
    for u in unresolved:
        out.notes.append(u)
    if not out.cmds and unresolved:
        raise LookError(unresolved[0])
    return out.cmds, out.notes


def _missing_text(step):
    c = step["find"][0]
    if len(step["find"]) > 1 or c["on"] in ("owner_sel", "effect_sel"):
        return "Skipped the opening: nothing here has a ring or brightness selection yet (set an effect's Applies to first)."
    if c["on"] == "effect":
        return f"Skipped {control_label(c)}: there is no {_fx.EFFECTS[c['type']]['label']} effect here."
    if c["on"] == "motion":
        return f"Skipped {control_label(c)}: this clip has no motion with that control."
    return f"Skipped {control_label(c)}: there is no such control here."


# ---------------------------------------------------------------------------------------------- words
_SEL_WORDS = {("luma", "lo"): "brightness threshold", ("luma", "hi"): "brightness ceiling", ("radial", "radius"): "ring radius",
              ("radial", "width"): "ring width", ("hue", "center"): "colour position", ("band", "position"): "stripe position",
              ("band", "width"): "stripe width"}


def control_label(c):
    """A candidate or (kind, effect, control) as words: "Scale", "Glow amount", "Ring radius"."""
    ctl = c["control"].replace("_", " ")
    if c["on"] == "effect":
        return f"{_fx.EFFECTS[c['type']]['label']} {ctl}"
    if c["on"] in ("owner_sel", "effect_sel"):
        w = _SEL_WORDS.get((c["kind"], c["control"]), f"{_fx.SELECTIONS[c['kind']]['label'].lower()} {ctl}")
        return w.capitalize()
    if c["on"] == "motion":
        return f"Motion {ctl}"
    return ctl.capitalize()


_SOURCES = {"level": "the loudness", "low": "the bass", "mid": "the mids", "high": "the highs", "flux": "changes in the sound",
            "kick": "the kick", "snare": "the snare", "hat": "the hats", "onset": "every hit", "beat": "every beat", "bar": "every bar"}


def driver_phrase(spec):
    """One driver in words, without the control: "follows the kick", "swings on a 4 beat sine"."""
    k = spec["kind"]
    if k in ("audio", "trigger"):
        src = _SOURCES.get(spec["source"], spec["source"].replace("band", "band "))
        return f"follows {src}" if k == "audio" or spec["source"] not in ("beat", "bar", "onset") else f"jumps on {src}"
    if k == "lfo":
        n = spec["rate_beats"]
        return f"moves in a {spec['shape']} wave every {n:g} beat{'s' if n != 1 else ''}" if spec["sync"] == "beat" else \
            f"moves in a {spec['shape']} wave at {spec['rate_hz']:g} Hz"
    if k == "step":
        return f"steps through {len(spec['steps'])} values, {spec['rate_beats']:g} beat{'s' if spec['rate_beats'] != 1 else ''} each"
    if k == "clip":
        return "follows a curve drawn over the clip"
    if k == "breath":
        src = _SOURCES.get(spec["source"], spec["source"].replace("band", "band "))
        return f"breathes with {src}" + (" and keeps breathing in silence" if spec.get("drift", 0) > 0 else "")
    if k == "transition":
        what = "the column launch" if spec.get("source") == "comp" else "the layer's transition"
        return f"peaks half way through {what}" if spec.get("shape") == "peak" else f"follows {what}"
    return f"follows macro {spec['index'] + 1}"


def _selection_words(sel):
    k, p = sel["kind"], {n: b["base"] for n, b in sel["params"].items()}
    if k == "luma":
        return "on bright parts" if p.get("lo", 0.5) >= 0.5 else "on dark parts" if p.get("hi", 1.0) <= 0.5 else "in a brightness band"
    if k == "hue":
        return "on one colour"
    if k == "radial":
        return "in a disc" if p.get("width", 2.0) >= 2.0 else "in a ring"
    if k == "band":
        return "in a stripe"
    if k == "matte":
        return "through a matte"
    return ""


def _bank_lines(label_of, bank, defaults=None):
    lines = []
    for n, b in bank.items():
        for spec in b["drivers"]:
            lines.append(f"{label_of(n)} {driver_phrase(spec)}")
    return lines


def _effect_lines(e):
    label = _fx.EFFECTS[e["type"]]["label"]
    where = _selection_words(e["selection"])
    lines = [f"Adds {label}" + (f" {where}" if where else "") + ("" if e["enabled"] else " (switched off)")]
    lines += _bank_lines(lambda n: f"{label} {n.replace('_', ' ')}", e["params"])
    lines += _bank_lines(lambda n: f"{label} {_SEL_WORDS.get((e['selection']['kind'], n), n.replace('_', ' ')).lower()}",
                         e["selection"]["params"])
    return lines


def _changed(bank, defaults, label_of):
    out = []
    for n, b in bank.items():
        if n in defaults and not _same(b["base"], defaults[n]["base"]):
            out.append(f"{label_of(n)} set to {b['base']:g}")
    return out


def summary_lines(look):
    """What applying this look will do, one short line each, in plain words (for the preview list)."""
    d, lines = look["data"], []
    if look["role"] == "preset":
        for s in d["steps"]:
            c = s["find"][0]
            if len(s["find"]) > 1:
                names = " or ".join(dict.fromkeys(control_label(x).lower() for x in s["find"]))
                lines.append(f"{names[0].upper()}{names[1:]} {driver_phrase(s['drivers'][0])}")
                continue
            for spec in s["drivers"]:
                lines.append(f"{control_label(c)} {driver_phrase(spec)}")
            if c.get("ensure") and c["on"] in ("effect", "effect_sel"):
                lines[-1] += f" (adds {_fx.EFFECTS[c['type']]['label']} if missing)"
        return lines
    if look["kind"] == "effect":
        return _effect_lines(d["effect"])
    plain = (lambda n: n.replace("_", " ").capitalize())
    if look["kind"] == "clip":
        lines += _changed(d["params"], _defaults(_md.CLIP_PARAMS), plain)
        lines += _bank_lines(plain, d["params"])
        if d["motion"]["kind"] != "none":
            lines.append(f"Moves as: {_fx.MOTIONS[d['motion']['kind']]['label']}")
            lines += _bank_lines(lambda n: f"Motion {n.replace('_', ' ')}", d["motion"]["params"])
        if d["sync"] != "tempo":
            lines.append(f"Length syncs {d['sync']}")
        if d["direction"] != "forward":
            lines.append(f"Plays {d['direction']}")
        if d["actions"]:
            lines.append(f"{len(d['actions'])} onset action{'s' if len(d['actions']) != 1 else ''}")
    else:
        lines.append(f"Blend: {d['blend']}")
        lines += _changed(d["params"], _defaults(_md.LAYER_PARAMS), plain)
        lines += _bank_lines(plain, d["params"])
        if d["selection"]["kind"] != "all":
            lines.append(f"Layer shows only {_fx.SELECTIONS[d['selection']['kind']]['label'].lower()}")
        t = d["transition"]
        lines.append(f"Transition: {t['kind']}" + (f", {t['beats']:g} beats" if t["beats"] else ""))
    for e in d["effects"]:
        lines += _effect_lines(e)
    return lines


def _count_drivers(bank):
    return sum(len(b["drivers"]) for b in bank.values())


def summary(look):
    """A tiny summary for lists: "3 effects, 2 sound drivers"."""
    d = look["data"]
    if look["role"] == "preset":
        n = sum(len(s["drivers"]) for s in d["steps"])
        return f"{n} sound driver{'s' if n != 1 else ''}"
    effects = [d["effect"]] if look["kind"] == "effect" else d["effects"]
    n = sum(_count_drivers(e["params"]) + _count_drivers(e["selection"]["params"]) for e in effects)
    if look["kind"] == "clip":
        n += _count_drivers(d["params"]) + _count_drivers(d["motion"]["params"])
    elif look["kind"] == "layer":
        n += _count_drivers(d["params"]) + _count_drivers(d["selection"]["params"])
    parts = [f"{len(effects)} effect{'s' if len(effects) != 1 else ''}", f"{n} sound driver{'s' if n != 1 else ''}"]
    if look["kind"] == "clip" and d["motion"]["kind"] != "none":
        parts.append("motion")
    return ", ".join(parts)


def preset_entry(look):
    """The picker entry of a preset (starter or user)."""
    builtin = bool(look.get("builtin"))
    d = look["data"]
    return dict(id=look["id"], label=look["name"], description=look.get("description") or look["summary"],
                applies_to=list(d["applies_to"]), builtin=builtin)


# ---------------------------------------------------------------------------------------------- the store
def slugify(name):
    """A look name -> a file stem: lowercase letters, digits and single hyphens (never an underscore, so a user id can
    never equal a starter preset id). ValueError for an empty name."""
    if not isinstance(name, str):
        raise ValueError("a name is required")
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40].strip("-")
    if not s:
        raise ValueError("a name is required")
    return s + "-look" if s in _RESERVED else s


def valid_id(lid):
    return isinstance(lid, str) and bool(_ID.match(lid)) and lid not in _RESERVED


class LookStore:
    """`<state_dir>/looks/<slug>.json` plus a small `index.json`. Reads are tolerant (a broken file is skipped), writes
    are atomic. Safe to call from any thread; the engine does its file work on its worker."""

    def __init__(self, state_dir, now=time.time):
        self.dir = Path(state_dir) / "looks"
        self._now = now
        self._lock = threading.Lock()

    # ---- files
    def _path(self, lid):
        return self.dir / f"{lid}.json"

    def _read(self, path):
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                raise LookError("this look file is too large")
            raw = json.loads(path.read_bytes().decode("utf-8"))
        except FileNotFoundError:
            raise LookError("there is no such look") from None
        except LookError:
            raise
        except (OSError, ValueError, RecursionError):
            raise LookError("this look file is damaged") from None
        return clean_look(raw, path.stem)

    def _write(self, path, obj):
        text = json.dumps(obj, separators=(",", ":"))
        if len(text.encode("utf-8")) > MAX_FILE_BYTES:
            raise LookError("this look is too large to save")
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(tmp, "wb") as f:
                f.write(text.encode("utf-8"))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except OSError as ex:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise LookError(f"could not write {path.name}: {ex.strerror or type(ex).__name__}") from None

    def _ids_on_disk(self):
        try:
            return sorted(p.stem for p in self.dir.glob("*.json")
                          if p.stem != "index" and valid_id(p.stem) and p.stem not in BUILTIN)
        except OSError:
            return []

    # ---- the index
    @staticmethod
    def _entry(look):
        return dict(id=look["id"], name=look["name"], kind=look["kind"], role=look["role"], tags=look["tags"],
                    created=look["created"], summary=look["summary"])

    def _rebuild(self):
        entries = []
        for lid in self._ids_on_disk():
            try:
                entries.append(self._entry(self._read(self._path(lid))))
            except LookError:
                pass
        try:
            self._write(self.dir / "index.json", dict(format=INDEX_FORMAT, version=VERSION, looks=entries))
        except LookError:
            pass
        return entries

    def index(self):
        """Every readable look's index entry (looks and user presets), newest first. Rebuilt from the files when the
        index is missing, damaged or out of step with the folder."""
        with self._lock:
            ids = self._ids_on_disk()
            try:
                raw = json.loads((self.dir / "index.json").read_bytes().decode("utf-8"))
                entries = [e for e in raw["looks"] if isinstance(e, dict) and isinstance(e.get("id"), str)]
                ok = raw.get("format") == INDEX_FORMAT and sorted(e["id"] for e in entries) == ids
            except (OSError, ValueError, KeyError, TypeError, RecursionError):
                ok, entries = False, []
            if not ok:
                entries = self._rebuild()
            return sorted(entries, key=lambda e: (-float(e.get("created") or 0), e["id"]))

    def list_looks(self):
        return [e for e in self.index() if e.get("role") != "preset"]

    def list_presets(self):
        """Starter presets first, then the user's, each as the picker's entry (id, label, description, applies_to, builtin)."""
        out = [preset_entry(builtin_look(p["id"])) for p in STARTER_PRESETS]
        for e in self.index():
            if e.get("role") == "preset":
                try:
                    out.append(preset_entry(self._read(self._path(e["id"]))))
                except LookError:
                    pass
        return out

    # ---- single looks
    def load(self, lid):
        """A look (or a starter preset) by id; LookError with plain words when it cannot be had."""
        if not isinstance(lid, str) or not valid_id(lid):
            raise LookError("there is no such look")
        b = builtin_look(lid)
        if b is not None:
            return b
        return self._read(self._path(lid))

    def get(self, lid):
        try:
            return self.load(lid)
        except LookError:
            return None

    def save(self, look):
        """Write a new look (from `capture`) under a fresh slug made from its name; returns the saved look."""
        with self._lock:
            have = set(self._ids_on_disk())
            if len(have) >= MAX_LOOKS:
                raise LookError(f"there are already {MAX_LOOKS} saved looks")
            base = slugify(look["name"])
            lid, n = base, 1
            while lid in have or lid in BUILTIN:
                n += 1
                lid = f"{base[:44]}-{n}"
                if n > 999:
                    raise LookError("could not find a free name for this look")
            saved = clean_look(dict(look, id=lid, created=float(int(self._now()))), lid)
            self._write(self._path(lid), saved)
            self._rebuild()
        return saved

    def delete(self, lid):
        if lid in BUILTIN:
            raise LookError("the starter presets cannot be deleted")
        if not valid_id(lid):
            raise LookError("there is no such look")
        with self._lock:
            try:
                self._path(lid).unlink()
            except FileNotFoundError:
                raise LookError("there is no such look") from None
            except OSError as ex:
                raise LookError(f"could not delete it: {ex.strerror or type(ex).__name__}") from None
            self._rebuild()

    def rename(self, lid, name):
        if lid in BUILTIN:
            raise LookError("the starter presets cannot be renamed")
        look = self.load(lid)
        look["name"] = _clean_name(name)
        with self._lock:
            self._write(self._path(lid), look)
            self._rebuild()
        return look


def look_json(look):
    """A look as the `GET /api/looks/<id>` answer: the look plus `summary_lines`."""
    return dict(look, summary_lines=summary_lines(look))
