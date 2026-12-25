"""The composition: what is on the grid and how every control is set. Pure Python, no GL.

  Composition
    layers[]        bottom to top. Each: name, blend, bypass, solo, crossfader side, transition, a selection
                    (its key), effects, and a bank of controls (opacity).
    decks[]         pages of the grid. Each: name, a column count, and slots keyed "layer:column".
      ClipSlot      one library clip in one cell: its own controls (speed, scrub, scale, position, rotation,
                    colour), effects, sync mode, direction, and onset actions on the playhead.
    bank            master brightness, crossfader, and eight macro dials.

Everything is edited through `apply(command)` with a validated dict, the way the browser panel will send it; a
command that is wrong raises ValueError and changes nothing. Controls are addressed by path:

    comp/master                 layer/2/opacity            layer/2/sel/lo
    clip/0/2/5/speed            layer/2/fx/0/amount        clip/0/2/5/fx/1/sel/radius
         (deck/layer/column)    clip/0/2/5/motion/speed

What this module is not: it does not play anything. Which clip is playing, playheads, cueing and transitions
live in stage.transport; drawing lives in stage.render.
"""
import copy
import math
import re

from . import drivers as _dr
from . import effects as _fx
from . import playscenes as _playscenes
from . import text as _text
from .play import desk as _figures
from .clock import LAUNCH_UNITS
from .mapping.fairies import CONTROLS as FAIRY_CONTROLS
from .mapping.room import CONTROLS as ROOM_CONTROLS, clean_look as _clean_room_look
from .params import Param, ParamBank

FORMAT, VERSION = "stage-comp", 1
MAX_LAYERS, MAX_COLUMNS, MAX_DECKS, MAX_EFFECTS, MAX_ACTIONS, NAME_MAX = 16, 64, 32, 8, 8, 48
UNDO_DEPTH = 64
SIDES = ("a", "b", "both")
SYNCS = ("tempo", "half", "double", "free")          # how the clip's length follows the beat clock
DIRECTIONS = ("forward", "backward", "bounce")
# Play modes (Arena's Loop / Bounce / Random / Play Once & Clear / Play Once & Hold). "bounce" as a direction is the
# older spelling of the bounce play mode and still works. See DESIGN.md "Clip and layer launch options".
# once_next: play once, then launch the next filled cell of the row at the clip's end (a long clip's "advance").
PLAYS = ("loop", "bounce", "random", "once_clear", "once_hold", "once_next")
KINDS = ("loop", "long")        # a clip's kind: a beat loop, or a long clip (a whole video, played on time)
# iris: opens from the centre outward. aperture: the same, soft and fading in. dive: the view flies into the old
# picture while the new one opens from the centre. morph: the old picture bends into the new one.
TRANSITIONS = ("cut", "fade", "iris", "aperture", "dive", "morph", "soup", "morph3d", "melt3d", "unfold3d", "evert3d",
               "hollow3d", "flat3d", "pivot3d", "nest3d", "smoke3d", "mercury3d", "blocks")
# Those that end in 3d (stage.morph.KINDS) re-form one 3D model into the next when both clips are 3D models (DESIGN.md "3D morphs");
# between anything else they are a fade.
# blocks (stage.walltrans): a wall of blocks covers the old scene block by block and breaks open on the next one.
TRANSITION_UNITS = ("beats", "seconds")
ACTION_ON = ("kick", "snare", "hat", "onset", "beat", "bar")
ACTION_DO = ("jump", "restart", "reverse", "random")  # jump: move the playhead `beats`; random: to a random beat
BATCH_MAX = 200                                       # commands in one `batch`
BATCH_CMDS = ("set", "driver_add", "driver_update", "driver_remove", "fx_add", "fx_remove", "fx_move", "fx_set",
              "fx_select", "slot_opts", "slot_motion", "layer_set", "layer_select")

LAYER_PARAMS = (Param("opacity", 0, 1, 1.0),
                # the luma key blends (luma_key, luma_key_inv): where the key sits in the layer's brightness and how soft
                Param("key_threshold", 0, 1, 0.15), Param("key_soft", 0, 1, 0.1))
CLIP_PARAMS = (Param("speed", -4, 4, 1.0), Param("scrub", 0, 1, 0.0, wrap=True), Param("opacity", 0, 1, 1.0),
               Param("scale", 0.1, 4, 1.0), Param("x", -1, 1, 0.0), Param("y", -1, 1, 0.0),
               Param("rotate", 0, 1, 0.0, wrap=True))
COMP_PARAMS = (Param("master", 0, 1, 1.0), Param("crossfade", 0, 1, 0.0)) + tuple(Param(f"macro{i}", 0, 1, 0.0) for i in range(8)) \
    + tuple(Param(c[0], c[1], c[2], c[3]) for c in ROOM_CONTROLS + FAIRY_CONTROLS)          # the look that flows round the mapped shapes (stage.mapping.room), and who lives behind them (stage.mapping.fairies)


def _bank(params):
    return ParamBank({p.name: p for p in params})


def _perf_path(path):
    """A performance value (master, crossfader, macros): a plain `set` of it is never an undo step. The composition's
    effect controls (comp/fx/...) and its room look (comp/room_...) are ordinary edits."""
    return path.startswith("comp/") and not path.startswith(("comp/fx/", "comp/room_", "comp/fairy_"))


_INDEX = re.compile(r"[0-9]{1,3}\Z")        # one spelling per number in a control path (ASCII digits only)


def _finite(v):
    """A finite float, or None. Safe for ints too large for a float (a 400-digit JSON number)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except OverflowError:
        return None
    return f if math.isfinite(f) else None


def _bool(v, what):
    if not isinstance(v, bool):
        raise ValueError(f"{what} must be true or false")
    return v


def _path_ints(parts, text):
    if not all(_INDEX.match(p) for p in parts):
        raise ValueError(f"bad path {text!r}")
    return [int(p) for p in parts]


def _int(v, lo, hi, what):
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise ValueError(f"{what} must be a whole number from {lo} to {hi}")
    return v


def _name(v, fallback=None):
    if not isinstance(v, str) or not v.strip():
        if fallback is not None:
            return fallback
        raise ValueError("a name is required")
    return v.strip()[:NAME_MAX]


def _choice(v, allowed, what):
    if not isinstance(v, str) or v not in allowed:
        raise ValueError(f"unknown {what} {v!r}")
    return v


def _num(v, lo, hi, what):
    f = _finite(v)
    if f is None or not lo <= f <= hi:
        raise ValueError(f"{what} must be a number from {lo} to {hi}")
    return f


def clean_clip(raw):
    """The few facts about a library clip that a slot keeps (the library record stays the source of truth)."""
    if not isinstance(raw, dict):
        raise ValueError("clip: not a dict")
    cid = raw.get("id")
    if not isinstance(cid, str) or not 1 <= len(cid) <= 64:
        raise ValueError("clip: an id is required")
    fps = raw.get("fps", 30.0)
    if isinstance(fps, (list, tuple)) and len(fps) == 2:                 # the library gives (num, den)
        num, den = _finite(fps[0]), _finite(fps[1])
        fps = num / den if num is not None and den else None
    elif isinstance(fps, dict):
        num, den = _finite(fps.get("num")), _finite(fps.get("den"))
        fps = num / den if num is not None and den else None
    name = raw.get("name") if isinstance(raw.get("name"), str) and raw.get("name").strip() else raw.get("slug")
    out = dict(id=cid, name=_name(name, cid[:8]), beats=_num(raw.get("beats"), 1e-3, 4096, "clip beats"),
               frames=int(_num(raw.get("frames", 1), 1, 10_000_000, "clip frames")), fps=_num(fps, 0.001, 1000, "clip fps"))    # a still image is under 1
    # optional, from the library (loopkit FORMAT.md "Long clips"): what kind of clip and how it wants to be played.
    # Only kept when present, so a beat loop's clip dict stays exactly what it was.
    if raw.get("kind") == "long":
        out["kind"] = "long"
    if raw.get("play") in PLAYS:
        out["play"] = raw["play"]
    if isinstance(raw.get("protect"), bool):
        out["protect"] = raw["protect"]
    return out


def clean_transition(raw):
    if not isinstance(raw, dict):
        raise ValueError("transition: not a dict")
    kind = _choice(raw.get("kind"), TRANSITIONS, "transition")
    # unit "beats" (default: the length follows the tempo) or "seconds" (tempo independent, as Arena measures it).
    # Both lengths are kept so switching the unit back and forth loses nothing.
    more = dict(back=_bool(raw.get("back", False), "transition back")) if kind == "blocks" else {}      # played the other way round
    return dict(more, kind=kind, beats=_num(raw.get("beats", 0), 0, 64, "transition beats"),
                unit=_choice(raw.get("unit", "beats"), TRANSITION_UNITS, "transition unit"),
                seconds=_num(raw.get("seconds", 1.0), 0, 60, "transition seconds"),
                soft=_num(raw.get("soft", {"aperture": 0.35, "soup": 0.3, "blocks": 0.35}.get(kind, 0.05)), 0, 1, "transition softness"),
                x=_num(raw.get("x", 0.0), -1, 1, "transition centre x"), y=_num(raw.get("y", 0.0), -1, 1, "transition centre y"))


def clean_actions(raw):
    if not isinstance(raw, list) or len(raw) > MAX_ACTIONS:
        raise ValueError(f"actions: a list of at most {MAX_ACTIONS}")
    out = []
    for a in raw:
        if not isinstance(a, dict):
            raise ValueError("action: not a dict")
        out.append(dict(on=_choice(a.get("on"), ACTION_ON, "action trigger"), do=_choice(a.get("do"), ACTION_DO, "action"),
                        beats=_num(a.get("beats", 1.0), -64, 64, "action beats"),
                        chance=_num(a.get("chance", 1.0), 0, 1, "action chance")))
    return out


def _clean_play(v, slot=None):
    return _choice(v, PLAYS, "play mode")


# Launch options of a clip slot beyond sync / direction / actions: name -> default. Each has a cleaner in _SLOT_CLEAN
# taking (value, slot) and raising ValueError with a clear message. They are saved in the show file (a file without
# one loads the default), set with `slot_opts`, copied by a NEXT commit and undone with the slot.
def _clean_unit(v, slot=None):
    """A launch unit override: null follows the next level up (clip, then column, then the global launch unit)."""
    if v is None:
        return None
    if not isinstance(v, str) or v not in LAUNCH_UNITS:
        raise ValueError(f"unknown launch unit {v!r}: use null or one of " + ", ".join(LAUNCH_UNITS))
    return v


def _clean_slot_transition(v, slot=None):
    """A clip's own transition, used when it is launched; null = the layer's."""
    return None if v is None else clean_transition(v)


RATE_MIN, RATE_MAX = 0.1, 8.0


def _clean_point(what):
    def clean(v, slot=None):
        return _num(v, 0.0, 1.0, what)
    return clean


def _clean_rate(v, slot=None):
    return _num(v, RATE_MIN, RATE_MAX, "rate")


def check_window(loop_in, loop_out, frames):
    """In and out points (shares of the clip) must keep at least one frame between them, in before out."""
    if not loop_in < loop_out or (loop_out - loop_in) * frames < 1.0 - 1e-9:
        raise ValueError(f"loop_in must be before loop_out with at least one frame between them (got {loop_in:g}, {loop_out:g})")


# Trigger styles: normal (a launch replaces), toggle (launching the playing clip stops it), gate (plays while held:
# `launch_cell` with op "down" then "up"). Arena calls gate "Piano".
TRIGGERS = ("normal", "toggle", "gate")


def _clean_trigger(v, slot=None):
    return _choice(v, TRIGGERS, "trigger style")


def _clean_slot_autopilot(v, slot=None):
    """A clip's own autopilot (action may be "off" to hold this clip); null = the layer's."""
    return None if v is None else clean_autopilot(v, getattr(slot, "autopilot", None))   # a partial dict keeps the rest (M6)


def _clean_skin(v, slot=None):
    """A 3D model's skin: a library loop wrapped onto its surface (the clip dict the library gives), or None."""
    if v is None:
        return None
    if slot is not None and not str(getattr(slot, "clip_id", "")).startswith(_fx.MODEL_PREFIX):
        raise ValueError("skin: only a 3D model clip takes a skin")
    c = clean_clip(v)
    if c["id"].startswith(("live:", _fx.GEN_PREFIX, _fx.MODEL_PREFIX)):
        raise ValueError("skin: a skin is a library loop")
    return c


SCENE_MAX = 3                   # more models in a 3D scene besides the cell's own (stage.scene_physics.MAX_MEMBERS - 1)


def _clean_scene(v, slot=None):
    """A 3D scene: the model ids ("model:<name>") that share the cell's 3D space with its own model, or None. An empty
    list is None. The same model may come more than once."""
    if v is None or (isinstance(v, (list, tuple)) and not v):
        return None
    if slot is not None and not str(getattr(slot, "clip_id", "")).startswith(_fx.MODEL_PREFIX):
        raise ValueError("scene: only a 3D model clip takes a scene")
    if not isinstance(v, (list, tuple)):
        raise ValueError("scene: a list of 3D model ids")
    if len(v) > SCENE_MAX:
        raise ValueError(f"scene: at most {SCENE_MAX} more models (a scene is at most {SCENE_MAX + 1})")
    out = []
    for m in v:
        if not isinstance(m, str) or not m.startswith(_fx.MODEL_PREFIX) or _fx.gen_name(m) != _fx.MODEL_BANK:
            raise ValueError(f"scene: {str(m)[:64]!r} is not a 3D model id (model:<name>, a model name)")
        out.append(m)
    return out


MORPH_MAX = 4                   # more models in a morph chain besides the cell's own (stage.morph.MAX)


def _clean_morph(v, slot=None):
    """A morph chain: the model ids ("model:<name>") the cell's own model re-forms into, in turn, or None. An empty
    list is None. The same model may come more than once."""
    if v is None or (isinstance(v, (list, tuple)) and not v):
        return None
    if slot is not None and not str(getattr(slot, "clip_id", "")).startswith(_fx.MODEL_PREFIX):
        raise ValueError("morph: only a 3D model clip takes a morph chain")
    if not isinstance(v, (list, tuple)):
        raise ValueError("morph: a list of 3D model ids")
    if len(v) > MORPH_MAX:
        raise ValueError(f"morph: at most {MORPH_MAX} more models (a chain is at most {MORPH_MAX + 1})")
    out = []
    for m in v:
        if not isinstance(m, str) or not m.startswith(_fx.MODEL_PREFIX) or _fx.gen_name(m) != _fx.MODEL_BANK:
            raise ValueError(f"morph: {str(m)[:64]!r} is not a 3D model id (model:<name>, a model name)")
        out.append(m)
    return out


def _clean_protect(v, slot=None):
    """Play to the end: null follows the clip (on for a long clip or a natural loop), true or false sets it."""
    if v is None or isinstance(v, bool):
        return v
    raise ValueError("protect must be true, false or null")


SLOT_OPTS = dict(play="loop", launch_unit=None, transition=None, loop_in=0.0, loop_out=1.0, rate=1.0, trigger="normal",
                 autopilot=None, skin=None, scene=None, morph=None, protect=None, text=None, figures=None)
_SLOT_CLEAN = dict(play=_clean_play, launch_unit=_clean_unit, transition=_clean_slot_transition,
                   loop_in=_clean_point("loop_in"), loop_out=_clean_point("loop_out"), rate=_clean_rate,
                   trigger=_clean_trigger, autopilot=_clean_slot_autopilot, skin=_clean_skin, scene=_clean_scene, morph=_clean_morph,
                   protect=_clean_protect, text=_text.clean_slot, figures=_figures.clean_slot)
# Options of a layer (Arena's Ignore Column Trigger and Fader Start). Set with `layer_set`; NEXT stages them with the
# rest of the layer's settings. ignore_column: a column launch skips this layer. fader_start: raising the layer's
# opacity from 0 restarts its clip.
# autopilot: what the clip autopilot does on this layer (it runs only while the engine's `autopilot` switch is on).
AUTOPILOT_ACTIONS = ("off", "next", "prev", "random", "first")
AUTOPILOT_UNITS = ("loops", "bars")
AUTOPILOT_DEFAULT = dict(action="off", after=4, unit="loops")


def clean_autopilot(v, base=None):
    """{action, after: 1..256, unit: loops | bars}; missing keys come from `base` (or the default)."""
    if not isinstance(v, dict):
        raise ValueError("autopilot must be an object {action, after, unit}")
    bad = [k for k in v if k not in AUTOPILOT_DEFAULT]
    if bad:
        raise ValueError(f"autopilot: unknown field {str(bad[0])[:32]!r}")
    b = dict(AUTOPILOT_DEFAULT, **(base or {}))
    return dict(action=_choice(v.get("action", b["action"]), AUTOPILOT_ACTIONS, "autopilot action"),
                after=_int(v.get("after", b["after"]), 1, 256, "autopilot after"),
                unit=_choice(v.get("unit", b["unit"]), AUTOPILOT_UNITS, "autopilot unit"))


# stable: the steady base layer under the changing ones. Automatic drivers (the Full show, the co-pilot, the clip
# autopilot, AI senders) never replace its clip before that clip ends; a hand always can. Long clips go there.
LAYER_OPTS = dict(ignore_column=False, fader_start=False, autopilot=dict(AUTOPILOT_DEFAULT), stable=False)
_LAYER_CLEAN = dict(ignore_column=lambda v: _bool(v, "ignore_column"), fader_start=lambda v: _bool(v, "fader_start"),
                    autopilot=clean_autopilot, stable=lambda v: _bool(v, "stable"))
# Options of a grid column, per deck (Arena's column beat snap). Set with `column_set {deck, column, ...}`.
COLUMN_OPTS = dict(launch_unit=None, room=None)                  # room: the Room look this column brings along (stage.mapping.room.clean_look)
_COLUMN_CLEAN = dict(launch_unit=_clean_unit, room=_clean_room_look)


class Selection:
    def __init__(self, kind="all"):
        self.kind = _choice(kind, _fx.SELECTIONS, "selection")
        self.bank = _bank(_fx.SELECTIONS[self.kind]["params"])

    def to_json(self):
        return dict(kind=self.kind, params=self.bank.to_json())

    @classmethod
    def from_json(cls, raw):
        try:
            s = cls(raw.get("kind", "all"))
            s.bank.load_json(raw.get("params"))
            return s
        except (ValueError, AttributeError):
            return cls()


class Motion:
    """How a clip travels through the picture: a kind plus its own bank of controls (effects.MOTIONS)."""

    def __init__(self, kind="none"):
        self.kind = _choice(kind, _fx.MOTIONS, "motion")
        self.bank = _bank(_fx.MOTIONS[self.kind]["params"])

    def to_json(self):
        return dict(kind=self.kind, params=self.bank.to_json())

    @classmethod
    def from_json(cls, raw):
        try:
            m = cls(raw.get("kind", "none"))
            m.bank.load_json(raw.get("params"))
            return m
        except (ValueError, AttributeError):
            return cls()


class Effect:
    def __init__(self, type_):
        self.type = _choice(type_, _fx.EFFECTS, "effect")
        self.bank = _bank(_fx.EFFECTS[self.type]["params"])
        self.selection = Selection()
        self.enabled = True
        self.origin = None       # in a pending (NEXT) copy: the live Effect this one was copied from, so a commit can keep it
        self._gone = None        # an ISF effect whose file is not here: what the show said about it, kept as it was

    def to_json(self):
        if self._gone is not None:
            return dict(copy.deepcopy(self._gone), enabled=self.enabled, selection=self.selection.to_json())
        return dict(type=self.type, enabled=self.enabled, params=self.bank.to_json(), selection=self.selection.to_json())

    @classmethod
    def from_json(cls, raw):
        typ = raw.get("type") if isinstance(raw, dict) else None
        if _fx.is_isf(typ) and typ not in _fx.EFFECTS:                    # it draws nothing, and is saved again as it came
            e = cls("invert")
            e.type, e.bank = typ, _bank(())
            e._gone = dict(type=typ, enabled=True, params=copy.deepcopy(raw.get("params")), selection=None)
        else:
            e = cls(typ)                                                  # ValueError: the caller skips it
        e.enabled = bool(raw.get("enabled", True))
        e.bank.load_json(raw.get("params"))
        e.selection = Selection.from_json(raw.get("selection"))
        return e


def _effects_from(raw):
    out = []
    for r in (raw if isinstance(raw, list) else [])[:MAX_EFFECTS]:
        try:
            out.append(Effect.from_json(r))
        except ValueError:
            pass
    return out


class ClipSlot:
    def __init__(self, clip):
        c = clean_clip(clip)
        self.clip_id, self.name, self.beats, self.frames, self.fps = c["id"], c["name"], c["beats"], c["frames"], c["fps"]
        self.kind = c.get("kind", "loop")
        self._clip_play, self._clip_protect = c.get("play"), c.get("protect")
        self.bank = _bank(CLIP_PARAMS)
        self.effects = []
        self.sync, self.direction, self.actions = "tempo", "forward", []
        for k, v in SLOT_OPTS.items():
            setattr(self, k, copy.deepcopy(v))
        if self.kind == "long":          # a whole video: it runs on time at its own frame rate, played as it asks
            self.sync = "free"
        if self._clip_play is not None:
            self.play = self._clip_play
        self.motion = Motion()
        self.uid = 0             # stable identity, unique across the composition (set by Composition), kept through moves
        # a generator (clip id "gen:<name>", stage.effects.GENERATORS) has its own bank of controls: clip/.../gen/<ctl>
        # (an ISF generator whose file is not here keeps its place, draws nothing and keeps its controls as they were)
        if self.clip_id.startswith(_fx.GEN_PREFIX) and _fx.gen_name(self.clip_id) is None and not _fx.is_isf_clip(self.clip_id):
            raise ValueError(f"clip: unknown generator {self.clip_id!r}")
        # a 3D model (clip id "model:<name>", stage/meshes.py) has the bank stage.effects.MODEL at the same paths
        if self.clip_id.startswith(_fx.MODEL_PREFIX) and _fx.gen_name(self.clip_id) is None:
            raise ValueError(f"clip: a model name is lower case letters, digits, - and _: {self.clip_id!r}")
        gname = _fx.gen_name(self.clip_id)
        self.gen = _bank(_fx.GEN_SPECS[gname]["params"]) if gname else None
        self._gen_gone = None

    @property
    def protected(self):
        """Play to the end before an automatic driver may replace it: the slot's own `protect` when set, else what
        the clip asks (on for a long clip and a natural loop)."""
        if self.protect is not None:
            return self.protect
        if self._clip_protect is not None:
            return self._clip_protect
        return self.kind == "long"

    def clip_dict(self):
        out = dict(id=self.clip_id, name=self.name, beats=self.beats, frames=self.frames, fps=self.fps)
        if self.kind == "long":
            out["kind"] = "long"
        if self._clip_play is not None:
            out["play"] = self._clip_play
        if self._clip_protect is not None:
            out["protect"] = self._clip_protect
        return out

    def gen_values(self, dt, sig):
        """The generator's evaluated controls (drivers stepped), {} for a clip. For the transport's plan (draw "gen")."""
        return self.gen.values(dt, sig) if self.gen is not None else {}

    def gen_peek(self):
        return self.gen.peek() if self.gen is not None else {}

    def to_json(self):
        out = dict(uid=self.uid, clip=self.clip_dict(),
                   name=self.name, params=self.bank.to_json(), effects=[e.to_json() for e in self.effects],
                   sync=self.sync, direction=self.direction, actions=copy.deepcopy(self.actions),
                   motion=self.motion.to_json(), **{k: copy.deepcopy(getattr(self, k)) for k in SLOT_OPTS})
        if self.gen is not None:
            out["gen"] = self.gen.to_json()
        elif self._gen_gone is not None:
            out["gen"] = copy.deepcopy(self._gen_gone)
        return out

    @classmethod
    def from_json(cls, raw):
        s = cls(raw.get("clip") if isinstance(raw, dict) else None)       # ValueError: the caller skips it
        uid = raw.get("uid")
        s.uid = uid if isinstance(uid, int) and not isinstance(uid, bool) and uid > 0 else 0
        s.bank.load_json(raw.get("params"))
        s.effects = _effects_from(raw.get("effects"))
        s.motion = Motion.from_json(raw.get("motion"))
        if s.gen is not None:
            s.gen.load_json(raw.get("gen"))
        elif _fx.is_isf_clip(s.clip_id) and isinstance(raw.get("gen"), dict):
            s._gen_gone = copy.deepcopy(raw["gen"])
        s.sync = raw.get("sync") if raw.get("sync") in SYNCS else "tempo"
        s.direction = raw.get("direction") if raw.get("direction") in DIRECTIONS else "forward"
        try:
            s.actions = clean_actions(raw.get("actions", []))
        except ValueError:
            s.actions = []
        for k in SLOT_OPTS:                                # an old file has none of these: the defaults stay
            if k in raw:
                try:
                    setattr(s, k, _SLOT_CLEAN[k](raw[k], s))
                except (ValueError, TypeError, AttributeError):
                    pass
        try:
            check_window(s.loop_in, s.loop_out, s.frames)
        except ValueError:
            s.loop_in, s.loop_out = 0.0, 1.0               # a broken window plays the whole clip
        return s


class Layer:
    def __init__(self, name, uid=0):
        self.name, self.uid = name, uid                  # uid: stable across moves, so the transport can follow a layer
        self.blend, self.bypass, self.solo, self.side = _fx.BLENDS[0], False, False, "both"
        self.fx_layer = False                            # an effect layer never plays clips (its grid row is inert)
        for k, v in LAYER_OPTS.items():                  # ignore_column, fader_start, autopilot (see LAYER_OPTS)
            setattr(self, k, copy.deepcopy(v))
        self.transition = clean_transition(dict(kind="fade", beats=1.0))
        self.selection = Selection()
        self.effects = []
        self.bank = _bank(LAYER_PARAMS)

    def to_json(self):
        return dict(name=self.name, uid=self.uid, blend=self.blend, bypass=self.bypass, solo=self.solo, side=self.side,
                    fx_layer=self.fx_layer, transition=dict(self.transition), selection=self.selection.to_json(),
                    effects=[e.to_json() for e in self.effects], params=self.bank.to_json(),
                    **{k: copy.deepcopy(getattr(self, k)) for k in LAYER_OPTS})

    @classmethod
    def from_json(cls, raw, fallback):
        if not isinstance(raw, dict):
            return cls(fallback)
        uid = raw.get("uid")
        l = cls(_name(raw.get("name"), fallback), uid if isinstance(uid, int) and not isinstance(uid, bool) and uid > 0 else 0)
        l.blend = raw.get("blend") if raw.get("blend") in _fx.BLENDS else _fx.BLENDS[0]
        l.bypass, l.solo = bool(raw.get("bypass", False)), bool(raw.get("solo", False))
        l.side = raw.get("side") if raw.get("side") in SIDES else "both"
        l.fx_layer = raw.get("fx_layer") is True
        for k in LAYER_OPTS:                              # an old file has none of these: the defaults stay
            if k in raw:
                try:
                    setattr(l, k, _LAYER_CLEAN[k](raw[k]))
                except (ValueError, TypeError, AttributeError):
                    pass
        try:
            l.transition = clean_transition(raw.get("transition"))
        except ValueError:
            pass
        l.selection = Selection.from_json(raw.get("selection"))
        l.effects = _effects_from(raw.get("effects"))
        l.bank.load_json(raw.get("params"))
        return l


class Deck:
    def __init__(self, name, columns):
        self.name, self.columns, self.slots = name, columns, {}        # slots: (layer, column) -> ClipSlot
        self.cols = {}                   # column -> {option: value}, only options that differ from COLUMN_OPTS

    def column_opts(self, column):
        """Every option of one column (COLUMN_OPTS defaults filled in)."""
        return dict(COLUMN_OPTS, **self.cols.get(column, {}))

    def set_column_opts(self, column, values):
        merged = dict(self.cols.get(column, {}), **values)
        merged = {k: v for k, v in merged.items() if v != COLUMN_OPTS[k]}
        if merged:
            self.cols[column] = merged
        else:
            self.cols.pop(column, None)

    def to_json(self):
        return dict(name=self.name, columns=self.columns, slots={f"{l}:{c}": s.to_json() for (l, c), s in sorted(self.slots.items())},
                    column_opts={str(k): dict(v) for k, v in sorted(self.cols.items())})

    def load_column_opts(self, raw):
        """Tolerant: a missing or broken entry is dropped (an old file has none)."""
        for key, opts in (raw if isinstance(raw, dict) else {}).items():
            try:
                col = int(key)
            except (TypeError, ValueError):
                continue
            if not 0 <= col < self.columns or not isinstance(opts, dict):
                continue
            clean = {}
            for k, v in opts.items():
                if k in COLUMN_OPTS:
                    try:
                        clean[k] = _COLUMN_CLEAN[k](v)
                    except (ValueError, TypeError):
                        pass
            self.set_column_opts(col, clean)


def _link_effects(src, dst):
    """After copying `src` into `dst`: remember, on each copied effect, the live effect it came from."""
    for a, b in zip(src.effects, dst.effects):
        b.origin = a


def _merge_bank(dst, src):
    """Make `dst` (live) read like `src` (pending), touching only what differs so unchanged drivers keep running."""
    for name in dst.params:
        if name not in src.params:
            continue
        if dst.base(name) != src.base(name):
            dst.set_base(name, src.base(name))
        have, want = dst.drivers(name), src.drivers(name)
        for i, spec in enumerate(want):
            if i >= len(have):
                dst.add_driver(name, spec)
            elif have[i] != spec:
                dst.update_driver(name, i, spec)
        for i in range(len(have) - 1, len(want) - 1, -1):
            dst.remove_driver(name, i)


def _merge_selection(dst, src):
    if dst.selection.kind == src.selection.kind:
        _merge_bank(dst.selection.bank, src.selection.bank)
    else:
        dst.selection = src.selection


def _merge_owner(live, pend):
    """Selection (if the owner has one), effects and controls of a pending copy into the live layer or slot."""
    if hasattr(live, "selection"):
        _merge_selection(live, pend)
    _merge_bank(live.bank, pend.bank)
    taken, out = set(), []
    for pe in pend.effects:
        o = pe.origin
        if o is not None and id(o) not in taken and any(o is e for e in live.effects) and o.type == pe.type:
            taken.add(id(o))
            o.enabled = pe.enabled
            _merge_selection(o, pe)
            _merge_bank(o.bank, pe.bank)
            out.append(o)
        else:
            pe.origin = None
            out.append(pe)
    live.effects = out


def _owner_banks(prefix, o):
    """{control path prefix: bank} for every bank of a layer or slot, as Composition._control addresses them."""
    out = {prefix: o.bank}
    if hasattr(o, "selection"):
        out[prefix + "/sel"] = o.selection.bank
    if hasattr(o, "motion"):
        out[prefix + "/motion"] = o.motion.bank
    if getattr(o, "gen", None) is not None:
        out[prefix + "/gen"] = o.gen
    for j, e in enumerate(o.effects):
        out[f"{prefix}/fx/{j}"] = e.bank
        out[f"{prefix}/fx/{j}/sel"] = e.selection.bank
    return out


def _mirror_bank(live, pend):
    for name in pend.params:
        if name in live.params and live._specs[name] == pend._specs[name]:
            for a, b in zip(live._rts[name], pend._rts[name]):
                b.out = a.out


def _mirror_owner(live, pend):
    _mirror_bank(live.bank, pend.bank)
    if hasattr(live, "selection") and live.selection.kind == pend.selection.kind:
        _mirror_bank(live.selection.bank, pend.selection.bank)
    for pe in pend.effects:
        o = pe.origin
        if o is not None and any(o is e for e in live.effects):
            _mirror_bank(o.bank, pe.bank)
            if o.selection.kind == pe.selection.kind:
                _mirror_bank(o.selection.bank, pe.selection.bank)


SCENE_DECK, SCENE_LAYER = "Room scenes", "Room scene"       # where stage.scenes puts its clips


class Composition:
    def __init__(self):
        self.layers, self.decks, self.deck = [], [], 0
        self.bank = _bank(COMP_PARAMS)
        self.effects = []                # the composition's own effect chain (target "comp", paths comp/fx/<i>/<ctl>)
        self._undo, self._redo, self._merge = [], [], None
        self.revision = 0                # goes up on every change: the panel refetches the structure only then
        self._slot_seq = 0               # the highest slot uid handed out: a cleared slot's uid is never reused
        # Adjust target NEXT: pending copies of layer settings and of playing slots, keyed by uid. They are not part
        # of the file, not undo steps, and they never move `revision`; `adjust_rev` counts their changes.
        self._adj_layers, self._adj_slots = {}, {}
        self.adjust_rev = 0              # every change to the pending copies
        self.adjust_shape = 0            # copies made, dropped or committed, or an edit that is not a plain value
        self.live_probe = None           # set by the transport: a callable returning the uids of the slots now drawing
        self._peek = False               # while a NEXT command is being checked: look through to existing pending copies
        self._nx = None                  # while a NEXT command runs: the pending copies it created (dropped on failure)
        self._batching = False           # while a `batch` runs: its commands are not undo steps of their own

    @classmethod
    def new(cls, layers=4, columns=8):
        c = cls()
        c.layers = [Layer(f"Layer {i + 1}", i + 1) for i in range(_int(layers, 1, MAX_LAYERS, "layers"))]
        c.decks = [Deck("Deck 1", _int(columns, 1, MAX_COLUMNS, "columns"))]
        return c

    # ---------------------------------------------------------------- files
    def to_json(self):
        return dict(format=FORMAT, version=VERSION, deck=self.deck, params=self.bank.to_json(),
                    layers=[l.to_json() for l in self.layers], decks=[d.to_json() for d in self.decks],
                    effects=[e.to_json() for e in self.effects])

    def state(self):
        """What the panel draws: the file's shape plus the revision. Send it only when the revision changes."""
        return dict(self.to_json(), revision=self.revision)

    @classmethod
    def from_json(cls, data):
        """Load what fits. Broken pieces are dropped; only a newer file version raises."""
        if isinstance(data, dict) and isinstance(data.get("version"), int) and data["version"] > VERSION:
            raise ValueError(f"this file is from a newer Stage (version {data['version']})")
        c = cls()
        d = data if isinstance(data, dict) else {}
        raw_layers = d.get("layers") if isinstance(d.get("layers"), list) else []
        c.layers = [Layer.from_json(r, f"Layer {i + 1}") for i, r in enumerate(raw_layers[:MAX_LAYERS])] or [Layer("Layer 1")]
        seen = set()
        for l in c.layers:                                # every layer needs its own uid; repair missing or repeated ones
            if l.uid <= 0 or l.uid in seen:
                l.uid = max([x.uid for x in c.layers] + list(seen)) + 1
            seen.add(l.uid)
        for r in (d.get("decks") if isinstance(d.get("decks"), list) else [])[:MAX_DECKS]:
            if not isinstance(r, dict):
                continue
            cols = r.get("columns")
            deck = Deck(_name(r.get("name"), f"Deck {len(c.decks) + 1}"),
                        cols if isinstance(cols, int) and not isinstance(cols, bool) and 1 <= cols <= MAX_COLUMNS else 8)
            deck.load_column_opts(r.get("column_opts"))
            for key, raw in (r.get("slots") if isinstance(r.get("slots"), dict) else {}).items():
                try:
                    l, col = (int(x) for x in str(key).split(":"))
                    if 0 <= l < len(c.layers) and 0 <= col < deck.columns:
                        deck.slots[(l, col)] = ClipSlot.from_json(raw)
                except (ValueError, AttributeError):
                    pass
            c.decks.append(deck)
        if not c.decks:
            c.decks = [Deck("Deck 1", 8)]
        for deck in c.decks:                              # every slot needs its own uid; repair missing or repeated ones
            for key in sorted(deck.slots):
                c._ensure_slot_uid(deck.slots[key])
        c.bank.load_json(d.get("params"))
        c.effects = _effects_from(d.get("effects"))         # the comp chain (an older file has none)
        dk = d.get("deck")
        c.deck = dk if isinstance(dk, int) and not isinstance(dk, bool) and 0 <= dk < len(c.decks) else 0
        return c

    # ---------------------------------------------------------------- slot identity
    def _alloc_slot_uid(self):
        top = max([self._slot_seq] + [s.uid for d in self.decks for s in d.slots.values()])
        self._slot_seq = top + 1
        return self._slot_seq

    def _ensure_slot_uid(self, slot):
        """Give `slot` a uid that no other slot in the composition has (a missing or repeated one is replaced)."""
        if slot.uid <= 0 or any(o is not slot and o.uid == slot.uid for d in self.decks for o in d.slots.values()):
            slot.uid = self._alloc_slot_uid()
        else:
            self._slot_seq = max(self._slot_seq, slot.uid)

    def find_slot(self, uid):
        """(deck, layer, column, slot) of the slot with this uid wherever it is now, or None."""
        for di, d in enumerate(self.decks):
            for (l, k), s in d.slots.items():
                if s.uid == uid:
                    return di, l, k, s
        return None

    # ---------------------------------------------------------------- lookups
    def slot(self, deck, layer, column):
        return self.decks[deck].slots.get((layer, column))

    def _deck(self, i):
        return self.decks[_int(i, 0, len(self.decks) - 1, "deck")]

    def _layer_i(self, i):
        return _int(i, 0, len(self.layers) - 1, "layer")

    def _cell(self, c):
        d = self._deck(c.get("deck"))
        return d, self._layer_i(c.get("layer")), _int(c.get("column"), 0, d.columns - 1, "column")

    def _slot_of(self, c):
        d, l, col = self._cell(c)
        s = d.slots.get((l, col))
        if s is None:
            raise ValueError("that slot is empty")
        return self._slot_view(s)

    def _target(self, text):
        """ "layer/2" or "clip/0/2/5" -> the Layer or ClipSlot (the thing that owns effects)."""
        parts = text.split("/") if isinstance(text, str) and len(text) <= 96 else []
        nums = _path_ints(parts[1:], text)
        if parts[:1] == ["layer"] and len(nums) == 1:
            return self._layer_at(self._layer_i(nums[0]))
        if parts[:1] == ["clip"] and len(nums) == 3:
            return self._slot_of(dict(deck=nums[0], layer=nums[1], column=nums[2]))
        if parts == ["comp"]:                                      # the composition's own chain (always LIVE)
            return self
        raise ValueError(f"bad target {text!r}")

    def _control(self, path):
        """A control path -> (bank, name)."""
        if not isinstance(path, str) or not path or len(path) > 96:
            raise ValueError("bad control path")
        parts = path.split("/")
        if parts[0] == "comp" and len(parts) == 2:
            bank, name = self.bank, parts[1]
        else:
            n = 2 if parts[0] == "layer" else 4 if parts[0] == "clip" else 1 if parts[0] == "comp" else 0
            if not n or len(parts) <= n:
                raise ValueError(f"bad control path {path!r}")
            owner, rest = self._target("/".join(parts[:n])), parts[n:]
            if rest[0] == "fx" and len(rest) >= 3:
                i = _path_ints(rest[1:2], path)[0]
                if not 0 <= i < len(owner.effects):
                    raise ValueError("no such effect")
                owner, rest = owner.effects[i], rest[2:]
            if rest[0] == "sel" and len(rest) == 2 and hasattr(owner, "selection"):
                bank, name = owner.selection.bank, rest[1]
            elif rest[0] == "motion" and len(rest) == 2 and hasattr(owner, "motion"):
                bank, name = owner.motion.bank, rest[1]
            elif rest[0] == "gen" and len(rest) == 2 and getattr(owner, "gen", None) is not None:
                bank, name = owner.gen, rest[1]
            elif len(rest) == 1:
                bank, name = owner.bank, rest[0]
            else:
                raise ValueError(f"bad control path {path!r}")
        if name not in bank.params:
            raise ValueError(f"no control {path!r}")
        return bank, name

    # ---------------------------------------------------------------- commands
    def apply(self, c, undo=True):
        """One validated edit. Raises ValueError (and changes nothing) when the command is wrong.

        Every handler checks its whole command before it changes anything, so a rejected command costs nothing
        and never disturbs what is playing. Undo keeps only the part a command touches (one control, one slot,
        one layer), so an edit costs the same in a small show and a huge one. Fader drags merge into one undo
        step when the commands carry the same gesture id "g". Performance moves (master, crossfader, macros,
        deck select) are not undo steps. undo=False (the Full show's small moves) records nothing and keeps the redo
        list, so Undo always takes back the operator's own last edit."""
        if not isinstance(c, dict) or not isinstance(c.get("cmd"), str):
            raise ValueError("not a command")
        if c["cmd"] == "batch":                                       # a compound edit, not a handler of its own
            return self._apply_batch(c)
        fn = getattr(self, "_c_" + c["cmd"], None) if c["cmd"].isidentifier() else None
        if fn is None:
            raise ValueError(f"unknown command {c['cmd']!r}")
        mode = self._adjust_of(c)
        if self._adj_layers or self._adj_slots:
            self._prune_adjust()
        if mode == "next" and self._route(c) == "pending":
            return self._apply_pending(fn, c)
        try:
            scope = None if self._batching else self._scope(c)
            before = self._snap(scope) if scope is not None else None
            result = fn(c)
        except ValueError:
            raise
        except Exception as ex:                                       # a wrong shape inside a command, a huge number
            raise ValueError(f"{c['cmd']}: {type(ex).__name__}: {ex}") from None
        self.revision += 1
        if scope is not None and undo:
            g = c.get("g")
            key = (scope, g) if g is not None and isinstance(g, (int, str)) and not isinstance(g, bool) else None
            if key is None or key != self._merge:
                self._undo.append((scope, before))
                del self._undo[:-UNDO_DEPTH]
            self._merge = key
            self._redo.clear()
        return result

    # ---------------------------------------------------------------- compound edit
    def _batch_owner(self, owner):
        """ "layer/2" or "clip/0/2/5" -> (canonical text, undo scope). The owner must exist."""
        parts = owner.split("/") if isinstance(owner, str) and len(owner) <= 96 else []
        if parts[:1] == ["layer"] and len(parts) == 2:
            i = self._layer_i(_path_ints(parts[1:], owner)[0])
            return f"layer/{i}", ("layer", i)
        if parts[:1] == ["clip"] and len(parts) == 4:
            d, l, col = _path_ints(parts[1:], owner)
            self._slot_of(dict(deck=d, layer=l, column=col))
            return f"clip/{d}/{l}/{col}", ("slot", d, l, col)
        raise ValueError("batch: the owner must be layer/<i> or clip/<deck>/<layer>/<column>")

    @staticmethod
    def _batch_inside(sub, canon, scope):
        """True when a command of a batch touches only the batch's owner."""
        name = sub["cmd"]
        if name in ("set", "driver_add", "driver_update", "driver_remove"):
            return isinstance(sub.get("path"), str) and sub["path"].startswith(canon + "/")
        if name.startswith("fx_"):
            return sub.get("target") == canon
        if name in ("slot_opts", "slot_motion"):
            return scope[0] == "slot" and [sub.get("deck"), sub.get("layer"), sub.get("column")] == list(scope[1:])
        return scope[0] == "layer" and sub.get("layer") == scope[1]               # layer_set, layer_select

    def _adj_save(self):
        return ({u: (p.to_json(), [e.origin for e in p.effects]) for u, p in self._adj_layers.items()},
                {u: (p.to_json(), [e.origin for e in p.effects]) for u, p in self._adj_slots.items()})

    def _adj_load(self, saved):
        layers, slots = {}, {}
        for u, (js, origins) in saved[0].items():
            p = Layer.from_json(js, js.get("name", "Layer"))
            p.uid = u
            for e, o in zip(p.effects, origins):
                e.origin = o
            layers[u] = p
        for u, (js, origins) in saved[1].items():
            p = ClipSlot.from_json(js)
            p.uid = u
            for e, o in zip(p.effects, origins):
                e.origin = o
            slots[u] = p
        self._adj_layers, self._adj_slots = layers, slots
        self.adjust_rev += 1
        self.adjust_shape += 1

    def _apply_batch(self, c):
        """Several edits of one layer or clip as ONE undo step, all or nothing. `c` = {cmd: "batch", owner: "layer/<i>" |
        "clip/<deck>/<layer>/<column>", cmds: [...], adjust?: "live" | "next"}. Every command must be one of BATCH_CMDS
        and must touch only the owner. `adjust` is given to each command (NEXT edits go to the pending copies, which are
        never undo steps; edits of a slot that is not on the output are live and are the undo step)."""
        cmds = c.get("cmds")
        if not isinstance(cmds, list) or not 1 <= len(cmds) <= BATCH_MAX:
            raise ValueError(f"batch: cmds must be a list of 1 to {BATCH_MAX} commands")
        canon, scope = self._batch_owner(c.get("owner"))
        mode = self._adjust_of(c)
        subs = []
        for sub in cmds:
            if not isinstance(sub, dict) or sub.get("cmd") not in BATCH_CMDS:
                raise ValueError("batch: every command must be an ordinary edit of the owner")
            if not self._batch_inside(sub, canon, scope):
                raise ValueError(f"batch: {sub['cmd']} reaches outside {canon}")
            s = dict(sub)
            s["adjust"] = mode
            s.pop("g", None)
            subs.append(s)
        before = self._snap(scope)
        saved = self._adj_save() if mode == "next" else None
        rev0 = self.revision
        self._batching = True
        try:
            for s in subs:
                self.apply(s)
        except Exception as ex:
            self._batching = False
            if self.revision != rev0:
                self._put(scope, before)
                self.revision += 1
            if saved is not None:
                self._adj_load(saved)
            if isinstance(ex, ValueError):
                raise
            raise ValueError(f"batch: {type(ex).__name__}: {ex}") from None
        finally:
            self._batching = False
        if self.revision != rev0:
            self._undo.append((scope, before))
            del self._undo[:-UNDO_DEPTH]
            self._redo.clear()
            self._merge = None
        return len(subs)

    # ---------------------------------------------------------------- adjust target: LIVE or NEXT
    def _adjust_of(self, c):
        """"live" (default) or "next". The command's `target` says so, except for fx_* commands, where `target` is
        the effect's owner path: those say it with `adjust`. `adjust` is accepted on every command."""
        v = c.get("adjust")
        if v is None and not c["cmd"].startswith("fx_"):
            v = c.get("target")
        if v is None:
            return "live"
        if not isinstance(v, str) or v not in ("live", "next"):
            raise ValueError("the adjust target must be 'live' or 'next'")
        return v

    def _live_uids(self):
        try:
            return set(self.live_probe()) if self.live_probe is not None else set()
        except Exception:
            return set()

    def _cell_playing(self, c):
        d, l, col = self._cell(c)
        s = d.slots.get((l, col))
        return s is not None and s.uid in self._live_uids()

    def _path_route(self, path):
        parts = path.split("/")
        if parts[0] == "layer":
            return "pending"
        if parts[0] == "clip":
            return "pending" if self._target("/".join(parts[:4])).uid in self._live_uids() else "live"
        return "live"                                              # comp/...: master, crossfade, macros

    def _route(self, c):
        """Where a command aimed at NEXT goes: "live" (the thing is not on the output, or is always live) or
        "pending" (a pending copy). Refuses what cannot be staged. Changes nothing (paths are checked against the
        pending copies that already exist, so a control added on NEXT can be addressed)."""
        self._peek = True
        try:
            return self._route_checked(c)
        finally:
            self._peek = False

    def _route_checked(self, c):
        cmd = c["cmd"]
        if cmd in ("deck_select", "deck_rename"):
            return "live"
        if cmd in ("set", "driver_add", "driver_update", "driver_remove"):
            path = c.get("path")
            self._control(path)
            return self._path_route(path)
        if cmd in ("slot_set", "slot_clear"):
            if self._cell_playing(c):
                raise ValueError(f"{cmd}: that clip is playing; replacing it can only be done on LIVE, not NEXT")
            return "live"
        if cmd in ("slot_opts", "slot_motion"):
            return "pending" if self._cell_playing(c) else "live"
        if cmd in ("layer_set", "layer_select"):
            self._layer_i(c.get("layer"))
            if cmd == "layer_set" and any(k in c for k in ("name", "bypass", "solo", "side", "fx_layer")):
                raise ValueError("layer_set: name, bypass, solo, crossfader side and fx_layer are always LIVE, not NEXT")
            return "pending"
        if cmd.startswith("fx_"):
            target = c.get("target")
            self._target(target)
            return self._path_route(target)
        raise ValueError(f"{cmd}: this changes the structure and can only be done on LIVE, not NEXT")

    def _apply_pending(self, fn, c):
        """Run a command against pending copies (made on first use). A failure drops the copies it made."""
        self._nx = []
        try:
            result = fn(c)
        except Exception as ex:
            for kind, uid in self._nx:
                (self._adj_layers if kind == "layer" else self._adj_slots).pop(uid, None)
            if isinstance(ex, ValueError):
                raise
            raise ValueError(f"{c['cmd']}: {type(ex).__name__}: {ex}") from None
        finally:
            self._nx = None
        self.adjust_rev += 1
        if c["cmd"] != "set":
            self.adjust_shape += 1
        return result

    def _layer_at(self, i):
        """The layer a command edits: the live one, or (while a NEXT command runs) its pending copy."""
        layer = self.layers[i]
        if self._nx is None and not self._peek:
            return layer
        p = self._adj_layers.get(layer.uid)
        if p is None:
            if self._nx is None:
                return layer
            p = Layer.from_json(layer.to_json(), layer.name)
            p.uid = layer.uid
            _link_effects(layer, p)
            self._adj_layers[layer.uid] = p
            self._nx.append(("layer", layer.uid))
            self.adjust_shape += 1
        return p

    def _slot_view(self, slot):
        if self._nx is None and not self._peek:
            return slot
        p = self._adj_slots.get(slot.uid)
        if p is None:
            if self._nx is None:
                return slot
            p = ClipSlot.from_json(slot.to_json())
            p.uid = slot.uid
            _link_effects(slot, p)
            self._adj_slots[slot.uid] = p
            self._nx.append(("slot", slot.uid))
            self.adjust_shape += 1
        return p

    def pending_layer(self, uid):
        return self._adj_layers.get(uid)

    def pending_slot(self, uid):
        return self._adj_slots.get(uid)

    def pending_count(self):
        self._prune_adjust()
        return len(self._adj_layers) + len(self._adj_slots)

    def _prune_adjust(self):
        """Forget copies whose layer or slot is gone, or whose slot now holds another clip."""
        if not self._adj_layers and not self._adj_slots:
            return
        uids = {l.uid for l in self.layers}
        gone = [u for u in self._adj_layers if u not in uids]
        for u in gone:
            del self._adj_layers[u]
        stale = []
        for u, p in self._adj_slots.items():
            hit = self.find_slot(u)
            if hit is None or hit[3].clip_id != p.clip_id:
                stale.append(u)
        for u in stale:
            del self._adj_slots[u]
        if gone or stale:
            self.adjust_rev += 1
            self.adjust_shape += 1

    def adjust_discard(self):
        n = len(self._adj_layers) + len(self._adj_slots)
        self._adj_layers, self._adj_slots = {}, {}
        if n:
            self.adjust_rev += 1
            self.adjust_shape += 1
        return n

    def adjust_commit(self):
        """Make every pending copy the live settings (one instant). The layer and the slot keep their uid, name and
        place; effects, selections and controls that did not change keep their objects, so their drivers run on.
        Not an undo step. Returns True when something was committed."""
        self._prune_adjust()
        if not self._adj_layers and not self._adj_slots:
            return False
        owners = []                                        # (undo scope, path prefix, owner, its banks before the commit)
        for i, l in enumerate(self.layers):
            p = self._adj_layers.get(l.uid)
            if p is not None:
                owners.append((("layer", i), f"layer/{i}", l, _owner_banks(f"layer/{i}", l)))
                l.blend, l.transition = p.blend, dict(p.transition)
                for k in LAYER_OPTS:
                    setattr(l, k, copy.deepcopy(getattr(p, k)))
                _merge_owner(l, p)
        for u, p in self._adj_slots.items():
            hit = self.find_slot(u)
            s = hit[3]
            prefix = f"clip/{hit[0]}/{hit[1]}/{hit[2]}"
            owners.append((("slot", hit[0], hit[1], hit[2]), prefix, s, _owner_banks(prefix, s)))
            s.name, s.sync, s.direction, s.actions = p.name, p.sync, p.direction, copy.deepcopy(p.actions)
            for k in SLOT_OPTS:
                setattr(s, k, copy.deepcopy(getattr(p, k)))
            if s.motion.kind == p.motion.kind:
                _merge_bank(s.motion.bank, p.motion.bank)
            else:
                s.motion = p.motion
            if s.gen is not None and p.gen is not None:        # a generator's controls (same clip, same generator)
                _merge_bank(s.gen, p.gen)
            _merge_owner(s, p)
        self._adj_layers, self._adj_slots = {}, {}
        self._undo_follow(owners)
        self.revision += 1
        self.adjust_rev += 1
        self.adjust_shape += 1
        self._merge = None
        return True

    def _undo_follow(self, owners):
        """After a commit: undo and redo steps address controls by path, and the commit may have moved, removed or
        replaced effects (and selections, motions) outside the undo stack. A control step follows its bank to the path it
        has now, or is dropped when the bank is gone, so Undo never changes a different control. Steps under a whole
        snapshot of the same layer or slot (or of the composition) are left alone: their paths are right again once that
        snapshot has been put back."""
        moved, prefixes = {}, {}
        for scope, prefix, o, before in owners:
            prefixes[scope] = prefix
            now = {id(b): p for p, b in _owner_banks(prefix, o).items()}
            for p, b in before.items():
                if now.get(id(b)) != p:
                    moved[p] = now.get(id(b))
        if not moved:
            return
        for stack in (self._undo, self._redo):
            kept, barred, done = [], [], False
            for scope, snap in reversed(stack):                # newest first
                if done:
                    pass
                elif scope[0] == "all":
                    done = True
                elif scope in prefixes:
                    barred.append(prefixes[scope])
                elif scope[0] == "control":
                    head, _, name = scope[1].rpartition("/")
                    if head in moved and not any(head == b or head.startswith(b + "/") for b in barred):
                        if moved[head] is None:
                            continue                           # its effect is gone: the step goes with it
                        scope = ("control", f"{moved[head]}/{name}")
                kept.append((scope, snap))
            stack[:] = kept[::-1]

    def sync_pending_outputs(self):
        """Copy the live drivers' last outputs into the pending copies' matching drivers, so a preview of the next
        look shows the same reactions as the output for every control whose drivers did not change."""
        for l in self.layers:
            p = self._adj_layers.get(l.uid)
            if p is not None:
                _mirror_owner(l, p)
        for u, p in self._adj_slots.items():
            hit = self.find_slot(u)
            if hit is not None:
                if hit[3].motion.kind == p.motion.kind:
                    _mirror_bank(hit[3].motion.bank, p.motion.bank)
                if hit[3].gen is not None and p.gen is not None:
                    _mirror_bank(hit[3].gen, p.gen)
                _mirror_owner(hit[3], p)

    def adjust_json(self):
        """The pending copies in compact form for the panel (empty lists when nothing is pending)."""
        self._prune_adjust()
        layers = [dict(layer=i, uid=l.uid, blend=p.blend, transition=dict(p.transition), selection=p.selection.to_json(),
                       effects=[e.to_json() for e in p.effects], params=p.bank.to_json(),
                       **{k: copy.deepcopy(getattr(p, k)) for k in LAYER_OPTS})
                  for i, l in enumerate(self.layers) for p in [self._adj_layers.get(l.uid)] if p is not None]
        slots = []
        for u, p in self._adj_slots.items():
            hit = self.find_slot(u)
            if hit is not None:
                slots.append(dict(cell=[hit[0], hit[1], hit[2]], uid=u, slot=p.to_json()))
        return dict(layers=layers, slots=slots)

    def _scope(self, c):
        """Which part of the composition a command touches (also validates its address). None = not an undo step."""
        cmd = c["cmd"]
        if cmd in ("set", "driver_add", "driver_update", "driver_remove"):
            path = c.get("path")
            self._control(path)
            return None if cmd == "set" and _perf_path(path) else ("control", path)
        if cmd in ("slot_set", "slot_clear", "slot_opts", "slot_motion"):
            _, l, col = self._cell(c)
            return ("slot", c["deck"], l, col)
        if cmd.startswith("fx_"):
            target = c.get("target")
            self._target(target)
            if target == "comp":
                return ("comp_fx",)
            nums = [int(p) for p in target.split("/")[1:]]
            return ("layer", nums[0]) if target.startswith("layer/") else ("slot",) + tuple(nums)
        if cmd in ("layer_set", "layer_select"):
            return ("layer", self._layer_i(c.get("layer")))
        if cmd == "deck_select":
            return None
        if cmd == "column_set":
            d = self._deck(c.get("deck"))
            return ("column", c["deck"], _int(c.get("column"), 0, d.columns - 1, "column"))
        return ("all",)

    def _snap(self, scope):
        kind = scope[0]
        if kind == "control":
            bank, name = self._control(scope[1])
            return dict(base=bank.base(name), drivers=bank.drivers(name))
        if kind == "column":
            return dict(self.decks[scope[1]].cols.get(scope[2], {}))
        if kind == "slot":
            s = self.decks[scope[1]].slots.get((scope[2], scope[3]))
            return s.to_json() if s is not None else None
        if kind == "layer":
            return self.layers[scope[1]].to_json()
        if kind == "comp_fx":
            return [e.to_json() for e in self.effects]
        return self.to_json()

    def _put(self, scope, snap):
        kind = scope[0]
        if kind == "control":                                         # in place: the drivers keep their state
            bank, name = self._control(scope[1])
            if not _perf_path(scope[1]):                              # performance values are never an undo step
                bank.set_base(name, snap["base"])
            have = len(bank.drivers(name))
            for i, spec in enumerate(snap["drivers"]):
                if i < have:
                    bank.update_driver(name, i, spec)
                else:
                    bank.add_driver(name, spec)
            for i in range(have - 1, len(snap["drivers"]) - 1, -1):
                bank.remove_driver(name, i)
        elif kind == "slot":
            slots = self.decks[scope[1]].slots
            if snap is None:
                slots.pop((scope[2], scope[3]), None)
            else:
                slot = ClipSlot.from_json(snap)
                slots.pop((scope[2], scope[3]), None)
                self._ensure_slot_uid(slot)                          # same uid as before unless something else took it
                slots[(scope[2], scope[3])] = slot
        elif kind == "layer":
            self.layers[scope[1]] = Layer.from_json(snap, f"Layer {scope[1] + 1}")
        elif kind == "comp_fx":
            self.effects = _effects_from(snap)
        elif kind == "column":
            d = self.decks[scope[1]]
            d.cols.pop(scope[2], None)
            d.set_column_opts(scope[2], snap)
        else:
            self._restore(snap, room=kind == "scene")

    def _restore(self, snap, room=False):
        """room: the Room look and the fairies go back too."""
        other = Composition.from_json(snap)
        for n in self.bank.params:                                    # master, crossfader, macros: what is live now stays
            if room and n.startswith(("room_", "fairy_")):
                self.bank.set_base(n, other.bank.base(n))
            other.bank.set_base(n, self.bank.base(n))
        same = all(self.bank.drivers(n) == other.bank.drivers(n) for n in self.bank.params)
        if not same:
            self.bank = other.bank                                    # (otherwise keep ours: its driver runtimes run on)
        self.layers, self.decks = other.layers, other.decks
        self.effects = other.effects
        self.deck = min(self.deck, len(other.decks) - 1)
        self._slot_seq = max(self._slot_seq, other._slot_seq)

    def _step(self, src, dst):
        while src:
            scope, snap = src.pop()
            try:
                now = self._snap(scope)
            except (ValueError, IndexError, KeyError):         # its target is gone: the step is dropped, the next one is tried
                continue
            dst.append((scope, now))
            self._put(scope, snap)
            self._merge = None
            self.revision += 1
            return True
        return False

    def undo(self):
        return self._step(self._undo, self._redo)

    def redo(self):
        return self._step(self._redo, self._undo)

    # controls
    def _c_set(self, c):
        bank, name = self._control(c.get("path"))
        v = c.get("value")
        v = (1.0 if v else 0.0) if isinstance(v, bool) else _finite(v)
        if v is None:
            raise ValueError("value must be a number")
        bank.set_base(name, v)

    def _c_driver_add(self, c):
        bank, name = self._control(c.get("path"))
        return bank.add_driver(name, c.get("spec"))

    def _c_driver_update(self, c):
        bank, name = self._control(c.get("path"))
        bank.update_driver(name, _int(c.get("index"), 0, 63, "driver"), c.get("spec"))

    def _c_driver_remove(self, c):
        bank, name = self._control(c.get("path"))
        bank.remove_driver(name, _int(c.get("index"), 0, 63, "driver"))

    # slots
    def _c_slot_set(self, c):
        d, l, col = self._cell(c)
        if self.layers[l].fx_layer:
            raise ValueError(f"slot_set: layer {l} is an effect layer and does not hold clips; "
                             "turn fx_layer off for it first")
        new = ClipSlot(c.get("clip"))
        old = d.slots.get((l, col))
        if c.get("only_empty") and old is not None:                          # the sender saw an empty cell: never replace what came in since
            if old.clip_id == new.clip_id:
                return
            raise ValueError("that cell was filled a moment ago; its clip was not replaced")
        new.uid = old.uid if old is not None else self._alloc_slot_uid()     # replacing a cell keeps its identity
        d.slots[(l, col)] = new

    def _c_slot_clear(self, c):
        d, l, col = self._cell(c)
        d.slots.pop((l, col), None)

    def _c_slot_opts(self, c):
        s = self._slot_of(c)
        sync = _choice(c["sync"], SYNCS, "sync") if "sync" in c else s.sync
        direction = _choice(c["direction"], DIRECTIONS, "direction") if "direction" in c else s.direction
        actions = clean_actions(c["actions"]) if "actions" in c else s.actions
        name = _name(c["name"]) if "name" in c else s.name
        extra = {k: _SLOT_CLEAN[k](c[k], s) for k in SLOT_OPTS if k in c}    # all checked before anything changes
        for key, point in (("in_beats", "loop_in"), ("out_beats", "loop_out")):   # in / out given in clip beats
            if key in c:
                if point in c:
                    raise ValueError(f"slot_opts: give {point} or {key}, not both")
                extra[point] = _num(c[key], 0.0, s.beats, key) / s.beats
        check_window(extra.get("loop_in", s.loop_in), extra.get("loop_out", s.loop_out), s.frames)
        s.sync, s.direction, s.actions, s.name = sync, direction, actions, name
        for k, v in extra.items():
            setattr(s, k, v)

    def _c_slot_motion(self, c):
        s = self._slot_of(c)
        s.motion = Motion(c.get("kind"))                  # a new kind starts from its defaults

    # layers
    def _c_layer_set(self, c):
        l = self._layer_at(self._layer_i(c.get("layer")))
        new = dict(blend=_choice(c["blend"], _fx.BLENDS, "blend") if "blend" in c else l.blend,
                   side=_choice(c["side"], SIDES, "crossfader side") if "side" in c else l.side,
                   name=_name(c["name"]) if "name" in c else l.name,
                   transition=clean_transition(c["transition"]) if "transition" in c else l.transition,
                   bypass=_bool(c["bypass"], "bypass") if "bypass" in c else l.bypass,
                   solo=_bool(c["solo"], "solo") if "solo" in c else l.solo,
                   fx_layer=_bool(c["fx_layer"], "fx_layer") if "fx_layer" in c else l.fx_layer)
        new.update({k: clean_autopilot(c[k], l.autopilot) if k == "autopilot" else _LAYER_CLEAN[k](c[k])
                    for k in LAYER_OPTS if k in c})                       # checked before anything changes
        for k, v in new.items():
            setattr(l, k, v)

    def _c_layer_select(self, c):
        self._layer_at(self._layer_i(c.get("layer"))).selection = Selection(c.get("kind"))

    def _remap(self, fn):
        """Re-key every deck's slots by fn(layer) -> new layer (None drops the slot)."""
        for d in self.decks:
            d.slots = {(fn(l), col): s for (l, col), s in d.slots.items() if fn(l) is not None}

    def _c_layer_add(self, c):
        if len(self.layers) >= MAX_LAYERS:
            raise ValueError(f"at most {MAX_LAYERS} layers")
        fx = _bool(c["fx_layer"], "fx_layer") if "fx_layer" in c else False
        self.layers.append(Layer(f"Layer {len(self.layers) + 1}", max(l.uid for l in self.layers) + 1))
        self.layers[-1].fx_layer = fx
        return len(self.layers) - 1

    # text (stage.text)
    def text_layer(self):
        """The index of the layer the Text quick action uses: the uppermost one called "Text" that holds clips, or None."""
        return next((i for i in range(len(self.layers) - 1, -1, -1)
                     if self.layers[i].name == _text.LAYER_NAME and not self.layers[i].fx_layer), None)

    def _c_text_show(self, c):
        """{text, font?, preset?, size?, ...}: put a text into a cell of the "Text" layer of the deck on
        view, making that layer (on top, blend alpha) the first time. ONE undo step. Returns (deck, layer, column).
        A cell that already says the same is used again; else the first empty one; else the oldest that is not
        playing. The size is chosen once so the text fits the frame, unless `size` is given."""
        text = _text.clean_text(c.get("text"))
        if not text.strip():
            raise ValueError("text_show: type a text first")
        font = _text.clean_font(c.get("font"))
        presets = {p["id"]: p for p in _fx.GEN_PRESETS[_text.GEN]}
        pid = c.get("preset")
        if pid is not None and pid not in presets:
            raise ValueError(f"text_show: unknown preset {str(pid)[:40]!r}; known: " + ", ".join(presets))
        size = _num(c["size"], 0.02, 1.0, "size") if c.get("size") is not None else None
        i = self.text_layer()
        if i is None and len(self.layers) >= MAX_LAYERS:
            raise ValueError(f"text_show: a text needs a layer of its own and there are {MAX_LAYERS} already; remove one, or put "
                             "the generator Text into a cell")
        d = self.decks[self.deck]
        slot = ClipSlot(_fx.gen_clip(_text.GEN))
        slot.text = _text.clean_slot(dict(text=text, font=font), slot)
        if i is None:                                    # everything is checked: from here on nothing fails
            i = self._c_layer_add({})
            self.layers[i].name, self.layers[i].blend = _text.LAYER_NAME, "alpha"
            self.layers[i].ignore_column = True          # a column launch and the Full show leave the title alone
        mine = {col: s for (l, col), s in d.slots.items() if l == i}
        live = self._live_uids()
        same = [col for col, s in sorted(mine.items()) if s.clip_id == slot.clip_id and s.text == slot.text]
        empty = [col for col in range(d.columns) if col not in mine]
        old = sorted((col for col, s in mine.items() if s.clip_id == slot.clip_id and s.uid not in live), key=lambda col: mine[col].uid)
        if not (same or empty or old):
            raise ValueError("text_show: the Text layer has no free cell in this deck; clear one")
        col = same[0] if same else empty[0] if empty else old[0]
        if same:
            slot = mine[col]                             # as it was left, with the operator's own settings
        else:
            slot.uid = self._alloc_slot_uid()
        for k, v in (presets[pid]["values"] if pid is not None else {}).items():
            slot.gen.set_base(k, v)
        ticker = slot.gen.base("anim") == _text.A_TICKER
        if size is not None or not same:
            slot.gen.set_base("size", size if size is not None else 0.1 if ticker else _text.fit_size(text))
        if ticker and not same:
            slot.gen.set_base("y", -0.8)
        d.slots[(i, col)] = slot
        return self.deck, i, col

    # Play along (stage.playalong): the engine makes `recipe` from the table of scenes; a client never sends this
    def play_layer(self):
        """The index of the layer the ready scenes of Play along use, or None."""
        return next((i for i in range(len(self.layers) - 1, -1, -1)
                     if self.layers[i].name == _playscenes.LAYER and not self.layers[i].fx_layer), None)

    def _c_play_show(self, c):
        """{recipe: stage.playscenes.recipe(...)}: that scene into a cell of the "Play along" layer of the deck on view, making the layer the
        first time (below the text). ONE undo step. Returns (deck, layer, column). A cell that already holds the scene is used as it was left."""
        r = c.get("recipe")
        if not isinstance(r, dict):
            raise ValueError("play_show: only the Play along card makes this")
        i = self.play_layer()
        if i is None and len(self.layers) >= MAX_LAYERS:
            raise ValueError(f"Play along needs a layer of its own and there are {MAX_LAYERS} already; remove one")
        slot = ClipSlot(r["clip"])                       # everything that can fail, fails here, before anything changes
        slot.name = r["name"]
        bank = lambda k: slot.gen if k.startswith("gen/") else slot.bank      # noqa: E731
        for k, v in r["set"].items():
            bank(k).set_base(k.split("/")[-1], v)
        for k, spec in r["follow"]:
            bank(k).add_driver(k.split("/")[-1], spec)
        for e in r["effects"]:
            fx = Effect(e["type"])
            for k, v in e["set"].items():
                fx.bank.set_base(k, v)
            for k, spec in e["follow"]:
                fx.bank.add_driver(k, spec)
            slot.effects.append(fx)
        d, live = self.decks[self.deck], self._live_uids()
        mine = {col: s for (l, col), s in d.slots.items() if l == i} if i is not None else {}
        same = [col for col, s in sorted(mine.items()) if s.clip_id == slot.clip_id and s.name == slot.name]
        empty = [col for col in range(d.columns) if col not in mine]
        old = sorted((col for col, s in mine.items() if s.uid not in live), key=lambda col: mine[col].uid)
        if not (same or empty or old):
            raise ValueError("the Play along layer has no free cell in this deck; clear one")
        col = (same or empty or old)[0]
        if i is None:
            i = self._c_layer_add({})
            self.layers[i].name, self.layers[i].blend, self.layers[i].ignore_column = _playscenes.LAYER, "alpha", True
            text = self.text_layer()
            if text is not None:
                self._c_layer_move(dict(layer=i, to=text))
                i = text
        if not same:
            slot.uid = self._alloc_slot_uid()
            d.slots[(i, col)] = slot
        return self.deck, i, col

    def _c_slot_figures(self, c):
        """{scene, deck?, layer?, column?}: a scene of figures (stage.play) into that cell, or into a free one of the layer "Figures", which is made on top the
        first time. ONE undo step. Returns (deck, layer, column)."""
        slot = ClipSlot(_fx.gen_clip(_figures.GEN))
        slot.figures = _figures.clean_slot(c.get("scene"), slot)
        slot.name = _name(slot.figures["name"])
        if c.get("deck") is not None:
            d, i, col = self._cell(c)
        else:
            d = self.decks[self.deck]
            i = next((i for i in range(len(self.layers) - 1, -1, -1) if self.layers[i].name == _figures.LAYER_NAME and not self.layers[i].fx_layer), None)
            col = next((k for k in range(d.columns) if i is None or (i, k) not in d.slots), None)
            if i is None and len(self.layers) >= MAX_LAYERS:
                raise ValueError(f"figures: a scene needs a layer of its own and there are {MAX_LAYERS} already; remove one, or keep the scene in a cell")
            if col is None:
                raise ValueError("figures: the Figures layer has no free cell in this deck; clear one")
            if i is None:                                # everything is checked: from here on nothing fails
                i = self._c_layer_add({})
                self.layers[i].name, self.layers[i].blend, self.layers[i].ignore_column = _figures.LAYER_NAME, "alpha", True
        slot.uid = self._alloc_slot_uid()
        d.slots[(i, col)] = slot
        return self.decks.index(d), i, col

    def _c_layer_remove(self, c):
        i = self._layer_i(c.get("layer"))
        if len(self.layers) == 1:
            raise ValueError("the last layer stays")
        del self.layers[i]
        self._remap(lambda l: None if l == i else l - 1 if l > i else l)

    def _c_layer_move(self, c):
        i, to = self._layer_i(c.get("layer")), self._layer_i(c.get("to"))
        order = list(range(len(self.layers)))
        order.insert(to, order.pop(i))                                 # order[new] = old
        new_of = {old: new for new, old in enumerate(order)}
        self.layers = [self.layers[old] for old in order]
        self._remap(lambda l: new_of[l])

    # columns and decks
    def _c_column_add(self, c):
        d = self._deck(c.get("deck"))
        if d.columns >= MAX_COLUMNS:
            raise ValueError(f"at most {MAX_COLUMNS} columns")
        d.columns += 1

    def _c_column_remove(self, c):
        d = self._deck(c.get("deck"))
        col = _int(c.get("column"), 0, d.columns - 1, "column")
        if d.columns == 1:
            raise ValueError("the last column stays")
        d.slots = {(l, k - 1 if k > col else k): s for (l, k), s in d.slots.items() if k != col}
        d.cols = {(k - 1 if k > col else k): v for k, v in d.cols.items() if k != col}
        d.columns -= 1

    def _c_column_set(self, c):
        """Options of one column: {deck, column, launch_unit?: <unit> | null, room?: <room look> | null}. Unknown fields are refused."""
        d = self._deck(c.get("deck"))
        col = _int(c.get("column"), 0, d.columns - 1, "column")
        bad = [k for k in c if k not in ("cmd", "deck", "column", "g", "adjust", "target") and k not in COLUMN_OPTS]
        if bad:
            raise ValueError(f"column_set: unknown field {str(bad[0])[:32]!r}")
        values = {k: _COLUMN_CLEAN[k](c[k]) for k in COLUMN_OPTS if k in c}
        if not values:
            raise ValueError("column_set: nothing to set")
        d.set_column_opts(col, values)

    def _c_deck_add(self, c):
        if len(self.decks) >= MAX_DECKS:
            raise ValueError(f"at most {MAX_DECKS} decks")
        self.decks.append(Deck(_name(c.get("name"), f"Deck {len(self.decks) + 1}"), self.decks[0].columns))
        return len(self.decks) - 1

    # room scenes (stage.scenes): methods, no commands. Only their desk calls them, which keeps the way back first
    def _as_one_step(self, fn):
        """fn() as ONE undo step that takes the Room look and the fairies back too."""
        before = self._snap(("scene",))
        out = fn()
        self.revision += 1
        self._undo.append((("scene",), before))
        del self._undo[:-UNDO_DEPTH]
        self._merge = None
        self._redo.clear()
        return out

    def scene_put(self, c):
        return self._as_one_step(lambda: self._scene_put(c))

    def scene_back(self, comp):
        """The whole grid as it was, but for master, crossfader and macros."""
        if not isinstance(comp, dict):
            raise ValueError("there is nothing to go back to")
        self._as_one_step(lambda: self._restore(comp, room=True))

    def _scene_put(self, c):
        """{layers: [{layer, slot}], room: {control: json}} of a clean pack: into a column of the deck "Room scenes", on layers of its own on top, made the first time. ONE undo step; nothing that is
        in the grid already is replaced. Returns (deck, column, [layer, ...])."""
        new = [(Layer.from_json(l["layer"], SCENE_LAYER), ClipSlot.from_json(l["slot"])) for l in c.get("layers") or ()]
        rows = [next((i for i, l in enumerate(self.layers) if l.name == f"{SCENE_LAYER} {k + 1}" and not l.fx_layer), None) for k in range(len(new))]
        if len(self.layers) + rows.count(None) > MAX_LAYERS:
            raise ValueError(f"this scene needs {rows.count(None)} more layers, and there is room for {MAX_LAYERS} in all")
        d = next((i for i, k in enumerate(self.decks) if k.name == SCENE_DECK), None)
        if d is None and len(self.decks) >= MAX_DECKS:
            raise ValueError(f"at most {MAX_DECKS} decks")
        if d is None:
            self.decks.append(Deck(SCENE_DECK, self.decks[0].columns))
            d = len(self.decks) - 1
        for k, (layer, _) in enumerate(new):
            layer.name = f"{SCENE_LAYER} {k + 1}"
            if rows[k] is None:
                layer.uid = max(l.uid for l in self.layers) + 1
                self.layers.append(layer)
                rows[k] = len(self.layers) - 1
            else:
                layer.uid = self.layers[rows[k]].uid
                self.layers[rows[k]] = layer
        deck, mine = self.decks[d], [i for i, l in enumerate(self.layers) if l.name.startswith(SCENE_LAYER + " ")]
        bare = lambda s: None if s is None else dict(s.to_json(), uid=0)
        want = {r: bare(s) for r, (_, s) in zip(rows, new)}
        cols = range(deck.columns)
        col = next((k for k in cols if any(r in want for r in mine) and all(bare(deck.slots.get((r, k))) == want.get(r) for r in mine)), None)      # the same scene once more
        if col is None:
            col = next((k for k in cols if not any((r, k) in deck.slots for r in range(len(self.layers)))), None)
        if col is None:                                                  # full: the one that was filled first makes room
            col = min(cols, key=lambda k: min((s.uid for (r, kk), s in deck.slots.items() if kk == k), default=0))
        if any(bare(deck.slots.get((r, col))) != want.get(r) for r in mine):
            for r in range(len(self.layers)):
                deck.slots.pop((r, col), None)
            for r, (_, s) in zip(rows, new):
                s.uid = self._alloc_slot_uid()
                deck.slots[(r, col)] = s
        room = _bank(COMP_PARAMS)
        room.load_json(c.get("room"))
        for n in self.bank.params:
            if n.startswith(("room_", "fairy_")):                        # what the pack does not name is as it is by itself: off
                self.bank.set_base(n, room.base(n))
                for i in range(len(self.bank.drivers(n)) - 1, -1, -1):
                    self.bank.remove_driver(n, i)
                for spec in room.drivers(n):
                    self.bank.add_driver(n, spec)
        return d, col, rows

    def _c_deck_select(self, c):
        self.deck = _int(c.get("deck"), 0, len(self.decks) - 1, "deck")

    def _c_deck_rename(self, c):
        self._deck(c.get("deck")).name = _name(c.get("name"))

    # effects
    def _c_fx_add(self, c):
        owner = self._target(c.get("target"))
        if len(owner.effects) >= MAX_EFFECTS:
            raise ValueError(f"at most {MAX_EFFECTS} effects here")
        owner.effects.append(Effect(c.get("type")))
        return len(owner.effects) - 1

    def _fx(self, c):
        owner = self._target(c.get("target"))
        return owner, _int(c.get("index"), 0, len(owner.effects) - 1, "effect")

    def _c_fx_remove(self, c):
        owner, i = self._fx(c)
        del owner.effects[i]

    def _c_fx_move(self, c):
        owner, i = self._fx(c)
        to = _int(c.get("to"), 0, len(owner.effects) - 1, "effect position")
        owner.effects.insert(to, owner.effects.pop(i))

    def _c_fx_set(self, c):
        owner, i = self._fx(c)
        owner.effects[i].enabled = _bool(c.get("enabled", True), "enabled")

    def _c_fx_select(self, c):
        owner, i = self._fx(c)
        owner.effects[i].selection = Selection(c.get("kind"))
