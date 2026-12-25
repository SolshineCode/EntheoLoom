"""Outputs, edge blending, calibration aids and the venue mapping file. Pure Python, no GL.

Mapping belongs to the venue, not to the show, so it lives in `<state_dir>/mapping.json`, never in a show file:

    {"version": 1, "outputs": [
        {"name": "main", "display": null | <display index> | "<display name>", "size": [w, h], "sel": <id> | null,
         "surfaces": [<surface>, ...],                           see stage.mapping.surfaces
         "blend": {"left" | "right" | "top" | "bottom": {"width": px, "gamma": g, "lift": l}},
         "objects": {...}, "lens": {...} | null}]}               calibrated 3D objects: see stage.mapping.objects

An OUTPUT is one projector: the display it goes to, its size, its own surface set, and an edge-blend region per edge.
This process opens one window, which shows ONE output (`MappingStore.attach_output` picks it: the output whose
`display` names the window's display, else the first; a file with none gets one called "main"). The list exists so a
second window (a second projector) is a matter of opening it, not of changing the file.

Edge blending (per edge, in output pixels): inside the `width` band along that edge the picture is multiplied by
    blend_factor(d) = blend_curve(d / width) ** (1 / gamma)          d = distance from the edge, px
where blend_curve is the symmetric S-curve 0.5 (2x)^2 below x = 0.5 and 1 - 0.5 (2 - 2x)^2 above. It is symmetric
(curve(x) + curve(1 - x) = 1), so two projectors whose bands overlap exactly add up to full brightness in linear light
once each projector's own gamma (`gamma`, about 2.2) undoes the 1 / gamma. `lift` raises the black level OUTSIDE the
band (col + lift * (1 - col)), so the single-projector area matches the doubled black of the overlap.

Calibration aids (runtime only, never saved, never recorded): `grid` (a test grid over the whole output with a border
and a centre cross), `outline` (every surface's outline and number, the selected one highlighted; `surface_grid` adds
an 8 x 8 grid inside each surface), and `pattern`: "black" (brightness-stepped bars near black and across the range)
or "white" (a full-white frame to find the projector's edges). Each aid FADES (AidFader): its level moves at a fixed
rate and may only turn round once it has reached 0 or 1 and rested there for AID_HOLD_S, so however fast the switches
are pressed an aid cannot flash more than about once a second (the white frame takes AID_FADE_S["white"] to come up).
"""
import copy
import json
import math
import os
import re
import shutil
import threading
import time
from pathlib import Path

from . import objects as _obj
from . import fairies as _fairies
from . import room as _room
from . import seen as _seen
from . import surfaces as S
from . import warp as _warp
from . import warp_edit as _edit
from . import warp_layers as _more
from .mudras import DRAFT, EVERY, MOST, MUDRAS, clean_pose, good_name
from .wallscreen import WallScreen

FILE_VERSION = 1
AUTOSAVE_S = 1.5                       # quiet time after the last edit before writing
RETRY_MAX_S = 30.0                     # a failed write is retried 1.5, 3, 6 ... 30 s apart
PUBLISH_EVERY = 0.1                    # the editor's JSON (GET /api/mapping) is rebuilt at most this often
MAX_FILE_BYTES = 2 * 1024 * 1024
EDGE_DEFAULT = dict(width=0.0, gamma=2.2, lift=0.0)
BLEND_POWER = 2.0                      # the S-curve's exponent (fixed)
AID_FADE_S = dict(grid=0.25, outline=0.25, black=0.5, white=1.0, cross=0.25, heat=0.25)
MAX_WARPS = 64                         # warps kept by name
AID_HOLD_S = 0.2


# ---------------------------------------------------------------------------------------------- edge blending

def blend_curve(x, p=BLEND_POWER):
    """Symmetric S-curve on 0..1: curve(x) + curve(1 - x) == 1."""
    x = min(max(float(x), 0.0), 1.0)
    return 0.5 * (2.0 * x) ** p if x < 0.5 else 1.0 - 0.5 * (2.0 - 2.0 * x) ** p


def blend_factor(d, width, gamma):
    """The picture's multiplier at distance d (px) from an edge with a blend band of `width` px (encoded values)."""
    if width <= 0.0:
        return 1.0
    return blend_curve(d / width) ** (1.0 / gamma)


def clean_blend(raw):
    """{edge: {width, gamma, lift}} for all four edges from untrusted JSON (bad values fall back to defaults)."""
    out = {}
    raw = raw if isinstance(raw, dict) else {}
    for e in S.EDGES:
        src = raw.get(e) if isinstance(raw.get(e), dict) else {}
        d = dict(EDGE_DEFAULT)
        for k, lo, hi in (("width", 0.0, S.BLEND_MAX_WIDTH), ("gamma",) + S.BLEND_GAMMA, ("lift",) + S.BLEND_LIFT):
            v = src.get(k)
            if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v):
                d[k] = min(max(float(v), lo), hi)
        out[e] = d
    return out


def blend_active(blend):
    return any(b["width"] > 0.0 or b["lift"] > 0.0 for b in blend.values())


def bounded(limit, fw, fh):
    """The size to draw a mapped picture at for a window of fw x fh: inside `limit` (w, h), with the window's shape. The
    window's own size when there is no limit or it is larger. Used in Lean Mode (stage.lean.mapping_out)."""
    if not limit or fw <= 0 or fh <= 0:
        return fw, fh
    k = min(limit[0] / fw, limit[1] / fh)
    return (fw, fh) if k >= 1.0 else (max(2, round(fw * k)), max(2, round(fh * k)))


# ---------------------------------------------------------------------------------------------- calibration aids

class AidFader:
    """One aid's level 0..1. It moves at 1 / fade_s per second toward the wanted end and may turn round only after
    resting hold_s at an end, so a full on-off cycle takes at least 2 * (fade_s + hold_s) whatever the switch does."""

    def __init__(self, fade_s, hold_s=AID_HOLD_S):
        self.fade_s, self.hold_s = float(fade_s), float(hold_s)
        self.level, self.want, self.dir, self.held = 0.0, False, 0, float(hold_s)

    def set(self, on):
        self.want = bool(on)

    def step(self, dt):
        dt = min(max(float(dt) if math.isfinite(dt) else 0.0, 0.0), 0.25)
        if self.dir == 0:
            self.held += dt
            at_top = self.level >= 1.0
            if self.want != at_top and self.held >= self.hold_s:
                self.dir = 1 if self.want else -1
                dt = 0.0                               # starts moving on the next step
        if self.dir:
            self.level += self.dir * dt / self.fade_s
            if (self.dir > 0 and self.level >= 1.0) or (self.dir < 0 and self.level <= 0.0):
                self.level = 1.0 if self.dir > 0 else 0.0
                self.dir, self.held = 0, 0.0
        return self.level


class Aids:
    """The faders of every aid, driven from the store's switches (render thread)."""
    NAMES = ("grid", "outline", "black", "white", "cross", "heat")

    def __init__(self):
        self.f = {n: AidFader(AID_FADE_S[n]) for n in self.NAMES}

    def step(self, dt, switches):
        self.f["grid"].set(switches.get("grid"))
        self.f["outline"].set(switches.get("outline"))
        self.f["black"].set(switches.get("pattern") == "black")
        self.f["white"].set(switches.get("pattern") == "white")
        self.f["heat"].set(switches.get("heat"))              # how much a curved surface enlarges its picture
        self.f["cross"].set(switches.get("cross"))            # an object calibration's crosshairs (output_pass)
        return {n: f.step(dt) for n, f in self.f.items()}

    def levels(self):
        return {n: f.level for n, f in self.f.items()}


# ---------------------------------------------------------------------------------------------- outputs

class Output:
    """One projector: display, size, surface set and edge blend."""

    def __init__(self, name="main", display=None, size=S.DEFAULT_OUTPUT, surfaces=None, blend=None):
        self.name = name
        self.display = display
        self.set = surfaces if surfaces is not None else S.SurfaceSet(size)
        self.blend = clean_blend(blend)
        if not self.set.extra:
            self.set.extra = dict(objects={}, lens=None)      # calibrated objects and the lens (stage.mapping.objects)
        self.notes = []                                       # what loading had to drop of them

    @property
    def size(self):
        return self.set.output

    def resize(self, size):
        """Adopt a new output size (only done while the set is empty: surfaces keep their own pixel space). Blend bands
        are cut to half the new size, as when they are set."""
        self.set.output = (int(size[0]), int(size[1]))
        for e, b in self.blend.items():
            half = (self.set.output[0] if e in ("left", "right") else self.set.output[1]) / 2.0
            b["width"] = min(b["width"], half)

    def to_dict(self):
        d = self.set.to_dict()
        return dict(name=self.name, display=self.display, size=d["output"], sel=d["sel"], surfaces=d["surfaces"],
                    blend=copy.deepcopy(self.blend), objects=copy.deepcopy(self.set.extra.get("objects", {})),
                    lens=copy.deepcopy(self.set.extra.get("lens")),
                    **(dict(wraps=copy.deepcopy(self.set.extra["wraps"])) if self.set.extra.get("wraps") else {}))

    @classmethod
    def from_dict(cls, raw):
        if not isinstance(raw, dict):
            raise ValueError("an output must be an object")
        sset = S.SurfaceSet.from_dict(dict(surfaces=raw.get("surfaces", []), output=raw.get("size", list(S.DEFAULT_OUTPUT)),
                                           sel=raw.get("sel")))
        name = raw.get("name")
        name = "".join(ch for ch in name if ch.isprintable()).strip()[:S.MAX_NAME] if isinstance(name, str) else ""
        disp = raw.get("display")
        if not (disp is None or (isinstance(disp, int) and not isinstance(disp, bool) and 0 <= disp < 16)
                or (isinstance(disp, str) and 0 < len(disp) <= 120)):
            disp = None
        sset.extra, notes = _obj.clean_extra(raw)
        out = cls(name or "main", disp, sset.output, sset, raw.get("blend"))
        out.notes = notes
        out.lossy = getattr(sset, "lossy", False) or bool(notes)
        return out


# ---------------------------------------------------------------------------------------------- files

def _quarantine(path):
    try:
        path = Path(path)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for n in range(100):
            bad = path.with_name(f"{path.name}.{stamp}{'-%d' % n if n else ''}.bad")
            if not bad.exists():
                os.replace(path, bad)
                return bad
    except OSError:
        pass
    return None


def _atomic_write(path, text):
    tmp = None
    try:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")   # one per writer thread
        with open(tmp, "wb") as f:
            f.write(text.encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return True
    except Exception:
        try:
            if tmp is not None and tmp.exists():
                tmp.unlink()
        except Exception:
            pass
        return False


def _backup(path):
    """Copy a file aside as <name>.<time>.bak before it is overwritten. True if there is nothing to lose."""
    try:
        path = Path(path)
        if not path.exists():
            return True
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for n in range(100):
            bak = path.with_name(f"{path.name}.{stamp}{'-%d' % n if n else ''}.bak")
            if not bak.exists():
                shutil.copy2(path, bak)
                return True
    except OSError:
        pass
    return False


# ---------------------------------------------------------------------------------------------- the store

_WRITE_LOCK = threading.Lock()

class MappingStore:
    """The venue's mapping: outputs, the active output, the calibration-aid switches, the file. The engine owns it and
    applies `surf` commands on the render thread; `api()` may be read from any thread (a published (rev, text) pair).

        st = MappingStore(state_dir / "mapping.json", program_size=(1280, 720), post=engine_worker_post)
        st.command(cmd)            render thread; raises ValueError for a malformed or impossible command
        st.attach_output(display_name, (w, h))     render thread: which output this window shows
        st.tick(now)               render thread, every frame: autosave and publishing
        st.packet()                the live packet's `mapping` key
        st.api()                   any thread: (revision, json text) for GET /api/mapping
        st.flush()                 at exit: write what is unsaved (synchronously)

    Loading never raises: a missing file is no mapping; a corrupt one is moved aside as mapping.json.<time>.bad; an
    unreadable one (locked) gives no mapping with saving switched off; a file that held more than could be used is
    copied aside as mapping.json.<time>.bak before the first save.
    """

    def __init__(self, path, program_size=(1280, 720), post=None, now=time.monotonic, log=None):
        self.path = Path(path) if path is not None else None
        self.program_size = (int(program_size[0]), int(program_size[1]))
        self._post = post
        self._now = now
        self._log = log or (lambda msg: None)
        self.revision = 0
        self.aids = dict(grid=False, outline=False, surface_grid=False, pattern="none", heat=False)
        self.warps, self.clip = {}, None                # warps kept by name (saved with the room), and the copied one
        self.window = None                              # (w, h) of the window showing the active output
        self.windows = {}                               # several windows: window k -> its (w, h) (it shows output k)
        self.render_mode = "direct"                     # set by the GL side each frame: direct | mapped | fallback
        self.dark = False                               # the engine's BLACKOUT is on: the crosshair aid goes dark too
        self.can_save, self.backup_first, self.status = True, False, "empty"
        self.outputs = []
        self.active = 0
        self.room = _room.State()                       # the room look: set once a frame by the engine, drawn by every window
        self.fairies = _fairies.State()                 # small ones that live behind the mapped things, over whatever is shown; set once a frame by the engine
        self.seen = _seen.Seen(self.room)
        self.wall = WallScreen()                        # a scan's pictures, over everything (stage.mapping.automap)
        self.objcal = _obj.ObjectCal(self)              # calibrating real objects (the `objcal` command)
        self._load()
        if not self.outputs:
            self.outputs = [Output()]
        for o in self.outputs:
            o.set.frame_aspect = self.program_size[0] / self.program_size[1]
        self._edit_gen, self._saved_gen = 0, 0
        self._due, self._wait, self.save_failed = None, AUTOSAVE_S, False
        self._writing, self._result = False, None
        self._pub = (-1, "{}")
        self._pub_t = -math.inf
        self._packet = None
        self.publish(force=True)
        self._pub_t = -math.inf                         # the first edit after start goes out at once

    # ---- loading
    def _load(self):
        if self.path is None:
            return
        try:
            if not self.path.exists():
                return
            if self.path.stat().st_size > MAX_FILE_BYTES:
                raise ValueError("file too large")
            text = self.path.read_text(encoding="utf-8")
        except ValueError as ex:
            text, err = None, ex
        except OSError as ex:
            self._log(f"[stage] could not read {self.path.name} ({type(ex).__name__}): no mapping, saving is off")
            self.can_save, self.status = False, "unreadable"
            return
        else:
            err = None
        try:
            if text is None:
                raise err
            raw = json.loads(text)
            if not isinstance(raw, dict) or not isinstance(raw.get("outputs"), list):
                raise ValueError("not a mapping file")
            v = raw.get("version", 1)
            if isinstance(v, bool) or not isinstance(v, int) or v > FILE_VERSION:
                raise ValueError(f"version {v!r} is not one this program reads")
            outs, lossy = [], False
            for item in raw["outputs"][:S.MAX_OUTPUTS]:
                try:
                    o = Output.from_dict(item)
                except ValueError:
                    lossy = True
                    continue
                lossy = lossy or o.lossy
                for note in o.notes:
                    self._log(f"[stage] {self.path.name}: {note}")
                outs.append(o)
            if raw["outputs"] and not outs:
                raise ValueError("no usable output")
            self.outputs = outs
            if isinstance(raw.get("wall_model"), str):
                self.room.model = raw["wall_model"][:64]
            if isinstance(raw.get("play_with"), list):
                self.room.play.pick(i for i in raw["play_with"] if isinstance(i, int) and not isinstance(i, bool))
            if "mudras" in raw:
                lossy = self._read_mudras(raw["mudras"]) or lossy
            for item in raw["warps"][:MAX_WARPS] if isinstance(raw.get("warps"), list) else ():
                try:
                    self.warps[S._name(item["name"])] = _warp.clean(item["warp"])
                except (ValueError, TypeError, KeyError):
                    lossy = True
            self.backup_first = lossy or len(raw["outputs"]) > S.MAX_OUTPUTS
            self.status = "loaded"
        except (ValueError, TypeError, KeyError, RecursionError) as ex:
            moved = _quarantine(self.path)
            self._log(f"[stage] {self.path.name} is not a valid mapping file ({ex})"
                      + (f": moved aside as {moved.name}" if moved else ""))
            self.status = "quarantined"
            self.backup_first = moved is None

    # ---- outputs
    def output(self, index=None):
        i = self.active if index is None else index
        if not 0 <= i < len(self.outputs):
            raise ValueError(f"no output {i}")
        return self.outputs[i]

    def attach_output(self, display=None, size=None):
        """The window shows the output whose `display` matches (a display name or index), else the first. An output with
        no surfaces adopts the window's size; one with surfaces keeps its own pixel space (the picture is scaled)."""
        idx = 0
        for i, o in enumerate(self.outputs):
            if display is not None and o.display is not None and o.display == display:
                idx = i
                break
        changed = idx != self.active
        self.active = idx
        o = self.outputs[idx]
        if size is not None and size[0] > 0 and size[1] > 0:
            size = (int(size[0]), int(size[1]))
            changed = changed or size != self.window
            self.window = size
            if not o.set.surfaces and o.set.output != size:
                o.resize(size)
                changed = True
        if changed:
            self._bump()
        return o

    # ---- several windows (stage.mapping.multiout): window k shows output k
    def ensure_outputs(self, n, names=()):
        """Make sure outputs 0..n-1 exist (new ones are saved with the venue's mapping). True when any was added."""
        n = min(int(n), S.MAX_OUTPUTS)
        added = False
        while len(self.outputs) < n:
            i = len(self.outputs)
            o = Output(names[i] if i < len(names) and names[i] else f"output {i + 1}")
            o.set.frame_aspect = self.program_size[0] / self.program_size[1]
            self.outputs.append(o)
            added = True
        if added:
            self._edited()
        return added

    def attach_window(self, k, size=None, name=None):
        """Window k (0 = the main window) shows output k, created when missing. An output with no surfaces adopts the
        window's size, as with one window. Only a change moves the revision."""
        k = int(k)
        self.ensure_outputs(k + 1, [None] * k + [name])
        if not hasattr(self, "windows"):
            self.windows = {}
        o = self.outputs[k]
        changed = False
        if size is not None and size[0] > 0 and size[1] > 0:
            size = (int(size[0]), int(size[1]))
            changed = self.windows.get(k) != size
            self.windows[k] = size
            if k == 0:
                self.window = size
            if not o.set.surfaces and o.set.output != size:
                o.resize(size)
                changed = True
        elif k not in self.windows:
            self.windows[k] = None
            changed = True
        if k == 0 and self.active != 0:
            self.active, changed = 0, True
        if changed:
            self._bump()
        return o

    def remove_output(self, i):
        """The output window i was removed (output_remove): its mapping goes with it and the outputs after it move down
        one place, so window k keeps showing the surfaces that belong to the k-th output of the setting."""
        if not 0 < i < len(self.outputs):
            return False
        self.outputs.pop(i)
        self.objcal.output_removed(i)
        self.windows = {(k - 1 if k > i else k): v for k, v in self.windows.items() if k != i}
        if self.active == i:
            self.active = 0
        elif self.active > i:
            self.active -= 1
        self._edited()
        return True

    def detach_window(self, k):
        if getattr(self, "windows", None) and k in self.windows:
            del self.windows[k]
            self._bump()

    def apply_span(self, layout, sizes, names=()):
        """The span helper (multiout.span_layout): output i gets ONE full-frame surface showing its crop of the program
        picture, and an edge blend on its shared edges (the other edges' bands are cleared). One undo step per output."""
        n = len(layout["outputs"])
        self.ensure_outputs(n, names)
        for i, part in enumerate(layout["outputs"]):
            o = self.outputs[i]
            if not o.set.surfaces and o.set.output != tuple(sizes[i]):
                o.resize(sizes[i])
            surf = S.new_surface(1, o.size, f"Span {i + 1}")
            surf["source"] = dict(mode="rect", rect=[round(v, 6) for v in part["rect"]])
            o.set.apply(S.validate_cmd(dict(cmd="surf", op="replace", surfaces=[surf])))
            for e in S.EDGES:
                w = part["blend"].get(e, 0.0)
                half = (o.size[0] if e in ("left", "right") else o.size[1]) / 2.0
                o.blend[e]["width"] = min(float(w), half)
                if w > 0:
                    o.blend[e]["gamma"] = 2.2
                else:
                    o.blend[e]["lift"] = 0.0               # an old lift on an outer edge would lift the whole picture
        self._edited()

    # ---- commands
    def command(self, c):
        """One `surf` command. Raises ValueError when it is malformed or names a surface / output that does not exist,
        or when nothing could be done (a fold, a crossing mask, an empty undo). Returns True when something changed."""
        v = S.validate_cmd(c)
        o = self.output(v.get("output"))
        op = v["op"]
        if op == "wall" and "hold" in v:
            self.seen.hold(v["hold"])
            return False
        if op == "wall" and "rise" in v:
            self.room.raise_(v["rise"])
            return False
        if op == "wall":
            if self.room.model == v["model"]:
                return False
            self.room.model = v["model"]
            return self._edited()
        if op in ("grid", "heat"):
            return self._aid(**{op: v["on"]})
        if op in S.NAMED_OPS:
            v = self._named(o, v)
            if v is None:
                return True
            op = v["op"]
        if op == "outline":
            new = dict(outline=v["on"])
            if "surface_grid" in v:
                new["surface_grid"] = v["surface_grid"]
            return self._aid(**new)
        if op == "pattern":
            return self._aid(pattern=v["kind"])
        if op == "blend":
            return self._blend(o, v)
        sset = o.set
        if op in ("undo", "redo"):
            if not sset.apply(v):
                raise ValueError(f"nothing to {op}")
            return self._edited()
        if "id" in v and sset.get(v["id"]) is None:
            raise ValueError(f"no surface {v['id']}")
        if op == "select":
            if sset.apply(v):
                self._bump()
                return True
            return False
        changed = sset.apply(v)
        if not changed:
            if op in _warp.OPS:
                self._warp_refused(o.set, v)
            if op in ("move_corner", "nudge", "corners", "mask", "mask_del", "shift", "square", "angle", "edge", "rotate"):
                raise ValueError("refused: that would fold the quad, cross the mask or leave the frame")
            if op in ("add", "dup") and len(sset.surfaces) >= S.MAX_SURFACES:
                raise ValueError(f"at most {S.MAX_SURFACES} surfaces")
            if op == "dup":
                raise ValueError(f"at most {_warp.MAX_WARPED} curved surfaces on one output")
            return False
        return self._edited()

    def _named(self, o, v):
        """Warps by name and the clipboard. Loading and pasting come back as the edit they are; None when it is done."""
        op = v["op"]
        if op == "warp_forget":
            if self.warps.pop(v["name"], None) is None:
                raise ValueError(f"no warp is called '{v['name']}'")
            self._edited()
            return None
        s = o.set.get(v["id"])
        if s is None:
            raise ValueError(f"no surface {v['id']}")
        if op in ("warp_save", "warp_copy"):
            if not s.get("warp"):
                raise ValueError("this surface has no grid to keep")
            w = copy.deepcopy(s["warp"])
            if op == "warp_copy":
                self.clip = w
                self._bump()
                return None
            if v["name"] not in self.warps and len(self.warps) >= MAX_WARPS:
                raise ValueError(f"at most {MAX_WARPS} warps are kept by name")
            self.warps[v["name"]] = w
            self._edited()
            return None
        w = self.warps.get(v["name"]) if op == "warp_load" else self.clip
        if w is None:
            raise ValueError(f"no warp is called '{v['name']}'" if op == "warp_load" else "nothing was copied yet")
        return dict(cmd="surf", op="warp_put", id=v["id"], warp=dict(copy.deepcopy(w), on=True))

    @staticmethod
    def _warp_refused(sset, v):
        """Why a warp command changed nothing: ValueError with the reason, or a return when it asked for nothing new."""
        s, op = sset.get(v["id"]), v["op"]
        w = s.get("warp")
        if not _warp.active(s):
            if op in ("warp_points", "warp_nudge", "warp_reset") or (op in _edit.OPS and op not in ("warp_input", "warp_put", "warp_ab")):
                raise ValueError("this surface has no grid: send 'warp' with mode 'grid' first")
            if v.get("mode") == "corners":
                return
            if sum(_warp.active(x) for x in sset.surfaces) >= _warp.MAX_WARPED:
                raise ValueError(f"at most {_warp.MAX_WARPED} curved surfaces on one output")
            raise ValueError("refused: the grid would leave the frame")
        if op in ("warp_points", "warp_nudge", "warp_reset") and "layer" not in v and any(p[0] > w["cols"] or p[1] > w["rows"] for p in v.get("pts", v.get("sel", []))):
            raise ValueError(f"the grid has columns 0..{w['cols']} and rows 0..{w['rows']}")
        trial = copy.deepcopy(s)                             # refused, or nothing new?
        probe = S.SurfaceSet(sset.output, [trial])
        try:
            ok = _warp.edit(probe, trial, op, v)
        except ValueError as ex:
            raise ValueError(str(ex) or "refused") from None
        except (TypeError, IndexError):
            ok = False
        if op in _edit.OPS and not ok:
            if any(k in v for k in ("clear", "merge")) or v.get("do") in ("clear", "drop") or op in ("warp_fine", "warp_input", "warp_even"):
                return                                       # it was so already
        if not ok:
            raise ValueError("refused: that would fold the quad or leave the frame")

    def object_command(self, c):
        """One `objcal` command (stage.mapping.objects): calibrating a real object. Raises ValueError when refused."""
        return self.objcal.command(c)

    def _aid(self, **new):
        before = dict(self.aids)
        self.aids.update(new)
        if self.aids == before:
            return False
        self._bump()
        return True

    def _blend(self, o, v):
        e = o.blend[v["edge"]]
        before = dict(e)
        half = (o.size[0] if v["edge"] in ("left", "right") else o.size[1]) / 2.0
        for k in ("width", "gamma", "lift"):
            if k in v:
                e[k] = min(v[k], half) if k == "width" else v[k]
        if e == before:
            return False
        return self._edited()

    def _edited(self):
        self._edit_gen += 1
        self._due = self._now() + (self._wait if self.save_failed else AUTOSAVE_S)
        self._bump()
        return True

    def _bump(self):
        self.revision += 1
        self._packet = None

    # ---- saving
    def file_dict(self):
        d = dict(version=FILE_VERSION, outputs=[o.to_dict() for o in self.outputs])
        if self.warps:                                       # only when there are any: a file without stays as it always was
            d["warps"] = [dict(name=n, warp=w) for n, w in self.warps.items()]
        if self.room.model:
            d["wall_model"] = self.room.model
        if self.room.play.only:                              # the things the drawn hands may touch; without: all
            d["play_with"] = list(self.room.play.only)
        m = self.room.mudras
        own, names = {k: v for k, v in m.own.items() if k != DRAFT}, [n for n in m.names if n != DRAFT]
        if names or own:
            d["mudras"] = dict(names=names, every=m.every, own=own)
        return d

    def play_with(self, ids):
        """The surfaces the hands play with (stage.mapping.handplay); none: all."""
        was = self.room.play.only
        self.room.play.pick(ids)
        return self._edited() if self.room.play.only != was else False

    # ---- the hands' gestures (stage.mapping.mudras)
    def _read_mudras(self, d):
        """Takes from a file what can be used, by the same rules as the command. True when something had to be left out."""
        m, lost = self.room.mudras, False
        if not isinstance(d, dict):
            return True
        own = d.get("own", {})
        for k, v in own.items() if isinstance(own, dict) else ():
            try:
                if not good_name(k) or len(m.own) >= MOST:
                    raise ValueError
                m.own[k] = clean_pose(v)
            except ValueError:
                lost = True                                              # one broken pose does not cost the others
        names = d.get("names", [])
        if not isinstance(names, list):
            names, lost = [], True
        known = [n for n in names if isinstance(n, str) and (n in MUDRAS or n in m.own)][:32]
        try:
            m.play(known, d.get("every", 0))
        except (ValueError, TypeError):
            m.play(known, 0)
            lost = True
        return lost or not isinstance(own, dict) or len(known) != len(names)

    def mudra_command(self, c):
        """{names?, every?} holds gestures, one after the other; [] lets go. {save, pose} keeps a pose of one's own, {forget} drops it. ValueError says what is wrong."""
        m = self.room.mudras
        if "save" in c:
            n = c["save"]
            if not good_name(n):
                raise ValueError("a pose's name is made of small letters, digits, - and _, and is not the name of a mudra")
            if n != DRAFT and n not in m.own and len([k for k in m.own if k != DRAFT]) >= MOST:
                raise ValueError(f"there are {MOST} poses of your own already: forget one first")
            m.own = {**m.own, n: clean_pose(c.get("pose"))}
            m.said = ""                                                  # shown anew if it is held now
            return self._edited()
        if "forget" in c:
            if c["forget"] not in m.own:
                raise ValueError("no such pose")
            m.own = {k: v for k, v in m.own.items() if k != c["forget"]}
            m.names = tuple(n for n in m.names if n != c["forget"])
            return self._edited()
        names = c.get("names", list(m.names))
        if isinstance(names, str):
            names = [names]
        if not isinstance(names, list) or len(names) > 32 or any(not isinstance(n, str) for n in names):
            raise ValueError("'names' is a list of gestures, or one")
        m.play(names, c.get("every", m.every if len(names) > 1 else 0))
        return self._edited()

    def mudras_state(self):
        m = self.room.mudras
        return dict(all=[dict(name=k, label=x.label, what=x.what, tradition=x.tradition) for k, x in MUDRAS.items()], names=list(m.names), every=m.every, own=m.own, steps=list(EVERY))

    def file_text(self):
        return json.dumps(self.file_dict(), allow_nan=False, indent=1)

    def _write(self, text):
        """Worker thread (or the caller): write the file. Returns True when it is on disk."""
        if self.path is None or not self.can_save:
            return False
        with _WRITE_LOCK:                                   # the autosave job and flush() at exit never write at once
            return self._write_locked(text)

    def _write_locked(self, text):
        if self.backup_first:
            if not _backup(self.path):
                return False                               # never overwrite the only copy
            self.backup_first = False
        return _atomic_write(self.path, text)

    def tick(self, now=None):
        now = self._now() if now is None else now
        self._collect(now)
        self._dispatch(now)
        self._collect(now)
        self.objcal.tick(now)
        self.publish(now)

    def _collect(self, now):
        """The result of the last write (written by the job, read here on the render thread)."""
        res, self._result = self._result, None
        if res is not None:
            gen, ok = res
            if ok:
                self._saved_gen = max(self._saved_gen, gen)
                if self.save_failed:
                    self._log(f"[stage] saving {self.path.name} works again")
                self.save_failed, self._wait = False, AUTOSAVE_S
            else:
                self._wait = AUTOSAVE_S if not self.save_failed else min(RETRY_MAX_S, self._wait * 2.0)
                if not self.save_failed:
                    self._log(f"[stage] could not save {self.path.name}: trying again")
                self.save_failed = True
                self._due = now + self._wait
            self._packet = None

    def _dispatch(self, now):
        """Hand a write to the worker once edits have been quiet for the autosave delay."""
        if (self._due is not None and now >= self._due and not self._writing and self._edit_gen != self._saved_gen
                and self.path is not None and self.can_save):
            self._due = None
            gen, text = self._edit_gen, self.file_text()
            self._writing = True

            def job():
                try:
                    ok = self._write(text)
                except Exception:
                    ok = False
                self._result = (gen, ok)
                self._writing = False
            if self._post is not None:
                self._post(job)
            else:
                job()
        elif self._due is not None and self._edit_gen == self._saved_gen:
            self._due = None

    def flush(self, tries=3):
        """At exit (any thread, after the render loop stopped): write anything unsaved. True when nothing is left."""
        if self.path is None or not self.can_save or self._edit_gen == self._saved_gen:
            return True
        text, gen = self.file_text(), self._edit_gen
        for _ in range(max(1, tries)):
            if self._write(text):
                self._saved_gen = gen
                return True
            time.sleep(0.1)
        self._log(f"[stage] UNSAVED mapping edits could not be written to {self.path}")
        return False

    def saved_state(self):
        if self.path is None or not self.can_save:
            return "off"
        if self.save_failed:
            return "failed"
        return "pending" if self._edit_gen != self._saved_gen else "saved"

    # ---- what the panel reads
    def packet(self):
        """The live packet's `mapping` key (rebuilt only when something changed)."""
        from .facing import words
        state = (self.saved_state(), self.render_mode, words(self.room), self.room.below, tuple(self.room.drop.packet().items()), self.room.depth_says, self.room.space_says, self.room.ready)
        if self._packet is None or self._packet[0] != state:
            o = self.output()
            self._packet = (state, dict(
                revision=self.revision, active=self.active, selected=o.set.sel, grid=self.aids["grid"],
                outline=self.aids["outline"], surface_grid=self.aids["surface_grid"], pattern=self.aids["pattern"], heat=self.aids["heat"],
                outputs=[dict(name=x.name, size=list(x.size), surfaces=len(x.set.surfaces), blend=blend_active(x.blend))
                         for x in self.outputs],
                undo=len(o.set._undo), redo=len(o.set._redo), saved=state[0], path=state[1], facing=state[2], below=[list(x) for x in state[3]], depth_look=state[5], space_look=state[6], wall_look=state[7], drop=dict(state[4]),
                objects=self.objcal.packet(),
                windows=[dict(window=k, output=k, size=list(v) if v else None)
                         for k, v in sorted(getattr(self, "windows", {}).items())]))
        return self._packet[1]

    def api_dict(self):
        outs = []
        for i, o in enumerate(self.outputs):
            d = o.to_dict()
            d.update(index=i, undo=len(o.set._undo), redo=len(o.set._redo), geometry={
                str(k): dict(v, **self._more_of(o, o.set.get(k))) for k, v in o.set.describe_all().items()}, span_box=list(o.set.span_box()))
            outs.append(d)
        return dict(revision=self.revision, program=list(self.program_size), active=self.active,
                    window=list(self.window) if self.window else None, aids=dict(self.aids), warps=list(self.warps), wall_model=self.room.model, play_with=list(self.room.play.only), mudras=self.mudras_state(), copied=self.clip is not None,
                    outputs=outs, saved=self.saved_state(), status=self.status, limits=limits(),
                    objcal=self.objcal.api_session())

    def _more_of(self, o, s):
        """What the editor draws of a surface beyond its even grid, and its stretch while that map is on."""
        out = _more.describe(s, s["id"] == o.set.sel) if _warp.active(s) else {}
        if self.aids["heat"]:
            try:
                out["stretch"] = [[round(float(v), 2) for v in row] for row in _more.stretch(s, o.set.source_matrix(s), self.program_size)]
                out["stretch_at"] = _more.parts_px(s).round(1).tolist()
            except ValueError:
                pass
        return out

    def publish(self, now=None, force=False):
        """Render thread: rebuild the editor's JSON when the revision moved (at most every PUBLISH_EVERY seconds; the
        first change after a quiet spell goes out at once)."""
        now = self._now() if now is None else now
        if self._pub[0] == self.revision and not force:
            return
        if not force and now - self._pub_t < PUBLISH_EVERY:
            return
        self._pub = (self.revision, json.dumps(self.api_dict(), allow_nan=False))
        self._pub_t = now

    def api(self):
        """Any thread: (revision, json text) of the last published state."""
        return self._pub


def limits():
    """Ranges the editor needs (also in DESIGN.md, "Mapping tab")."""
    return dict(max_surfaces=S.MAX_SURFACES, max_mask=S.MAX_MASK, max_feather=S.MAX_FEATHER,
                brightness=[0.0, S.MAX_BRIGHTNESS], opacity=[0.0, 1.0], glow=[0.0, 1.0], overscan=S.OVERSCAN,
                undo_depth=S.UNDO_DEPTH, max_name=S.MAX_NAME, contents=list(S.CONTENTS), sources=list(S.SOURCE_MODES),
                warp=dict(max_cells=_warp.MAX_CELLS, max_surfaces=_warp.MAX_WARPED, curves=list(_warp.CURVES),
                          shapes=list(_warp.SHAPES), symmetries=list(_warp.SYMS),
                          layers=list(_edit.LAYERS), max_pins=_more.MAX_PINS, max_cut=_more.MAX_CUT, max_named=MAX_WARPS, max_soft=_warp.MAX_SOFT),
                shapes=list(S.SHAPES), patterns=list(S.PATTERNS), edges=list(S.EDGES),
                blend=dict(width=[0.0, S.BLEND_MAX_WIDTH], gamma=list(S.BLEND_GAMMA), lift=list(S.BLEND_LIFT),
                           default=dict(EDGE_DEFAULT)),
                aid_fade_s=dict(AID_FADE_S), aid_hold_s=AID_HOLD_S,
                objects=dict(max_points=_obj.MAX_POINTS, max_objects=_obj.MAX_OBJECTS))
