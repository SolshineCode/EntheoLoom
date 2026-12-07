"""The arrangement (timeline) of a show: what is placed on the bar line, and the player that walks along it. Pure Python.

An `Arrangement` holds five kinds of item, each with a stable id (text, one letter plus a number, never reused):

  block    "b<n>"  a clip on a layer's track: layer uid, start beat, length in beats, and either a grid slot (slot uid)
                   or a clip of its own (the dict `model.clean_clip` makes), plus an optional transition in.
  cue      "c<n>"  launch column N of deck D on a beat, with an optional transition.
  point    "p<n>"  one point of an automation lane: control path, beat, value, curve (hold | linear | smooth) to the next.
  marker   "m<n>"  a named beat.
  section  "s<n>"  a named region [start, end) with a hold flag.

Overlap rule (documented and tested): blocks on one layer may overlap in the data, but the playing result is
deterministic. The block that starts LATER cuts the earlier one short at its own start. Two blocks with the same start:
the one created later (higher id number) wins and the other has zero length and never plays. The data is never
changed by this (move the later block away and the earlier one is whole again); `resolved_blocks()` shows the result.

Every edit (`add`, `move`, `resize`, `set`, `remove`) validates everything first: a rejected edit raises ValueError and
changes nothing. A `snap` argument (beats; 0.25, 1 or 4 for 1/4 beat, beat, bar) rounds the beat fields of the edit
to that grid; the caller chooses it. Edits have their own bounded undo / redo stack and their own `revision`. Edits
that carry the same gesture id `g` as the one before merge into one undo step.

`Player(arrangement)` walks the arrangement. `advance(clock_beat_delta, clock_epoch)` moves the playhead and returns
the events it crossed, in order, with their exact beats. Event rules:

  * An event at beat b is crossed by an advance from p0 to p1 when p0 < b <= p1 (within EPS), so an event is fired in
    the frame that reaches it, never twice, and none is skipped however long the frame is.
  * After `play()` or a `seek` the first advance also fires what sits exactly on the new position and starts the blocks
    that span it (marked `chase`).
  * Loop [a, b) and section hold wrap the playhead from b back to a. Block ends exactly at b fire; block starts and
    cues exactly at b do not (they lie outside the loop). Arriving at a fires what is at a, and blocks spanning a start
    unless the very same block was already playing (then it plays on, uncut).
  * A change of clock epoch (a resync) holds the position for that advance instead of jumping.

What this module is not: it launches nothing. The engine turns the events into transport calls.
"""
import bisect
import copy
import math
import re

from . import model as _md

FORMAT, VERSION = "stage-arrangement", 1
MAX_BLOCKS, MAX_CUES, MAX_LANES, MAX_POINTS = 2000, 1000, 200, 5000
MAX_POINTS_TOTAL, MAX_MARKERS, MAX_SECTIONS = 20000, 500, 200
BEAT_MAX = 100_000.0
MIN_LEN = 1.0 / 64.0
MIN_LOOP = 0.25
UNDO_DEPTH = 100
NAME_MAX = 48
EPS = 1e-9
CURVES = ("hold", "linear", "smooth")
KINDS = ("block", "cue", "point", "marker", "section")
MAX_ADVANCE = 1024.0              # a larger step than this is treated as a discontinuity and ignored
MAX_WRAPS = 512                   # wraps handled in one advance; the rest of a very long frame is dropped
MAX_EVENTS = 4096                 # events returned by one advance
VALUE_GAP = 1.0                   # beats without a recorded sample after which a fader move counts as finished
VALUE_TOL = 0.01                  # recorded curves are simplified to within this much (value units)
REC_GRID_MAX = 0.25               # recorded automation points are never quantised coarser than this
from .clock import LAUNCH_UNITS as UNITS, unit_beats as _unit_beats    # noqa: E402  one list for the program (M19)

_PREFIX = dict(block="b", cue="c", marker="m", section="s", point="p")
_ID = re.compile(r"([bcmsp])([0-9]{1,9})\Z")
_PATH = re.compile(r"[A-Za-z0-9_]{1,32}(/[A-Za-z0-9_]{1,32}){1,7}\Z")
_FIELDS = dict(
    block=("layer", "start", "length", "slot", "clip", "transition"),
    cue=("beat", "deck", "column", "transition"),
    point=("path", "beat", "value", "curve"),
    marker=("beat", "name"),
    section=("start", "end", "name", "hold"))
_BEAT_FIELDS = dict(block=("start", "length"), cue=("beat",), point=("beat",), marker=("beat",), section=("start", "end"))
_PRIO = dict(block_end=0, section_enter=1, block_start=2, cue=3)


# ------------------------------------------------------------------ validation helpers
def _finite(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except OverflowError:
        return None
    return f if math.isfinite(f) else None


def _num(v, lo, hi, what):
    f = _finite(v)
    if f is None or not lo <= f <= hi:
        raise ValueError(f"{what} must be a number from {lo:g} to {hi:g}")
    return f


def _int(v, lo, hi, what):
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise ValueError(f"{what} must be a whole number from {lo} to {hi}")
    return v


def _beat(v, what):
    return round(_num(v, 0.0, BEAT_MAX, what), 6)


def _name(v):
    if not isinstance(v, str) or not v.strip():
        raise ValueError("a name is required")
    return v.strip()[:NAME_MAX]


def _path(v):
    if not isinstance(v, str) or len(v) > 96 or not _PATH.match(v):
        raise ValueError("bad control path")
    return v


def _seq(item_id):
    return int(item_id[1:])


def quantise(beat, snap):
    """Round `beat` to the nearest multiple of `snap` (halves round up). snap None or 0 leaves it alone."""
    if not snap:
        return beat
    return round(math.floor(beat / snap + 0.5) * snap, 6)


def _snap_value(snap):
    if snap is None:
        return None
    s = _finite(snap)
    if s is None or not 0.0 <= s <= 64.0:
        raise ValueError("snap must be a number from 0 to 64 beats")
    return s or None


def _clean(kind, d, strict):
    """A whole item (without its id) from a dict of fields. `strict`: unknown fields are an error."""
    if not isinstance(d, dict):
        raise ValueError(f"{kind}: not a dict")
    if strict:
        extra = set(d) - set(_FIELDS[kind]) - {"id"}
        if extra:
            raise ValueError(f"{kind}: unknown field {sorted(map(str, extra))[0]!r}")
    if kind == "block":
        layer = _int(d.get("layer"), 1, 10 ** 9, "block layer")
        start, length = _beat(d.get("start"), "block start"), round(_num(d.get("length"), MIN_LEN, BEAT_MAX, "block length"), 6)
        if start + length > BEAT_MAX:
            raise ValueError("block ends beyond the end of time")
        slot, clip = d.get("slot"), d.get("clip")
        if (slot is None) == (clip is None):
            raise ValueError("a block needs a slot or a clip of its own, not both and not neither")
        slot = _int(slot, 1, 10 ** 9, "block slot") if slot is not None else None
        clip = _md.clean_clip(clip) if clip is not None else None
        tr = _md.clean_transition(d["transition"]) if d.get("transition") is not None else None
        return dict(layer=layer, start=start, length=length, slot=slot, clip=clip, transition=tr)
    if kind == "cue":
        tr = _md.clean_transition(d["transition"]) if d.get("transition") is not None else None
        return dict(beat=_beat(d.get("beat"), "cue beat"), deck=_int(d.get("deck"), 0, _md.MAX_DECKS - 1, "cue deck"),
                    column=_int(d.get("column"), 0, _md.MAX_COLUMNS - 1, "cue column"), transition=tr)
    if kind == "point":
        curve = d.get("curve", "linear")
        if curve not in CURVES:
            raise ValueError(f"unknown curve {curve!r}")
        return dict(path=_path(d.get("path")), beat=_beat(d.get("beat"), "point beat"),
                    value=_num(d.get("value"), -1e9, 1e9, "point value"), curve=curve)
    if kind == "marker":
        return dict(beat=_beat(d.get("beat"), "marker beat"), name=_name(d.get("name")))
    if kind == "section":
        start, end = _beat(d.get("start"), "section start"), _beat(d.get("end"), "section end")
        if end - start < MIN_LEN:
            raise ValueError("a section must end after it starts")
        hold = d.get("hold", False)
        if not isinstance(hold, bool):
            raise ValueError("hold must be true or false")
        return dict(start=start, end=end, name=_name(d.get("name")), hold=hold)
    raise ValueError(f"unknown kind {kind!r}")


def _copy(d):
    return copy.deepcopy(d)


def _pkey(p):
    return (p["beat"], _seq(p["id"]))


def simplify(samples, tol):
    """Ramer-Douglas-Peucker on (beat, value) pairs sorted by beat, using the vertical distance to the chord. The
    first and last samples always stay."""
    n = len(samples)
    if n <= 2:
        return list(samples)
    keep = [False] * n
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        (x0, y0), (x1, y1) = samples[a], samples[b]
        worst, at = -1.0, -1
        for i in range(a + 1, b):
            x, y = samples[i]
            t = (x - x0) / (x1 - x0) if x1 > x0 else 0.0
            err = abs(y - (y0 + (y1 - y0) * t))
            if err > worst:
                worst, at = err, i
        if worst > tol:
            keep[at] = True
            stack.append((a, at))
            stack.append((at, b))
    return [s for s, k in zip(samples, keep) if k]


class Arrangement:
    def __init__(self):
        self._blocks, self._cues, self._markers, self._sections = {}, {}, {}, {}
        self._lanes = {}                       # path -> list of point dicts sorted by (beat, id number)
        self._next = 1                         # next id number; never goes back, so an id is never reused
        self.revision = 0
        self._undo, self._redo, self._merge = [], [], None
        self._cache_rev = -1

    # ---------------------------------------------------------------- files
    def to_json(self):
        def items(d):
            return [_copy(v) for v in sorted(d.values(), key=lambda x: (x.get("start", x.get("beat")), _seq(x["id"])))]
        return dict(format=FORMAT, version=VERSION, next_id=self._next, blocks=items(self._blocks), cues=items(self._cues),
                    lanes={p: [dict(x) for x in pts] for p, pts in sorted(self._lanes.items())},
                    markers=items(self._markers), sections=items(self._sections))

    @classmethod
    def from_json(cls, raw):
        """Load what fits. Broken items are dropped, over-limit items are dropped; only a newer version raises."""
        if isinstance(raw, dict) and isinstance(raw.get("version"), int) and not isinstance(raw.get("version"), bool) \
                and raw["version"] > VERSION:
            raise ValueError(f"this arrangement is from a newer Stage (version {raw['version']})")
        a = cls()
        d = raw if isinstance(raw, dict) else {}
        loaded = []                             # (kind, id or None, item, path)

        def scan(kind, key, limit):
            lst = d.get(key) if isinstance(d.get(key), list) else []
            n = 0
            for r in lst:
                if n >= limit:
                    break
                if not isinstance(r, dict):
                    continue
                try:
                    item = _clean(kind, r, False)
                except (ValueError, TypeError, KeyError, AttributeError):
                    continue
                loaded.append((kind, r.get("id"), item, None))
                n += 1

        scan("block", "blocks", MAX_BLOCKS)
        scan("cue", "cues", MAX_CUES)
        scan("marker", "markers", MAX_MARKERS)
        scan("section", "sections", MAX_SECTIONS)
        lanes = d.get("lanes") if isinstance(d.get("lanes"), dict) else {}
        total, lane_count = 0, 0
        for path, pts in lanes.items():
            if lane_count >= MAX_LANES:
                break
            try:
                _path(path)
            except ValueError:
                continue
            if not isinstance(pts, list):
                continue
            n = 0
            for r in pts:
                if n >= MAX_POINTS or total >= MAX_POINTS_TOTAL:
                    break
                if not isinstance(r, dict):
                    continue
                try:
                    item = _clean("point", dict(r, path=path), False)
                except (ValueError, TypeError, KeyError, AttributeError):
                    continue
                loaded.append(("point", r.get("id"), item, path))
                n += 1
                total += 1
            if n:
                lane_count += 1
        top = 0
        for _, i, _, _ in loaded:
            m = _ID.match(i) if isinstance(i, str) else None
            if m:
                top = max(top, int(m.group(2)))
        nxt = d.get("next_id")
        a._next = max(top + 1, nxt if isinstance(nxt, int) and not isinstance(nxt, bool) and 0 < nxt < 10 ** 9 else 1)
        seen = set()
        for kind, i, item, path in loaded:
            m = _ID.match(i) if isinstance(i, str) else None
            if not (m and m.group(1) == _PREFIX[kind]) or i in seen:
                i = a._new_id(kind)
            seen.add(i)
            item = dict(item, id=i)
            if kind == "point":
                a._lanes.setdefault(path, []).append(item)
            else:
                a._store(kind)[i] = item
        for pts in a._lanes.values():
            pts.sort(key=_pkey)
        a.revision = 0
        return a

    # ---------------------------------------------------------------- lookups
    def _store(self, kind):
        return dict(block=self._blocks, cue=self._cues, marker=self._markers, section=self._sections)[kind]

    def _new_id(self, kind):
        i = f"{_PREFIX[kind]}{self._next}"
        self._next += 1
        return i

    def _find(self, item_id):
        """(kind, item, lane path or None) of the item with this id, or ValueError."""
        m = _ID.match(item_id) if isinstance(item_id, str) else None
        if not m:
            raise ValueError("no such item")
        k = m.group(1)
        if k == "p":
            self._ensure()
            path = self._pt_index.get(item_id)
            if path is None:
                raise ValueError("no such item")
            for p in self._lanes[path]:
                if p["id"] == item_id:
                    return "point", p, path
            raise ValueError("no such item")
        kind = {v: x for x, v in _PREFIX.items()}[k]
        item = self._store(kind).get(item_id)
        if item is None:
            raise ValueError("no such item")
        return kind, item, None

    def get(self, item_id):
        """A copy of an item (with `kind`, and `path` for a point), or None."""
        try:
            kind, item, path = self._find(item_id)
        except ValueError:
            return None
        return dict(_copy(item), kind=kind)

    def counts(self):
        return dict(blocks=len(self._blocks), cues=len(self._cues), markers=len(self._markers),
                    sections=len(self._sections), lanes=len(self._lanes), points=sum(len(v) for v in self._lanes.values()))

    # ---------------------------------------------------------------- caches (rebuilt when the revision moved)
    def _ensure(self):
        if self._cache_rev == self.revision:
            return
        self._cache_rev = self.revision
        self._pt_index = {p["id"]: path for path, pts in self._lanes.items() for p in pts}
        self._lane_keys = {path: [p["beat"] for p in pts] for path, pts in self._lanes.items()}
        by_layer = {}
        for b in self._blocks.values():
            by_layer.setdefault(b["layer"], []).append(b)
        resolved = []
        for lst in by_layer.values():
            lst.sort(key=lambda b: (b["start"], _seq(b["id"])))
            for i, b in enumerate(lst):
                end = b["start"] + b["length"]
                if i + 1 < len(lst):
                    end = min(end, lst[i + 1]["start"])
                if end - b["start"] > EPS:
                    resolved.append((b, round(end, 6)))
        resolved.sort(key=lambda r: (r[0]["start"], _seq(r[0]["id"])))
        self._resolved = resolved
        self._res_by_id = {b["id"]: (b, e) for b, e in resolved}
        followed = set()
        last = {}
        for b, e in reversed(resolved):                       # latest first: the next block on the same layer
            nxt = last.get(b["layer"])
            if nxt is not None and abs(nxt["start"] - e) <= EPS:
                followed.add(b["id"])
            last[b["layer"]] = b
        ev = []
        for b, e in resolved:
            s = _seq(b["id"])
            ev.append((b["start"], _PRIO["block_start"], s, "block_start", b["id"],
                       dict(layer=b["layer"], slot=b["slot"], clip=b["clip"], transition=b["transition"])))
            ev.append((e, _PRIO["block_end"], s, "block_end", b["id"], dict(layer=b["layer"], followed=b["id"] in followed)))
        for c in self._cues.values():
            ev.append((c["beat"], _PRIO["cue"], _seq(c["id"]), "cue", c["id"],
                       dict(deck=c["deck"], column=c["column"], transition=c["transition"])))
        for s in self._sections.values():
            ev.append((s["start"], _PRIO["section_enter"], _seq(s["id"]), "section_enter", s["id"], dict(name=s["name"], hold=s["hold"])))
        ev.sort(key=lambda e: e[:3])
        self._events = ev
        self._keys = [e[0] for e in ev]
        self._sections_sorted = sorted(self._sections.values(), key=lambda s: (s["start"], _seq(s["id"])))

    def resolved_blocks(self):
        """The blocks as they play: each a copy with `end`, the overlap rule applied, zero-length ones left out."""
        self._ensure()
        return [dict(_copy(b), end=e) for b, e in self._resolved]

    def event_index(self):
        self._ensure()
        return self._keys, self._events

    def section_at(self, beat):
        """The section containing `beat` (the latest-starting one when they overlap), or None."""
        self._ensure()
        hit = None
        for s in self._sections_sorted:
            if s["start"] - EPS <= beat < s["end"] - EPS:
                hit = s
            elif s["start"] > beat:
                break
        return hit

    def values_at(self, beat):
        """{control path: value} for every lane at `beat`. Before the first point the first value, after the last the
        last; between two points the curve of the left one (hold: its value, linear, smooth: smoothstep)."""
        self._ensure()
        out = {}
        for path, pts in self._lanes.items():
            keys = self._lane_keys[path]
            i = bisect.bisect_right(keys, beat) - 1
            if i < 0:
                out[path] = pts[0]["value"]
            elif i >= len(pts) - 1:
                out[path] = pts[-1]["value"]
            else:
                p, q = pts[i], pts[i + 1]
                if p["curve"] == "hold":
                    out[path] = p["value"]
                else:
                    t = (beat - p["beat"]) / (q["beat"] - p["beat"])
                    if p["curve"] == "smooth":
                        t = t * t * (3.0 - 2.0 * t)
                    out[path] = p["value"] + (q["value"] - p["value"]) * t
        return out

    def lane_paths(self):
        return list(self._lanes)

    # ---------------------------------------------------------------- edits
    def _bump(self):
        self.revision += 1

    def _state(self):
        return (dict(self._blocks), dict(self._cues), dict(self._markers), dict(self._sections),
                {p: list(v) for p, v in self._lanes.items()})

    def _set_state(self, st):
        self._blocks, self._cues, self._markers, self._sections = (dict(x) for x in st[:4])
        self._lanes = {p: list(v) for p, v in st[4].items()}

    def _begin(self, g):
        """Push an undo step before a change (unless the gesture id `g` continues the previous edit)."""
        key = g if isinstance(g, (int, str)) and not isinstance(g, bool) else None
        if key is None or key != self._merge:
            self._undo.append(self._state())
            del self._undo[:-UNDO_DEPTH]
        self._merge = key
        self._redo.clear()

    def undo(self):
        if not self._undo:
            return False
        self._redo.append(self._state())
        self._set_state(self._undo.pop())
        self._merge = None
        self._bump()
        return True

    def redo(self):
        if not self._redo:
            return False
        self._undo.append(self._state())
        self._set_state(self._redo.pop())
        self._merge = None
        self._bump()
        return True

    def _snapped(self, kind, fields, snap):
        s = _snap_value(snap)
        out = dict(fields)
        if s is None:
            return out
        for k in _BEAT_FIELDS[kind]:
            v = _finite(out.get(k))
            if v is not None and k in out:
                q = quantise(v, s)
                if k == "length" and q < s:
                    q = s
                out[k] = q
        return out

    def _check_room(self, kind, path=None):
        self._ensure()
        cap = dict(block=MAX_BLOCKS, cue=MAX_CUES, marker=MAX_MARKERS, section=MAX_SECTIONS)
        if kind == "point":
            lane = self._lanes.get(path)
            if lane is None and len(self._lanes) >= MAX_LANES:
                raise ValueError(f"at most {MAX_LANES} automation lanes")
            if lane is not None and len(lane) >= MAX_POINTS:
                raise ValueError(f"at most {MAX_POINTS} points on a lane")
            if sum(len(v) for v in self._lanes.values()) >= MAX_POINTS_TOTAL:
                raise ValueError(f"at most {MAX_POINTS_TOTAL} automation points in all")
        elif len(self._store(kind)) >= cap[kind]:
            raise ValueError(f"at most {cap[kind]} {kind}s")

    def add(self, kind, snap=None, g=None, **fields):
        """Add an item; returns its id. A point needs `path`. Nothing changes when this raises."""
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        fields = self._snapped(kind, fields, snap)
        item = _clean(kind, fields, True)
        self._check_room(kind, item.get("path"))
        self._begin(g)
        i = self._new_id(kind)
        item["id"] = i
        if kind == "point":
            lane = self._lanes.setdefault(item["path"], [])
            lane.append(item)
            lane.sort(key=_pkey)
        else:
            self._store(kind)[i] = item
        self._bump()
        return i

    def set(self, item_id, snap=None, g=None, **fields):
        """Change fields of an item. Giving `slot` drops the clip of its own and the other way round."""
        kind, old, path = self._find(item_id)
        if "path" in fields and kind == "point" and fields["path"] != path:
            raise ValueError("a point cannot change lane (remove it and add it to the other lane)")
        if "path" in fields and kind != "point":
            raise ValueError(f"{kind}: unknown field 'path'")
        fields = self._snapped(kind, fields, snap)
        merged = {k: v for k, v in old.items() if k != "id"}
        merged.update(fields)
        if kind == "block":
            if fields.get("slot") is not None and "clip" not in fields:
                merged["clip"] = None
            if fields.get("clip") is not None and "slot" not in fields:
                merged["slot"] = None
        new = _clean(kind, merged, True)
        new["id"] = item_id
        if new == old:
            return
        self._begin(g)
        if kind == "point":
            lane = self._lanes[path]
            lane[lane.index(old)] = new
            lane.sort(key=_pkey)
        else:
            self._store(kind)[item_id] = new
        self._bump()

    def move(self, item_id, beat=None, layer=None, value=None, snap=None, g=None):
        """Move an item in time (`beat`; a block's or section's start), a block to another layer (`layer`, a uid) or a
        point to another value. A section keeps its length."""
        kind, old, _ = self._find(item_id)
        f = {}
        if beat is not None:
            f["start" if kind in ("block", "section") else "beat"] = beat
        if layer is not None:
            if kind != "block":
                raise ValueError("only a block has a layer")
            f["layer"] = layer
        if value is not None:
            if kind != "point":
                raise ValueError("only a point has a value")
            f["value"] = value
        if kind == "section" and "start" in f:
            s = _finite(f["start"])
            if s is None:
                raise ValueError("section start must be a number")
            f = self._snapped("section", dict(start=s), snap)
            f["end"] = round(f["start"] + (old["end"] - old["start"]), 6)
            return self.set(item_id, g=g, **f)
        return self.set(item_id, snap=snap, g=g, **f)

    def resize(self, item_id, start=None, end=None, length=None, snap=None, g=None):
        """Change a block's or section's edges: `start` and / or `end`, or `length` (from the start)."""
        kind, old, _ = self._find(item_id)
        if kind not in ("block", "section"):
            raise ValueError("only a block or a section can be resized")
        s = _snap_value(snap)
        new_start = quantise(_num(start, 0.0, BEAT_MAX, "start"), s) if start is not None else old["start"]
        if end is not None:
            new_end = quantise(_num(end, 0.0, BEAT_MAX, "end"), s)
        elif length is not None:
            ln = _num(length, 0.0, BEAT_MAX, "length")
            new_end = new_start + (max(quantise(ln, s), s) if s else ln)
        else:
            new_end = (old["start"] + old["length"]) if kind == "block" else old["end"]
        if kind == "block":
            return self.set(item_id, g=g, start=new_start, length=round(new_end - new_start, 6))
        return self.set(item_id, g=g, start=new_start, end=new_end)

    def remove(self, item_id, g=None):
        kind, old, path = self._find(item_id)
        self._begin(g)
        if kind == "point":
            lane = self._lanes[path]
            lane.remove(old)
            if not lane:
                del self._lanes[path]
        else:
            del self._store(kind)[item_id]
        self._bump()

    def replace_points(self, path, lo, hi, points, g=None):
        """Replace the points of a lane that lie in [lo, hi] with `points` ([(beat, value, curve)]) as one edit. Used
        by recording (a new take overwrites what it covers)."""
        _path(path)
        new = [_clean("point", dict(path=path, beat=b, value=v, curve=c), True) for b, v, c in points]
        lane = self._lanes.get(path, [])
        keep = [p for p in lane if not lo - EPS <= p["beat"] <= hi + EPS]
        if len(keep) + len(new) > MAX_POINTS:
            raise ValueError(f"at most {MAX_POINTS} points on a lane")
        if path not in self._lanes and len(self._lanes) >= MAX_LANES:
            raise ValueError(f"at most {MAX_LANES} automation lanes")
        total = sum(len(v) for v in self._lanes.values()) - len(lane) + len(keep) + len(new)
        if total > MAX_POINTS_TOTAL:
            raise ValueError(f"at most {MAX_POINTS_TOTAL} automation points in all")
        self._begin(g)
        for n in new:
            n["id"] = self._new_id("point")
        merged = keep + new
        merged.sort(key=_pkey)
        if merged:
            self._lanes[path] = merged
        else:
            self._lanes.pop(path, None)
        self._bump()
        return [n["id"] for n in new]


# ====================================================================== playback
_UNSET = object()


def _ev(kind, beat, elapsed, eid, data=None, **extra):
    d = dict(kind=kind, beat=round(beat, 6), elapsed=elapsed, id=eid)
    if data:
        d.update(data)
    d.update(extra)
    return d


class Player:
    """Walks an arrangement. See the module text for the event rules."""

    def __init__(self, arrangement):
        self.arr = arrangement
        self.pos = 0.0
        self.playing = False
        self.rec = False
        self.snap = 1.0                       # grid for recording (beats)
        self.beats_per_bar, self.phrase_beats = 4.0, 16.0
        self.last_error = None                # the last ValueError of a recording call (text), for the engine's error list
        self._epoch = _UNSET
        self._arrive = False                  # fire what sits at the position on the next advance
        self._active = {}                     # layer uid -> block id that has been started and not ended
        self._loop = None                     # (start, end)
        self._jump = None                     # (target beat, destination beat, marker id)
        self._released = None                 # id of the hold section that was released
        self._sec_id = None
        self._suspended = {}                  # control path -> layer uid or None
        self._open = {}                       # layer uid -> id of a block being recorded
        self._vbuf = {}                       # control path -> dict(samples=[(beat, value)], snap=float)

    # ---------------------------------------------------------------- controls
    @property
    def loop(self):
        return self._loop

    @property
    def suspended(self):
        return set(self._suspended)

    def play(self):
        if not self.playing:
            self.playing = True
            self._arrive = True
            self._suspended.clear()

    def stop(self):
        """Pause where it is. Layers keep playing what they play (the hand takes over)."""
        if self.playing:
            self._close_all(self.pos)
            self.flush_values(self.pos, force=True)
        self.playing = False
        self._active.clear()
        self._jump = None

    def seek(self, beat):
        b = _num(beat, 0.0, BEAT_MAX, "beat")
        self.flush_values(self.pos, force=True)
        self.pos = round(b, 6)
        self._arrive = True
        self._jump = None
        self._released = None

    def jump(self, marker_id, unit="now"):
        """Go to a marker: at once (`unit` "now", or when stopped) or at the next beat / bar / 4 bars / phrase line."""
        m = self.arr._markers.get(marker_id)
        if m is None:
            raise ValueError("no such marker")
        if unit not in UNITS:
            raise ValueError(f"unknown unit {unit!r}")
        if unit == "now" or not self.playing:
            self.seek(m["beat"])
            return
        u = _unit_beats(unit, self.beats_per_bar, self.phrase_beats)
        target = (math.floor((self.pos + EPS) / u) + 1.0) * u
        self._jump = (round(target, 6), m["beat"], marker_id)

    def set_loop(self, start=None, end=None):
        """Loop [start, end). Both None clears it."""
        if start is None and end is None:
            self._loop = None
            return
        a, b = _num(start, 0.0, BEAT_MAX, "loop start"), _num(end, 0.0, BEAT_MAX, "loop end")
        if b - a < MIN_LOOP:
            raise ValueError(f"a loop must be at least {MIN_LOOP} beat long")
        self._loop = (round(a, 6), round(b, 6))

    def clear_loop(self):
        self._loop = None

    def release_hold(self):
        s = self.arr.section_at(self.pos)
        if s is not None and s["hold"]:
            self._released = s["id"]

    def touched(self, path, layer=None):
        """The hand moved this control: its lane stops driving it until `release` or the next block on `layer`."""
        if path in self.arr._lanes:
            self._suspended[path] = layer

    def release(self, path=None):
        if path is None:
            self._suspended.clear()
        else:
            self._suspended.pop(path, None)

    def set_rec(self, on):
        on = bool(on)
        if self.rec and not on:
            self._close_all(self.pos)
            self.flush_values(self.pos, force=True)
        self.rec = on

    # ---------------------------------------------------------------- queries
    def section(self):
        return self.arr.section_at(self.pos)

    def holding(self):
        s = self.section()
        return bool(self.playing and s is not None and s["hold"] and s["id"] != self._released)

    def values_at(self, beat=None):
        """Automation at `beat` (default: the playhead) for every lane that is not taken over by the hand."""
        vals = self.arr.values_at(self.pos if beat is None else beat)
        for p in self._suspended:
            vals.pop(p, None)
        return vals

    def _boundary(self, pos):
        """The nearest place ahead where the playhead is sent elsewhere: (beat, destination, kind) or None."""
        best = None
        if self._jump is not None and self._jump[0] > pos + EPS:
            best = (self._jump[0], self._jump[1], "jump", 0)
        if self._loop is not None and self._loop[1] > pos + EPS:
            c = (self._loop[1], self._loop[0], "loop", 1)
            if best is None or c[0] < best[0] - EPS:
                best = c
        self.arr._ensure()
        for s in self.arr._sections_sorted:                  # the nearest end of a hold section that is here or ahead
            if s["hold"] and s["id"] != self._released and s["end"] > pos + EPS:
                if best is None or s["end"] < best[0] - EPS:
                    best = (s["end"], s["start"], "hold", 2)
        return best[:3] if best else None

    def upcoming(self, n=4):
        """The next `n` events ahead of the playhead (following loop, hold and jump wraps), as small dicts."""
        keys, evs = self.arr.event_index()
        out, pos, inclusive = [], self.pos, False
        for _ in range(3):
            b = self._boundary(pos)
            i = bisect.bisect_left(keys, pos - EPS) if inclusive else bisect.bisect_right(keys, pos + EPS)
            while i < len(evs) and len(out) < n:
                beat, _, _, kind, eid, data = evs[i]
                i += 1
                if b is not None:
                    if beat > b[0] + EPS:
                        break
                    if beat >= b[0] - EPS and kind != "block_end":
                        continue
                out.append(self._brief(kind, beat, eid, data))
            if len(out) >= n or b is None:
                break
            out.append(dict(kind="jump" if b[2] == "jump" else "loop_wrap", beat=round(b[0], 6), to=round(b[1], 6), id=None))
            pos, inclusive = b[1], True
        return out[:n]

    @staticmethod
    def _brief(kind, beat, eid, data):
        d = dict(kind=kind, beat=round(beat, 6), id=eid)
        if "layer" in data:
            d["layer"] = data["layer"]
        if "name" in data:
            d["name"] = data["name"]
        if kind == "cue":
            d["deck"], d["column"] = data["deck"], data["column"]
        return d

    def state(self):
        s = self.section()
        bpb = self.beats_per_bar
        return dict(playing=self.playing, beat=round(self.pos, 3), bar=int(self.pos // bpb) + 1,
                    beat_in_bar=round(self.pos % bpb + 1.0, 3), section=s["name"] if s else None,
                    section_id=s["id"] if s else None, holding=self.holding(), rec=self.rec,
                    loop=dict(start=self._loop[0], end=self._loop[1]) if self._loop else None,
                    upcoming=self.upcoming(4), suspended=sorted(self._suspended),
                    jump=dict(marker=self._jump[2], at=self._jump[0]) if self._jump else None)

    # ---------------------------------------------------------------- advance
    def advance(self, delta, epoch=None):
        """Move the playhead by `delta` clock beats; returns the events crossed, in order. Each event is a dict with
        `kind` (block_start, block_end, cue, section_enter, loop_wrap, jump), `beat` (where it happened on the
        timeline), `elapsed` (clock beats into this advance when it happened) and `id`, plus fields of the item."""
        events = []
        if self._epoch is _UNSET:                        # the first call only learns the epoch
            self._epoch = epoch
        elif epoch != self._epoch:                       # a resync: hold the position for this advance
            self._epoch = epoch
            self._arrive_if_pending(events)
            return events
        d = _finite(delta)
        if d is None or d < 0.0 or d > MAX_ADVANCE:
            d = 0.0
        if not self.playing:
            return events
        if not self._arrive_if_pending(events):
            self._reconcile(events)
        remaining, consumed, wraps = d, 0.0, 0
        while remaining > 0.0:
            b = self._boundary(self.pos)
            target = self.pos + remaining
            if b is not None and target >= b[0] - EPS:
                self._collect(events, self.pos, b[0], True, consumed)
                move = max(0.0, b[0] - self.pos)
                consumed += move
                remaining = max(0.0, remaining - move)
                if remaining <= EPS:
                    remaining = 0.0
                self._wrap(events, b, consumed)
                wraps += 1
                if wraps >= MAX_WRAPS or len(events) >= MAX_EVENTS:
                    break
                if remaining <= 0.0:
                    break
            else:
                self._collect(events, self.pos, target, False, consumed)
                self.pos = round(target, 9)
                break
        if self._released is not None:
            s = self.arr.section_at(self.pos)
            if s is None or s["id"] != self._released:
                self._released = None
        if self.rec:
            self.flush_values(self.pos)
        return events

    def _arrive_if_pending(self, events):
        if not self._arrive:
            return False
        self._arrive = False
        if self.playing:
            self._arrival(events, self.pos, self.pos, 0.0, False)
        return True

    def _skip(self):
        return set(self._open.values())

    def _collect(self, events, a, b, wrap, base):
        keys, evs = self.arr.event_index()
        lo, hi = bisect.bisect_right(keys, a + EPS), bisect.bisect_right(keys, b + EPS)
        skip = self._skip()
        for i in range(lo, hi):
            beat, _, _, kind, eid, data = evs[i]
            if wrap and beat >= b - EPS and kind != "block_end":
                continue
            elapsed = base + max(0.0, beat - a)
            if kind == "block_start":
                if eid in skip:
                    continue
                self._active[data["layer"]] = eid
                self._release_layer(data["layer"])
                events.append(_ev(kind, beat, elapsed, eid, data, chase=False))
            elif kind == "block_end":
                if self._active.get(data["layer"]) == eid and eid not in skip:
                    del self._active[data["layer"]]
                    events.append(_ev(kind, beat, elapsed, eid, data))
            elif kind == "section_enter":
                if self._sec_id != eid:
                    self._released = None if self._released != eid else self._released
                self._sec_id = eid
                events.append(_ev(kind, beat, elapsed, eid, data))
            else:
                events.append(_ev(kind, beat, elapsed, eid, data))

    def _wrap(self, events, b, consumed):
        beat, dest, kind = b
        self.flush_values(self.pos, force=True)
        if kind == "jump":
            self._jump = None
            events.append(_ev("jump", beat, consumed, None, to=round(dest, 6)))
        else:
            events.append(_ev("loop_wrap", beat, consumed, None, to=round(dest, 6), reason=kind))
        self.pos = round(dest, 9)
        self._arrival(events, dest, beat, consumed, True)

    def _arrival(self, events, dest, from_beat, elapsed, wrapped):
        """The playhead is now at `dest` (a seek, a play, a wrap): end what no longer applies, start what spans it."""
        self.arr._ensure()
        skip = self._skip()
        want = {}
        for blk, end in self.arr._resolved:
            if blk["start"] - EPS <= dest < end - EPS and blk["id"] not in skip:
                want[blk["layer"]] = (blk, end)
        for layer, bid in list(self._active.items()):
            w = want.get(layer)
            if w is None or w[0]["id"] != bid:
                del self._active[layer]
                data = dict(layer=layer, followed=w is not None)
                events.append(_ev("block_end", from_beat if wrapped else dest, elapsed, bid, data))
        for layer, (blk, end) in want.items():
            if self._active.get(layer) != blk["id"]:
                self._active[layer] = blk["id"]
                self._release_layer(layer)
                events.append(_ev("block_start", dest, elapsed, blk["id"],
                                  dict(layer=layer, slot=blk["slot"], clip=blk["clip"], transition=blk["transition"]),
                                  chase=blk["start"] < dest - EPS))
        for c in self.arr._cues.values():
            if abs(c["beat"] - dest) <= EPS:
                events.append(_ev("cue", dest, elapsed, c["id"], dict(deck=c["deck"], column=c["column"], transition=c["transition"])))
        s = self.arr.section_at(dest)
        sid = s["id"] if s else None
        if s is not None and (sid != self._sec_id or (wrapped and abs(s["start"] - dest) <= EPS)):
            events.append(_ev("section_enter", dest, elapsed, sid, dict(name=s["name"], hold=s["hold"])))
        if sid != self._sec_id:
            self._released = None if self._released != sid else self._released
        self._sec_id = sid

    def _reconcile(self, events):
        """Blocks that were edited, moved or removed under the playhead: end the ones that no longer hold it."""
        self.arr._ensure()
        for layer, bid in list(self._active.items()):
            r = self.arr._res_by_id.get(bid)
            if r is None or not r[0]["start"] - EPS <= self.pos < r[1] - EPS:
                del self._active[layer]
                events.append(_ev("block_end", self.pos, 0.0, bid, dict(layer=layer, followed=False), reason="edited"))

    def _release_layer(self, layer):
        for p in [p for p, l in self._suspended.items() if l == layer]:
            del self._suspended[p]

    # ---------------------------------------------------------------- recording
    def _rec_ok(self):
        return self.rec and self.playing

    def _fail(self, ex):
        self.last_error = str(ex)[:200]
        return None

    def _grid(self, snap):
        s = _snap_value(self.snap if snap is None else snap)
        return s

    def _close(self, layer, beat, final):
        bid = self._open.pop(layer, None)
        if bid is None:
            return
        blk = self.arr._blocks.get(bid)
        if blk is None:
            return
        ln = round(beat - blk["start"], 6)
        if ln < MIN_LEN:
            if final:
                return                                         # keeps its provisional length
            self.arr.remove(bid, g="rec")
        else:
            self.arr.set(bid, g="rec", length=ln)

    def _close_all(self, beat):
        s = self._grid(None)
        for layer in list(self._open):
            try:
                self._close(layer, quantise(beat, s), True)
            except ValueError as ex:
                self._fail(ex)

    def record_launch(self, layer, slot, beat, snap=None):
        """A hand launch while recording: close the layer's open block here and open a new one. Returns its id."""
        if not self._rec_ok():
            return None
        try:
            s = self._grid(snap)
            q = quantise(_num(beat, 0.0, BEAT_MAX, "beat"), s)
            self._close(layer, q, False)
            bid = self.arr.add("block", g="rec", layer=layer, start=q, length=max(s or MIN_LEN, MIN_LEN), slot=slot)
            self._open[layer] = bid
            return bid
        except ValueError as ex:
            return self._fail(ex)

    def record_stop(self, layer, beat, snap=None):
        """A hand stop while recording: the layer's open block ends here."""
        if not self._rec_ok() or layer not in self._open:
            return None
        try:
            self._close(layer, quantise(_num(beat, 0.0, BEAT_MAX, "beat"), self._grid(snap)), False)
        except ValueError as ex:
            return self._fail(ex)
        return True

    def record_cue(self, deck, column, beat, snap=None):
        """A hand column launch while recording. A cue already on that beat is replaced. Returns the cue's id."""
        if not self._rec_ok():
            return None
        try:
            q = quantise(_num(beat, 0.0, BEAT_MAX, "beat"), self._grid(snap))
            for c in list(self.arr._cues.values()):
                if abs(c["beat"] - q) <= EPS:
                    self.arr.remove(c["id"], g="rec")
            return self.arr.add("cue", g="rec", beat=q, deck=deck, column=column)
        except ValueError as ex:
            return self._fail(ex)

    def record_value(self, path, value, beat, snap=None):
        """One sample of a hand-moved control while recording. Samples are collected, and written as a simplified
        curve once the move is over (no sample for VALUE_GAP beats, a stop, a seek or a wrap)."""
        if not self._rec_ok():
            return False
        try:
            _path(path)
            v = _num(value, -1e9, 1e9, "value")
            b = _num(beat, 0.0, BEAT_MAX, "beat")
            s = self._grid(snap)
        except ValueError as ex:
            self._fail(ex)
            return False
        buf = self._vbuf.get(path)
        if buf is not None and b < buf["samples"][-1][0] - EPS:
            self._finish(path)
            buf = None
        if buf is None:
            buf = self._vbuf[path] = dict(samples=[], snap=s)
        buf["samples"].append((b, v))
        if len(buf["samples"]) > 20000:
            self._finish(path)
        return True

    def flush_values(self, beat, force=False):
        """Write finished fader moves (all of them when `force`)."""
        for path in list(self._vbuf):
            if force or beat - self._vbuf[path]["samples"][-1][0] >= VALUE_GAP:
                self._finish(path)

    def _finish(self, path):
        buf = self._vbuf.pop(path, None)
        if buf is None or not buf["samples"]:
            return
        grid = min(buf["snap"], REC_GRID_MAX) if buf["snap"] else REC_GRID_MAX
        q = {}
        for b, v in buf["samples"]:
            g = quantise(b, grid)
            if g not in q or abs(b - g) <= q[g][0]:
                q[g] = (abs(b - g), v)                        # on one grid line the sample nearest to it speaks
        pts = sorted((g, v) for g, (_, v) in q.items())
        pts = simplify(pts, VALUE_TOL)
        curve = "linear" if len(pts) > 1 else "hold"
        try:
            self.arr.replace_points(path, pts[0][0], pts[-1][0], [(b, v, curve) for b, v in pts], g=None)
        except ValueError as ex:
            self._fail(ex)
