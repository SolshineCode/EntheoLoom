"""Transport: what is playing on each layer, where its playhead is, and what is cued to go next. Pure Python.

The model (stage.model) says what is on the grid; the transport plays it. Each frame `tick(dt, clock, signals)`
advances the playheads and returns a plan: plain dicts that tell the renderer what to draw.

  cue_column / cue_cell   arm clips for the next GO. Nothing changes on the output; the preview shows them.
  go(unit)                launch what is cued on the next beat / bar / 4 bars / phrase, or now.
  launch_cell             cue one cell and go in one step (a tap on the grid).
  stop_layer              clear a layer, with its transition.

Playheads follow the beat clock: a clip of 4 beats takes exactly 4 beats of the clock to loop (or 8 on half,
2 on double), so loops stay on the bar for hours. "free" clips run at their own frame rate. Speed, scrub and
every other control come from the slot's bank, so sound can drive them; onset actions (jump, restart,
reverse, random) act on the playhead directly.

A launch goes through the layer's transition: cut, fade, iris (the new clip opens from the centre outward
over the old one), aperture (a soft opening that also fades in) or blocks (stage.walltrans: a wall that closes over the old scene and
breaks open on the new one, one wall for all layers), among others.

Playing clips are tracked by the layer's uid and the slot's uid and looked up in the model every frame, so
moving layers, removing a column, undo, or replacing a playing slot never leaves the transport holding something
stale: a play follows its slot to wherever it now sits, and stops when the slot is gone. Cued and pending cells
follow the same rule. Several launches can be pending at once, each firing at its own boundary.

Clip and layer launch options (DESIGN.md "Clip and layer launch options"): play modes (loop, bounce, random,
once_clear, once_hold), launch units with clip and column overrides, transitions in beats or seconds, the
`transition` / `comp_transition` signals for drivers, in / out points and rate, trigger styles (normal, toggle, gate),
ignore_column and fader_start, and the deterministic autopilot (off unless `autopilot_on`).

Long clips and play-to-end protection (LONG_CLIPS_DESIGN.md): while `auto` is set (the engine sets it around the
commands of automatic drivers: the Full show, the clip autopilot, AI senders), a launch, stop or GO on a layer whose
playing clip is protected (slot.protected) or on a `stable` layer that plays anything waits for the end of that clip's
current pass (its out point or last frame), re-predicted every frame. A hand launch is never held, and replaces a
waiting automatic one. once_next plays once and then launches the next filled cell of its row.

What this module is not: it draws nothing and decodes nothing.
"""
import collections
import math
import random

from loopkit import beatmap as _bmap

from . import model as _md
from . import morph as _morph
from . import scene_physics as _scene
from . import tempomatch as _tm
from . import text as _text
from .play import desk as _figures
from . import walltrans as _wt
from .clock import BOUNDARY_EPS, LAUNCH_UNITS, UNITS as CLOCK_UNITS, unit_beats
from .drivers import _hash01

UNITS = {u: unit_beats(u) for u in CLOCK_UNITS}     # grid unit -> beats in 4/4 (the real length follows the clock's bar)
SYNC_LEN = dict(tempo=1.0, half=2.0, double=0.5)
EPS = 1e-6
MAX_STEP_BEATS = 64.0            # a larger beat jump between frames is treated as a discontinuity
BEAT_MAX = 1.0e12                # a clock beat beyond this is garbage (same limit as stage.drivers) and is ignored
JITTER_BEATS = 1.0               # a backward step this small within one epoch is clock jitter, not a jump
BAR_BEATS, PHRASE_BEATS = 4.0, 16.0
# A motion's phase is in cycles: speed 1 is one cycle per 4 beats. It is kept modulo this whole number of cycles
# (a power of two, so the wrap is exact in floating point and precision holds for hours). The phase is a plain
# position inside the period, not a count: a renderer places instance i of n at fract(phase + i / n) and seeds each
# lap from floor(phase + i / n) taken modulo MOTION_PERIOD, so the picture is identical across the wrap.
MOTION_PERIOD = 1024.0


def _num(v, default):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return default
    return float(v)


def _index(v, n, what):
    if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < n:
        raise ValueError(f"no such {what}")
    return v


ONCE = ("once_clear", "once_hold", "once_next")
END = "end"                      # the unit of a launch an automatic driver made wait for a protected clip's end
TRIGGER_OPS = ("down", "up")


def play_mode(slot):
    """The slot's play mode; the older direction "bounce" reads as the bounce play mode when the mode is loop."""
    mode = getattr(slot, "play", "loop")
    return "bounce" if mode == "loop" and slot.direction == "bounce" else mode


def effective_rate(slot):
    """The clip's rate multiplier as played: any value 0.1..8 for a free clip; for a synced clip the nearest power of
    two from 1/8 to 8, so the loop still divides the bar and stays on the beat."""
    r = float(getattr(slot, "rate", 1.0) or 1.0)
    if slot.sync == "free":
        return r
    return 2.0 ** min(3, max(-3, round(math.log2(r))))


def _window(slot):
    """(in, width) of the clip's loop window, as shares of the clip."""
    a, b = getattr(slot, "loop_in", 0.0), getattr(slot, "loop_out", 1.0)
    return (a, b - a) if b > a else (0.0, 1.0)


def _in_window(x, slot):
    a, w = _window(slot)
    return min(a + x * w, 1.0 - 1e-9)


def _map_position(pos, length, direction, scrub, mode="loop", offset=0.0):
    """Playhead (beats or seconds played, signed) -> 0..1 inside the clip, for the drawn frame.

    loop: wraps. bounce: a triangle, one loop length per leg. random: wraps, plus `offset` (the jump the last loop
    boundary chose, a whole number of clip beats as a share of the loop). once_*: runs one loop and stops on the last
    frame it reached (the last frame forward, the first frame backward)."""
    x = pos / length if length > 0.0 else 0.0
    if not math.isfinite(x):
        x = 0.0
    if mode == "bounce" or (direction == "bounce" and mode == "loop"):     # a play mode wins over the old bounce direction
        y = (x / 2.0 - math.floor(x / 2.0)) * 2.0
        x = min(y if y <= 1.0 else 2.0 - y, 1.0 - 1e-9)       # at the exact turnaround stay on the last frame
    elif mode in ONCE:
        x = min(x, 1.0 - 1e-9) if x >= 0.0 else 1.0 + max(x, -1.0)
    elif mode == "random":
        x = x + offset
    x = x + scrub
    return min(max(x - math.floor(x), 0.0), 1.0 - 1e-9)


def _scene_members(slot):
    """The model ids of a 3D scene (the cell's own model first), or None: no scene, or not a model."""
    sc = getattr(slot, "scene", None)
    cid = getattr(slot, "clip_id", "")
    if not sc or not isinstance(cid, str) or not cid.startswith(_md._fx.MODEL_PREFIX):
        return None
    return [cid] + list(sc)[:_scene.MAX_MEMBERS - 1]


def _is_model(slot):
    cid = getattr(slot, "clip_id", None)
    return isinstance(cid, str) and cid.startswith(_md._fx.MODEL_PREFIX)


def _morph_form(slot, gen):
    """The model a clip shows as a morph transition leaves it: its own, or (a clip with a morph chain) the form its
    `morph` control is nearest to."""
    ms = _morph.members(slot)
    if not ms:
        return slot.clip_id
    i, j, u = _morph.chain(float(gen.get("morph", 0.0) or 0.0) * len(ms), len(ms))
    return ms[j if u >= 0.5 else i]


def _scene_preview(slot, beat=None):
    """A cued scene in the preview: its starting layout, not stepped (as the preview's drivers are peeked)."""
    members = _scene_members(slot)
    if not members:
        return {}
    g = slot.gen_peek() if hasattr(slot, "gen_peek") else {}
    fade = _scene.fades(beat, len(members), g.get("scene_phase", 0.0))
    return dict(scene=dict(models=members, at=[list(p) + [f] for p, f in zip(_scene.layout(len(members), slot.uid, g.get("size")),
                                                                              fade)]))


class _Cell:
    """A grid cell by the identity of its slot (uid), with the place it was last seen. uid None = by place only."""

    def __init__(self, deck, column, uid):
        self.deck, self.column, self.uid = deck, column, uid
        self.slot = None                 # a transient slot (launch_clip) that is not in the grid; deck and column are None then
        self.stop = False                # cued from a column whose cell here is empty: GO stops the layer


class _Play(_Cell):
    """One clip playing on one layer."""
    launches = 0

    def __init__(self, deck, column, backward, uid=None):
        super().__init__(deck, column, uid)
        _Play.launches += 1
        self.launch = _Play.launches     # a number of its own: what keeps a state (a live flow) starts afresh with each launch
        self.pos = 0.0                   # beats played (synced clips) or seconds played (free clips); signed
        self.sign = -1.0 if backward else 1.0
        self.position = 0.0              # 0..1 inside the clip, as last drawn
        self.fresh = None                # beats since the launch line, consumed by the first advance
        self.prev = {}                   # action edge detection: last value per trigger
        self.mphase = 0.0                # motion phase in cycles, 0..MOTION_PERIOD (beat clock, not clip length)
        self.motion = dict(kind="none", values={}, phase=0.0)    # as last drawn
        self.rand_n, self.rand_off = 0, 0.0   # play mode random: the loop number last seen and the jump it chose
        self.done = False                # a once_* clip has played its loop
        self.tm_warp_cache = None        # (key, Warp or None): the warp made for the last beat map seen
        self.tm_warp = None              # tempo match +beatwarp: (key, Warp) of the clip's beat map, or None
        self.tm_j = None                 # tempo match: the clip beat is 2**tm_j music beats (stage.tempomatch), None until chosen
        self.start = None                # the beat it was launched on (autopilot bars)
        self.speed = 1.0                 # the speed control as last evaluated (autopilot loops)
        self.ap_done = False             # the autopilot has scheduled the next clip for this play
        self.scene = None                # a 3D scene's simulation (stage.scene_physics), made on the first draw
        self.text_beat = 0.0
        self.text = None                 # a text cell's animation clock (stage.text.Anim), made on the first draw
        self.figures = None              # a scene's player (stage.play.engine.Player), made on the first draw


class _LayerState:
    def __init__(self):
        self.cur = None                  # the playing clip
        self.out = None                  # the clip a transition is leaving
        self.tr = None                   # the running transition: its spec plus "t" (beats so far)


class Transport:
    def __init__(self, comp, seed=0):
        self.comp = comp
        self.seed = seed if isinstance(seed, int) and not isinstance(seed, bool) else 0
        self.rng = random.Random(seed)
        self.beat, self.bpm, self.epoch = 0.0, 120.0, None
        self.tempo_match = "off"          # stage.tempomatch mode: off | auto | half-double (the engine sets it)
        self.tempo_known = False         # the music's tempo is known (tap, ctl, MIDI, Link, a soundtrack): tempo match may act
        self.vision_of = None            # callable(clip id) -> the sidecar's `vision` block or None, used by the +vision modes
        self.footage_at = None           # callable(clip id, beat) -> 0..1 or None: a planned video's shots (stage.footagesync, offline only)
        self.beatmap_of = None           # callable(clip id) -> the sidecar's `beatmap` block or None, used by the +beatwarp modes
        self.motion_of = None            # callable(clip id) -> the sidecar's `motion` block or None (the engine sets it)
        self.wrap_for = None             # callable(model id) -> {face number: what it shows} (stage.faces), for `mapping` 4
        self.pose_for = None             # callable(model id) -> {p, size, rev} | None: the calibrated pose of a real
        #                                  object (stage.mapping.objects); the engine sets it, a draw carries the answer
        self.lyric_line = ""             # the last heard line (stage.lyrics), for text cells that ask for it; the engine sets it
        self.figures_wishes = []         # what acts of playing scenes ask of the show ("next"); the engine takes them
        self.figures_room, self.figures_events = None, ()    # scenes of figures (stage.play): fn() -> (things, space, mapped), set by the engine; what happened this frame
        self._figures_cued, self._dt, self._ticks = {}, 0.0, 0
        self._warm_texts = (None, [])
        self._layers = {}                # layer uid -> _LayerState
        self.wall = None                 # the running `blocks` transition (stage.walltrans.Run), one for all layers
        self.wall_shows = False          # the living wall is on the output already (the engine says so)
        self.look_now = None             # (Room look, seconds): another look goes on now, seen by the engine
        self._wall_look = None           # one that waits behind the wall: dict(look, armed)
        self.wall_done = False           # the last run ended with a wall that was there before: the engine takes it away
        self._cued = {}                  # layer uid -> _Cell
        self._cued_look = None           # a ready wall look that goes with the next GO: its name (stage.mapping.wall_looks)
        self._cue_beat = 0.0
        self._pending = []               # launches: dict(target, unit, cells {layer uid: _Cell | None}, transition, column)
        self._live_column = None
        self._commits = []               # adjust_commit calls waiting for a boundary: dict(target, unit)
        self._tseq = 0                   # transient slots (launch_clip) get the uids -1, -2, ... (grid uids are positive)
        comp.live_probe = self._live_uids            # the model asks which slots are on the output (adjust target NEXT)
        self.bar_len, self.phrase_len = BAR_BEATS, PHRASE_BEATS     # from the clock, every tick
        self.launch_unit = "bar"         # what a launch with no unit of its own (and no clip or column override) waits for
        self._col_uids = None            # layer uids of the most recent column launch (the comp_transition signal)
        self._fader = {}                 # layer uid -> opacity base value last frame (fader start)
        self._auto = {}                  # layer uid -> the _Cell the autopilot scheduled for it (still waiting, maybe)
        self._look_go = None
        self._go_seq, self._col_go = 0, None   # GO ids: the parts of one staggered column launch add up (H9)
        self._autopilot_on = False       # the global switch of the clip autopilot: it never runs unless this is on
        self.auto_log = collections.deque(maxlen=64)   # what the autopilot scheduled: {layer, deck, from, to, rule, unit, at_beat}
        self.auto = False                # the command being applied comes from an automatic driver (see the module doc)
        self.held_log = collections.deque(maxlen=64)   # automatic changes made to wait for a clip's end: {layer, beats_left}

    # ---------------------------------------------------------------- lookups
    def _uid(self, layer):
        return self.comp.layers[_index(layer, len(self.comp.layers), "layer")].uid

    def _index_of(self):
        return {l.uid: i for i, l in enumerate(self.comp.layers)}

    def _slot(self, cell, index):
        """The slot a play or cell points at, on layer `index`, wherever it now sits (None when it is gone)."""
        if cell is None:
            return None
        if cell.slot is not None:                                        # a transient slot: it follows its layer by uid only
            return cell.slot
        decks = self.comp.decks
        if cell.uid is None:                                             # by place only
            return decks[cell.deck].slots.get((index, cell.column)) if 0 <= cell.deck < len(decks) else None
        if 0 <= cell.deck < len(decks):
            s = decks[cell.deck].slots.get((index, cell.column))
            if s is not None and s.uid == cell.uid:
                return s
        hit = self.comp.find_slot(cell.uid)
        if hit is None or hit[1] != index:
            return None
        cell.deck, cell.column = hit[0], hit[2]                          # it moved: follow it
        return hit[3]

    def _check_cell(self, deck, column):
        d = self.comp.decks[_index(deck, len(self.comp.decks), "deck")]
        _index(column, d.columns, "column")
        return d

    # ---------------------------------------------------------------- cueing
    def cue_column(self, deck, column):
        d = self._check_cell(deck, column)
        self._cued_look = None
        # A column is a whole scene: a layer whose cell in it is empty is cued to stop, so nothing from the scene before
        # stays on screen unasked (Arena does the same). A layer set to ignore columns keeps what it plays.
        self._cued = {l.uid: _Cell(deck, column, d.slots[(i, column)].uid if (i, column) in d.slots else None)
                      for i, l in enumerate(self.comp.layers)
                      if not l.fx_layer and not getattr(l, "ignore_column", False)}
        for i, l in enumerate(self.comp.layers):
            if l.uid in self._cued and (i, column) not in d.slots:
                self._cued[l.uid].stop = True
        self._cue_beat = self.beat

    def cue_cell(self, deck, layer, column):
        d = self._check_cell(deck, column)
        uid = self._uid(layer)
        if self.comp.layers[layer].fx_layer:                             # an effect layer never plays clips: its row is inert
            return
        slot = d.slots.get((layer, column))
        if not self._cued:
            self._cue_beat = self.beat
        self._cued[uid] = _Cell(deck, column, slot.uid if slot is not None else None)
        self._cued[uid].stop = slot is None                              # an empty cell: GO clears the layer, as a launch of it does

    def cue_only(self, deck, layer, column):
        """Cue this one cell as the whole next scene: every other layer is cued to stop on GO, so only this clip is left.
        Effect layers and layers set to ignore columns are left alone, as with a column cue."""
        d = self._check_cell(deck, column)
        layer = _index(layer, len(self.comp.layers), "layer")
        if self.comp.layers[layer].fx_layer:
            return
        slot = d.slots.get((layer, column))
        self._cued, self._cued_look = {}, None
        for i, l in enumerate(self.comp.layers):
            if l.fx_layer or (i != layer and getattr(l, "ignore_column", False)):
                continue
            cell = _Cell(deck, column, slot.uid if (i == layer and slot is not None) else None)
            cell.stop = i != layer or slot is None                        # an empty cell here: the next scene is empty
            self._cued[l.uid] = cell
        self._cue_beat = self.beat

    def cue_look(self, name):
        """A ready wall look goes with the next GO, alone or with what is cued besides. None takes it out again; so does cueing a whole scene afterwards. Nothing on the output changes."""
        from .mapping.wall_looks import check
        if name is not None:
            check(name)
            if not self._cued:
                self._cue_beat = self.beat
        self._cued_look = name

    def uncue(self, layer):
        """Take one layer out of the cue (a cued clip or a cued stop): GO leaves that layer as it is."""
        self._cued.pop(self._uid(layer), None)

    def cancel(self):
        """Drop the cue, the scheduled launches and commits, and every pending (NEXT) copy."""
        self._drop_auto()                                                 # the autopilot plans again for what plays
        self._cued, self._pending, self._commits, self._cued_look = {}, [], [], None
        self.comp.adjust_discard()

    def adjust_discard(self):
        """Drop every pending (NEXT) copy; the cue stays."""
        self.comp.adjust_discard()

    def adjust_commit(self, unit="now"):
        """Make the pending copies live without a launch: now, or on the next boundary of `unit`."""
        target = self._target(unit)                                       # raises on a bad unit
        if unit == "now":
            self.comp.adjust_commit()
        else:
            self._commits.append(dict(target=target, unit=unit))

    def _live_uids(self):
        """Slot uids drawing now (playing, or fading out)."""
        out = set()
        for st in self._layers.values():
            for play in (st.cur, st.out):
                if play is not None and play.uid is not None:
                    out.add(play.uid)
        return out

    def _unit_len(self, unit):
        return unit_beats(unit, self.bar_len, self.phrase_len)

    def resolve_unit(self, deck, layer, column, unit=None):
        """The unit a launch of that cell waits for: an explicit `unit`, else the clip's own `launch_unit`, else its
        column's, else the global `launch_unit` (Arena: clip, then column, then composition)."""
        if unit is not None:
            return unit
        try:
            d = self.comp.decks[deck]
            slot = d.slots.get((layer, column))
            if slot is not None and getattr(slot, "launch_unit", None):
                return slot.launch_unit
            col = d.column_opts(column).get("launch_unit") if hasattr(d, "column_opts") else None
            if col:
                return col
        except (IndexError, TypeError, AttributeError):
            pass
        return self.launch_unit

    def _target(self, unit):
        if unit == "now":
            return self.beat
        if unit not in UNITS:
            raise ValueError(f"unknown launch unit {unit!r}")
        u = self._unit_len(unit)
        # the clock's rule (stage.clock.BOUNDARY_EPS): a line counts as passed only within 1e-9 beats, so a launch armed a
        # hair before a bar fires on that bar and the countdown and the launch agree (review L3)
        return (math.floor((self.beat + BOUNDARY_EPS) / u) + 1.0) * u

    def _when(self, unit, at):
        """The beat a launch fires on: the next boundary of `unit`, or exactly `at` (a beat number) when it is given."""
        target = self._target(unit)                                       # also validates the unit
        if at is None:
            return target
        if isinstance(at, bool) or not isinstance(at, (int, float)) or not math.isfinite(at) or abs(at) > BEAT_MAX:
            raise ValueError("at must be a finite beat number")
        return float(at)

    def _schedule(self, cells, unit, transition, column=None, at=None, keep_others=False, go=None):
        """Add a launch. It joins a pending launch with the same target beat, unit, transition and column launch (`go`,
        an id shared by the cells of one GO); anything else is its own launch, so one launch's transition never leaks
        onto another's layer. A layer is in at most one pending launch: the later one replaces its entry in the earlier
        ones, unless `keep_others` (a gate release stopping now must not cancel a different cell's waiting launch). With
        `at` the launch fires on that beat (when it is not after the current beat, on the next tick, with the playhead
        offset by the time since `at`, as a late boundary launch is); `unit` is then only validated."""
        target = self._when(unit, at)
        if at is not None:
            unit = "now"                                                  # a clock jump fires it at once instead of moving it
        tr = _md.clean_transition(transition) if transition is not None else None
        if self.auto:                                                     # protected clips play to their end first
            cells = dict(cells)
            for uid in list(cells):
                if self._hold_for(uid) is not None:
                    self._hold_until_end(uid, cells.pop(uid), target, tr)
            if not cells:
                return
        entry = next((p for p in self._pending if abs(p["target"] - target) < 1e-9 and p["unit"] == unit
                      and p["transition"] == tr and p.get("go") == go), None)
        if entry is None:
            entry = dict(target=target, unit=unit, cells={}, transition=tr, column=None, go=go)
            self._pending.append(entry)
        if column is not None:
            entry["column"] = column
        if not keep_others:
            for p in self._pending:
                if p is not entry:
                    for uid in cells:
                        p["cells"].pop(uid, None)
        entry["cells"].update(cells)
        self._pending = [p for p in self._pending if p["cells"] or p.get("look")]

    # ---------------------------------------------------------------- play to the end
    def _hold_for(self, uid):
        """The play an automatic change of layer `uid` must wait for (its clip is protected, or the layer is stable and
        plays something), or None. A once clip that has played its loop is free."""
        st = self._layers.get(uid)
        play = st.cur if st is not None else None
        if play is None or play.done:
            return None
        index = self._index_of().get(uid)
        if index is None:
            return None
        slot = self._slot(play, index)
        if slot is None:
            return None
        if getattr(slot, "protected", False) or getattr(self.comp.layers[index], "stable", False):
            return play
        return None

    def _remaining(self, play, slot):
        """Clock beats until `play` ends its current pass (inf when it does not move)."""
        length, speed = self._loop_len(slot), abs(play.speed)
        if length <= 0.0 or speed <= 1e-9:
            return math.inf
        mode = play_mode(slot)
        x = abs(play.pos)
        if mode in ONCE:
            if play.done:
                return 0.0
            left = max(length - x, 0.0)
        else:
            left = length - (x - math.floor(x / length) * length)
        left /= speed
        if slot.sync == "free":
            left *= self.bpm / 60.0                                       # seconds -> beats at the current tempo
        return left

    def _hold_until_end(self, uid, cell, target, tr):
        """Park an automatic change of layer `uid` until its playing clip ends (and not before `target`)."""
        play = self._hold_for(uid)
        for p in self._pending:                                           # one waiting change per layer, the latest
            p["cells"].pop(uid, None)
        self._pending = [p for p in self._pending if p["cells"] or p.get("look")]
        index = self._index_of()[uid]
        left = self._remaining(play, self._slot(play, index))
        end = max(target, self.beat + left) if math.isfinite(left) else BEAT_MAX
        self._pending.append(dict(target=end, unit=END, cells={uid: cell}, transition=tr, column=None, go=None,
                                  not_before=target, wait=play))
        self.held_log.append({"layer": index, "beats_left": round(end - self.beat, 3) if end < BEAT_MAX else None})

    def _retarget_held(self, base):
        """Every frame, before launches fire: a waiting automatic change fires on the frame its clip's pass ends,
        predicted from the playhead as last drawn (at clock beat `base`), so a tempo or speed change never makes it
        early."""
        index_of = None
        for p in self._pending:
            if p["unit"] != END:
                continue
            uid = next(iter(p["cells"]), None)
            st = self._layers.get(uid)
            play = st.cur if st is not None else None
            if play is not p["wait"] or play is None or play.done:
                p["target"] = max(p["not_before"], base)                  # the clip it waited for is over
                continue
            index_of = index_of if index_of is not None else self._index_of()
            slot = self._slot(play, index_of[uid]) if uid in index_of else None
            left = self._remaining(play, slot) if slot is not None else 0.0
            p["target"] = max(p["not_before"], base + left) if math.isfinite(left) else BEAT_MAX

    def protected_layers(self):
        """Layer indexes an automatic driver must leave alone now: a protected clip that has not ended, or a stable
        layer that plays anything."""
        out = []
        for uid, i in self._index_of().items():
            if self._hold_for(uid) is not None:
                out.append(i)
        return sorted(out)

    def go(self, unit=None, transition=None):
        """Launch what is cued on the next boundary of `unit` ("now" = this frame). With no unit each cued cell waits
        for its own resolved unit (clip, then column, then the global launch unit), so the cells of one column can
        land on different lines when a clip says so."""
        self._target(unit if unit is not None else self.launch_unit)        # raises on a bad unit before anything changes
        tr = _md.clean_transition(transition) if transition is not None else None
        if not self._cued and self._cued_look is None:
            return
        look, self._cued_look = self._cued_look, None
        cols = {(c.deck, c.column) for c in self._cued.values()}
        column = next(iter(cols)) if len(cols) == 1 else None
        index_of = self._index_of()
        groups = {}
        for uid, cell in self._cued.items():
            u = unit
            if u is None:
                if uid in index_of and not cell.stop:
                    self._slot(cell, index_of[uid])                         # follow the clip if its column moved (M5)
                    u = self.resolve_unit(cell.deck, index_of[uid], cell.column)
                else:                                                       # a cued stop: its column's unit, so one scene
                    try:                                                    # change lands on one line
                        u = self.comp.decks[cell.deck].column_opts(cell.column).get("launch_unit") or self.launch_unit
                    except (IndexError, TypeError, AttributeError):
                        u = self.launch_unit
            if cell.stop:
                cell = None                                                 # the column had no clip here: the layer stops
            groups.setdefault(u, {})[uid] = cell
        self._go_seq += 1
        for u, cells in groups.items():
            self._schedule(cells, u, tr, column=column, go=self._go_seq if column is not None else None)
        self._cued = {}
        if look is not None:                                                # after the scene's own: a look that was cued by itself counts more
            self.launch_look(dict(ready=look), unit, tr if tr is not None else dict(_wt.LOOK))

    def launch_look(self, look, unit=None, transition=None):
        """Another Room look on the next boundary of `unit`, through a transition of its own (the wall of blocks unless another is named). No clip changes."""
        unit = unit if unit is not None else self.launch_unit
        target = self._target(unit)
        tr = _md.clean_transition(transition if transition is not None else dict(kind="blocks", beats=8))
        self._pending = [p for p in self._pending if not p.get("look")]                         # one waiting look, the latest
        self._pending.append(dict(target=target, unit=unit, cells={}, transition=tr, column=None, go=None, look=dict(look)))

    def _apply_look(self, look, tr, late):
        """A look goes on with the launch that has just happened: behind the wall when there is one, else within its transition's time."""
        tr = dict(tr or dict(kind="cut", beats=0.0, unit="beats", seconds=0.0))
        sec = tr.get("unit") == "seconds"
        long = float(tr["seconds"] if sec else tr["beats"])
        if tr["kind"] == "blocks" and long > 0.0 and self.wall is None:
            self.wall = self._new_wall(tr, sec, long, late)
        if self.wall is None:
            self.look_now = (look, 0.0 if tr["kind"] == "cut" else long if sec else long * 60.0 / self.bpm)
            return
        self._wall_look = dict(look=look, armed=self.wall.mix <= 0.0)
        self.wall.dir = 1 if self._wall_look["armed"] else -1

    def _new_wall(self, tr, sec, long, late):
        return _wt.Run(long, sec, tr.get("back", False), self.wall_shows, late * 60.0 / self.bpm if sec else late, tr["soft"], tr["x"], tr["y"])

    def _pending_cell(self, uid):
        """(pending launch, its cell) holding layer `uid`, or (None, None)."""
        for p in self._pending:
            if uid in p["cells"]:
                return p, p["cells"][uid]
        return None, None

    def _drop_pending(self, uid):
        for p in self._pending:
            p["cells"].pop(uid, None)
        self._pending = [p for p in self._pending if p["cells"] or p.get("look")]

    def launch_cell(self, deck, layer, column, unit=None, transition=None, at=None, op=None):
        """Launch one cell (an empty cell clears the layer). `op` is "down" (default) or "up" (a pad or key let go):
        the clip's trigger style decides. normal: a launch replaces what plays, "up" does nothing. toggle: launching the
        clip that plays stops it on the unit (and pressing again while that launch or stop waits takes it back). gate:
        "down" launches, "up" stops it at once (or takes back a launch that has not fired yet)."""
        if op is not None and op not in TRIGGER_OPS:
            raise ValueError(f"op must be one of {', '.join(TRIGGER_OPS)}")
        d = self._check_cell(deck, column)
        i = _index(layer, len(self.comp.layers), "layer")
        unit = self.resolve_unit(deck, i, column, unit)
        if self.comp.layers[i].fx_layer:                                  # an effect layer never plays clips: skipped, no error
            self._when(unit, at)
            return
        slot = d.slots.get((i, column))
        style = getattr(slot, "trigger", "normal") if slot is not None else "normal"
        uid = self.comp.layers[i].uid
        st = self._layers.get(uid)
        on_now = slot is not None and st is not None and st.cur is not None and st.cur.uid == slot.uid
        pend, pcell = self._pending_cell(uid)
        waiting = slot is not None and pend is not None and pcell is not None and pcell.uid == slot.uid
        if op == "up":
            if style == "gate":
                self._when(unit, at)
                if waiting:
                    self._drop_pending(uid)
                if on_now:
                    self._schedule({uid: None}, "now", None, keep_others=True)   # another cell's waiting launch stays (H10)
            return
        if style == "toggle":
            if waiting or (on_now and pend is not None and pcell is None):
                self._when(unit, at)
                self._drop_pending(uid)                                   # a second press takes the waiting change back
                return
            if on_now:
                self._schedule({uid: None}, unit, transition, at=at)
                return
        cell = _Cell(deck, column, slot.uid) if slot is not None else None   # an empty cell clears the layer
        self._schedule({self.comp.layers[i].uid: cell}, unit, transition, at=at)
        self._cued.pop(self.comp.layers[i].uid, None)                     # a launch supersedes this layer's cue

    def launch_clip(self, layer, clip, unit=None, transition=None, at=None):
        """Play a clip that is not in a grid slot (`clip` as model.clean_clip takes it) through a transient slot owned
        by the transport: default controls, no effects. It is tracked like any play (it follows its layer by uid) and
        ends on the next launch or stop of that layer. On an effect layer it is skipped."""
        i = _index(layer, len(self.comp.layers), "layer")
        slot = _md.ClipSlot(clip)                                         # ValueError for a bad clip
        unit = unit if unit is not None else self.launch_unit
        self._when(unit, at)
        if self.comp.layers[i].fx_layer:
            return
        self._tseq += 1
        slot.uid = -self._tseq
        cell = _Cell(None, None, slot.uid)
        cell.slot = slot
        self._schedule({self.comp.layers[i].uid: cell}, unit, transition, at=at)

    def stop_layer(self, layer, unit=None, transition=None, at=None):
        self._schedule({self._uid(layer): None}, unit if unit is not None else self.launch_unit, transition, at=at)

    # ---------------------------------------------------------------- per frame
    def tick(self, dt, clock, signals):
        """Advance one frame. clock: dict(beat, bpm, epoch). Returns the plan for the renderer. Never raises
        for bad clock or signal values."""
        dt = _num(dt, 0.0)
        self._dt, self._ticks = dt, self._ticks + 1
        dt = min(max(dt, 0.0), 1.0)
        clock = clock if isinstance(clock, dict) else {}
        beat = _num(clock.get("beat"), self.beat)
        if abs(beat) > BEAT_MAX:                                            # garbage (or hostile): keep the last good beat
            beat = self.beat
        bar = _num(clock.get("beats_per_bar"), BAR_BEATS)
        phrase = _num(clock.get("phrase_beats"), PHRASE_BEATS)
        self.bar_len = bar if 1.0 <= bar <= 64.0 else BAR_BEATS
        self.phrase_len = phrase if 1.0 <= phrase <= 4096.0 else PHRASE_BEATS
        bpm = _num(clock.get("bpm"), self.bpm)
        self.bpm = bpm if bpm > 1.0 else 120.0
        epoch = clock.get("epoch", self.epoch)
        jumped = epoch != self.epoch and self.epoch is not None
        dbeat = beat - self.beat
        if jumped:
            dbeat = 0.0
        elif -JITTER_BEATS < dbeat < 0.0:                                   # same epoch, a hair backwards: jitter
            dbeat = 0.0
        elif not 0.0 <= dbeat <= MAX_STEP_BEATS:
            dbeat, jumped = 0.0, True
        old_beat = self.beat
        self.beat, self.epoch = beat, epoch
        if jumped:                                                          # the beat numbers changed under the launches
            shift = beat - old_beat
            self._cue_beat += shift                                         # the preview keeps its place (M4)
            for st in self._layers.values():                                # bars counted since a launch keep counting (H8)
                for play in (st.cur, st.out):
                    if play is not None and play.start is not None:
                        play.start += shift
            self._drop_auto()                                               # autopilot launches are planned again on the new grid
            for p in self._pending + self._commits:
                if p["unit"] == END:
                    p["not_before"] = beat                                  # now it only waits for its clip's end
                else:
                    p["target"] = self._target(p["unit"])

        self._settle_auto()
        self._retarget_held(beat if jumped else old_beat)
        index_of = self._index_of()
        for uid in [u for u in self._layers if u not in index_of]:          # the layer was removed
            del self._layers[uid]
        for d in (self._fader, self._auto):                                 # and what was remembered for it (L3)
            for uid in [u for u in d if u not in index_of]:
                del d[uid]
        due = [p for p in self._pending if beat >= p["target"] - EPS]
        due_commits = [p for p in self._commits if beat >= p["target"] - EPS]
        if due_commits:
            self._commits = [p for p in self._commits if p not in due_commits]
        if due or due_commits:
            self.comp.adjust_commit()                                       # the next look goes live in this same instant
        if due:
            self._pending = [p for p in self._pending if p not in due]
            for p in sorted(due, key=lambda q: q["target"]):
                self._launch(p, index_of)
        for layer in self.comp.layers:                                      # a layer that became an effect layer stops its clips
            st = self._layers.get(layer.uid)
            if layer.fx_layer and st is not None and st.cur is not None:
                self._apply_play(st, layer, None, None, 0.0)

        sig = dict(signals) if isinstance(signals, dict) else {}
        sig["beat"], sig["bpm"] = beat, self.bpm
        if "beats_per_bar" in clock or "phrase_beats" in clock:
            sig["beats_per_bar"], sig["phrase_beats"] = self.bar_len, self.phrase_len
        for k in ("beat_phase", "bar_phase", "phrase_phase"):
            v = _num(clock.get(k), None)
            if v is not None:
                sig[k] = v
        self._wall_step(dt, dbeat)
        prog = {}
        for layer in self.comp.layers:                                      # transitions first: drivers can read their progress
            st = self._layers.setdefault(layer.uid, _LayerState())
            self._tr_step(st, dt, dbeat)
            prog[layer.uid] = self._tr_progress(st)
        sig["transition"] = 0.0                                             # comp controls have no layer of their own
        sig["comp_transition"] = self._comp_progress(prog)
        bank = self.comp.bank
        macros = [n for n in bank.params if n.startswith("macro")]
        comp_vals = bank.values(dt, sig, names=macros)                      # the dials first, so master and crossfade
        sig.update(comp_vals)                                               # can be driven by them
        comp_vals.update(bank.values(dt, sig, names=[n for n in bank.params if n not in comp_vals]))
        any_solo = any(l.solo for l in self.comp.layers)
        xf = comp_vals["crossfade"]
        side_gain = dict(a=min(1.0, 2.0 * (1.0 - xf)), b=min(1.0, 2.0 * xf), both=1.0)

        layers = []
        for i, layer in enumerate(self.comp.layers):
            st = self._layers.setdefault(layer.uid, _LayerState())
            fader = layer.bank.base("opacity")
            was = self._fader.get(layer.uid)
            self._fader[layer.uid] = fader
            if getattr(layer, "fader_start", False) and was is not None and was <= 0.0 < fader and st.cur is not None:
                self._restart(st.cur, self._slot(st.cur, i))                # fader start: up from 0 restarts the clip
                st.cur.start = beat
            p = prog.get(layer.uid)
            lsig = dict(sig, transition=p if p is not None else 0.0)        # this layer's own transition progress
            draws = self._layer_draws(st, layer, i, dt, dbeat, jumped, lsig)
            if self.autopilot_on:
                was, self.auto = self.auto, True                            # the clip autopilot is an automatic driver
                try:
                    self._autopilot(st, layer, i)
                finally:
                    self.auto = was
            lv = layer.bank.values(dt, lsig)
            opacity = lv["opacity"] * side_gain[layer.side]
            if layer.bypass or (any_solo and not layer.solo):
                opacity = 0.0
            layers.append(dict(layer=i, uid=layer.uid, fx_layer=layer.fx_layer, blend=layer.blend, opacity=opacity, values=lv,
                               selection=self._selection(layer.selection, dt, lsig),
                               effects=self._effects(layer.effects, dt, lsig), draws=draws))
        return dict(beat=beat, bpm=self.bpm, dt=dt, master=comp_vals["master"], wall=self.wall.frame() if self.wall is not None else None, room={k: v for k, v in comp_vals.items() if k.startswith("room_")}, fairy={k: v for k, v in comp_vals.items() if k.startswith("fairy_")}, layers=layers, preview=self._preview(index_of, sig),
                    text_warm=self._text_warm(),
                    comp_fx=self._effects(getattr(self.comp, "effects", []), dt, sig),      # the composition's effect chain
                    audio=dict(level=_num(sig.get("level"), 0.0),                          # for the spectrum generator
                               bands=[_num(sig.get(f"band{i}"), 0.0) for i in range(8)]))

    def _autopilot(self, st, layer, index):
        """The deterministic autopilot (no AI): once the playing clip is within one launch unit of having played its
        `after` loops (or bars), schedule the next / previous / random / first filled cell of this layer's row, on the
        first line of that cell's launch unit at or after the end. The launch shows as pending like any other. A layer
        that already has a launch waiting (a hand launch, the timeline) is left alone, and each play schedules once."""
        play = st.cur
        if play is None or play.ap_done or play.slot is not None or layer.fx_layer:
            return
        slot = self._slot(play, index)
        if slot is None:
            return
        spec = getattr(slot, "autopilot", None) or getattr(layer, "autopilot", None)
        if not spec or spec.get("action", "off") == "off":
            return
        if self._pending_cell(layer.uid)[0] is not None:
            return
        after = spec["after"]
        if spec["unit"] == "bars":
            start = play.start if play.start is not None else self.beat
            remaining = start + after * self.bar_len - self.beat
        else:
            length, speed = self._loop_len(slot) * 2.0 ** (play.tm_j or 0), abs(play.speed)
            if length <= 0.0 or speed <= 1e-9:
                return
            remaining = (after * length - abs(play.pos)) / speed
            if slot.sync == "free":
                remaining *= self.bpm / 60.0                                 # seconds -> beats at the current tempo
        if play.deck is None or not 0 <= play.deck < len(self.comp.decks):
            return
        row = sorted(k for (l, k) in self.comp.decks[play.deck].slots if l == index)
        units = [self.resolve_unit(play.deck, index, k, None) for k in row]
        look = max([self._unit_len(x) for x in units if x != "now"] + [1.0])
        if not row or remaining > look + EPS:                                # not yet within one unit of the end
            return
        target = self._autopilot_target(spec["action"], play, index)        # (random draws only now: once per play)
        if target is None:
            return
        unit = self.resolve_unit(play.deck, index, target, None)
        u = 0.0 if unit == "now" else self._unit_len(unit)
        end = self.beat + max(remaining, 0.0)
        at = end if u <= 0.0 else math.ceil((end - EPS) / u) * u
        if not math.isfinite(at) or abs(at) > BEAT_MAX:                     # past the clock's range: nothing to schedule
            play.ap_done = True
            return
        tslot = self.comp.decks[play.deck].slots.get((index, target))
        cell = _Cell(play.deck, target, tslot.uid)
        self._schedule({layer.uid: cell}, "now", None, at=at)
        self._auto[layer.uid] = cell                                        # so switching off or a resync can take it back
        self.auto_log.append({"layer": index, "deck": play.deck, "from": play.column, "to": target, "rule": dict(spec),
                              "unit": unit, "at_beat": round(at, 3)})        # for the session log (the engine empties it)
        play.ap_done = True

    @property
    def autopilot_on(self):
        return self._autopilot_on

    @autopilot_on.setter
    def autopilot_on(self, on):
        self._autopilot_on = bool(on)
        if not on:
            self._drop_auto()                                               # off means off: what it scheduled is taken back

    def _drop_auto(self):
        """Take back the launches the autopilot scheduled (not a hand launch that replaced one), and let each play plan
        again."""
        for uid, cell in self._auto.items():
            for p in self._pending:
                if p["cells"].get(uid) is cell:
                    del p["cells"][uid]
            st = self._layers.get(uid)
            if st is not None and st.cur is not None:
                st.cur.ap_done = False
        self._auto = {}
        self._pending = [p for p in self._pending if p["cells"] or p.get("look")]

    def _settle_auto(self):
        """An autopilot launch that no longer waits (taken back by a toggle's second press or a gate release, replaced
        by a hand launch) is forgotten, and the clip that plays may be planned for again: the autopilot never stalls."""
        for uid, cell in list(self._auto.items()):
            if not any(p["cells"].get(uid) is cell for p in self._pending):
                del self._auto[uid]
                st = self._layers.get(uid)
                if st is not None and st.cur is not None:
                    st.cur.ap_done = False

    def _autopilot_target(self, action, play, index):
        """The column the autopilot launches next on this layer's row of the play's deck (None: nothing to launch)."""
        d = self.comp.decks[play.deck]
        cols = sorted(k for (l, k) in d.slots if l == index)
        if not cols:
            return None
        cur = play.column
        if action == "first":
            return cols[0]
        if action == "next":
            later = [k for k in cols if k > cur]
            return later[0] if later else cols[0]
        if action == "prev":
            earlier = [k for k in cols if k < cur]
            return earlier[-1] if earlier else cols[-1]
        others = [k for k in cols if k != cur] or cols                       # random: another filled cell if there is one
        return others[self.rng.randrange(len(others))]

    @staticmethod
    def _restart(play, slot):
        """Back to the start of the clip as on a launch frame (the playhead runs from this frame on)."""
        play.pos, play.fresh, play.mphase = 0.0, 0.0, 0.0
        play.text = None
        play.rand_n, play.rand_off, play.done = 0, 0.0, False
        play.start, play.ap_done = None, False
        if slot is not None:
            play.sign = -1.0 if slot.direction == "backward" else 1.0

    def _comp_progress(self, prog):
        """Progress of the most recent column launch: the least advanced of its layers' running transitions (so it
        reaches 1 when the last one ends), 0 when none of them runs any more."""
        if not self._col_uids:
            return 0.0
        running = [prog[u] for u in self._col_uids if prog.get(u) is not None]
        if not running:
            self._col_uids = None
            return 0.0
        return min(running)

    def _launch(self, pending, index_of):
        late = max(0.0, self.beat - pending["target"])                      # the frame landed this far past the line
        launched = {u for u in pending["cells"] if u in index_of}
        if pending.get("column") is not None:
            gid = pending.get("go")
            if gid is not None and gid == self._col_go and self._col_uids:
                self._col_uids |= launched                                  # a later part of the same staggered GO
            else:
                self._col_uids = launched
            self._col_go = gid
        elif self._col_uids:
            self._col_uids -= launched                                      # another launch replaced that layer's transition
        for uid, cell in pending["cells"].items():
            if uid not in index_of:
                continue
            auto = cell is not None and self._auto.get(uid) is cell
            if auto:
                del self._auto[uid]
            layer = self.comp.layers[index_of[uid]]
            st = self._layers.setdefault(uid, _LayerState())
            new = None
            if cell is not None:
                if layer.fx_layer:
                    continue                                                # it became an effect layer after the cue
                slot = self._slot(cell, index_of[uid])
                if slot is None:
                    if auto and st.cur is not None:
                        st.cur.ap_done = False                              # the autopilot's target is gone: it plans again
                    continue                                                # cleared between the cue and the line
                new = _Play(cell.deck, cell.column, slot.direction == "backward", slot.uid)
                new.slot = cell.slot
                new.fresh = late
                new.start = pending["target"]
            tr = pending["transition"]
            if tr is None and new is not None:
                tr = getattr(slot, "transition", None)                      # the clip's own transition, else the layer's
            self._apply_play(st, layer, new, tr, late)
        look, first = pending.get("look"), False
        if pending.get("column") is not None:
            first = pending.get("go") is None or pending["go"] != self._look_go                 # the parts of one GO bring their look once
            self._look_go = pending.get("go")
            self._live_column = pending["column"]
            deck, col = pending["column"]
            if first and 0 <= deck < len(self.comp.decks):
                look = self.comp.decks[deck].column_opts(col).get("room")
                if look is None:
                    self._wall_look = None                                  # this scene leaves the look as it is
        if look is not None:
            tr = pending["transition"]
            if tr is None:                                                  # that of the launched layers, the longest
                trs = [getattr(self._slot(c, index_of[u]), "transition", None) or self.comp.layers[index_of[u]].transition for u, c in pending["cells"].items() if u in index_of]
                trs = [x for x in trs if x["kind"] != "cut"]
                tr = max(trs, key=lambda x: (x["kind"] == "blocks", x["beats"]), default=None)
            self._apply_look(look, tr, late)

    def _apply_play(self, st, layer, new, transition, late):
        """Make `new` (a _Play, or None to stop) the layer's clip, through `transition` or else the layer's own.
        `late` is in beats; a transition in seconds counts it at the current tempo."""
        tr = dict(transition or layer.transition)
        tr["sec"] = tr.get("unit") == "seconds"
        tr["len"] = float(tr.get("seconds", 0.0)) if tr["sec"] else float(tr["beats"])
        if tr["kind"] == "blocks" and tr["len"] > 0.0 and not (new is None and st.cur is None and st.out is None):
            self._wall_play(st, new, tr, late)
            return
        if st.tr is not None and st.tr["kind"] == "blocks" and self._wall_mix(st) < 0.5:
            st.cur = st.out                                                 # what is seen is still the old clip: go on from there
        if tr["kind"] == "cut" or tr["len"] <= 0.0 or (new is None and st.cur is None):
            st.cur, st.out, st.tr = new, None, None
        else:
            tr["t"], tr["fresh"] = (late * 60.0 / self.bpm if tr["sec"] else late), True
            st.out, st.cur, st.tr = st.cur, new, tr

    def _wall_mix(self, st):
        """How far this layer has changed behind the wall. A layer launched after the change waits until the wall has closed again."""
        return self.wall.mix if self.wall is not None and st.tr.get("armed") else 0.0

    def _wall_play(self, st, new, tr, late):
        """Make `new` the layer's clip behind the wall: the running one (made to close again when it has opened), or a new one."""
        if self.wall is None:
            self.wall = self._new_wall(tr, tr["sec"], tr["len"], late)
        run = self.wall
        if st.tr is not None and st.tr["kind"] == "blocks":
            if 0.0 < self._wall_mix(st) < 1.0:                              # just changing: this one is next
                st.tr["next"], run.dir = (new, tr), 1
                return
            if self._same_play(new, st.out):                                # the old one again: as if nothing had been launched
                st.cur, st.out, st.tr = st.out, None, None
                return
            st.cur = new
        else:
            st.out, st.cur, st.tr = st.cur, new, dict(tr, armed=run.mix <= 0.0, fresh=False)
        run.dir = 1 if st.tr["armed"] else -1

    @staticmethod
    def _same_play(a, b):
        if a is None or b is None:
            return a is b
        return (a.deck, a.column, a.uid) == (b.deck, b.column, b.uid) and a.slot is b.slot

    def _wall_step(self, dt, dbeat):
        """Once a frame: the wall moves on, and layers whose scenes have changed let go of the old one."""
        run = self.wall
        if run is None:
            return
        run.step(dt, dbeat)
        mine = [st for st in self._layers.values() if st.tr is not None and st.tr["kind"] == "blocks"]
        look = self._wall_look
        if look is not None and look["armed"] and run.mix > 0.0:            # the wall is whole: now
            self.look_now, self._wall_look, look = (look["look"], (_wt.SWAP[1] - _wt.SWAP[0]) * run.len * (1.0 if run.sec else 60.0 / self.bpm)), None, None
            run.looked = True
        if run.mix <= 0.0:
            for st in mine:
                st.tr["armed"] = True
            if look is not None:
                look["armed"] = True
            run.dir = 1 if mine or look is not None else -1                                     # nobody waits for the change any more: the blocks leave as they came
        elif run.mix >= 1.0:
            for st in mine:
                if st.tr["armed"]:
                    then, st.out, st.tr = st.tr.get("next"), None, None
                    if then is not None:
                        self._wall_play(st, *then, 0.0)
        if run.over:
            self.wall, self.wall_done = None, run.shows and run.dir > 0 and not run.looked

    @staticmethod
    def _tr_step(st, dt, dbeat):
        """Advance the layer's running transition by one frame (once per frame, before anything reads its progress)."""
        if st.tr is None or st.tr["kind"] == "blocks":                      # blocks: _wall_step
            return
        if st.tr.pop("fresh", False):                                       # the launch frame already holds the time since the line
            pass
        else:
            st.tr["t"] += dt if st.tr["sec"] else dbeat
        if st.tr["t"] >= st.tr["len"] - EPS:
            st.out, st.tr = None, None

    def _tr_progress(self, st):
        """0..1 through the running transition, or None when none runs."""
        if st.tr is None:
            return None
        if st.tr["kind"] == "blocks":
            return self.wall.p if self.wall is not None else 1.0
        return min(max(st.tr["t"] / st.tr["len"], 0.0), 1.0) if st.tr["len"] > 0.0 else 1.0

    def _layer_draws(self, st, layer, index, dt, dbeat, jumped, sig):
        plays = []
        for play, incoming in ((st.out, False), (st.cur, True)):
            slot = self._slot(play, index)
            if slot is None:
                if incoming:
                    st.cur = None
                else:
                    st.out = None
                continue
            plays.append((play, slot, self._advance(play, slot, dt, dbeat, jumped, sig)))
        cur = st.cur
        if cur is not None and cur.done and any(p is cur and play_mode(s) == "once_clear" for p, s, _ in plays):
            self._apply_play(st, layer, None, None, 0.0)                    # played once: the layer clears, through its transition
            if st.tr is not None:
                st.tr.pop("fresh", None)
        elif cur is not None and cur.done and not cur.ap_done and any(p is cur and play_mode(s) == "once_next" for p, s, _ in plays):
            self._advance_next(cur, layer, index)
        p = self._tr_progress(st)
        p = 1.0 if p is None else p
        kind = st.tr["kind"] if st.tr is not None else None
        morphing = None                                                     # a 3D morph: both clips are 3D models (else a fade)
        if kind in _morph.KINDS:
            if st.cur is not None and st.out is not None and len(plays) == 2 and all(_is_model(s) for _, s, _ in plays):
                morphing, kind = kind, None
            else:
                kind = "fade"
        out = []
        for play, slot, vals in plays:
            incoming = play is st.cur
            if play is not st.cur and play is not st.out:
                continue
            opacity, reveal = vals["opacity"], None
            if kind is not None:
                closing = st.cur is None                                    # a stop: the old clip closes instead
                if kind == "blocks":                                        # behind the wall, while it is whole
                    opacity *= self._wall_mix(st) if incoming else 1.0 - self._wall_mix(st)
                elif kind == "fade":
                    opacity *= p if incoming else 1.0 - p
                elif incoming or closing:
                    reveal = dict(kind="iris" if kind == "aperture" else kind, progress=p if incoming else 1.0 - p,
                                  soft=st.tr["soft"], x=st.tr["x"], y=st.tr["y"])
                    if kind == "aperture":
                        if incoming:                                        # the opening fades in; the old picture stays whole
                            reveal["fade"] = reveal["progress"]
                        else:                                               # a stop: the closing picture fades out
                            opacity *= reveal["progress"]
                elif kind == "dive":                                        # the old picture: the view flies into it
                    reveal = dict(kind="dive_out", progress=p, soft=st.tr["soft"], x=st.tr["x"], y=st.tr["y"])
            out.append(dict(clip_id=slot.clip_id, uid=slot.uid, name=slot.name, position=play.position,
                            frame=min(int(play.position * slot.frames), slot.frames - 1), frames=slot.frames,
                            opacity=opacity, reveal=reveal, launch=play.launch,
                            values={k: vals[k] for k in ("scale", "x", "y", "rotate")}, motion=play.motion,
                            effects=self._effects(slot.effects, dt, dict(sig, clip_pos=play.position)),
                            gen=slot.gen_values(dt, dict(sig, clip_pos=play.position)) if hasattr(slot, "gen_values") else {}))
            sk = getattr(slot, "skin", None)
            if sk:                       # a 3D model's skin: a library loop at the frame the beat says, in its own length
                pos = (_num(sig.get("beat"), 0.0) / max(sk["beats"], 1e-3)) % 1.0
                out[-1]["skin"] = dict(clip_id=sk["id"], frame=min(pos * sk["frames"], sk["frames"] - 1.0))
            members = _scene_members(slot)
            if members:                  # a 3D scene: one simulation per play, stepped here once a tick (DESIGN.md "3D scenes")
                if play.scene is None or play.scene.n != len(members):
                    play.scene = _scene.SceneSim(len(members), slot.uid)
                at = play.scene.advance(sig.get("beat"), out[-1]["gen"], sig.get("kick_n"))
                fade = _scene.fades(sig.get("beat"), len(members), out[-1]["gen"].get("scene_phase", 0.0))
                out[-1]["scene"] = dict(models=members, at=[list(p) + [f] for p, f in zip(at, fade)])
            if slot.clip_id == _text.CLIP_ID:
                out[-1]["text"] = self._text_draw(play, slot, out[-1]["gen"], sig)
            if slot.clip_id == _figures.CLIP_ID:
                play.figures = self._figures_step(play.figures, slot, out[-1], dt, sig, self.figures_events)
                if play is st.cur and play.figures is not None and opacity > 0.01:
                    self.figures_wishes += play.figures.wishes
            chain = _morph.members(slot)
            if chain:                    # a morph chain: the compositor places it (the `morph` control, `morph_speed`)
                out[-1]["morph"] = dict(models=chain)
            warm = self._morph_warm(play, slot, layer, index)
            if warm:
                out[-1]["morph_warm"] = warm
            if self.wrap_for is not None and out[-1]["gen"].get("mapping", 0) >= 3.5:
                out[-1]["wrap"] = self.wrap_for(slot.clip_id)
            if self.pose_for is not None and out[-1]["gen"].get("projector", 0) >= 0.5:
                pose = self.pose_for(slot.clip_id)           # `projector` is on and this model is calibrated here:
                if pose is not None:                        # the draw carries the pose, as it carries a scene
                    out[-1]["pose"] = pose
        if morphing is not None and len(out) == 2:
            out = [self._morph_draw(out[0], out[1], plays, p, morphing)]
        return out

    def _figures_step(self, player, slot, draw, dt, sig, events=()):
        """One frame of a scene of figures: puts what is to be drawn into the draw, gives the player back."""
        if not slot.figures or self.figures_room is None:
            return player
        things, space, mapped = self.figures_room()
        if player is None:
            player = _figures.Player(slot.figures)
        elif player.scene is not slot.figures and player.scene != slot.figures:
            player.load(slot.figures)
        f = player.frame(self.beat, dt, sig, things, events, self.bar_len, scale=draw["gen"].get("size", 1.0), space=space)
        if things is not None:
            draw["figures"] = dict(show=_figures.Show(f.figures, f.marks, things, space, f.troupes), mapped=mapped)
        return player

    def _figures_preview(self, slot, draw, sig):
        """A cued scene plays in the preview too, by itself: from GO on it begins anew."""
        if slot.clip_id != _figures.CLIP_ID:
            return draw
        held = self._figures_cued.get(slot.uid)
        now = self._figures_step(held[0] if held else None, slot, draw, self._dt, sig)
        self._figures_cued = {k: v for k, v in self._figures_cued.items() if self._ticks - v[1] < 120}
        self._figures_cued[slot.uid] = (now, self._ticks)
        return draw

    def _text_draw(self, play, slot, gen, sig):
        """What a text cell shows this frame: its words (or the last heard line) and its animation's clock."""
        if play.text is None:
            play.text = _text.Anim()
            late = self.beat - play.start if play.start is not None else 0.0
            play.text_beat = self.beat - (late if 0.0 <= late < 1.0 else 0.0)            # the launch line, not the frame after it
        opt = slot.text or {}
        shown = _text.shown_text(opt, self.lyric_line)
        dbeat = self.beat - play.text_beat
        play.text_beat = self.beat
        play.text.step(self.beat, dbeat if 0.0 <= dbeat < 8.0 else 0.0, gen.get("speed", 0.0),     # (a jump of the clock is no time)
                       (int(gen.get("anim", 0)), shown))
        return dict(text=shown, font=opt.get("font", ""), id=slot.uid, **play.text.state())

    @staticmethod
    def _text_still(slot, lyric=""):
        """A text cell in the preview: the whole text, at rest."""
        if slot.clip_id != _text.CLIP_ID:
            return {}
        opt = slot.text or {}
        gen = slot.gen_peek()
        run, ticks = _text.still(int(gen.get("anim", 0)))
        return dict(text=dict(text=_text.shown_text(opt, lyric), font=opt.get("font", ""), id=slot.uid, run=run, ticks=ticks, since=1.0))

    def _text_warm(self):
        """[(text, font)] of the deck's text cells, so a launch never waits for its letters; read again when the show changes."""
        key = (self.comp.revision, self.comp.deck)
        if self._warm_texts[0] != key:
            out = []
            for (_, _), s in sorted(self.comp.decks[self.comp.deck].slots.items()):
                if s.clip_id == _text.CLIP_ID and s.text and s.text["text"].strip() and not s.text["lyrics"]:
                    t = s.text["text"]
                    out.append((_text.one_line(t) if s.gen.base("anim") == _text.A_TICKER else t, s.text["font"]))
            self._warm_texts = (key, list(dict.fromkeys(out)))
        return self._warm_texts[1]

    def _advance_next(self, play, layer, index):
        """once_next: the clip has played once; launch the next filled cell of its row now (it holds its last frame
        when it is alone in the row or not in the grid). A launch already waiting for this layer is left alone."""
        play.ap_done = True
        if play.deck is None or not 0 <= play.deck < len(self.comp.decks) or self._pending_cell(layer.uid)[0] is not None:
            return
        target = self._autopilot_target("next", play, index)
        if target is None or target == play.column:
            return
        tslot = self.comp.decks[play.deck].slots.get((index, target))
        if tslot is None:
            return
        self._schedule({layer.uid: _Cell(play.deck, target, tslot.uid)}, "now", None)

    def _morph_warm(self, play, slot, layer, index):
        """The models whose distance fields should be ready: this clip's and its chain's, and (when this layer or clip
        launches with a 3D morph) the other 3D models in the layer's row, so a morph never has to wait for one."""
        if not _is_model(slot):
            return None
        ids = list(_morph.members(slot) or ())
        tr = getattr(slot, "transition", None) or layer.transition
        if (tr or {}).get("kind") in _morph.KINDS or layer.transition.get("kind") in _morph.KINDS:
            ids = ids or [slot.clip_id]
            deck = getattr(play, "deck", None)
            try:
                d = self.comp.decks[deck] if deck is not None else None
            except (IndexError, TypeError):
                d = None
            for c in range(d.columns if d is not None else 0):
                other = d.slots.get((index, c))
                if other is not None and _is_model(other) and other.clip_id not in ids:
                    ids.append(other.clip_id)
        return ids[:_morph.WARM] or None

    @staticmethod
    def _morph_draw(old, new, plays, p, kind):
        """The one draw of a 3D morph transition: the incoming clip's draw with the leaving clip's model re-forming into
        its own. Opacity, place and the look glide from the old clip's to the new one's; the new clip's morph controls
        say how; the skin changes over halfway; effects are the new clip's."""
        s = p * p * (3.0 - 2.0 * p)
        d = dict(new)
        d["opacity"] = old["opacity"] + (new["opacity"] - old["opacity"]) * s
        d["values"] = {k: old["values"][k] + (new["values"][k] - old["values"][k]) * s for k in new["values"]}
        d["gen"] = _morph.blend_values(old["gen"], new["gen"], p, _md._fx.MODEL["params"], keep=_morph.CONTROLS)
        d["reveal"] = None
        d.pop("scene", None)
        d.pop("skin", None)
        skin = (old if p < 0.5 else new).get("skin")
        if skin:
            d["skin"] = skin
        d["morph"] = dict(models=[_morph_form(plays[0][1], old["gen"]), new["clip_id"]], pos=p, mode=_morph.KINDS[kind],
                          back=dict(clip_id=old["clip_id"]))
        d["morph_warm"] = list(dict.fromkeys((old.get("morph_warm") or []) + (new.get("morph_warm") or [])))[:_morph.WARM] or None
        return d

    @staticmethod
    def _loop_len(slot):
        """Length of one loop between the in and out points: seconds for a free clip, clock beats for a synced one.
        The window keeps the picture's speed (frames per beat), so a window of 2 of the clip's 4 beats loops in 2 beats;
        the rate divides the length."""
        w = _window(slot)[1]
        base = slot.frames / slot.fps if slot.sync == "free" else slot.beats * SYNC_LEN.get(slot.sync, 1.0)
        return base * w / effective_rate(slot)

    @staticmethod
    def _segments(slot):
        """Beat-aligned places a random jump can land on: one per whole clip beat in the window (at least one)."""
        return max(1, int(round(slot.beats * _window(slot)[1])))

    def _tempo_match(self, play, slot):
        """(scale, offset, grid) when tempo match is acting on this clip, else None (and the clip plays as before).

        scale: the loop is this many times longer in clock beats (2**j); offset: clock beats added to the playhead to
        put the clip's first motion peak on the launch beat; grid: the spacing a peak may sit on. See stage.tempomatch.
        A clip's tempo is its sidecar's (beats * 60 * fps / frames). Only a plain forward loop of the whole clip on the
        clip beat (sync tempo, rate 1) is touched: anything the performer set by hand is theirs."""
        mode = self.tempo_match
        if mode == "off" or not self.tempo_known or slot.sync != "tempo" or play.sign < 0.0:
            play.tm_j = None
            return None
        cid = str(getattr(slot, "clip_id", ""))
        if (play_mode(slot) != "loop" or slot.direction != "forward" or effective_rate(slot) != 1.0
                or _window(slot) != (0.0, 1.0) or cid.startswith(("gen:", "model:")) or slot.frames < 2):
            play.tm_j = None
            return None
        try:
            clip_bpm = float(slot.beats) * 60.0 * float(slot.fps) / float(slot.frames)
        except (TypeError, ValueError, ZeroDivisionError):
            return None
        if not (math.isfinite(clip_bpm) and clip_bpm > 0.0 and self.bpm > 0.0):
            return None
        j = _tm.fold_exponent(self.bpm / clip_bpm, mode, play.tm_j)
        motion = None
        if self.motion_of is not None:
            try:
                motion = self.motion_of(cid)
            except Exception:
                motion = None
        vision = None
        if _tm.uses_vision(mode) and self.vision_of is not None:            # opt-in: a vision anchor where motion has no peak
            try:
                vision = self.vision_of(cid)
            except Exception:
                vision = None
        phi = _tm.phase_beats(motion, vision)
        play.tm_warp = None
        if _tm.uses_beatwarp(mode) and self.beatmap_of is not None:         # opt-in: every key point of the beat map on its beat
            try:
                bm = self.beatmap_of(cid)
                if not (isinstance(bm, dict) and abs(float(bm.get("beats", 0)) - float(slot.beats)) < 1e-6):
                    bm = None                                                   # made for another beat count: not this clip as loaded
                key = (cid, id(bm))
                warp = play.tm_warp_cache[1] if play.tm_warp_cache and play.tm_warp_cache[0] == key else _bmap.make_warp(bm, slot.frames)
                play.tm_warp_cache = (key, warp)
                if warp is not None:
                    play.tm_warp, phi = warp, float(bm.get("offset_beats", 0.0)) % 1.0     # the grid's lines are the beats
            except Exception:
                play.tm_warp = None
        if play.tm_j is not None and j != play.tm_j:                        # the fold changed: keep the picture where it is
            ratio = 2.0 ** (j - play.tm_j)
            play.pos = (play.pos + phi * 2.0 ** play.tm_j) * ratio - phi * 2.0 ** j
        play.tm_j = j
        return 2.0 ** j, phi * 2.0 ** j, min(1.0, 2.0 ** j)

    def _advance(self, play, slot, dt, dbeat, jumped, sig):
        vals = slot.bank.values(dt, dict(sig, clip_pos=play.position))
        free = slot.sync == "free"
        mode = play_mode(slot)
        tmc = self._tempo_match(play, slot)
        length = self._loop_len(slot) * (tmc[0] if tmc else 1.0)
        mstep = dbeat if play.fresh is None else play.fresh                 # motion runs on beats in every sync mode
        if play.fresh is not None:                                          # the launch frame: time since the line
            step, play.fresh = (0.0 if free else play.fresh), None
        else:
            step = dt if free else dbeat
        if jumped and not free and mode not in ONCE:
            play.pos = self.beat                                            # a resync: back in phase with the clock
        swell = 1.0 + _num(sig.get("rx.pulse"), 0.0)                        # the footage pulse (stage.reactivity): +-few %, net zero
        play.pos += step * vals["speed"] * play.sign * swell
        if tmc and abs(vals["speed"] - 1.0) < 1e-6 and step > 0.0:         # a peak must meet a music beat: walk back to the grid
            play.pos += _tm.relock(play.pos - self.beat, tmc[2], step)
        play.speed = vals["speed"]
        self._advance_motion(play, slot, dt, mstep, jumped, sig)
        fired = {}                                                          # each trigger is read once a frame, so
        for a in slot.actions:                                              # several actions can share it
            if a["on"] not in fired:
                fired[a["on"]] = self._fired(play, a["on"], sig)
            if fired[a["on"]] and self.rng.random() < a["chance"]:
                amount = a["beats"] * (60.0 / self.bpm if free else 1.0)
                if a["do"] == "jump":
                    play.pos += amount
                elif a["do"] == "restart":
                    play.pos = 0.0
                elif a["do"] == "reverse":
                    play.sign = -play.sign
                else:
                    play.pos = self.rng.random() * length
        if not math.isfinite(play.pos):
            play.pos = 0.0
        if mode == "random" and length > 0.0:
            n = math.floor(play.pos / length)
            if n != play.rand_n:                                            # a loop boundary: jump to a beat-aligned frame
                play.rand_n = n
                segs = self._segments(slot)
                play.rand_off = math.floor(_hash01(self.seed * 7919 + slot.uid, n) * segs) % segs / segs
        if mode == "once_hold" and length > 0.0 and abs(play.pos) > length:
            play.pos = math.copysign(length, play.pos)                      # held at the end: a reversed speed moves at once
        play.done = mode in ONCE and abs(play.pos) >= length - EPS
        pos = play.pos
        if mode in ONCE and pos == 0.0 and play.sign * vals["speed"] < 0.0:
            pos = -0.0 if length <= 0.0 else -1e-12 * length                # a backward once clip starts on its last frame
        if tmc:
            pos += tmc[1]
        play.position = _in_window(_map_position(pos, length, slot.direction, vals["scrub"], mode, play.rand_off), slot)
        if tmc and play.tm_warp is not None:                                # beat warp: the key points on their beats
            play.position = min(max(play.tm_warp(play.position), 0.0), 1.0 - 1e-9)
        if self.footage_at is not None:                                     # a planned shot: the clip follows the beat clock itself
            planned = self.footage_at(str(getattr(slot, "clip_id", "")), self.beat)
            if planned is not None:
                play.position = planned
        return vals

    def _advance_motion(self, play, slot, dt, dbeat, jumped, sig):
        """Step the motion's controls and its phase (beats from the clock, whatever the clip's sync mode)."""
        mvals = slot.motion.bank.values(dt, dict(sig, clip_pos=play.position))
        speed = mvals.get("speed", 0.0)
        if jumped:
            play.mphase = self.beat * speed / 4.0                           # a resync: back in step with the clock
        play.mphase = (play.mphase + dbeat * speed / 4.0) % MOTION_PERIOD
        if not math.isfinite(play.mphase):
            play.mphase = 0.0
        play.motion = dict(kind=slot.motion.kind, values=mvals, phase=play.mphase if slot.motion.kind != "none" else 0.0)

    def _fired(self, play, on, sig):
        if on in ("beat", "bar"):
            n = math.floor(self.beat / (self.bar_len if on == "bar" else 1.0))
            prev = play.prev.get(on)
            play.prev[on] = n
            return prev is not None and n > prev
        count = _num(sig.get(on + "_n"), None)
        if count is not None:                                               # the analyser's onset counter: nothing is missed
            prev = play.prev.get(on + "_n")
            play.prev[on + "_n"] = count
            return prev is not None and count > prev
        v = _num(sig.get(on), 0.0)
        prev = play.prev.get(on)                                            # None: first frame, arm without firing
        play.prev[on] = v
        return prev is not None and v > 0.5 and prev <= 0.5

    @staticmethod
    def _selection(sel, dt, sig, peek=False):
        return dict(kind=sel.kind, values=sel.bank.peek() if peek else sel.bank.values(dt, sig))

    def _effects(self, effects, dt, sig, peek=False):
        return [dict(type=e.type, values=e.bank.peek() if peek else e.bank.values(dt, sig),
                     selection=self._selection(e.selection, dt, sig, peek))
                for e in effects if e.enabled]

    def _preview(self, index_of, sig):
        """The cued clips, looping from the moment they were cued, for the preview monitor. Reads every control
        with peek(), so nothing the live pass already stepped is stepped again (a control only shows reactions
        once the clip is live).

        Adjust target NEXT: a layer with a pending copy is drawn with that copy's settings, and so is a slot with a
        pending copy. A layer that has pending changes but nothing cued shows the clip it is playing, so the preview
        is the next look; a layer with no pending change and no cue stays out of the preview."""
        comp = self.comp
        comp.sync_pending_outputs()
        out = {}
        for uid, cell in self._cued.items():
            if uid not in index_of or cell.stop:                            # a cued stop: the layer is left out below
                continue
            i = index_of[uid]
            slot = self._slot(cell, i)
            if slot is None:
                continue
            slot = comp.pending_slot(slot.uid) or slot
            vals = slot.bank.peek()
            elapsed = self.beat - self._cue_beat
            beats_elapsed = elapsed
            length = self._loop_len(slot)
            if slot.sync == "free":
                elapsed = elapsed * 60.0 / self.bpm
            sign = -1.0 if slot.direction == "backward" else 1.0
            pos = _in_window(_map_position(elapsed * vals["speed"] * sign, length, slot.direction, vals["scrub"], play_mode(slot)), slot)
            speed = slot.motion.bank.peek().get("speed", 0.0)
            out[i] = self._preview_layer(i, comp.layers[i], [self._preview_draw(slot, pos, beats_elapsed * speed / 4.0, sig)], sig)
        for i, layer in enumerate(comp.layers):
            if i in out:
                continue
            st = self._layers.get(layer.uid)
            play = st.cur if st is not None else None
            slot = self._slot(play, i) if play is not None else None
            pend_slot = comp.pending_slot(slot.uid) if slot is not None else None
            cue = self._cued.get(layer.uid)
            if cue is not None and cue.stop:
                continue                                                    # a cued column leaves this layer empty: GO stops it
            keeps = bool(self._cued) and slot is not None                   # something is cued and GO leaves this layer playing
            if comp.pending_layer(layer.uid) is None and pend_slot is None and not keeps:
                continue
            draws = [self._preview_draw(pend_slot or slot, play.position, play.mphase, sig)] if slot is not None else []
            out[i] = self._preview_layer(i, layer, draws, sig)
        return [out[i] for i in sorted(out)]

    def _preview_layer(self, i, layer, draws, sig):
        layer_now = self.comp.pending_layer(layer.uid) or layer
        return dict(layer=i, uid=layer.uid, fx_layer=layer.fx_layer, blend=layer_now.blend, opacity=layer_now.bank.base("opacity"),
                    values=layer_now.bank.peek(),
                    selection=self._selection(layer_now.selection, 0.0, sig, True),
                    effects=self._effects(layer_now.effects, 0.0, sig, True), draws=draws)

    @staticmethod
    def _morph_preview(slot):
        """A cued model in the preview: its morph chain, and its distance field made ready before GO."""
        if not _is_model(slot):
            return {}
        chain = _morph.members(slot)
        out = dict(morph_warm=(chain or [slot.clip_id])[:_morph.WARM])
        if chain:
            out["morph"] = dict(models=chain)
        return out

    def _preview_draw(self, slot, pos, phase, sig):
        vals = slot.bank.peek()
        pm = slot.motion.bank.peek()
        return self._figures_preview(slot, dict(clip_id=slot.clip_id, name=slot.name, position=pos, frame=min(int(pos * slot.frames), slot.frames - 1),
                    frames=slot.frames, opacity=vals["opacity"], reveal=None,
                    values={k: vals[k] for k in ("scale", "x", "y", "rotate")},
                    motion=dict(kind=slot.motion.kind, values=pm, phase=(phase % MOTION_PERIOD) if slot.motion.kind != "none" else 0.0),
                    effects=self._effects(slot.effects, 0.0, sig, True),
                    gen=slot.gen_peek() if hasattr(slot, "gen_peek") else {},
                    **_scene_preview(slot, sig.get("beat")), **self._morph_preview(slot), **self._text_still(slot, self.lyric_line)), sig)

    # ---------------------------------------------------------------- for the panel
    def _pending_state(self, p, index_of):
        cells = {}
        for u, c in p["cells"].items():
            if u not in index_of:
                continue
            if c is None:
                cells[str(index_of[u])] = None
            elif self._slot(c, index_of[u]) is not None:
                cells[str(index_of[u])] = [c.deck, c.column]
        return dict(target=p["target"], unit=p["unit"], beats_left=max(0.0, p["target"] - self.beat), cells=cells)

    def state(self):
        index_of = self._index_of()
        playing = {}
        for uid, st in self._layers.items():
            if uid in index_of and st.cur is not None:
                slot = self._slot(st.cur, index_of[uid])
                playing[str(index_of[uid])] = dict(cell=[st.cur.deck, st.cur.column] if st.cur.slot is None else None,
                                                   position=round(st.cur.position, 4),
                                                   name=slot.name if slot is not None else None)
                if slot is not None and (getattr(slot, "kind", "loop") == "long" or getattr(slot, "protected", False)):
                    left = self._remaining(st.cur, slot)                 # beats; the panel shows seconds
                    playing[str(index_of[uid])].update(
                        long=getattr(slot, "kind", "loop") == "long", protected=bool(slot.protected),
                        play=play_mode(slot), length_s=round(slot.frames / slot.fps, 3) if slot.fps else None,
                        left_s=round(left * 60.0 / self.bpm, 3) if math.isfinite(left) else None)
        # pending: the earliest launch (what the panel counts down to); pending_all: every launch, earliest first
        pend_all = [self._pending_state(p, index_of) for p in sorted(self._pending, key=lambda q: q["target"])]
        cued, cued_stops = {}, []
        for u, c in self._cued.items():
            if u not in index_of:
                continue
            if c.stop:                                                      # a cued column's empty cell: GO stops this layer
                cued_stops.append(index_of[u])
            elif c.uid is None or self._slot(c, index_of[u]) is not None:
                cued[str(index_of[u])] = [c.deck, c.column]
        return dict(playing=playing, pending=pend_all[0] if pend_all else None, pending_all=pend_all, cued=cued,
                    cued_stops=sorted(cued_stops), cued_look=self._cued_look, look_waits=next((p["look"].get("ready", "") for p in self._pending if p.get("look")), None),
                    live_column=list(self._live_column) if self._live_column is not None else None)
