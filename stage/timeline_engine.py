"""The engine's side of the timeline: commands, the per-frame step, hand-over rules, recording hooks, packets.

`TimelineMixin` is mixed into `stage.engine.Engine` (it keeps engine.py small). It owns one `Arrangement` and one
`Player`; everything runs on the render thread except `timeline_structure()`, which any thread may read.

Per frame (`_tl_frame`, after the clock update and before the transport ticks):
  * the player advances by the clock's beat delta (a clock resync holds the position);
  * its events become transport calls: a block start launches that layer's slot (or, for a block that carries its own
    clip, the clip through `launch_clip`) with `at=` the event's clock beat, so the clip starts in phase and the
    transition begins on the line, through the block's transition or else the layer's; a block end that nothing follows
    stops the layer; a cue launches every slot of that column (effect layers are skipped by the transport);
  * automation values are written to the controls' base values directly (no undo step, no structure revision).

Hand-over rules: a hand `set` on an automated control suspends its lane (`Player.touched`); a hand launch or stop on
a layer wins until that layer's next block (a block end then no longer stops the layer).
"""
import json
import math

from . import timeline as _tl
from .clock import LAUNCH_UNITS as _LAUNCH_UNITS, unit_beats as _unit_beats

TL_CMDS = frozenset(["tl_play", "tl_stop", "tl_seek", "tl_jump", "tl_loop", "tl_rec", "tl_release", "tl_hold_release",
                     "tl_add", "tl_move", "tl_resize", "tl_remove", "tl_set", "tl_undo", "tl_redo"])
_META = ("cmd", "g", "snap", "_as")


def _snapped(c, beat):
    s = _tl._snap_value(c.get("snap"))
    return _tl.quantise(beat, s) if isinstance(beat, (int, float)) and not isinstance(beat, bool) else beat


class TimelineMixin:
    # ------------------------------------------------------------------ state
    def _tl_init(self):
        self._tl_rev = 0
        self._tl_struct, self._tl_struct_t = (-1, "{}"), -math.inf
        self._tl_prev = None
        self._tl_reset(_tl.Arrangement())

    def _tl_reset(self, arr):
        """Use `arr` from now on (a new show, a restore): a fresh player, nothing remembered from the old one."""
        old = getattr(self, "player", None)
        self.arr, self.player = arr, _tl.Player(arr)
        if old is not None:
            self.player.snap = old.snap
        self._tl_seen = arr.revision
        self._tl_rev += 1
        self._tl_hand = set()                    # layer uids a hand launch took over since their last block
        self._tl_reported = set()
        self._tl_applied = {}                    # control path -> (lane value, base after we set it)

    def _read_arr(self, data):
        """The arrangement in a show file's data (ValueError for a newer version); a file without one gives an empty one."""
        raw = data.get("timeline") if isinstance(data, dict) else None
        return _tl.Arrangement.from_json(raw) if raw is not None else _tl.Arrangement()

    def _show_json(self):
        return dict(self.comp.to_json(), timeline=self.arr.to_json())

    def timeline_structure(self):
        """Any thread: (revision, json_text) of the arrangement, the last published pair. The text is the whole answer
        of `GET /api/timeline`: {"revision": int, "arrangement": {...}}."""
        return self._tl_struct

    def _tl_publish(self):
        self._tl_struct = (self._tl_rev, json.dumps(dict(revision=self._tl_rev, arrangement=self.arr.to_json())))

    def _tl_live(self):
        return dict(self.player.state(), revision=self._tl_rev)

    def _tl_report(self, key, msg):
        """One line in the error list per problem, however often the timeline runs into it."""
        if key in self._tl_reported:
            return
        if len(self._tl_reported) > 2000:
            self._tl_reported.clear()
        self._tl_reported.add(key)
        self._err(0, "timeline", msg)

    # ------------------------------------------------------------------ commands (render thread)
    @staticmethod
    def _fields(c, drop=()):
        return {k: v for k, v in c.items() if k not in _META and k not in drop}

    def _cmd_tl_play(self, cid, c, ts):
        self.player.play()
        self._tl_hand.clear()

    def _cmd_tl_stop(self, cid, c, ts):
        self.player.stop()

    def _cmd_tl_seek(self, cid, c, ts):
        self.player.seek(_snapped(c, c.get("beat")))
        self._tl_hand.clear()

    def _cmd_tl_jump(self, cid, c, ts):
        self.player.jump(c.get("marker"), c.get("unit", "bar"))

    def _cmd_tl_loop(self, cid, c, ts):
        if c.get("start") is None and c.get("end") is None:
            self.player.set_loop()
        else:
            self.player.set_loop(_snapped(c, c.get("start")), _snapped(c, c.get("end")))

    def _cmd_tl_rec(self, cid, c, ts):
        on = c.get("on")
        if not isinstance(on, bool):
            raise ValueError("on must be true or false")
        s = _tl._snap_value(c.get("snap")) if "snap" in c else None
        if s is not None:
            self.player.snap = s
        self.player.set_rec(on)

    def _cmd_tl_release(self, cid, c, ts):
        path = c.get("path")
        if path is not None and not isinstance(path, str):
            raise ValueError("path must be text")
        self.player.release(path)

    def _cmd_tl_hold_release(self, cid, c, ts):
        self.player.release_hold()

    def _cmd_tl_add(self, cid, c, ts):
        self.arr.add(c.get("kind"), snap=c.get("snap"), g=c.get("g"), **self._fields(c, ("kind",)))

    def _cmd_tl_move(self, cid, c, ts):
        """Move an item. A block that references a grid slot and moves to another layer cannot keep the slot (the slot
        sits on its old layer, which the player skips): it becomes an own-clip block carrying that slot's clip, unless
        the command names a `slot` that sits on the target layer, which it then uses."""
        beat = c.get("beat", c.get("start"))
        layer, slot = c.get("layer"), c.get("slot")
        if slot is not None and layer is None:
            raise ValueError("slot: only together with a layer")
        if layer is not None:
            item = self.arr.get(c.get("id"))
            if item is not None and item["kind"] == "block" and item["layer"] != layer:
                if slot is not None:
                    self._tl_check_slot_on_layer(slot, layer)
                    return self.arr.set(c.get("id"), snap=c.get("snap"), g=c.get("g"), layer=layer, slot=slot,
                                        **({} if beat is None else dict(start=beat)))
                if item["slot"] is not None:
                    hit = self.comp.find_slot(item["slot"])
                    if hit is None:
                        raise ValueError("its slot no longer exists, so the block cannot follow it to another layer")
                    clip = dict(id=hit[3].clip_id, name=hit[3].name, beats=hit[3].beats, frames=hit[3].frames, fps=hit[3].fps)
                    return self.arr.set(c.get("id"), snap=c.get("snap"), g=c.get("g"), layer=layer, clip=clip, slot=None,
                                        **({} if beat is None else dict(start=beat)))
            elif slot is not None:
                if item is None or item["kind"] != "block":
                    raise ValueError("only a block has a slot")
                self._tl_check_slot_on_layer(slot, layer)                     # same layer: just another slot of it
                return self.arr.set(c.get("id"), snap=c.get("snap"), g=c.get("g"), slot=slot,
                                    **({} if beat is None else dict(start=beat)))
        self.arr.move(c.get("id"), beat=beat, layer=layer, value=c.get("value"), snap=c.get("snap"), g=c.get("g"))

    def _tl_check_slot_on_layer(self, slot, layer_uid):
        hit = self.comp.find_slot(slot)
        if hit is None:
            raise ValueError("no such slot")
        if self._tl_layer_index(layer_uid) != hit[1]:
            raise ValueError("that slot is not on the layer the block moves to")

    def _cmd_tl_resize(self, cid, c, ts):
        self.arr.resize(c.get("id"), start=c.get("start"), end=c.get("end"), length=c.get("length"),
                        snap=c.get("snap"), g=c.get("g"))

    def _cmd_tl_remove(self, cid, c, ts):
        self.arr.remove(c.get("id"), g=c.get("g"))

    def _cmd_tl_set(self, cid, c, ts):
        self.arr.set(c.get("id"), snap=c.get("snap"), g=c.get("g"), **self._fields(c, ("id",)))

    def _cmd_tl_undo(self, cid, c, ts):
        self.arr.undo()

    def _cmd_tl_redo(self, cid, c, ts):
        self.arr.redo()

    # ------------------------------------------------------------------ the frame
    def _tl_frame(self, st):
        pl = self.player
        try:
            pl.beats_per_bar, pl.phrase_beats = float(st.beats_per_bar), float(st.phrase_beats)
            prev, self._tl_prev = self._tl_prev, st.beat
            delta = 0.0 if prev is None else st.beat - prev
            if not 0.0 <= delta <= 64.0:                       # a resync, a snap or garbage: hold
                delta = 0.0
            events = pl.advance(delta, st.epoch)
            origin = st.beat - delta
            for e in events:
                try:
                    self._tl_event(e, origin + e["elapsed"])
                except Exception as ex:
                    self._tl_report((e["kind"], e.get("id"), type(ex).__name__, str(ex)[:60]),
                                    f"timeline {e['kind']} {e.get('id')}: {ex}")
            self._tl_automation()
            if pl.last_error:
                self._tl_report(("rec", pl.last_error), f"timeline recording: {pl.last_error}")
                pl.last_error = None
        except Exception as ex:
            self._err(0, "timeline", f"{type(ex).__name__}: {ex}")
        self._tl_count_edit()

    def _tl_count_edit(self):
        """Count an arrangement change made since the last look into the timeline revision and the show's edit counter."""
        if self.arr.revision != self._tl_seen:
            self._tl_seen = self.arr.revision
            self._tl_rev += 1
            self._edit += 1                                    # the show now differs from its file and autosave

    def _tl_layer_index(self, uid):
        return next((i for i, l in enumerate(self.comp.layers) if l.uid == uid), None)

    def _tl_event(self, e, clock_beat):
        kind = e["kind"]
        if kind == "block_start":
            uid = e["layer"]
            self._tl_hand.discard(uid)
            li = self._tl_layer_index(uid)
            if li is None:
                return self._tl_report(("layer", e["id"]), f"timeline block {e['id']}: its layer no longer exists")
            if e.get("slot") is None:
                if not isinstance(e.get("clip"), dict):
                    return self._tl_report(("own", e["id"]), f"timeline block {e['id']}: it has neither a slot nor a clip")
                return self.transport.launch_clip(li, e["clip"], "now", e.get("transition"), at=clock_beat)
            hit = self.comp.find_slot(e["slot"])
            if hit is None:
                return self._tl_report(("slot", e["id"]), f"timeline block {e['id']}: its slot no longer exists, skipped")
            if hit[1] != li:
                return self._tl_report(("slot-layer", e["id"]), f"timeline block {e['id']}: its slot is on another layer, skipped")
            self.transport.launch_cell(hit[0], li, hit[2], "now", e.get("transition"), at=clock_beat)
        elif kind == "block_end":
            if e.get("followed") or e["layer"] in self._tl_hand:
                return
            li = self._tl_layer_index(e["layer"])
            if li is None:
                return
            self.transport.stop_layer(li, "now", at=clock_beat)
        elif kind == "cue":
            deck, col = e["deck"], e["column"]
            if not (0 <= deck < len(self.comp.decks) and 0 <= col < self.comp.decks[deck].columns):
                return self._tl_report(("cue", e["id"]), f"timeline cue {e['id']}: no such column, skipped")
            for li in range(len(self.comp.layers)):
                if (li, col) in self.comp.decks[deck].slots and not getattr(self.comp.layers[li], "ignore_column", False):
                    self.transport.launch_cell(deck, li, col, "now", e.get("transition"), at=clock_beat)

    def _tl_automation(self):
        pl = self.player
        if not pl.playing:
            return
        memo, skip = self._tl_applied, self._tl_skip_paths()
        for path, v in pl.values_at().items():
            if path in skip:
                continue
            try:
                bank, name = self.comp._control(path)
            except ValueError as ex:
                self._tl_report(("auto", path), f"timeline automation {path}: {ex}")
                continue
            cur = bank.base(name)
            if memo.get(path) == (v, cur):
                continue
            bank.set_base(name, v)
            self._vdirty = True
            memo[path] = (v, bank.base(name))

    # ------------------------------------------------------------------ hand actions (called by the engine)
    def _tl_path_layer(self, path):
        parts = path.split("/") if isinstance(path, str) else []
        try:
            i = int(parts[1]) if parts[0] == "layer" else int(parts[2]) if parts[0] == "clip" else None
            return self.comp.layers[i].uid if i is not None else None
        except (IndexError, ValueError, TypeError):
            return None

    def _tl_skip_paths(self):
        """Control paths no lane may write this frame (the engine: master while blacked out)."""
        return ()

    def _tl_after_set(self, c, record=True):
        """A hand `set` went through: take over the lane, and record it (`record=False`: a blackout is never recorded)."""
        pl = self.player
        if not pl.playing:
            return
        path, v = c.get("path"), c.get("value")
        pl.touched(path, self._tl_path_layer(path))
        if record and pl.rec and isinstance(v, (int, float)):
            pl.record_value(path, float(v), pl.pos)

    def _tl_delay(self, unit):
        """Clock beats from now to the next line of `unit` (what a launch with that unit waits)."""
        st = getattr(self, "_clock_state", None)
        if unit not in _LAUNCH_UNITS or unit == "now" or st is None:
            return 0.0
        u = _unit_beats(unit, st.beats_per_bar, st.phrase_beats)
        return (math.floor((st.beat + 1e-6) / u) + 1.0) * u - st.beat

    def _tl_hand_launch(self, layer_index, deck, column, unit):
        """A hand launch of one cell (or, with no slot there, a clear) on a layer."""
        pl = self.player
        uid = self.comp.layers[layer_index].uid
        if pl.playing:
            self._tl_hand.add(uid)
        if pl.rec and pl.playing:
            at = pl.pos + self._tl_delay(unit)
            slot = self.comp.decks[deck].slots.get((layer_index, column))
            if slot is not None:
                pl.record_launch(uid, slot.uid, at)
            else:
                pl.record_stop(uid, at)

    def _tl_hand_stop(self, layer_index, unit):
        pl = self.player
        uid = self.comp.layers[layer_index].uid
        if pl.playing:
            self._tl_hand.add(uid)
        if pl.rec and pl.playing:
            pl.record_stop(uid, pl.pos + self._tl_delay(unit))

    def _tl_hand_go(self, cued, unit):
        """GO went through; `cued` is the transport's cued map {layer index (text): [deck, column]} from before it."""
        pl = self.player
        if not pl.playing or not cued:
            return
        cells = {int(k): v for k, v in cued.items()}
        for li in cells:
            self._tl_hand.add(self.comp.layers[li].uid)
        if not pl.rec:
            return
        at = pl.pos + self._tl_delay(unit)
        cols = {tuple(v) for v in cells.values()}
        if len(cols) == 1:
            deck, col = next(iter(cols))
            whole = {i for i in range(len(self.comp.layers)) if (i, col) in self.comp.decks[deck].slots}
            if len(cells) >= 2 and set(cells) == whole:
                pl.record_cue(deck, col, at)
                return
        for li, (deck, col) in cells.items():
            slot = self.comp.decks[deck].slots.get((li, col))
            uid = self.comp.layers[li].uid
            if slot is not None:
                pl.record_launch(uid, slot.uid, at)
            else:
                pl.record_stop(uid, at)
