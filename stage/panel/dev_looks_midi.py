"""Dev mock: saved looks, sound presets and MIDI, built on the real pure-Python modules.

`LooksMidiMixin` is mixed into `dev_server.Mock`. Looks and presets are the engine's own `LooksMixin` (stage.looks_engine)
with its file work run inline instead of on a worker, so `look_save`, `look_apply`, `preset_apply`, `look_delete`,
`look_rename`, the live `looks.notice` and `GET /api/looks[/<id>]` behave as in Stage. MIDI is a real
`stage.midi.MidiControl` on the in-memory back end (no mido, no device): a test plays the part of a controller with
`mock.midi_backend.emit(port, "cc", channel, number, value)` after `mock.midi_backend.add_port(name)`, and
`mock.set_midi("memory" | "unavailable" | "none")` switches what the panel sees. Every `midi_*` command, the live
packet's `midi` key and `GET /api/midi` come from that object.
"""
import tempfile
import time
import types
from pathlib import Path

from stage import looks as _lk
from stage import midi as _mi
from stage.looks_engine import LOOK_CMDS, LooksMixin


def _no_mido():
    raise ImportError("No module named 'mido'")


class _View:
    """What `stage.midi.EngineHost` reads from the engine, answered by the mock."""

    def __init__(self, mock):
        self.m = mock
        self.clock = types.SimpleNamespace(attach_midi=lambda mc: None, state=lambda: types.SimpleNamespace(beat_phase=0.0))

    comp = property(lambda s: s.m.comp)
    transport = property(lambda s: s.m.transport)

    def _now(self):
        return time.monotonic()

    def _selection(self):
        return self.m.sel_layer, self.m.sel_cell

    def safety_state(self):
        return dict(blackout=False)

    def _rec_live(self):
        return dict(active=False)


class LooksMidiMixin(LooksMixin):
    def _lm_init(self):
        self._lm_tmp = tempfile.TemporaryDirectory(prefix="stage-dev-")
        self.state_dir = Path(self._lm_tmp.name)
        self._looks_init()
        self.midi, self.midi_backend = None, None
        self.set_midi("memory")

    # ---- MIDI
    def set_midi(self, kind):
        """"memory": a working MIDI object with an in-memory back end. "unavailable": mido is missing. "none": no MIDI object."""
        old, self.midi, self.midi_backend = self.midi, None, None
        if old is not None:
            old.close()
        if kind == "none":
            return
        be = _mi.MemoryBackend() if kind == "memory" else None
        ctl = _mi.MidiControl(self.state_dir, backend=be, now=time.monotonic, threaded=False, rescan_s=0.2, persist=False)
        if kind == "unavailable":
            ctl.input._factory = _no_mido
        ctl.host = _mi.EngineHost(_View(self))
        self.midi_backend, self.midi = be, ctl

    def _midi_emit(self, c):
        try:
            self.dispatch(c)
        except Exception as ex:
            self.err(0, c.get("cmd", "?") if isinstance(c, dict) else "?", ex)

    def lm_frame(self):
        if self.midi is not None:
            self.midi.frame(self._midi_emit, time.monotonic())

    def midi_api(self):
        if self.midi is None:
            return dict(available=False, error="MIDI is not available", install_hint="pip install mido python-rtmidi",
                        settings={}, profiles=[], ports=[], global_bindings=[], targets={}, modes={}, generic_plan={})
        return self.midi.api()

    # ---- looks
    def _post_job(self, fn):
        fn()

    def _look_read_job(self, cid, label, lid, to, mode, adjust):
        try:
            look = self.looks.load(lid)
        except Exception as ex:
            self._err(cid, label, ex)
            return
        self._look_run(label, look, to, mode, adjust)

    def looks_json(self):
        return dict(looks=self.looks.list_looks(), presets=self.looks.list_presets())

    def look_one(self, lid):
        """One look with its summary lines; `_lk.LookError` for an unknown or bad id."""
        return _lk.look_json(self.looks.load(lid))

    # ---- shared hooks
    def lm_dispatch(self, c):
        """Run a looks or MIDI command. False when the command is neither."""
        name = c["cmd"]
        if name in LOOK_CMDS and name != "look_ready":
            getattr(self, "_cmd_" + name)(0, c, None)
            return True
        if name in _mi.MIDI_CMDS:
            if self.midi is None:
                raise ValueError("MIDI is not available (install mido and python-rtmidi, or start without --no-midi)")
            self.midi.command(c)
            return True
        return False

    def lm_live(self):
        midi = self.midi.packet() if self.midi is not None else dict(
            available=False, error="", ports=[], learning=None, setup=None, last=None, clock=False, adjust="live",
            blackout=False, follow_clock="auto", launch_unit="bar", notice=None)
        return dict(looks=self._looks_live(), midi=midi)
