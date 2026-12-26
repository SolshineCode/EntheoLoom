"""MIDI control for Stage: plug in a controller and play.

Adapted from the project root `midi.py` (port scanning and hot-plug, the thread-safe queue, atomic JSON writes,
quarantine of a bad file) and from `control.py` (the learn flow, LED feedback, MIDI clock hand-off), 2026-12-06.
Stage imports nothing from the root program, so those pieces are copied and changed here.

Layers, from the device up:

  * `MidoBackend` / `MemoryBackend`: the only code that touches a MIDI library (`mido` with `python-rtmidi`, both
    optional) or, in tests, memory. A back end lists, opens and closes ports and delivers `(kind, ch, num, val)`.
  * `MidiInput`: opens EVERY input port, rescans every few seconds (a controller plugged in mid-show just works,
    an unplugged one is dropped quietly) and pushes what arrives into an `Inbox`. Nothing here raises into the caller.
  * `Inbox`: thread-safe. Continuous controls (cc, pitch bend) are coalesced to the latest value per control
    (plus the few most recent values, for endless encoders), buttons, program changes and clock bytes are kept
    in order, so a flood of 10,000 messages in one frame costs one frame and loses no button press.
  * `Profile`s: a known controller (chosen by port name) gets default bindings and an LED map. A controller
    nobody knows gets the generic default. All of it only MAPS: no profile ever sends SysEx or any other message
    that changes how the device behaves, so an unverified profile cannot do harm.
  * `MidiStore`: `<state_dir>/midi.json`, versioned, atomic, tolerant on load.
  * `MidiControl`: what the engine owns. Each frame it drains the inbox, turns messages into the same commands the
    panel sends (the engine runs them through its normal command path, so validation, undo, LIVE / NEXT and the
    adjust rules apply unchanged), runs learn and the touch-to-assign setup, follows MIDI clock and paints LEDs.

Target names (the text a binding holds):

  continuous: any control path the model accepts (`layer/2/opacity`, `comp/master`, `clip/0/1/2/fx/0/amount`),
              the relative paths `selected_layer/...` and `selected_clip/...` (they follow the selection),
              and `macro:<0-7>` (the same as `comp/macro<n>`);
  actions:    go cancel drop tap resync nudge+ nudge- blackout undo redo rec adjust_toggle deck_next deck_prev copilot_skip copilot_next
              cue_column:<n> launch_cell:<layer>:<column> stop_layer:<n> select_layer:<n> deck:<n> grid_pad:<n>
              wall_look:<name> (eye mandala mandala_hands sanctuary off: stage.mapping.wall_looks)
              (`grid_pad:<n>` is the n-th cell of the current deck, row by row; the generic default uses it).
"""
import json
import math
import os
import re
import threading
import time
from collections import deque, namedtuple
from dataclasses import dataclass, field
from pathlib import Path

RESCAN_S = 3.0                    # seconds between two scans for hot-plugged ports
MAX_EVENTS = 2048                 # buttons, program changes and clock bytes waiting for the next frame
MAX_VALS = 32                     # recent values kept per continuous control (for endless encoders)
MAX_DRAIN = 8192                  # most messages one frame will look at
MAX_EMIT = 512                    # most commands one frame will send to the engine
LED_HZ = 30                       # LED passes per second at most
LED_PER_PASS = 128                # LED messages per pass at most
LEARN_TIMEOUT_S = 60.0
SETUP_IDLE_S = 30.0
NUDGE_RATE = 0.08                 # the same size as the panel's nudge buttons
DARK = 0.001                      # a master at or below this counts as dark (as in the panel)
GESTURE_GAP_S = 0.75              # a pause this long ends a fader sweep (the next move is a new undo step)
PICKUP_TOL = 0.02
INSTALL_HINT = "pip install mido python-rtmidi"
VERSION = 1

PRESS_KINDS = ("chanpress", "polypress")          # aftertouch: only the player (stage.player) reads it, no binding does
KINDS = ("note_on", "note_off", "cc", "pitchbend", "chanpress", "polypress", "program", "clock", "start", "stop", "continue", "songpos")
CLOCK_KINDS = ("clock", "start", "stop", "continue", "songpos")
CONTINUOUS_KINDS = ("cc", "pitchbend", "songpos") + PRESS_KINDS
FOLLOW = ("auto", "never")
from .clock import LAUNCH_UNITS as UNITS     # noqa: E402  (one list of launch units for the whole program)
LAUNCH_UNITS = UNITS + ("panel",)       # the `launch_unit` setting: a fixed unit, or "panel" = follow the engine's own launch unit
CURVES = ("linear", "fine")
ENCODINGS = ("auto", "twos", "offset64")
VALUE_MODES = ("abs", "rel")
BUTTON_MODES = ("momentary", "toggle", "trigger")
MIDI_CMDS = frozenset(["midi_learn", "midi_unbind", "midi_clear", "midi_reset", "midi_setup", "midi_setup_skip",
                       "midi_setup_back", "midi_setup_done", "midi_settings", "midi_edit"])

Msg = namedtuple("Msg", "port kind ch num val t vals")
Ctl = namedtuple("Ctl", "lo hi base wrap")


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


# ================================================================== port names
def port_key(name):
    """A port name without the part that changes between USB sockets (the trailing index, the ALSA client numbers):
    "APC mini mk2 1" and "APC mini mk2 0" are the same controller."""
    if not isinstance(name, str):
        return ""
    s = name.strip().lower()
    if ":" in s:
        s = s.split(":", 1)[0]
    s = re.sub(r"\s+\d+$", "", s).strip()
    return s[:64]


_IGNORED = (re.compile(r"(?<![a-z0-9])daw(?![a-z0-9])"), re.compile(r"midi through"), re.compile(r"gs wavetable"))


def is_ignored_port(name):
    """Ports Stage never opens: a controller's DAW port (another program owns it), the system synth and loopbacks that
    only exist for other software."""
    s = name.lower() if isinstance(name, str) else ""
    return any(r.search(s) for r in _IGNORED)


# ================================================================== message inbox
def _clean_message(port, kind, ch, num, val):
    """(port, kind, ch, num, val) as plain ints, or None for anything that is not a MIDI message."""
    if not isinstance(port, str) or not port or kind not in KINDS:
        return None
    if kind in CLOCK_KINDS:
        ch, num = 0, 0
    elif not _is_int(ch) or not 0 <= ch <= 15:
        return None
    if kind in ("clock", "start", "stop", "continue"):
        return port, kind, 0, 0, 0
    if kind in ("pitchbend", "chanpress"):
        num = 0
    elif not _is_int(num) or not 0 <= num <= 127:
        if kind != "songpos":
            return None
        num = 0
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    if not math.isfinite(val):
        return None
    top = 16383 if kind in ("pitchbend", "songpos") else 127
    val = int(_clamp(round(val), 0, top))
    if kind == "note_on" and val == 0:
        kind = "note_off"
    if kind == "note_off":
        val = 0
    return port, kind, ch, num, val


class Inbox:
    """Where the device threads put what arrives and the render thread takes it from. See the module text."""

    def __init__(self):
        self._lock = threading.Lock()
        self._events = deque()
        self._cont = {}                 # (port, kind, ch, num) -> [latest value, t, deque of recent values]
        self.dropped = 0

    def push(self, port, kind, ch, num, val, t):
        """One message. Never raises: anything that is not a plain MIDI message is dropped."""
        try:
            m = _clean_message(port, kind, ch, num, val)
            if m is None:
                return False
            port, kind, ch, num, val = m
            t = float(t)
            with self._lock:
                if kind in CONTINUOUS_KINDS:
                    key = (port, kind, ch, num)
                    slot = self._cont.get(key)
                    if slot is None:
                        self._cont[key] = [val, t, deque([val], maxlen=MAX_VALS)]
                    else:
                        slot[0], slot[1] = val, t
                        slot[2].append(val)
                else:
                    if len(self._events) >= MAX_EVENTS:
                        self._events.popleft()
                        self.dropped += 1
                    self._events.append(Msg(port, kind, ch, num, val, t, (val,)))
            return True
        except Exception:
            return False

    def drain(self):
        """Everything since the last call: buttons and clock in arrival order, then one message per continuous control
        carrying its latest value and its few most recent ones."""
        with self._lock:
            events, cont = list(self._events), self._cont
            self._events.clear()
            self._cont = {}
        out = events
        for (port, kind, ch, num), (val, t, vals) in cont.items():
            out.append(Msg(port, kind, ch, num, val, t, tuple(vals)))
        return out[:MAX_DRAIN]


# ================================================================== back ends
class MidoBackend:
    """The real back end: `mido` with `python-rtmidi`. Raises ImportError (or the library's own error) when they are
    not installed or no MIDI driver loads; `MidiInput` turns that into a plain message."""

    def __init__(self):
        import mido
        self.mido = mido
        mido.get_input_names()                      # forces the rtmidi backend to load

    def input_names(self):
        return list(dict.fromkeys(self.mido.get_input_names()))

    def output_names(self):
        return list(dict.fromkeys(self.mido.get_output_names()))

    def open_input(self, name, callback):
        def cb(m):
            try:
                r = self._convert(m)
                if r is not None:
                    callback(*r)
            except Exception:
                pass
        return self.mido.open_input(name, callback=cb)

    def open_output(self, name):
        return _MidoOut(self.mido, self.mido.open_output(name))

    @staticmethod
    def _convert(m):
        t = m.type
        if t == "control_change":
            return "cc", m.channel, m.control, m.value
        if t == "note_on":
            return ("note_on" if m.velocity > 0 else "note_off"), m.channel, m.note, m.velocity
        if t == "note_off":
            return "note_off", m.channel, m.note, 0
        if t == "pitchwheel":
            return "pitchbend", m.channel, 0, m.pitch + 8192
        if t == "aftertouch":
            return "chanpress", m.channel, 0, m.value
        if t == "polytouch":
            return "polypress", m.channel, m.note, m.value
        if t == "program_change":
            return "program", m.channel, m.program, 0
        if t in ("clock", "start", "stop", "continue"):
            return t, 0, 0, 0
        if t == "songpos":
            return "songpos", 0, 0, m.pos
        return None                                 # sysex, active sensing: not used


class _MidoOut:
    def __init__(self, mido, port):
        self._mido, self._port = mido, port

    def send(self, kind, ch, num, val):
        if kind == "note_on":
            self._port.send(self._mido.Message("note_on", channel=ch, note=num, velocity=val))
        elif kind == "note_off":
            self._port.send(self._mido.Message("note_off", channel=ch, note=num, velocity=0))
        elif kind == "cc":
            self._port.send(self._mido.Message("control_change", channel=ch, control=num, value=val))
        else:
            raise ValueError(f"Stage never sends {kind!r} to a controller")

    def close(self):
        self._port.close()


class _Boom(int):
    def __float__(self):
        raise RuntimeError("bad value")

    def __index__(self):
        raise RuntimeError("bad value")


class MemoryBackend:
    """A back end made of memory: for tests, and for trying Stage with no controller. `emit` plays the part of a device."""

    def __init__(self):
        self._ports = []                            # names, in the order they were plugged in
        self._ins = {}                              # name -> open input handle
        self._outs = {}
        self.outputs_open = []
        self.out_log = {}                           # name -> [(kind, ch, num, val), ...] sent to that output
        self.fail_open, self.fail_list, self.fail_send = set(), False, False
        self._boom = set()

    # ---- the world
    def add_port(self, name):
        if name not in self._ports:
            self._ports.append(name)

    def remove_port(self, name):
        if name in self._ports:
            self._ports.remove(name)
        h = self._ins.pop(name, None)
        if h is not None:
            h.closed = True
        if name in self.outputs_open:
            self.outputs_open.remove(name)
        h = self._outs.pop(name, None)
        if h is not None:
            h.closed = True

    def raise_in_callback(self, name):
        self._boom.add(name)

    def emit(self, name, kind, ch, num, val):
        h = self._ins.get(name) if isinstance(name, str) else None
        if h is None or h.closed:
            return
        if name in self._boom:
            self._boom.discard(name)
            val = _Boom(5)
        h.callback(kind, ch, num, val)

    # ---- the back end interface
    def input_names(self):
        if self.fail_list:
            raise OSError("cannot list ports")
        return list(self._ports)

    def output_names(self):
        if self.fail_list:
            raise OSError("cannot list ports")
        return list(self._ports)

    def open_input(self, name, callback):
        if name in self.fail_open or name not in self._ports:
            raise OSError(f"cannot open {name}")
        h = _MemIn(callback)
        self._ins[name] = h
        return h

    def open_output(self, name):
        if name in self.fail_open or name not in self._ports:
            raise OSError(f"cannot open {name}")
        h = _MemOut(self, name)
        self._outs[name] = h
        if name not in self.outputs_open:
            self.outputs_open.append(name)
        self.out_log.setdefault(name, [])
        return h


class _MemIn:
    def __init__(self, callback):
        self.callback, self.closed = callback, False

    def close(self):
        self.closed = True


class _MemOut:
    def __init__(self, be, name):
        self.be, self.name, self.closed = be, name, False

    def send(self, kind, ch, num, val):
        if self.closed or self.be.fail_send:
            raise OSError("output is gone")
        self.be.out_log[self.name].append((kind, ch, num, val))

    def close(self):
        self.closed = True


# ================================================================== the device layer
class MidiInput:
    """Opens every MIDI input port, keeps rescanning, never raises. `drain()` hands over what arrived.

    With `threaded=False` nothing runs by itself: the caller calls `scan()` (MidiControl does, every RESCAN_S of its own
    clock), which is what the tests use."""

    def __init__(self, backend=None, now=time.monotonic, rescan_s=RESCAN_S, threaded=True, wants_output=None,
                 backend_factory=None):
        self._backend = backend
        self._factory = backend_factory or MidoBackend
        self._now = now
        self.rescan_s = float(rescan_s)
        self.wants_output = wants_output
        self.inbox = Inbox()
        self.available = backend is not None
        self.error = ""
        self._lock = threading.RLock()
        self._ins, self._outs, self._order, self._fresh = {}, {}, [], set()
        self._stop = threading.Event()
        self._thread = None
        if threaded:
            self._thread = threading.Thread(target=self._run, name="stage-midi-scan", daemon=True)
            self._thread.start()

    # ---- ports
    def _backend_or_none(self):
        if self._backend is None:
            try:
                self._backend = self._factory()
                self.available, self.error = True, ""
            except Exception as ex:
                self.available = False
                self.error = f"MIDI input is off ({type(ex).__name__}: {ex}). To use MIDI controllers install: {INSTALL_HINT}"[:240]
                return None
        return self._backend

    def scan(self):
        """One pass: open new ports, drop vanished ones, open LED outputs. Never raises."""
        try:
            with self._lock:
                be = self._backend_or_none()
                if be is None:
                    return
                try:
                    names = [n for n in dict.fromkeys(be.input_names()) if not is_ignored_port(n)]
                except Exception as ex:
                    self.error = f"could not list MIDI ports: {type(ex).__name__}"[:160]
                    return
                self.error = ""
                for name in [n for n in self._ins if n not in names]:           # unplugged
                    self._close(self._ins.pop(name, None))
                    self._close(self._outs.pop(name, None))
                for name in names:
                    if name not in self._ins:
                        try:
                            self._ins[name] = be.open_input(name, self._make_cb(name))
                        except Exception:
                            continue                                            # busy or vanished: retry next scan
                        if name not in self._order:
                            self._order.append(name)
                self._scan_outputs(be, names)
        except Exception as ex:
            self.error = f"{type(ex).__name__}: {ex}"[:160]

    def _make_cb(self, name):
        def cb(kind, ch, num, val):
            try:
                self.inbox.push(name, kind, ch, num, val, self._now())
            except Exception:
                pass
        return cb

    def _scan_outputs(self, be, names):
        if self.wants_output is None:
            return
        try:
            outs = be.output_names()
        except Exception:
            return
        for name in names:
            if name in self._outs or name not in self._ins:
                continue
            try:
                if not self.wants_output(name):
                    continue
            except Exception:
                continue
            match = name if name in outs else next((o for o in outs if port_key(o) == port_key(name)
                                                    and not is_ignored_port(o)), None)
            if match is None:
                continue
            try:
                self._outs[name] = be.open_output(match)
                self._fresh.add(name)
            except Exception:
                pass

    @staticmethod
    def _close(h):
        try:
            if h is not None:
                h.close()
        except Exception:
            pass

    def ports(self):
        with self._lock:
            return [dict(name=n, connected=n in self._ins) for n in self._order]

    def has_output(self, name):
        with self._lock:
            return name in self._outs

    def pop_fresh(self):
        """Names of ports whose LED output was opened since the last call (they need a full repaint)."""
        with self._lock:
            out, self._fresh = sorted(self._fresh), set()
        return out

    def drain(self):
        return self.inbox.drain()

    def send(self, port, kind, ch, num, val):
        """One message to a controller's LED output. False when there is no output or it failed (a failed output is
        dropped and reopened by the next scan)."""
        with self._lock:
            h = self._outs.get(port)
        if h is None:
            return False
        try:
            h.send(kind, ch, num, val)
            return True
        except Exception:
            with self._lock:
                if self._outs.get(port) is h:
                    del self._outs[port]
            self._close(h)
            return False

    def _run(self):
        while not self._stop.is_set():
            self.scan()
            self._stop.wait(self.rescan_s)

    def close(self):
        self._stop.set()
        t, self._thread = self._thread, None
        if t is not None and t is not threading.current_thread():
            t.join(timeout=2)
        with self._lock:
            ins, outs = list(self._ins.values()), list(self._outs.values())
            self._ins, self._outs = {}, {}
        for h in ins + outs:
            self._close(h)


# ================================================================== LED output
class LedOut:
    """Keeps what a controller's LEDs show and sends only the difference: at most LED_HZ passes a second and at most
    `per_pass` messages in a pass (the rest follows in the next pass). `send(key, value)` returns False or raises when
    the device is gone; the pass then stops and is tried again later."""

    def __init__(self, send, now=time.monotonic, hz=LED_HZ, per_pass=LED_PER_PASS):
        self._send, self._now = send, now
        self.interval = 1.0 / hz
        self.per_pass = int(per_pass)
        self._want, self._sent = {}, {}
        self._last = -math.inf
        self.passes = 0

    def update(self, desired):
        self._want = desired

    def reset(self, port=None):
        """Forget what the device shows (it was just plugged in): everything is sent again."""
        if port is None:
            self._sent = {}
        else:
            self._sent = {k: v for k, v in self._sent.items() if not (isinstance(k, tuple) and k and k[0] == port)}

    def flush(self):
        t = self._now()
        if t - self._last < self.interval:
            return 0
        self._last = t
        n = 0
        for k, v in list(self._want.items()):
            if self._sent.get(k) == v:
                continue
            if n >= self.per_pass:
                break
            try:
                ok = self._send(k, v) is not False
            except Exception:
                ok = False
            if not ok:
                break
            self._sent[k] = v
            n += 1
        self.passes += 1
        return n


# ================================================================== message helpers
def decode_relative(v, enc):
    """The step an endless encoder's value means. "twos": 1..63 up, 127..65 down. "offset64": 64 is zero, above is up."""
    if enc == "offset64":
        return v - 64
    if v == 0:
        return 0
    return v if v < 64 else v - 128


class RelativeDetector:
    """Works out from the first few values whether an encoder sends two's complement (1, 127) or offset 64 (65, 63).
    An encoding given by hand (`enc` "twos" or "offset64") is never second-guessed."""

    DECIDE = 4

    def __init__(self, enc=None):
        self.fixed = enc if enc in ("twos", "offset64") else None
        self._twos = self._off = 0
        self._best = self.fixed or "twos"

    @property
    def enc(self):
        return self.fixed or self._best

    def feed(self, v):
        if self.fixed is None and abs(self._twos - self._off) < self.DECIDE:
            if 1 <= v <= 20 or 108 <= v <= 127:
                self._twos += 1
            elif 44 <= v <= 84:
                self._off += 1
            if self._twos != self._off:
                self._best = "twos" if self._twos > self._off else "offset64"
        return decode_relative(v, self.enc)


def apply_curve(x, curve="linear", lo=0.0, hi=1.0):
    """0..1 in -> 0..1 out: the response curve, then the range lo..hi (lo above hi inverts)."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(x):
        return 0.0
    x = _clamp(x, 0.0, 1.0)
    if curve == "fine":
        x = x * x                                    # slow near zero, full at the top
    return lo + x * (hi - lo)


class Pickup:
    """Soft takeover: a control does not move until the knob passes the value it is already at."""

    def __init__(self, tol=PICKUP_TOL):
        self.tol, self.picked, self.prev, self.last = tol, False, None, None

    def accept(self, m, cur):
        """`m` is where the knob is now, `cur` where the control is, both 0..1. True when the control should follow."""
        if self.picked and self.last is not None and abs(cur - self.last) > self.tol:
            self.picked, self.prev = False, self.last          # someone else moved it: pick up again
        if not self.picked:
            if abs(m - cur) <= self.tol or (self.prev is not None and (self.prev - cur) * (m - cur) <= 0):
                self.picked = True
        self.prev = m
        if self.picked:
            self.last = m
            return True
        return False


# ================================================================== targets
_IDX = r"(?:0|[1-9][0-9]{0,2})"
_REST = r"(?:fx/" + _IDX + r"/)?(?:(?:sel|motion|gen)/)?[a-z][a-z0-9_]{0,31}"
from .mapping import wall_looks as _wall_looks      # names only, nothing heavy

_PATHS = (re.compile(r"comp/[a-z][a-z0-9_]{0,31}"), re.compile(r"layer/" + _IDX + r"/" + _REST),
          re.compile(r"clip/" + _IDX + "/" + _IDX + "/" + _IDX + "/" + _REST),
          re.compile(r"selected_layer/" + _REST), re.compile(r"selected_clip/" + _REST))
_N = r"(?:0|[1-9][0-9]?)"
_ACTIONS = ("go", "cancel", "tap", "resync", "nudge+", "nudge-", "blackout", "undo", "redo", "rec", "adjust_toggle",
            "deck_next", "deck_prev", "copilot_skip", "copilot_next", "drop", "link")
_ACTION_RES = (re.compile(r"cue_column:" + _N), re.compile(r"launch_cell:" + _N + ":" + _N), re.compile(r"stop_layer:" + _N),
               re.compile(r"select_layer:" + _N), re.compile(r"deck:" + _N), re.compile(r"figures_key:[0-9]"), re.compile("wall_look:(?:" + "|".join(_wall_looks.NAMES) + ")"), re.compile(r"grid_pad:(?:0|[1-9][0-9]{0,2})"))
_MACRO = re.compile(r"macro:[0-7]")


def target_kind(t):
    """"continuous", "action" or None for a text that is not a target."""
    if not isinstance(t, str) or not t or len(t) > 96:
        return None
    if _MACRO.fullmatch(t) or any(r.fullmatch(t) for r in _PATHS):
        return "continuous"
    if t in _ACTIONS or any(r.fullmatch(t) for r in _ACTION_RES):
        return "action"
    return None


def valid_target(t):
    return target_kind(t) is not None


def target_label(t):
    if t == "comp/master":
        return "Master"
    if t == "comp/crossfade":
        return "Crossfader"
    if t.startswith("comp/fairy_"):
        from .mapping.fairies import CONTROLS
        name = next((c[4] for c in CONTROLS if "comp/" + c[0] == t), None)
        if name:
            return name if t == "comp/fairy_on" else f"Fairies: {name.lower()}"
    if t.startswith("comp/room_"):
        from .mapping.room import CONTROLS
        name = next((c[4] for c in CONTROLS if "comp/" + c[0] == t), None)
        if name:
            return name if t == "comp/room_on" else f"Room look: {name.lower()}"
    m = re.fullmatch(r"layer/(\d+)/opacity", t)
    if m:
        return f"Layer {int(m.group(1)) + 1} opacity"
    m = re.fullmatch(r"comp/macro(\d)", t) or re.fullmatch(r"macro:(\d)", t)
    if m:
        return f"Macro {int(m.group(1)) + 1}"
    m = re.fullmatch(r"selected_clip/(gen/)?([a-z][a-z0-9_]*)", t)
    if m:                                       # both have speed, x, y and scale: the label must tell them apart
        return f"Selected clip{' generator' if m.group(1) else ''}: {m.group(2)}"
    m = re.fullmatch(r"launch_cell:(\d+):(\d+)", t)
    if m:
        return f"Clip: layer {int(m.group(1)) + 1}, column {int(m.group(2)) + 1}"
    if t.startswith("wall_look:"):
        return "Wall look: " + _wall_looks.LOOKS[t[10:]].label if t[10:] in _wall_looks.LOOKS else t
    if t.startswith("figures_key:"):                 # a rule of a scene of figures that waits for this key (stage.play.moments)
        return f"Figures: key {t[-1]}"
    return {"go": "GO", "cancel": "CANCEL", "tap": "TAP", "blackout": "BLACKOUT", "copilot_skip": "Co-pilot: skip",
            "copilot_next": "Co-pilot: next idea", "link": "Ableton Link on / off"}.get(t, t)


# ================================================================== bindings
def default_mode(typ, target):
    if target_kind(target) == "continuous":
        return "abs" if typ in ("cc", "pitchbend") else "momentary"
    return "momentary" if target in ("nudge+", "nudge-") else "trigger"


def clean_binding(d):
    """A normal-form copy of one binding dict, or None when it is malformed."""
    try:
        if not isinstance(d, dict):
            return None
        typ, target = d.get("type"), d.get("target")
        if typ not in ("note", "cc", "pitchbend", "program") or not valid_target(target):
            return None
        num = 0 if typ == "pitchbend" else d.get("num")
        if not _is_int(num) or not 0 <= num <= 127:
            return None
        ch = d.get("ch", "any")
        ch = "any" if ch is None else ch
        if ch != "any" and (not _is_int(ch) or not 0 <= ch <= 15):
            return None
        port = d.get("port", "any")
        port = port_key(port) if isinstance(port, str) and port not in ("", "any") else "any"
        mode = d.get("mode")
        if mode not in VALUE_MODES + BUTTON_MODES:
            mode = default_mode(typ, target)
        curve = d.get("curve") if d.get("curve") in CURVES else "linear"
        enc = d.get("enc") if d.get("enc") in ENCODINGS else "auto"

        def num_field(k, lo, hi, dflt):
            v = d.get(k, dflt)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                return dflt
            return float(_clamp(v, lo, hi))
        return dict(port=port, type=typ, ch=ch, num=num, target=target, mode=mode, pickup=bool(d.get("pickup", True)),
                    curve=curve, lo=num_field("lo", 0.0, 1.0, 0.0), hi=num_field("hi", 0.0, 1.0, 1.0), enc=enc,
                    step=num_field("step", 0.0005, 0.5, 0.01))
    except Exception:
        return None


def binding_id(b):
    """One source (port, type, channel, number) has one binding; this text names that source."""
    return f"{b.get('port') or 'any'}|{b.get('type')}|{b.get('ch', 'any') if b.get('ch') is not None else 'any'}|{b.get('num', 0)}"


def _overlap(a, b):
    return (a["type"] == b["type"] and a["num"] == b["num"]
            and (a["ch"] == b["ch"] or "any" in (a["ch"], b["ch"])))


def B(typ, num, target, ch="any", **opts):
    return dict(type=typ, num=num, target=target, ch=ch, **opts)


# ================================================================== profiles
@dataclass(frozen=True)
class LedSpec:
    """How to light a controller. Everything here is a plain note or CC message; there is no SysEx.

    channel: the MIDI channel pad notes are sent on (on the APC mini mk2 the channel also sets pad brightness).
    colors: pad colour (a velocity) for each state: empty filled cued pending pending_off playing on off.
    rgb_note_max: notes below this are RGB pads (colors); notes at or above are single colour buttons (button_colors).
    cc_buttons: buttons bound as CC are lit with a CC message of the same number (the Launchpad's round buttons).
    echo: continuous CC bindings send their value back (a ring around an encoder follows the control)."""
    channel: int = 0
    colors: dict = field(default_factory=dict)
    rgb_note_max: int = 128
    button_channel: int = 0
    button_colors: dict = field(default_factory=lambda: dict(on=127, off=0))
    cc_buttons: bool = False
    echo: bool = False


@dataclass(frozen=True)
class Profile:
    id: str
    label: str
    match: tuple
    confidence: str                  # "verified" | "unverified" | "generic"
    basis: str                       # where the numbers come from, in plain words
    notes: str
    bindings: tuple
    led: object = None
    exclude: tuple = ()

    def matches(self, lowered):
        return any(re.search(p, lowered) for p in self.match) and not any(re.search(p, lowered) for p in self.exclude)


_ACTIONS8 = ["go", "cancel", "tap", "resync", "blackout", "undo", "deck_prev", "deck_next"]
_CLIP_CONTROLS = ["speed", "scale", "x", "y", "rotate", "opacity"]
_MEM = ("UNVERIFIED: note and CC numbers are from memory of the maker's MIDI implementation chart and the project's "
        "root midi.py (community references), not checked against a device or a document in research/.")


def _generic_bindings():
    b = []
    for n in range(1, 9):                                           # cc 1..8 -> layers 1..8, cc 7 is the master
        b.append(B("cc", n, "comp/master" if n == 7 else f"layer/{n - 1}/opacity"))
    for n in range(36, 100):                                        # notes 36 up -> the grid, row by row (GM drum pads)
        b.append(B("note", n, f"grid_pad:{n - 36}"))
    return b


def _apc_mini_bindings():
    b = [B("cc", 48 + i, f"layer/{i}/opacity") for i in range(8)] + [B("cc", 56, "comp/master")]
    for l in range(6):
        for c in range(8):
            b.append(B("note", 8 * l + c, f"launch_cell:{l}:{c}"))
    for i, a in enumerate(_ACTIONS8):
        b.append(B("note", 48 + i, a, mode="momentary" if a.startswith("nudge") else "trigger"))
    for c in range(8):
        b.append(B("note", 56 + c, f"cue_column:{c}"))
    for i in range(8):
        b.append(B("note", 100 + i, f"select_layer:{i}"))
        b.append(B("note", 112 + i, f"stop_layer:{i}"))
    return b


def _apc40_bindings():
    b = [B("cc", 7, f"layer/{i}/opacity", ch=i) for i in range(8)]
    b += [B("cc", 14, "comp/master"), B("cc", 15, "comp/crossfade")]
    b += [B("cc", 48 + i, f"comp/macro{i}") for i in range(8)]
    b += [B("cc", 16 + i, f"selected_clip/{n}") for i, n in enumerate(["speed", "scale", "x", "y", "rotate", "opacity", "scrub"])]
    for t in range(8):                                              # clip launch: one channel per track, five rows
        for row in range(5):
            b.append(B("note", 53 + row, f"launch_cell:{t}:{row}", ch=t))
    b += [B("note", 82 + r, f"cue_column:{r}") for r in range(5)]
    b += [B("note", 91, "go"), B("note", 92, "cancel"), B("note", 99, "tap"), B("note", 81, "blackout"),
          B("note", 100, "nudge+", mode="momentary"), B("note", 101, "nudge-", mode="momentary"),
          B("note", 98, "resync")]
    return b


def _launchpad_bindings():
    b = []
    for l in range(6):
        for c in range(8):
            b.append(B("note", 11 + 10 * l + c, f"launch_cell:{l}:{c}"))
    for i, a in enumerate(_ACTIONS8):
        b.append(B("note", 71 + i, a, mode="momentary" if a.startswith("nudge") else "trigger"))
    for c in range(8):
        b.append(B("note", 81 + c, f"cue_column:{c}"))
    for i in range(8):                                              # round buttons: CC in programmer layout, notes hedged
        for typ in ("cc", "note"):
            b.append(B(typ, 91 + i, f"select_layer:{i}"))
            b.append(B(typ, 10 * (i + 1) + 9, f"stop_layer:{i}"))
    return b


def _lcxl_bindings():
    b = [B("cc", 77 + i, f"layer/{i}/opacity") for i in range(7)] + [B("cc", 84, "comp/master")]
    b += [B("cc", 13 + i, f"comp/macro{i}") for i in range(8)]
    b += [B("cc", 29 + i, f"selected_clip/{n}") for i, n in enumerate(_CLIP_CONTROLS)]
    b += [B("cc", 35, "selected_layer/opacity"), B("cc", 36, "comp/crossfade"),
          B("cc", 49, "selected_layer/fx/0/amount"), B("cc", 50, "selected_clip/fx/0/amount")]
    for i, n in enumerate([41, 42, 43, 44, 57, 58, 59, 60]):
        b.append(B("note", n, f"cue_column:{i}"))
    for i, n in enumerate([73, 74, 75, 76, 89, 90, 91, 92]):
        b.append(B("note", n, _ACTIONS8[i], mode="momentary" if _ACTIONS8[i].startswith("nudge") else "trigger"))
    return b


def _twister_bindings():
    b = [B("cc", i, f"layer/{i}/opacity", ch=0) for i in range(4)]
    b += [B("cc", 4 + i, f"comp/macro{i}", ch=0) for i in range(4)]
    b += [B("cc", 8, "comp/master", ch=0), B("cc", 9, "comp/crossfade", ch=0)]
    b += [B("cc", 10 + i, f"selected_clip/{n}", ch=0) for i, n in enumerate(_CLIP_CONTROLS)]
    b += [B("cc", i, f"select_layer:{i}", ch=1) for i in range(4)]
    b += [B("cc", 4 + i, f"cue_column:{i}", ch=1) for i in range(4)]
    b += [B("cc", 8 + i, a, ch=1) for i, a in enumerate(_ACTIONS8)]
    return b


def _nano2_bindings():
    b = [B("cc", i, f"layer/{i}/opacity") for i in range(8)]
    b += [B("cc", 16 + i, f"comp/macro{i}") for i in range(8)]
    b += [B("cc", 32 + i, f"select_layer:{i}") for i in range(8)]
    b += [B("cc", 48 + i, f"stop_layer:{i}") for i in range(8)]
    b += [B("cc", 64 + i, f"cue_column:{i}") for i in range(8)]
    for n, t in ((41, "go"), (42, "cancel"), (45, "blackout"), (43, "undo"), (44, "redo"), (46, "tap"),
                 (58, "deck_prev"), (59, "deck_next"), (60, "resync")):
        b.append(B("cc", n, t))
    b += [B("cc", 61, "nudge-", mode="momentary"), B("cc", 62, "nudge+", mode="momentary")]
    return b


def _lpd8_bindings():
    b = [B("cc", 1 + i, f"layer/{i}/opacity") for i in range(4)]
    b += [B("cc", 5, "comp/master"), B("cc", 6, "comp/crossfade"), B("cc", 7, "selected_clip/speed"),
          B("cc", 8, "selected_clip/scale")]
    b += [B("note", 36, "go"), B("note", 37, "cancel"), B("note", 38, "tap"), B("note", 39, "blackout")]
    b += [B("note", 40 + i, f"cue_column:{i}") for i in range(4)]
    return b


def _keyboard_bindings():
    b = _generic_bindings()
    b.append(B("pitchbend", 0, "comp/crossfade"))
    b.append(B("cc", 64, "go"))                                     # sustain pedal
    b += [B("note", 24 + i, a) for i, a in enumerate(_ACTIONS8)]    # the two lowest octave C..G notes
    b += [B("program", i, f"deck:{i}") for i in range(8)]
    return b


_PAD_PALETTE = dict(empty=0, filled=1, cued=45, pending=13, pending_off=1, playing=9, on=3, off=0)
_APC_LED = LedSpec(channel=6, colors=dict(_PAD_PALETTE), rgb_note_max=64, button_channel=0, button_colors=dict(on=1, off=0))
_LP_LED = LedSpec(channel=0, colors=dict(_PAD_PALETTE), rgb_note_max=128, button_channel=0, cc_buttons=True,
                  button_colors=dict(on=3, off=0))
_TWISTER_LED = LedSpec(channel=0, colors=dict(_PAD_PALETTE), rgb_note_max=0, button_channel=0, echo=True,
                       button_colors=dict(on=127, off=0))


def _make_profiles():
    ps = [
        Profile("apc_mini_mk2", "Akai APC mini mk2", (r"apc\s*mini\s*mk\s*(?:2|ii)\b",), "unverified",
                _MEM + " LED colours are palette indices from memory; pad brightness is the channel (6 = full).",
                "Faders 1-8 = layer opacity, fader 9 = master. Pad rows 1-6 (from the bottom) = clips of layers 1-6, "
                "row 7 = GO CANCEL TAP RESYNC BLACKOUT UNDO DECK-PREV DECK-NEXT, row 8 = cue column 1-8. Track buttons select "
                "a layer, scene buttons stop a layer. Works as shipped (no mode message needed).",
                tuple(_apc_mini_bindings()), led=_APC_LED),
        Profile("apc40_mk2", "Akai APC40 mk2", (r"apc\s*40\s*mk\s*(?:2|ii)\b",), "unverified",
                _MEM + " The 8x5 clip grid and five scene buttons are described on the Ableton page cited in "
                "research/vj_survey_2026-12/06_control_sync_cueing.md; the note numbers are not.",
                "Generic mode only (the controller's power-on mode): track faders, master, crossfader, knobs, clip grid "
                "(5 rows x 8 tracks). No LEDs: lighting it needs the mode-introduction SysEx, which Stage never sends.",
                tuple(_apc40_bindings())),
        Profile("launchpad", "Novation Launchpad (Mini mk3 / X / Pro mk3)",
                (r"launchpad\s*(?:x|mini\s*(?:\[?mk\s*3\]?)|pro\s*(?:\[?mk\s*3\]?))", r"(?<![a-z0-9])lp(?:x|minimk3|promk3)(?![a-z0-9])"),
                "unverified", _MEM,
                "Programmer layout (pads are notes 11-88, bottom-left 11). Stage does NOT send the SysEx that selects "
                "Programmer mode: put the device in Programmer mode yourself (Novation Components, or the device's layout "
                "buttons). The DAW port is ignored. Pad rows 1-6 = clips, row 7 = actions, row 8 = cue column; top round "
                "buttons select a layer, right column buttons stop a layer.",
                tuple(_launchpad_bindings()), led=_LP_LED),
        Profile("launch_control_xl", "Novation Launch Control XL", (r"launch\s*control\s*xl",), "unverified", _MEM,
                "Any channel (factory templates use different ones). Faders 1-7 = layer opacity, fader 8 = master, knob row 1 = "
                "macros, row 2 = selected clip, row 3 = first effect amounts. Focus buttons cue a column, control buttons = "
                "GO CANCEL TAP RESYNC BLACKOUT UNDO DECK-PREV DECK-NEXT. No LEDs (the template channel is unknown).",
                tuple(_lcxl_bindings())),
        Profile("midi_fighter_twister", "DJ TechTools MIDI Fighter Twister", (r"midi\s*fighter\s*twister", r"\btwister\b"),
                "unverified", _MEM + " The 4 banks, side bank buttons and 11-LED ring are described in research/"
                "vj_survey_2026-12/06_control_sync_cueing.md (cycling74 article); the CC numbers are not.",
                "Bank 1 only, factory CC layout (encoders CC 0-15 on channel 1, pushes CC 0-15 on channel 2). Absolute "
                "mode; if the encoders were set to relative in the Twister utility, set the binding mode to rel. The ring "
                "follows each bound control (the value is sent back).",
                tuple(_twister_bindings()), led=_TWISTER_LED),
        Profile("nanokontrol2", "Korg nanoKONTROL2", (r"nanokontrol\s*2",), "unverified", _MEM,
                "Factory CC scene: faders CC 0-7 = layer opacity, knobs CC 16-23 = macros, S buttons select a layer, M buttons "
                "stop a layer, R buttons cue a column, transport keys = GO CANCEL BLACKOUT UNDO REDO TAP, track keys = deck "
                "prev / next. No LEDs (its LEDs are internal unless switched to external).",
                tuple(_nano2_bindings())),
        Profile("lpd8", "Akai LPD8 (mk1)", (r"lpd8(?!\s*mk\s*(?:2|ii))",), "unverified", _MEM,
                "Factory program 1: pads notes 36-43, knobs CC 1-8. The LPD8 mk2 is not matched (its factory notes differ "
                "in my memory): it gets the generic default.",
                tuple(_lpd8_bindings())),
        Profile("keyboard", "MIDI keyboard", (r"keyboard", r"keystation", r"launchkey", r"mpk", r"oxygen", r"microkey",
                                              r"minilab", r"keylab", r"vmini"), "unverified",
                "The generic default plus keyboard conventions (sustain pedal, pitch wheel, program change): the General MIDI "
                "drum-pad note 36 and the CC numbers are conventions, not a maker's document in research/.",
                "Generic default (cc 1-8 layers, notes 36+ = clip grid) plus: pitch wheel = crossfader, sustain = GO, "
                "program change 0-7 = deck, notes 24-31 = GO CANCEL TAP RESYNC BLACKOUT UNDO DECK-PREV DECK-NEXT.",
                tuple(_keyboard_bindings())),
        Profile("instrument", "Instrument (Play along)", (r"\borba\b", r"\bartiphon\b"), "unverified",
                "The name alone: the maker's MIDI table could not be read, and nothing was tried with a real one.",
                "Played, not used as a controller: its notes launch nothing. Choose it on the Play along card, or bind its pads yourself.",
                ()),
        Profile("generic", "Generic controller", (), "generic",
                "No device claim. The numbers are Stage's own convention: cc 1-8 for faders and the General MIDI drum-pad "
                "notes (36 up) for pads.",
                "cc 1-8 on any channel = layer 1-8 opacity (cc 7 = master), notes 36-99 = the clip grid of the current deck "
                "row by row. Run midi_setup for a touch-to-assign mapping.",
                tuple(_generic_bindings())),
    ]
    return {p.id: p for p in ps}


PROFILES = _make_profiles()
_ORDER = [p for p in PROFILES.values() if p.id != "generic"]


def identify(name):
    """The profile for a port name (the generic one for any controller nobody knows)."""
    s = name.lower() if isinstance(name, str) else ""
    for p in _ORDER:
        if p.matches(s):
            return p
    return PROFILES["generic"]


# ================================================================== persistence
def quarantine(path):
    """Move a corrupt state file aside under a unique name (kept for a post-mortem). Never raises."""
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


def atomic_write_json(path, obj):
    """Write JSON through a temporary file and os.replace, so a crash never leaves half a file. Never raises."""
    tmp = None
    try:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, path)
        return True
    except Exception:
        try:
            if tmp is not None and tmp.exists():
                tmp.unlink()
        except Exception:
            pass
        return False


class MidiStore:
    """`<state_dir>/midi.json`: settings, bindings that apply to every port, and one record per controller:
    {"profile": id, "cleared": bool, "setup": bool, "removed": [ids of profile defaults taken away], "bindings": [...]}."""

    MAX_PORTS = 32
    MAX_BINDINGS = 512

    def __init__(self, path, persist=True):
        self.path = Path(path) if path else None
        self.persist = bool(persist)
        self.settings = dict(follow_clock="auto", launch_unit="bar")
        self.globals = []
        self.ports = {}
        self.rev = 0
        self._ok = True                 # False after a read error or a newer file: saving is off

    def port(self, key, create=False):
        rec = self.ports.get(key)
        if rec is None and create:
            rec = self.ports[key] = dict(profile=None, cleared=False, setup=False, removed=[], bindings=[])
        return rec

    def touch(self):
        self.rev += 1

    def load(self):
        """Read the file. Never raises. True when a file was loaded."""
        self._ok = True
        self.touch()
        if self.path is None:
            return False
        try:
            text = self.path.read_text(encoding="utf-8") if self.path.exists() else None
        except OSError:
            self._ok = False
            return False
        if text is None:
            return False
        try:
            raw = json.loads(text)
            if not isinstance(raw, dict):
                raise ValueError("not an object")
        except (ValueError, RecursionError):
            if self.persist:
                quarantine(self.path)
            return False
        v = raw.get("version")
        if _is_int(v) and v > VERSION:
            self._ok = False            # written by a newer Stage: read nothing, overwrite nothing
            return False
        s = raw.get("settings") if isinstance(raw.get("settings"), dict) else {}
        self.settings = dict(follow_clock=s.get("follow_clock") if s.get("follow_clock") in FOLLOW else "auto",
                             launch_unit=s.get("launch_unit") if s.get("launch_unit") in LAUNCH_UNITS else "bar")
        g = raw.get("global") if isinstance(raw.get("global"), list) else []
        self.globals = [c for c in (clean_binding(dict(d, port="any")) if isinstance(d, dict) else None
                                    for d in g[:self.MAX_BINDINGS]) if c]
        self.ports = {}
        ports = raw.get("ports") if isinstance(raw.get("ports"), dict) else {}
        for key, rec in list(ports.items())[:self.MAX_PORTS]:
            if not isinstance(key, str) or not isinstance(rec, dict):
                continue
            k = port_key(key)
            if not k:
                continue
            bl = rec.get("bindings") if isinstance(rec.get("bindings"), list) else []
            rm = rec.get("removed") if isinstance(rec.get("removed"), list) else []
            prof = rec.get("profile")
            self.ports[k] = dict(profile=prof if isinstance(prof, str) and prof in PROFILES else None,
                                 cleared=bool(rec.get("cleared")), setup=bool(rec.get("setup")),
                                 removed=[x for x in rm[:self.MAX_BINDINGS] if isinstance(x, str)][:self.MAX_BINDINGS],
                                 bindings=[c for c in (clean_binding(dict(d, port=k)) if isinstance(d, dict) else None
                                                       for d in bl[:self.MAX_BINDINGS]) if c])
        return True

    def save(self):
        if self.path is None or not self.persist or not self._ok:
            return False
        return atomic_write_json(self.path, dict(version=VERSION, settings=self.settings, **{"global": self.globals},
                                                 ports=self.ports))

    def add_binding(self, key, b):
        """Add one user binding for a port (or "any"), replacing any user binding of the same source. Returns it."""
        c = clean_binding(dict(b, port=key))
        if c is None:
            return None
        lst = self.globals if key == "any" else self.port(key, create=True)["bindings"]
        lst[:] = [x for x in lst if not _overlap(x, c)]
        lst.append(c)
        self.touch()
        return c


# ================================================================== touch-to-assign setup
def setup_plan(host):
    """The fixed plan of the touch-to-assign session for the show as it is now.

    Continuous controls (cc, pitch bend), in order of first touch: master, crossfader, the opacity of layers 1..N, macros 1..8,
    then the controls of the selected clip (speed, scrub, opacity, scale, x, y, rotate).
    Buttons and pads (notes), in order of first touch: GO, CANCEL, TAP, BLACKOUT, then the clip cells of the current deck,
    row by row (layer 1: columns 1..C, layer 2: ...)."""
    try:
        from . import model as _md
        clip = [p.name for p in _md.CLIP_PARAMS]
    except Exception:
        clip = ["speed", "scrub", "opacity", "scale", "x", "y", "rotate"]
    layers, cols = host.layer_count(), host.deck_columns()
    cont = ["comp/master", "comp/crossfade"] + [f"layer/{i}/opacity" for i in range(layers)]
    cont += [f"comp/macro{i}" for i in range(8)] + [f"selected_clip/{n}" for n in clip]
    btn = ["go", "cancel", "tap", "blackout"] + [f"launch_cell:{l}:{c}" for l in range(layers) for c in range(cols)]
    return dict(continuous=cont, button=btn)


def source_text(typ, ch, num):
    c = "" if ch == "any" else f" ch{ch + 1}"
    return f"pitchbend{c}" if typ == "pitchbend" else f"{typ} {num}{c}"


class SetupSession:
    def __init__(self, port, key, plan, now):
        self.port, self.key, self.plan = port, key, plan
        self.idx = dict(continuous=0, button=0)
        self.assigned = []              # dicts: kind, source key, target, plan index, text
        self.seen = set()
        self.t_last = now
        self.last_kind = "continuous"

    def kind_of(self, m):
        if m.kind in ("cc", "pitchbend"):
            return "continuous"
        if m.kind == "note_on":
            return "button"
        return None

    def next(self, kind):
        i = self.idx[kind]
        lst = self.plan[kind]
        return lst[i] if i < len(lst) else None

    def touch(self, m, now):
        kind = self.kind_of(m)
        if kind is None:
            return None
        typ = "note" if kind == "button" else m.kind
        src = (typ, m.ch, 0 if typ == "pitchbend" else m.num)
        if src in self.seen:
            return None
        target = self.next(kind)
        if target is None:
            return None
        a = dict(kind=kind, src=src, target=target, index=self.idx[kind], text=source_text(typ, m.ch, src[2]),
                 label=target_label(target))
        self.idx[kind] += 1
        self.seen.add(src)
        self.assigned.append(a)
        self.t_last, self.last_kind = now, kind
        return a

    def skip(self, kind, now):
        if self.next(kind) is not None:
            self.idx[kind] += 1
        self.t_last = now

    def back(self, now):
        if not self.assigned:
            return False
        a = self.assigned.pop()
        self.idx[a["kind"]] = a["index"]
        self.seen.discard(a["src"])
        self.t_last = now
        return True

    def exhausted(self):
        return self.next("continuous") is None and self.next("button") is None

    def state(self, now):
        def nxt(kind):
            t = self.next(kind)
            return None if t is None else dict(target=t, label=target_label(t))
        return dict(port=self.port, key=self.key, next=dict(continuous=nxt("continuous"), button=nxt("button")),
                    assigned=[dict(kind=a["kind"], source=a["text"], target=a["target"], label=a["label"])
                              for a in self.assigned],
                    remaining=dict(continuous=len(self.plan["continuous"]) - self.idx["continuous"],
                                   button=len(self.plan["button"]) - self.idx["button"]),
                    idle_left=round(max(0.0, SETUP_IDLE_S - (now - self.t_last)), 1))


# ================================================================== the engine's side of the contract
class EngineHost:
    """What MidiControl needs to know about the engine, read through the engine's own attributes (render thread only)."""

    def __init__(self, engine):
        self.e = engine

    def now(self):
        return self.e._now()

    def layer_count(self):
        return len(self.e.comp.layers)

    def deck(self):
        return self.e.comp.deck

    def deck_count(self):
        return len(self.e.comp.decks)

    def deck_columns(self):
        return self.e.comp.decks[self.e.comp.deck].columns

    def selection(self):
        return self.e._selection()

    def control(self, path, nxt=False):
        """Ctl(lo, hi, base, wrap) of the control at an absolute path, or None when there is no such control. With `nxt` a
        pending (NEXT) copy of the layer or clip is looked through, so a pickup compares with the value being edited."""
        comp = self.e.comp
        try:
            if nxt:
                comp._peek = True
            bank, name = comp._control(path)
            p = bank.params[name]
            return Ctl(float(p.lo), float(p.hi), float(bank.base(name)), bool(p.wrap))
        except Exception:
            return None
        finally:
            comp._peek = False

    def master(self):
        return float(self.e.comp.bank.base("master"))

    def blackout(self):
        """True while the master is dark after a BLACKOUT (the engine's state, shared with the keys and the panel)."""
        return bool(self.e.safety_state()["blackout"])

    def rec(self):
        try:
            return bool(self.e._rec_live().get("active"))
        except Exception:
            return False

    def attach_clock(self, mc):
        self.e.clock.attach_midi(mc)

    def led_view(self):
        e = self.e
        comp = e.comp
        deck = comp.deck
        st = e.transport.state()
        view = dict(deck=deck, cells={}, cued_cols=set(), playing_layers=set(), selected=e._selection()[0],
                    rec=self.rec(), blackout=self.blackout(), wall_look=e.mapping.room.ready, beat_phase=float(e.clock.state().beat_phase))
        cells = view["cells"]
        for key in comp.decks[deck].slots:
            cells[key] = "filled"
        for l, p in st.get("playing", {}).items():
            view["playing_layers"].add(int(l))
            if p["cell"][0] == deck:
                cells[(int(l), p["cell"][1])] = "playing"
        for l, cell in st.get("cued", {}).items():
            if cell[0] == deck:
                cells[(int(l), cell[1])] = "cued"
                view["cued_cols"].add(cell[1])
        for p in st.get("pending_all", []):
            for l, cell in p["cells"].items():
                if cell and cell[0] == deck:
                    cells[(int(l), cell[1])] = "pending"
        return view


# ================================================================== the controller
class _BState:
    """Runtime state of one binding on one control: pickup, encoder detection, button edges."""
    __slots__ = ("pickup", "det", "pressed", "t")

    def __init__(self, b):
        self.pickup, self.det, self.pressed, self.t = Pickup(), RelativeDetector(b.get("enc")), False, 0.0


class MidiControl:
    """Everything MIDI the engine owns: ports, bindings, learn, setup, LEDs, clock. See the module text."""

    def __init__(self, state_dir, backend=None, now=time.monotonic, threaded=True, rescan_s=RESCAN_S, persist=True):
        self._lock = threading.RLock()
        self._now = now
        self.host = None
        self.threaded = bool(threaded)
        self.rescan_s = float(rescan_s)
        self.store = MidiStore(Path(state_dir) / "midi.json", persist=persist)
        self.store.load()
        self.input = MidiInput(backend, now=now, rescan_s=rescan_s, threaded=threaded, wants_output=self._wants_output)
        self.led = LedOut(self._led_send, now=now)
        self.stats = dict(msgs=0, presses=0, frame_msgs=0, ignored=0, emitted=0)
        self.learning, self._learn_t, self._learn_fields = None, 0.0, {}
        self.setup = None
        self.adjust = "live"
        self._last = None                    # (port, text, t)
        self._notice, self._notice_id = None, 0
        self._names = {}                     # port key -> the last port name seen
        self._bst = {}
        self._gest = {}
        self._gid = 0
        self._tables, self._tables_rev = {}, -1
        self._last_scan = -math.inf
        self._clock = None
        self._clock_port, self._clock_t = None, -math.inf
        self._clock_attached = None
        self._emitted = 0
        self.error = ""
        self.quiet = False                   # True: started for "Play along" alone, so no controller gets a default job
        self.tap, self.played = None, None   # "Play along" (stage.playalong): fn(msg) for the ports fn(name) says yes to

    # ---------------------------------------------------------------- ports and profiles
    def _wants_output(self, name):
        return identify(name).led is not None

    def _led_send(self, key, value):
        port, kind, ch, num = key
        return self.input.send(port, kind, ch, num, value)

    def _note_port(self, name):
        k = port_key(name)
        self._names[k] = name
        return k

    def _profile_of_key(self, key):
        name = self._names.get(key)
        if name is not None:
            return identify(name)
        rec = self.store.ports.get(key)
        return PROFILES.get(rec["profile"]) if rec and rec.get("profile") else PROFILES["generic"]

    # ---------------------------------------------------------------- binding tables
    def _effective(self, name):
        """The bindings in force for one port, in priority tiers: [(origin, binding), ...] with the user's own first."""
        key = self._note_port(name)
        if self._tables_rev != self.store.rev:
            self._tables, self._tables_rev = {}, self.store.rev
        t = self._tables.get(key)
        if t is not None:
            return t
        prof = identify(name)
        rec = self.store.ports.get(key) or {}
        user = [("user", b) for b in rec.get("bindings", [])]
        glob = [("user", dict(b, port="any")) for b in self.store.globals]
        defaults = []
        if not rec.get("cleared"):
            removed = set(rec.get("removed", []))
            for d in prof.bindings:
                c = clean_binding(dict(d, port=key))
                if c is not None and binding_id(c) not in removed:
                    defaults.append(("default", c))
        t = dict(user=user, glob=glob, default=defaults)
        index = {}
        for tier in ("user", "glob", "default"):
            for origin, b in t[tier]:
                index.setdefault((tier, b["type"], b["num"]), []).append(b)
        t["index"] = index
        self._tables[key] = t
        return t

    def _matches(self, name, typ, ch, num):
        t = self._effective(name)
        tiers = ("user", "glob") if self.quiet or (self.played is not None and self.played(name)) else ("user", "glob", "default")
        for tier in tiers:                       # an instrument that is played along keeps only the jobs a person gave it
            hit = [b for b in t["index"].get((tier, typ, num), ()) if b["ch"] == "any" or b["ch"] == ch]
            if hit:
                return hit
        return []

    # ---------------------------------------------------------------- the frame
    def frame(self, emit, now=None):
        """Called by the engine at the start of every frame: scan, drain, route, clock, LEDs. Never raises."""
        with self._lock:
            t = self._now() if now is None else now
            self._emitted = 0
            try:
                if not self.threaded and t - self._last_scan >= self.rescan_s:
                    self._last_scan = t
                    self.input.scan()
                for p in self.input.ports():
                    self._note_port(p["name"])
                for name in self.input.pop_fresh():
                    self.led.reset(name)
                msgs = self.input.drain()
                self.stats["frame_msgs"] = len(msgs)
                self.stats["dropped"] = self.input.inbox.dropped
                for m in msgs:
                    try:
                        self._handle(m, emit, t)
                    except Exception as ex:
                        self.error = f"{type(ex).__name__}: {ex}"[:160]
                self._timeouts(t)
                self._sync_clock()
                self._paint()
            except Exception as ex:
                self.error = f"{type(ex).__name__}: {ex}"[:160]

    def _timeouts(self, t):
        if self.learning is not None and t - self._learn_t > LEARN_TIMEOUT_S:
            self.learning = None
            self._say("Learn timed out")
        s = self.setup
        if s is not None and (t - s.t_last > SETUP_IDLE_S or s.exhausted()):
            self._finish_setup()

    def _say(self, text):
        self._notice_id += 1
        self._notice = dict(id=self._notice_id, text=text, t=self._now())

    # ---------------------------------------------------------------- one message
    def _handle(self, m, emit, t):
        self.stats["msgs"] += 1
        if m.kind in CLOCK_KINDS:
            return self._clock_msg(m)
        if self.tap is not None and self.played is not None and self.played(m.port):
            self.tap(m)
        if m.kind in PRESS_KINDS:
            return None
        key = self._note_port(m.port)
        typ = "note" if m.kind.startswith("note") else m.kind
        self._last = (m.port, source_text(typ, m.ch, m.num) + (f" = {m.val}" if m.kind != "note_off" else " off"), t)
        if self.learning is not None and m.kind in ("note_on", "cc", "pitchbend", "program"):
            return self._learn(m, key, typ)
        if self.setup is not None and key == self.setup.key:
            a = self.setup.touch(m, t)
            if a is not None:
                self.setup.t_last = t
            return None
        for b in self._matches(m.port, typ, m.ch, m.num):
            self._apply(b, m, emit, t)
        return None

    def _learn(self, m, key, typ):
        target, fields = self.learning, self._learn_fields
        self.learning, self._learn_fields = None, {}
        b = dict(fields, type=typ, ch=m.ch, num=0 if typ == "pitchbend" else m.num, target=target)
        self._replace_source(key, b)
        c = self.store.add_binding(key, b)
        self._persist()
        if c is not None:
            self._say(f"Bound {source_text(typ, m.ch, c['num'])} on {m.port} to {target}")

    def _replace_source(self, key, b):
        """The new binding replaces whatever that source did: user bindings of the source go, profile defaults of the source
        are added to the port's removed list."""
        c = clean_binding(dict(b, port=key))
        if c is None:
            return
        rec = self.store.port(key, create=True)
        prof = self._profile_of_key(key)
        rec["profile"] = prof.id
        for d in prof.bindings:
            dc = clean_binding(dict(d, port=key))
            if dc is not None and _overlap(dc, c) and binding_id(dc) not in rec["removed"]:
                rec["removed"].append(binding_id(dc))
        self.store.touch()

    def _persist(self):
        self.store.touch()
        self.store.save()

    # ---------------------------------------------------------------- applying a binding
    def _bstate(self, b, path, m):
        k = (binding_id(b), b["target"], path, self.adjust)
        st = self._bst.get(k)
        if st is None:
            if len(self._bst) > 4096:
                self._bst.clear()
            st = self._bst[k] = _BState(b)
        return st

    def _edges(self, b, m, st):
        """The button edges ("press", "release") a message makes on a binding."""
        if m.kind == "note_on" or m.kind == "program":
            return ["press"]
        if m.kind == "note_off":
            return ["release"]
        out = []
        thr = 8192 if m.kind == "pitchbend" else 64
        for v in m.vals:
            down = v >= thr
            if down != st.pressed:
                st.pressed = down
                out.append("press" if down else "release")
        return out

    def _resolve(self, target):
        """A target text -> an absolute control path, or None (no selection)."""
        h = self.host
        if target.startswith("macro:"):
            return "comp/macro" + target[6:]
        if target.startswith("selected_layer/"):
            layer = h.selection()[0]
            return None if layer is None else f"layer/{layer}/" + target[len("selected_layer/"):]
        if target.startswith("selected_clip/"):
            cell = h.selection()[1]
            return None if cell is None else "clip/{}/{}/{}/".format(*cell) + target[len("selected_clip/"):]
        return target

    def _apply(self, b, m, emit, t):
        h = self.host
        if h is None:
            return
        target = b["target"]
        if target_kind(target) == "continuous":
            path = self._resolve(target)
            info = h.control(path, self.adjust == "next") if path else None
            if info is None:
                self.stats["ignored"] += 1
                return
            st = self._bstate(b, path, m)
            if m.kind in ("note_on", "note_off", "program") or b["mode"] in BUTTON_MODES:
                self._continuous_button(b, m, st, path, info, emit, t)
            elif b["mode"] == "rel":
                self._relative(b, m, st, path, info, emit, t)
            else:
                self._absolute(b, m, st, path, info, emit, t)
            return
        st = self._bstate(b, target, m)
        for edge in self._edges(b, m, st):
            if edge == "press":
                self.stats["presses"] += 1
            self._action(b, target, edge, emit, t)

    def _norm(self, m):
        return m.val / (16383.0 if m.kind == "pitchbend" else 127.0)

    def _set(self, path, native, emit, t):
        if self._emitted >= MAX_EMIT:
            return
        g = self._gest.get(path)
        if g is None or t - g[1] > GESTURE_GAP_S:
            self._gid += 1
            g = [f"midi{self._gid}", t]
        g[1] = t
        self._gest[path] = g
        if len(self._gest) > 512:
            self._gest = {path: g}
        cmd = dict(cmd="set", path=path, value=round(native, 6), g=g[0])
        if self.adjust == "next" and not path.startswith("comp/"):
            cmd["adjust"] = "next"
        self._emit(emit, cmd)

    def _emit(self, emit, cmd):
        if self._emitted >= MAX_EMIT:
            return
        self._emitted += 1
        self.stats["emitted"] += 1
        emit(cmd)

    def _absolute(self, b, m, st, path, info, emit, t):
        y = apply_curve(self._norm(m), b["curve"], b["lo"], b["hi"])
        span = info.hi - info.lo
        cur = (info.base - info.lo) / span
        if b["pickup"] and not st.pickup.accept(y, cur):
            return
        self._set(path, info.lo + y * span, emit, t)

    def _relative(self, b, m, st, path, info, emit, t):
        total = sum(st.det.feed(v) for v in m.vals)
        if total == 0:
            return
        span = info.hi - info.lo
        y = (info.base - info.lo) / span + total * b["step"]
        lo, hi = min(b["lo"], b["hi"]), max(b["lo"], b["hi"])
        y = (y % 1.0) if info.wrap and (lo, hi) == (0.0, 1.0) else _clamp(y, lo, hi)
        self._set(path, info.lo + y * span, emit, t)

    def _continuous_button(self, b, m, st, path, info, emit, t):
        span = info.hi - info.lo
        on, off = b["hi"], b["lo"]
        mode = b["mode"] if b["mode"] in BUTTON_MODES else "momentary"
        for edge in self._edges(b, m, st):
            if edge == "press":
                self.stats["presses"] += 1
                if mode == "toggle":
                    cur = (info.base - info.lo) / span
                    y = off if abs(cur - on) < abs(cur - off) else on
                else:
                    y = on
            elif mode == "momentary":
                y = off
            else:
                continue
            self._set(path, info.lo + y * span, emit, t)
            info = info._replace(base=info.lo + y * span)

    # ---------------------------------------------------------------- actions
    def _action(self, b, target, edge, emit, t):
        h = self.host
        name, _, rest = target.partition(":")
        args = rest.split(":") if rest else []
        n = [int(a) for a in args] if all(a.isdigit() for a in args) else []
        unit = self.store.settings["launch_unit"]
        # "panel": no unit in the command, so the engine uses its own launch unit (the panel's selector, saved in settings)
        u = {} if unit == "panel" else dict(unit=unit)
        press = edge == "press"
        mode = b["mode"]
        if target in ("nudge+", "nudge-"):
            rate = (NUDGE_RATE if target == "nudge+" else -NUDGE_RATE) if press else 0.0
            return self._emit(emit, dict(cmd="nudge", rate=rate))
        if target == "blackout":
            if press or mode == "momentary":
                return self._blackout(press, mode == "momentary", emit, t)
            return None
        if target == "adjust_toggle":
            if mode == "momentary":
                self.adjust = "next" if press else "live"
            elif press:
                self.adjust = "next" if self.adjust == "live" else "live"
            return None
        if mode in ("momentary", "trigger") and name in ("launch_cell", "grid_pad"):
            # A clip pad sends op down on press and op up on release, so a gate clip plays while it is held (a normal
            # clip ignores the release, a toggle clip acts on the press). Trigger is the default pad mode (review M17).
            u = dict(u, op="down" if press else "up")
        elif not press:
            return None
        if target == "go":
            return self._emit(emit, dict(cmd="go", **u))
        if target in ("cancel", "tap", "resync", "undo", "redo", "copilot_skip", "copilot_next", "drop"):
            return self._emit(emit, dict(cmd=target))
        if target == "rec":
            return self._emit(emit, dict(cmd="rec", op="toggle"))
        if target == "link":                             # Ableton Link on / off (stage.ableton_link)
            return self._emit(emit, dict(cmd="link", op="toggle"))
        if target in ("deck_next", "deck_prev"):
            cnt = h.deck_count()
            return self._emit(emit, dict(cmd="deck_select", deck=(h.deck() + (1 if target == "deck_next" else -1)) % cnt))
        if name == "wall_look":
            return self._emit(emit, dict(cmd="wall_look", name=rest, **{k: v for k, v in u.items() if k == "unit"}))
        if name == "cue_column" and n and n[0] < h.deck_columns():
            return self._emit(emit, dict(cmd="cue_column", deck=h.deck(), column=n[0]))
        if name == "launch_cell" and len(n) == 2 and n[0] < h.layer_count() and n[1] < h.deck_columns():
            return self._emit(emit, dict(cmd="launch_cell", deck=h.deck(), layer=n[0], column=n[1], **u))
        if name == "grid_pad" and n:
            cols = h.deck_columns()
            l, c = divmod(n[0], cols)
            if l < h.layer_count():
                return self._emit(emit, dict(cmd="launch_cell", deck=h.deck(), layer=l, column=c, **u))
        elif name == "stop_layer" and n and n[0] < h.layer_count():
            return self._emit(emit, dict(cmd="stop_layer", layer=n[0], **u))
        elif name == "select_layer" and n and n[0] < h.layer_count():
            return self._emit(emit, dict(cmd="select", layer=n[0]))
        elif name == "figures_key" and args:
            return self._emit(emit, dict(cmd="figures", op="key", key=args[0]))
        elif name == "deck" and n and n[0] < h.deck_count():
            return self._emit(emit, dict(cmd="deck_select", deck=n[0]))
        else:
            self.stats["ignored"] += 1
        return None

    def _blackout(self, press, momentary, emit, t):
        """BLACKOUT is the engine's (one state for the keys, MIDI and the panel, the panel's rules): a toggle button sends
        `toggle`; a momentary one sends `on` when pressed and `off` when released."""
        op = ("on" if press else "off") if momentary else "toggle"
        return self._emit(emit, dict(cmd="blackout", op=op))

    # ---------------------------------------------------------------- MIDI clock
    def _clock_msg(self, m):
        if self.store.settings["follow_clock"] != "auto":
            return
        if self._clock_port is None or m.t - self._clock_t > 1.0:
            self._clock_port = m.port
        if m.port != self._clock_port:
            return
        self._clock_t = m.t
        mc = self._midi_clock()
        if m.kind == "clock":
            mc.tick(m.t)
        elif m.kind == "start":
            mc.start(m.t)
        elif m.kind == "stop":
            mc.stop()
        elif m.kind == "continue":
            mc.cont()
        elif m.kind == "songpos":
            mc.songpos(m.val)

    def _midi_clock(self):
        if self._clock is None:
            from .clock import MidiClock
            self._clock = MidiClock()
        return self._clock

    def _sync_clock(self):
        want = self._midi_clock() if self.store.settings["follow_clock"] == "auto" else None
        if self.host is not None and want is not self._clock_attached:
            self.host.attach_clock(want)
            self._clock_attached = want

    def clock_active(self):
        mc = self._clock
        try:
            return bool(mc is not None and self.store.settings["follow_clock"] == "auto" and mc.running
                        and mc.active(self._now()))
        except Exception:
            return False

    # ---------------------------------------------------------------- LEDs
    def _paint(self):
        led_ports = [p["name"] for p in self.input.ports() if p["connected"] and self.input.has_output(p["name"])]
        if not led_ports or self.host is None:
            self.led.update({})
            return
        view = self.host.led_view()
        want = {}
        for name in led_ports:
            spec = identify(name).led
            if spec is not None:
                self._paint_port(name, spec, view, want)
        self.led.update(want)
        self.led.flush()

    def _paint_port(self, name, spec, view, want):
        t = self._effective(name)
        h = self.host
        blink_on = view["beat_phase"] < 0.5
        for tier in ("user", "glob", "default"):
            for _, b in t[tier]:
                typ, tg = b["type"], b["target"]
                if spec.echo and typ == "cc" and target_kind(tg) == "continuous":
                    path = self._resolve(tg)
                    info = h.control(path) if path else None
                    if info is not None:                                 # the ring around an encoder follows the control
                        ch = b["ch"] if b["ch"] != "any" else 0
                        frac = _clamp((info.base - info.lo) / (info.hi - info.lo), 0.0, 1.0)
                        want[(name, "cc", ch, b["num"])] = int(round(frac * 127))
                    continue
                if typ not in ("note", "cc") or (typ == "cc" and not spec.cc_buttons):
                    continue
                state = self._led_state(tg, view)
                if state is None:
                    continue
                if typ == "note" and b["num"] < spec.rgb_note_max:        # an RGB pad: a colour for every state
                    pal = spec.colors
                    if state == "pending":
                        val = pal["pending"] if blink_on else pal["pending_off"]
                    else:
                        val = pal.get(state, pal["off"])
                    key = (name, "note_on", spec.channel, b["num"])
                else:                                                      # a single colour button, or a CC button
                    lit = state in ("playing", "cued", "on") or (state == "pending" and blink_on)
                    val = spec.button_colors["on" if lit else "off"]
                    key = (name, "cc" if typ == "cc" else "note_on", spec.button_channel, b["num"])
                want[key] = val

    def _led_state(self, target, view):
        name, _, rest = target.partition(":")
        args = rest.split(":") if rest else []
        n = [int(a) for a in args] if args and all(a.isdigit() for a in args) else []
        if name in ("launch_cell", "grid_pad"):
            if name == "grid_pad" and n:
                l, c = divmod(n[0], max(1, self.host.deck_columns()))
            elif len(n) == 2:
                l, c = n
            else:
                return None
            return view["cells"].get((l, c), "empty")
        if name == "wall_look":
            return "on" if view.get("wall_look") == rest else "off"
        if name == "cue_column" and n:
            return "cued" if n[0] in view["cued_cols"] else "off"
        if name == "select_layer" and n:
            return "on" if view["selected"] == n[0] else "off"
        if name == "stop_layer" and n:
            return "playing" if n[0] in view["playing_layers"] else "off"
        if name == "deck" and n:
            return "on" if view["deck"] == n[0] else "off"
        if target == "blackout":
            return "on" if view.get("blackout") else "off"
        if target == "adjust_toggle":
            return "on" if self.adjust == "next" else "off"
        if target == "rec":
            return "on" if view["rec"] else "off"
        return None

    # ---------------------------------------------------------------- commands
    def command(self, c):
        """One midi_* command (engine render thread). Raises ValueError for a bad one."""
        with self._lock:
            name = c.get("cmd", "")
            fn = getattr(self, "_c_" + name[5:], None) if name in MIDI_CMDS else None
            if fn is None:
                raise ValueError(f"unknown command {name!r}")
            fn(c)

    def _need_host(self):
        if self.host is None:
            raise ValueError("MIDI is not attached to an engine")

    def _find_port(self, arg, connected=False):
        if not isinstance(arg, str) or not arg:
            raise ValueError("a port name is required")
        key = port_key(arg)
        for p in self.input.ports():
            if (p["name"] == arg or port_key(p["name"]) == key) and (p["connected"] or not connected):
                return p["name"], port_key(p["name"])
        if connected:
            raise ValueError(f"no such MIDI port {arg[:40]!r}")
        return arg, key

    def _c_learn(self, c):
        self._need_host()
        target = c.get("target")
        if target is None:
            self.learning, self._learn_fields = None, {}
            return
        if not valid_target(target):
            raise ValueError("not a MIDI target")
        if target_kind(target) == "continuous" and not target.startswith("selected_") and not target.startswith("macro:"):
            if self.host.control(target) is None:
                raise ValueError(f"no such control {target[:60]!r}")
        fields = {k: c[k] for k in ("mode", "pickup", "curve", "lo", "hi", "enc", "step") if k in c}
        self.learning, self._learn_t, self._learn_fields = target, self._now(), fields

    def _c_unbind(self, c):
        tid, target = c.get("id"), c.get("target")
        if isinstance(tid, str) and tid:
            pk = tid.split("|", 1)[0]
            if pk == "any":
                self.store.globals = [b for b in self.store.globals if binding_id(dict(b, port="any")) != tid]
            else:
                rec = self.store.port(pk, create=True)
                prof = self._profile_of_key(pk)
                rec["profile"] = prof.id
                rec["bindings"] = [b for b in rec["bindings"] if binding_id(b) != tid]
                is_default = any(binding_id(clean_binding(dict(d, port=pk)) or {}) == tid for d in prof.bindings)
                if is_default and tid not in rec["removed"]:
                    rec["removed"].append(tid)
        elif isinstance(target, str) and valid_target(target):
            self.store.globals = [b for b in self.store.globals if b["target"] != target]
            for key in set(self._names) | set(self.store.ports):
                rec = self.store.port(key, create=True)
                rec["bindings"] = [b for b in rec["bindings"] if b["target"] != target]
                prof = self._profile_of_key(key)
                rec["profile"] = prof.id
                for d in prof.bindings:
                    dc = clean_binding(dict(d, port=key))
                    if dc is not None and dc["target"] == target and binding_id(dc) not in rec["removed"]:
                        rec["removed"].append(binding_id(dc))
        else:
            raise ValueError("midi_unbind needs an id or a target")
        self._persist()

    def _c_clear(self, c):
        arg = c.get("port")
        if arg == "all":
            self.store.globals = []
            for key in set(self._names) | set(self.store.ports):
                rec = self.store.port(key, create=True)
                rec.update(cleared=True, bindings=[], removed=[], setup=False)
        elif arg == "any":
            self.store.globals = []
        else:
            _, key = self._find_port(arg)
            rec = self.store.port(key, create=True)
            rec.update(cleared=True, bindings=[], removed=[], setup=False, profile=self._profile_of_key(key).id)
        self._persist()

    def _c_reset(self, c):
        arg = c.get("port")
        if arg == "all":
            self.store.ports = {}
        else:
            _, key = self._find_port(arg)
            self.store.ports.pop(key, None)
        self._persist()

    def _c_settings(self, c):
        fc, lu = c.get("follow_clock", self.store.settings["follow_clock"]), c.get("launch_unit", self.store.settings["launch_unit"])
        if fc not in FOLLOW:
            raise ValueError("follow_clock must be auto or never")
        if lu not in LAUNCH_UNITS:
            raise ValueError("launch_unit must be one of " + ", ".join(LAUNCH_UNITS))
        self.store.settings.update(follow_clock=fc, launch_unit=lu)
        self._persist()
        if fc == "never" and self._clock is not None:
            self._clock.reset()
            self._clock_port = None
        self._sync_clock()

    def _c_edit(self, c):
        bid = c.get("id")
        if not isinstance(bid, str) or "|" not in bid:
            raise ValueError("midi_edit needs a binding id")
        pk = bid.split("|", 1)[0]
        found = None
        if pk == "any":
            found = next((b for b in self.store.globals if binding_id(dict(b, port="any")) == bid), None)
        else:
            name = self._names.get(pk, pk)
            for tier in ("user", "default"):
                found = next((b for _, b in self._effective(name)[tier] if binding_id(b) == bid), None)
                if found is not None:
                    break
        if found is None:
            raise ValueError("no such binding")
        new = dict(found)
        for k in ("mode", "pickup", "curve", "lo", "hi", "enc", "step", "target"):
            if k in c:
                new[k] = c[k]
        if clean_binding(new) is None:
            raise ValueError("bad binding settings")
        if pk == "any":
            self.store.add_binding("any", new)
        else:
            self._replace_source(pk, new)
            self.store.add_binding(pk, new)
        self._persist()

    def _c_setup(self, c):
        self._need_host()
        name, key = self._find_port(c.get("port"), connected=True)
        if self.setup is not None:
            self._finish_setup()
        self.learning = None
        self.setup = SetupSession(name, key, setup_plan(self.host), self._now())

    def _c_setup_skip(self, c):
        if self.setup is None:
            raise ValueError("no setup session is running")
        kind = c.get("kind", self.setup.last_kind)
        if kind not in ("continuous", "button"):
            raise ValueError("kind must be continuous or button")
        self.setup.skip(kind, self._now())

    def _c_setup_back(self, c):
        if self.setup is None:
            raise ValueError("no setup session is running")
        self.setup.back(self._now())

    def _c_setup_done(self, c):
        if self.setup is None:
            raise ValueError("no setup session is running")
        self._finish_setup()

    def _finish_setup(self):
        s, self.setup = self.setup, None
        if s is None:
            return
        for a in s.assigned:
            typ, ch, num = a["src"]
            self._replace_source(s.key, dict(type=typ, ch=ch, num=num, target=a["target"]))
            self.store.add_binding(s.key, dict(type=typ, ch=ch, num=num, target=a["target"]))
        rec = self.store.port(s.key, create=True)
        rec["setup"] = True
        rec["profile"] = self._profile_of_key(s.key).id
        self._persist()
        self._say(f"Setup finished: {len(s.assigned)} controls assigned on {s.port}")

    # ---------------------------------------------------------------- what the panel sees
    def packet(self):
        """The live packet's `midi` key (render thread, once per frame)."""
        with self._lock:
            t = self._now()
            ports = []
            for p in self.input.ports():
                prof = identify(p["name"])
                key = port_key(p["name"])
                rec = self.store.ports.get(key) or {}
                ports.append(dict(name=p["name"], key=key, profile=prof.id, label=prof.label, confidence=prof.confidence,
                                  connected=p["connected"],
                                  needs_setup=prof.id == "generic" and not rec.get("setup") and not rec.get("bindings")
                                  and not rec.get("cleared")))
            last = None if self._last is None else dict(port=self._last[0], text=self._last[1], age=round(max(0.0, t - self._last[2]), 2))
            notice = None if self._notice is None else dict(id=self._notice["id"], text=self._notice["text"],
                                                            age=round(max(0.0, t - self._notice["t"]), 2))
            return dict(available=self.input.available, error=self.input.error or self.error, ports=ports,
                        learning=self.learning, setup=None if self.setup is None else self.setup.state(t), last=last,
                        clock=self.clock_active(), adjust=self.adjust,
                        blackout=self._blackout_on(),
                        follow_clock=self.store.settings["follow_clock"], launch_unit=self.store.settings["launch_unit"],
                        notice=notice)

    def _blackout_on(self):
        try:
            return bool(self.host is not None and self.host.blackout())
        except Exception:
            return False

    def api(self):
        """GET /api/midi: profiles, ports with their bindings, targets, the generic plan. Any thread."""
        with self._lock:
            profiles = [dict(id=p.id, label=p.label, confidence=p.confidence, basis=p.basis, notes=p.notes,
                             match=list(p.match), led=p.led is not None, bindings=len(p.bindings))
                        for p in PROFILES.values()]
            seen = {}
            for p in self.input.ports():
                seen[port_key(p["name"])] = (p["name"], p["connected"])
            ports = []
            for key in list(seen) + [k for k in self.store.ports if k not in seen]:
                name, conn = seen.get(key, (self._names.get(key, key), False))
                prof = identify(name) if key in seen or key in self._names else self._profile_of_key(key)
                rec = self.store.ports.get(key) or {}
                tab = self._effective(name) if (key in seen or key in self._names) else None
                blist = []
                if tab is not None:
                    for tier in ("default", "glob", "user"):
                        for origin, b in tab[tier]:
                            blist.append(dict(b, id=binding_id(b), origin="default" if tier == "default" else "user",
                                              label=target_label(b["target"])))
                else:
                    blist = [dict(b, id=binding_id(b), origin="user", label=target_label(b["target"]))
                             for b in rec.get("bindings", [])]
                ports.append(dict(name=name, key=key, profile=prof.id, label=prof.label, confidence=prof.confidence,
                                  connected=conn, cleared=bool(rec.get("cleared")), setup=bool(rec.get("setup")),
                                  bindings=blist))
            plan = dict(continuous=[], button=[])
            if self.host is not None:
                try:
                    plan = setup_plan(self.host)
                except Exception:
                    pass
            if not plan["continuous"]:
                class _H:
                    layer_count = staticmethod(lambda: 4)
                    deck_columns = staticmethod(lambda: 8)
                plan = setup_plan(_H)
            labels = {t: target_label(t) for t in plan["continuous"] + plan["button"]}
            return dict(available=self.input.available, error=self.input.error, install_hint=INSTALL_HINT,
                        settings=dict(self.store.settings), profiles=profiles, ports=ports,
                        global_bindings=[dict(b, id=binding_id(dict(b, port="any"))) for b in self.store.globals],
                        targets=dict(actions=list(_ACTIONS), action_forms=["cue_column:<n>", "launch_cell:<layer>:<column>",
                                                                           "stop_layer:<n>", "select_layer:<n>", "deck:<n>",
                                                                           "macro:<0-7>", "grid_pad:<n>", "figures_key:<0-9>", "wall_look:<name>"],
                                     paths=["comp/<control>", "layer/<i>/<control>", "clip/<d>/<l>/<c>/<control>",
                                            "selected_layer/<control>", "selected_clip/<control>",
                                            "selected_layer/fx/<j>/<control>", "selected_clip/fx/<j>/<control>"]),
                        modes=dict(continuous=list(VALUE_MODES), button=list(BUTTON_MODES), curves=list(CURVES),
                                   encodings=list(ENCODINGS)),
                        generic_plan=dict(plan, labels=labels))

    def close(self):
        with self._lock:
            try:
                self.input.close()
            except Exception:
                pass
            try:
                if self.host is not None and self._clock_attached is not None:
                    self.host.attach_clock(None)
            except Exception:
                pass
            self._clock_attached = None
