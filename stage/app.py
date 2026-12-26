"""Stage, the program: one window that shows the output, and a control panel in the browser.

    python -m stage                      a window on this screen, the panel opens in the browser
    python -m stage --monitor 1          borderless full screen on the second display (the projector)

What happens each frame, on one thread: the engine applies the panel's commands, advances the clock and the
transport and returns a plan; the clip cache uploads a few frames of any clip still loading; the compositor
draws the plan to the window and the cued clips to a small preview target; the window swaps.

Everything else is another thread and never blocks that loop: sound capture feeds the analyser, the HTTP server
answers the panel, the loader decodes clips, the engine's worker reads and writes show files and asks the library
for clip paths.

A failure in drawing one frame is logged once and the loop carries on: at a show a wrong frame is better than
a closed window. A failure while starting up releases whatever was created so far (a stack of cleanup steps, run
in reverse), prints one line and exits with 1; Ctrl+C is a normal exit. Closing is bounded: a step that hangs is
left behind after about a second, so the program is gone within about 3 s.

The window system is behind a small backend (`run(args, backend)`) so the wiring can be driven by fakes in tests;
`GlfwBackend` is the real one.

What this module is not: it holds no show logic and draws nothing itself.
"""
import argparse
import json
import os
import math
import signal
import sys
import threading
import time
import webbrowser
from pathlib import Path

from . import audio as audio_mod
from . import overlay as overlay_mod
from . import pairing as pairing_mod
from . import cpu_speed
from . import safety as safety_mod
from . import welcome as welcome_mod
from . import awake
from . import gpu_wait
from . import isf_live
from entheoloom import paths as _paths
from .audio_input import AudioInput
from .engine import Engine
from .keys import HELP_LINES, FlyKeys, HelpState, key_commands
from .mapping import multiout as _mo
from .library import Library
from .server import StageServer
from .settings import Settings

LIVE_PREFIX = "live:"                  # clip ids of live video inputs (stage.sources)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PREVIEW_SIZE = (640, 360)
IDLE_WAIT = 0.05                       # seconds to wait for window events when nothing is drawn (minimised)
CLOSE_BUDGET = 3.0                     # seconds the whole shut-down may take
STEP_LIMIT = 1.0                       # seconds one close step may take
REC_CLOSE = 1.0                        # seconds the recorder may take to close its encoder (the MP4 is finished detached)
DEFAULT_SIZE = "1280x720"
REMEMBER_EVERY = 2.0                   # seconds between two looks at where the output window sits


def apply_flash_flags(engine, args):
    """--flash-limit and --flash-limit-auto: for this run only; the setting file is not changed. Both start off."""
    if getattr(args, "flash_limit", None) in ("on", "off"):
        engine.flash_limit = args.flash_limit == "on"
    if getattr(args, "flash_limit_auto", None) in ("on", "off"):
        engine.flash_limit_auto = args.flash_limit_auto == "on"


def apply_spout_flags(control, args, lean_gate=None):
    """--spout-out and --spout-name: for this run only. Lean Mode's capability table can rule the output out."""
    if getattr(args, "spout_out", None) in ("on", "off"):
        control.override(enabled=args.spout_out == "on")
    if getattr(args, "spout_name", None):
        control.override(name=args.spout_name)
    row = lean_gate.features().get("spout_output") if lean_gate is not None else None
    if row is not None and row["state"] == "OFF":
        control.blocked = row["reason"]
        if control.config()["enabled"]:
            _say(f"[stage] {control.blocked}")


def apply_link_flag(engine, args):
    """--link on|off: for this run only. From here on Ableton Link works; off (the default) loads and opens nothing."""
    control = getattr(engine, "link", None)
    if control is None:
        return
    if getattr(args, "link", None) in ("on", "off"):
        control.override(enabled=args.link == "on")
    control.start()
    if control.config()["enabled"]:
        _say("[stage] Ableton Link is on: other programs on this network see Stage and share its tempo")


def _tm_modes():
    from .tempomatch import MODES            # off, auto, half-double and the +vision forms
    return MODES


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="stage", description="Stage: live loop player")
    ap.add_argument("--library", default=str(_paths.library()), help="the loop library folder")
    ap.add_argument("--state", default=str(_paths.state()), help="where shows and the autosave are kept")
    ap.add_argument("--port", type=int, default=8770, help="panel port (0 = any free port)")
    ap.add_argument("--host", default="127.0.0.1", help="panel address; 0.0.0.0 lets a phone or tablet connect")
    ap.add_argument("--monitor", type=int, default=None, help="show the output full screen on this display (0 = first); remembered for next time")
    ap.add_argument("--windowed", action="store_true", help="open a window even if the last run was full screen on a display")
    ap.add_argument("--size", default=None, help="window size when not full screen (default: the remembered size, else 1280x720)")
    ap.add_argument("--program-size", default="1280x720",
                    help="size of the program picture that projection mapping warps onto the projector (default 1280x720)")
    ap.add_argument("--vram", type=int, default=1200, help="graphics memory budget for loaded clips, in MB")
    ap.add_argument("--no-audio", action="store_true", help="do not capture the laptop's sound")
    ap.add_argument("--no-midi", action="store_true", help="do not open MIDI controllers")
    ap.add_argument("--flash-limit", choices=("on", "off"), default=None,
                    help="the output flash limiter for this run (default: the saved setting, which starts off)")
    ap.add_argument("--tempo-match", choices=_tm_modes(), default=None,
                    help="play clips that have a tempo reading against the music's tempo (default: the saved setting, "
                         "which starts off): auto folds each clip's tempo by powers of two into 0.7-1.4x and puts its "
                         "motion peaks on the beat; half-double folds at most one octave. Acts once the tempo is known "
                         "(tap, ctl bpm, MIDI, Link, or a steady audio tempo in auto)")
    ap.add_argument("--reactive", choices=("off", "rich"), default=None,
                    help="rich: install the multi-band, section-aware reactive effect chain on the composition (kick: scale punch "
                         "and warp; snare: RGB split, zoom blur, zoom-out; hats: edge glow; mids and spectral centroid: hue and "
                         "saturation; loudness and onset density: trails, tunnel zoom, kaleidoscope; a slow-in on every beat and a "
                         "roll every bar from the beat clock; restrained in a breakdown, bigger on a drop). Default: off")
    ap.add_argument("--reactivity", type=float, default=None, metavar="0..2",
                    help="how strongly the reactive chain moves, 0 (still) to 2 (double), default 1.0 or the saved setting; also "
                         "ctl {\"cmd\":\"settings\",\"reactivity\":1.5}. The chain is uncapped by default; "
                         "with the opt-in --flash-limit on, its brightness pulse is also held to a quarter of full brightness "
                         "and at most 3 a second. Neither this nor the chain ever turns the limiter on")
    ap.add_argument("--footage-pulse", choices=("off", "subtle", "strong"), default=None,
                    help="a small speed swell of every playing clip on each detected kick (subtle +8 %%, strong +45 %%), zero net "
                         "displacement per beat so the clips stay on the beat clock's phase (default off, this run only)")
    ap.add_argument("--flash-limit-auto", choices=("on", "off"), default=None,
                    help="also limit flashes while an automatic performer plays (Full show, co-pilot, assistant or agent, "
                         "flying a model by hand) for this run (default: the saved setting, which starts off)")
    ap.add_argument("--no-browser", action="store_true", help="do not open the panel in the browser")
    ap.add_argument("--headless", action="store_true",
                    help="headless projector run: bind LAN 0.0.0.0, no browser, no MIDI, fullscreen on projector")
    ap.add_argument("--qr-overlay", action="store_true",
                    help="show the phone pairing QR overlay on the projector output at start (Q or phone hides it)")
    ap.add_argument("--no-qr", action="store_true", help="do not print the pairing QR code in the terminal")
    ap.add_argument("--no-vsync", action="store_true")
    ap.add_argument("--hidden", action="store_true", help="no visible window (tests)")
    ap.add_argument("--frames", type=int, default=0, help="run this many frames and exit (tests)")
    ap.add_argument("--osc-in", type=int, default=None, metavar="PORT",
                    help="listen for OSC on this UDP port for this run (127.0.0.1 unless the osc setting names another address)")
    ap.add_argument("--lights", choices=("on", "off"), default=None,
                    help="the lighting output (Art-Net or sACN, patched in Setup > Lights) on or off for this run; default: as it "
                         "was left, off at first. off also makes sure nothing is sent to any fixture")
    ap.add_argument("--link", choices=("on", "off"), default=None,
                    help="Ableton Link: share tempo, beat and bar with DJ software and musicians on this network, for this run (default: "
                         "the saved switch, which starts off). Others see that Stage joined, and a tempo change here is one for all")
    ap.add_argument("--spout-out", choices=("on", "off"), default=None,
                    help="send the picture to other programs on this PC (OBS, Resolume, MadMapper, TouchDesigner) as a Spout "
                         "sender, for this run (Windows; default: the saved setting, which starts off)")
    ap.add_argument("--spout-name", default=None, metavar="NAME",
                    help="the sender name other programs see, for this run (default: the saved name, else \"EntheoLoom Stage\")")
    ap.add_argument("--lean", choices=("on", "off", "auto"), default=None,
                    help="Lean Mode for low-power hardware (default: auto, stays off unless the machine is weak)")
    ap.add_argument("--lean-preset", choices=("venue11", "lean-generic", "off"), default=None,
                    help="named Lean Mode preset (venue11: 854x480@30fps, 224 MB cache; lean-generic; off)")
    ap.add_argument("--touch", action="store_true",
                    help="open the touch page instead of the full panel, for a tablet (entheoloom tablet uses it)")
    ap.add_argument("--fps-cap", type=int, default=None, help="hard frame-rate cap (e.g. 24 or 30 in Lean Mode)")
    ap.add_argument("--allow-audio-input", action="store_true",
                    help="opt-in to allow microphone / USB mixer line-in audio inputs in Lean Mode (default: off)")
    ap.add_argument("--local-model", default=None, metavar="NAME",
                    help="the Ollama model the co-pilot's \"From: Local model\" asks (default: the one `entheoloom model --use NAME` "
                         "chose, else the one `entheoloom model` fetches)")
    ap.add_argument("--anchor-agent", choices=("on", "off"), default="off",
                    help="off (default): nobody places a 3D model's morph anchors unasked; a model without any morphs "
                         "in its own pose, and only the panel's Place anchors with an agent button uses the vision "
                         "agent, for that one model. on: models that join a morph chain without anchors are placed "
                         "in the background by the `claude` command line (your Claude Code sign-in: a few calls per "
                         "model, 15 models per run at most), and an AI's stage_anchors place may use it too")
    ap.add_argument("--session-log", choices=("on", "off"), default=None,
                    help="the session log (who changed what, in <state>/sessions/) on or off for this run; default: as the "
                         "Setup sheet's switch was left, on at first")
    ap.add_argument("--session-thumbs", action="store_true",
                    help="keep a small picture of the output in the session log every 10 seconds (off by default)")
    ap.add_argument("--output-check", choices=("on", "off"), default=None,
                    help="look at the output every 10 seconds and warn (panel, console, session log) when it is frozen "
                         "or black; never changes the show. Default: on, except in Lean Mode; the `output_check` "
                         "setting can switch it off")
    ap.add_argument("--text", default=None, metavar="WORDS",
                    help="start with this text over the picture, in a layer of its own (\\n starts a new line); off unless given")
    ap.add_argument("--record-seconds", type=float, default=None, metavar="N",
                    help="record the output for N seconds from the start, write the MP4, then exit (no one at the panel needed)")
    ap.add_argument("--test-tone", type=float, default=None, help=argparse.SUPPRESS)   # tests: capture a generated sine
    args = ap.parse_args(argv)
    if args.spout_name is not None:
        from .spout_out import clean_name
        try:
            args.spout_name = clean_name(args.spout_name)
        except ValueError as ex:
            ap.error(f"--spout-name: {ex}")
    raw = sys.argv[1:] if argv is None else list(argv)
    args.program_size_given = any(a == "--program-size" or a.startswith("--program-size=") for a in raw)
    args.vram_given = any(a == "--vram" or a.startswith("--vram=") for a in raw)
    host_given = any(a == "--host" or a.startswith("--host=") for a in raw)
    args.midi_refused = args.no_midi                                 # asked for by name: then Play along may not start MIDI either
    if args.headless:
        if not host_given:
            args.host = "0.0.0.0"
        args.no_browser = True
        args.no_midi = True
    return args


def program_size(args, saved):
    """The program picture's size: --program-size when given, else the `program_size` setting, else 1280x720."""
    if getattr(args, "program_size_given", True) or not saved:
        return _size(getattr(args, "program_size", None) or "1280x720")
    return int(saved[0]), int(saved[1])


def _size(text):
    try:
        w, h = (int(x) for x in text.lower().split("x"))
        if 160 <= w <= 7680 and 90 <= h <= 4320:
            return w, h
    except ValueError:
        pass
    raise SystemExit(f"--size must look like 1280x720, not {text!r}")


def record_key(key, action, mods, g):
    """True for the recording key in the output window: Ctrl+R pressed (not held, not with Alt, so AltGr is not it)."""
    return key == g.KEY_R and action == g.PRESS and bool(mods & g.MOD_CONTROL) and not mods & g.MOD_ALT


def tone_capture(hz, amp=0.3, block=480):
    """A LoopbackSource capture function that 'captures' a sine at hz, paced in real time (tests)."""
    def capture(device, stop, feed, sample_rate):
        import numpy as np
        n, t_next = 0, time.perf_counter()
        while not stop.is_set():
            x = amp * np.sin(2.0 * np.pi * hz * (np.arange(n, n + block) / sample_rate))
            n += block
            feed(np.repeat(x.astype(np.float32)[:, None], 2, axis=1))
            t_next += block / sample_rate
            delay = t_next - time.perf_counter()
            if delay > 0:
                stop.wait(delay)
    return capture


def clip_ids(plan):
    """Every clip the plan draws or previews, and the depth maps its depth selections use: these must stay loaded.
    Generators ("gen:<name>") and 3D models ("model:<name>", read by the compositor itself) have nothing to load."""
    ids = set()
    for group in (plan.get("layers") or (), plan.get("preview") or ()):
        for layer in group:
            for d in layer.get("draws") or ():
                cid = d.get("clip_id")
                if isinstance(cid, str) and not cid.startswith(("gen:", "model:")):
                    ids.add(cid)
                sk = d.get("skin")
                if isinstance(sk, dict) and isinstance(sk.get("clip_id"), str):    # a 3D model's skin: a library loop
                    ids.add(sk["clip_id"])
    try:
        from .render.compositor import depth_ids
        ids |= depth_ids(plan)
    except Exception:                                   # no GL stack (tests of the loop): clips only
        pass
    return ids


class Follow:
    """Hand a value to `fn` when it changes (and once at the start), never every frame. A missing hook does nothing; a
    hook that raises is logged once per value, not retried each frame."""

    def __init__(self, fn, log=None):
        self.fn, self.log, self.last = fn, log, object()

    def __call__(self, value):
        if value == self.last:
            return
        self.last = value
        if self.fn is None:
            return
        try:
            self.fn(value)
        except Exception as ex:
            if self.log is not None:
                self.log(f"stage: a setting could not be applied ({type(ex).__name__}: {ex})")


class Once:
    """Log a recurring failure the first time and then once a minute, with a count."""

    def __init__(self, log=print):
        self._log, self._seen = log, {}

    def __call__(self, where, ex):
        n, t = self._seen.get(where, (0, 0.0))
        now = time.monotonic()
        if n == 0 or now - t > 60.0:
            self._log(f"[stage] {where}: {type(ex).__name__}: {ex}" + (f" (x{n + 1})" if n else ""))
            t = now
        self._seen[where] = (n + 1, t)


def _say(msg):
    print(msg, flush=True)


def _one_line(ex, limit=200):
    text = " ".join(f"{type(ex).__name__}: {ex}".split()) if str(ex) else type(ex).__name__
    return text[:limit]


# ---------------------------------------------------------------------------------------------- the output window

def output_mode(args):
    """How the output window looks: full screen on a chosen display is borderless and floating (it covers the
    projector and nothing else); anything else is an ordinary window with a title bar and a close button."""
    fullscreen = args.monitor is not None and not args.hidden
    return dict(fullscreen=fullscreen, decorated=not fullscreen, floating=fullscreen)


def _find_display(infos, remembered):
    """Index in `infos` ((name, width, height, x, y) each) of the output's display, or None. Found by (name, size) so it
    survives Windows reordering the displays; a display of the same size under another name (a renamed driver) counts,
    but never the first one (the laptop's own screen)."""
    return _mo.find_remembered(infos, remembered)


def _find_ours(infos, remembered, others):
    """_find_display, passing over the displays in `others`: a screen of the same make and size is not ours."""
    return _find_display([i if tuple(i) not in others else (None, 0, 0, i[3], i[4]) for i in infos], remembered)


def monitor_action(before, after, remembered, at=None):
    """What to do with the output window when the display list changes: ("park", None) when its display went away,
    ("restore", info) when it came back, ("move", info) when it is still there but sits elsewhere or has another
    size, else ("none", None). `at` is the display (name, w, h, x, y) the window was put on, when that is known: it
    tells two screens of the same make apart (a laptop screen and a projector are both "Generic PnP Monitor")."""
    if at is None:
        was, now = _find_display(before, remembered), _find_display(after, remembered)
    else:
        seen = [tuple(i) for i in before]
        was = seen.index(tuple(at)) if tuple(at) in seen else None
        now = _find_ours(after, remembered, set(seen) - {tuple(at)})
    if was is not None and now is None:
        return "park", None
    if was is None and now is not None:
        return "restore", after[now]
    if was is not None and now is not None and tuple(before[was]) != tuple(after[now]):
        return "move", after[now]
    return "none", None


def _on_a_display(infos, x, y, w):
    """True when the title bar of a window at (x, y), w wide, lies on one of the displays."""
    px, py = x + w // 2, y + 12
    return any(ix <= px < ix + iw and iy <= py < iy + ih for _name, iw, ih, ix, iy in infos)


def pick_headless_monitor(infos):
    """For --headless without --monitor: choose the external projector (index 1) when 2+ displays exist, else 0."""
    if len(infos) >= 2:
        return 1
    if len(infos) == 1:
        return 0
    return None


def plan_window(args, remembered, infos):
    """Where the output window opens. `remembered` holds the settings' `window` {x, y, w, h} and `monitor` {index, name, w, h};
    `infos` are the displays now, (name, width, height, x, y) each. The command line wins over what was remembered
    (`--monitor`, `--windowed`, `--size`); a hidden test run ignores it all. Returns {monitor: index or None (windowed),
    size, pos: (x, y) or None, note: one log line or None}. A remembered display that is not connected gives a windowed
    output on the primary display and a note; a remembered position that is off every display is dropped."""
    hidden = bool(getattr(args, "hidden", False))
    rw, rm = (None, None) if hidden else (remembered.get("window"), remembered.get("monitor"))
    out0 = None if hidden else remembered.get("output")          # entry 0 of the `outputs` setting, when there is one
    # --size, then output 1's own size from the outputs setting, then the remembered window, then the default
    size = _size(args.size) if args.size is not None else (
        tuple(out0["size"]) if out0 and out0.get("size") else (rw["w"], rw["h"]) if rw else _size(DEFAULT_SIZE))
    mon, note, at = None, None, None
    if args.monitor is not None:
        mon = args.monitor
    elif out0 and out0.get("display") is not None and not getattr(args, "windowed", False):
        i = _mo.find_display(infos, out0["display"])
        if out0.get("mode") == "fullscreen":
            if i is not None:
                mon = i
            else:
                note = f"output 1's display {out0['display']!r} is not connected: opening windowed on the primary display"
        elif i is not None:
            at = (infos[i][3] + 60, infos[i][4] + 60)
    elif rm and not getattr(args, "windowed", False):
        i, n = _find_display(infos, (rm["name"], rm["w"], rm["h"])), rm.get("index")
        if isinstance(n, int) and 0 <= n < len(infos) and tuple(infos[n][:3]) == (rm["name"], rm["w"], rm["h"]):
            i = n                                                   # two screens of the same make and size: the number decides
        if i is not None:
            mon = i
        else:
            note = f"remembered display {rm['name']!r} is not connected: opening windowed on the primary display"
    if mon is None and not hidden and getattr(args, "headless", False) and not getattr(args, "windowed", False):
        mon = pick_headless_monitor(infos)
    pos = at
    if pos is None and mon is None and rw and note is None and _on_a_display(infos, rw["x"], rw["y"], size[0]):
        pos = (rw["x"], rw["y"])
    return dict(monitor=mon, size=size, pos=pos, note=note)


_key_warn = None
_hubs = {}


def on_monitors(glfw, fn):
    """Call fn() whenever the display list changes. glfw has ONE monitor callback; this shares it between the main
    window and the extra output windows."""
    hub = _hubs.get(id(glfw))
    if hub is None or hub[0] is not glfw:
        listeners = []

        def dispatch(*_a):
            for f in list(listeners):
                try:
                    f()
                except Exception as ex:
                    _key_failure(ex)
        hub = _hubs[id(glfw)] = (glfw, listeners, dispatch)
        glfw.set_monitor_callback(dispatch)
    hub[1].append(fn)
    return fn


def _key_failure(ex):
    global _key_warn
    if _key_warn is None:
        _key_warn = Once(log=_say)
    _key_warn("key", ex)


class GlfwWindow:
    """The output window on glfw. Everything here runs on the render thread."""

    def __init__(self, glfw, win, ctx, renderer, mode, remembered=None):
        self.glfw, self.win, self.ctx, self.renderer, self.mode = glfw, win, ctx, renderer, mode
        self.remembered, self._check, self._parked = remembered, False, False
        self.help = HelpState()                      # the key list drawn over the picture (H)
        self.monitor_choice = None                   # {index, name, w, h} when the output is full screen on a display
        self.at = None                               # the display (name, w, h, x, y) it is full screen on, when known
        self._infos = self._monitor_infos() if remembered is not None else []
        self._watching = False
        if remembered is not None:
            self._watch_displays()

    def _watch_displays(self):
        if not self._watching:
            self._watching = True
            on_monitors(self.glfw, lambda: setattr(self, "_check", True))

    def _monitor_infos(self):
        out = []
        for m in self.glfw.get_monitors():
            try:
                vm, (x, y) = self.glfw.get_video_mode(m), self.glfw.get_monitor_pos(m)
                name = self.glfw.get_monitor_name(m)
                out.append((name.decode(errors="replace") if isinstance(name, bytes) else str(name), vm.size.width, vm.size.height, x, y))
            except Exception:
                pass
        return out

    def should_close(self):
        return bool(self.glfw.window_should_close(self.win))

    def framebuffer_size(self):
        return self.glfw.get_framebuffer_size(self.win)

    def swap(self):
        self.glfw.swap_buffers(self.win)

    def poll(self, wait=None):
        if wait:
            self.glfw.wait_events_timeout(wait)
        else:
            self.glfw.poll_events()
        self.fly_service()

    def service(self):
        """Hot-plug: park the borderless window when its display is unplugged (it must not cover the panel on the
        laptop screen), put it back when the display returns. The engine and the server keep running throughout."""
        if not self._check:
            return
        self._check = False
        after = self._monitor_infos()
        if self.remembered is None:                        # an ordinary window (again): it stays where it is
            self._infos = after
            return
        taken = getattr(self, "taken", None)               # displays the extra output windows sit on: never ours
        try:
            held = {tuple(i) for i in taken()} if taken is not None else set()
        except Exception:
            held = set()
        action, info = monitor_action([i for i in self._infos if tuple(i) not in held],
                                      [i for i in after if tuple(i) not in held], self.remembered, self.at)
        self._infos = after
        g = self.glfw
        if action == "park":
            _say("[stage] output display unplugged: output window parked (engine and panel keep running)")
            g.set_window_attrib(self.win, g.FLOATING, False)
            g.iconify_window(self.win)
            self._parked = True
        elif action in ("restore", "move"):
            _name, w, h, x, y = info
            if self.at is not None:
                self.at = tuple(info)
            if action == "restore":
                _say(f"[stage] output display is back: window restored at {x},{y} {w}x{h}")
                g.restore_window(self.win)
                g.set_window_attrib(self.win, g.FLOATING, True)
                self._parked = False
            g.set_window_pos(self.win, x, y)
            g.set_window_size(self.win, w, h)

    # ---- another screen while running (stage.placement)
    def displays(self):
        return self._monitor_infos()

    def on_displays(self, fn):
        on_monitors(self.glfw, fn)

    def on_display(self):
        """The display (name, w, h, x, y) the output is full screen on, or None (a window)."""
        if not self.mode["fullscreen"]:
            return None
        if self.at is not None:
            return self.at
        i = _find_display(self._infos, self.remembered) if self.remembered is not None else None
        return tuple(self._infos[i]) if i is not None else None

    def place(self, index, geometry=None):
        """Move the output: borderless full screen on display `index`, or (None) into an ordinary window at `geometry`
        {x, y, w, h}, else on the first display. As open_window does it, without opening another window."""
        g, infos = self.glfw, self._monitor_infos()
        if g.get_window_attrib(self.win, g.ICONIFIED):
            g.restore_window(self.win)
        full = index is not None
        g.set_window_attrib(self.win, g.DECORATED, not full)
        g.set_window_attrib(self.win, g.FLOATING, full)
        self.mode = dict(fullscreen=full, decorated=not full, floating=full)
        self._infos, self._parked = infos, False
        if full:
            name, w, h, x, y = self.at = tuple(infos[index])
            self.remembered = (name, w, h)
            self.monitor_choice = dict(index=index, name=name, w=w, h=h)
            self._watch_displays()
        else:
            self.at = self.remembered = self.monitor_choice = None
            geo = geometry if geometry and _on_a_display(infos, geometry["x"], geometry["y"], geometry["w"]) else None
            w, h = (geometry["w"], geometry["h"]) if geometry else _size(DEFAULT_SIZE)
            x, y = (geo["x"], geo["y"]) if geo else (infos[0][3] + 60, infos[0][4] + 60) if infos else (60, 60)
        g.set_window_pos(self.win, x, y)
        g.set_window_size(self.win, w, h)

    def geometry(self):
        """{x, y, w, h} of a windowed output worth remembering, else None (full screen, minimised, parked, no size)."""
        if self.mode["fullscreen"] or self._parked:
            return None
        g = self.glfw
        if g.get_window_attrib(self.win, g.ICONIFIED):
            return None
        (x, y), (w, h) = g.get_window_pos(self.win), g.get_window_size(self.win)
        return dict(x=int(x), y=int(y), w=int(w), h=int(h)) if w >= 160 and h >= 90 and x > -30000 and y > -30000 else None

    def _install_keys(self):
        if getattr(self, "_key_cb", None) is None:
            self._key_cb = self._on_key                     # keep a reference for as long as the window lives
            self.glfw.set_key_callback(self.win, self._key_cb)

    def on_record_key(self, fn):
        """Ctrl+R in the output window calls fn() (recording)."""
        self._rec_fn = fn
        self._install_keys()

    def on_qr_key(self, fn):
        """Q in the output window toggles the pairing QR overlay."""
        self._qr_fn = fn
        self._install_keys()

    def on_key_commands(self, submit, deck_info=None):
        """The other keys of the output window (see stage.keys): each becomes the engine command the panel would send,
        passed to submit(cmd). deck_info() -> (current deck, number of decks) for the column and deck keys. They work
        with no browser connected. Esc and every unlisted key do nothing."""
        self._cmd_fn, self._deck_info = submit, deck_info
        self._install_keys()

    def on_fly_keys(self, submit, is_on):
        """Hands-on flying (stage.humanfly, stage.keys.FlyKeys): V switches it; while is_on() says it is on, W A S D
        Q E, the arrows, J L K I, C, Space and R fly instead of their usual meaning. Losing the focus lets every key go."""
        self._fly, self._fly_fn = FlyKeys(is_on), submit
        self._install_keys()
        setter = getattr(self.glfw, "set_window_focus_callback", None)
        if setter is not None and getattr(self, "_focus_cb", None) is None:
            self._focus_cb = self._on_focus                 # keep a reference for as long as the window lives
            setter(self.win, self._focus_cb)

    def _on_focus(self, _win, focused):
        try:
            fly = getattr(self, "_fly", None)
            if fly is not None and not focused:
                for cmd in fly.blur():
                    self._fly_fn(cmd)
        except Exception as ex:                              # a glfw callback must never raise
            _key_failure(ex)

    def fly_service(self, now=None):
        """Every frame: a held fly key is said again (the engine lets axes go that nobody repeats)."""
        fly = getattr(self, "_fly", None)
        if fly is not None and fly.held:
            for cmd in fly.keepalive(time.monotonic() if now is None else now):
                self._fly_fn(cmd)

    def _on_key(self, _win, k, _scancode, action, mods):
        try:
            self.handle_key(k, action, mods)
        except Exception as ex:                              # a glfw callback must never raise
            _key_failure(ex)

    def handle_key(self, k, action, mods):
        """One key event (what the glfw callback calls; tests call it directly)."""
        g = self.glfw
        rec = getattr(self, "_rec_fn", None)
        if rec is not None and record_key(k, action, mods, g):
            rec()
            return
        help_ = getattr(self, "help", None)
        if help_ is not None and k == getattr(g, "KEY_H", None) and not mods & (g.MOD_CONTROL | g.MOD_ALT | g.MOD_SUPER):
            if action == g.PRESS:
                help_.press()
            elif action == g.RELEASE:
                help_.release()
            return
        fly = getattr(self, "_fly", None)
        if fly is not None:
            taken = fly.event(k, action, mods, g)
            if taken is not None:                            # a fly key: not GO, not resync, not QR overlay
                for cmd in taken:
                    self._fly_fn(cmd)
                return
        qr_fn = getattr(self, "_qr_fn", None)
        if qr_fn is not None and k == getattr(g, "KEY_Q", None) and action == g.PRESS and not mods & (g.MOD_CONTROL | g.MOD_ALT | g.MOD_SUPER):
            qr_fn()
            return
        submit = getattr(self, "_cmd_fn", None)
        if submit is not None:
            for cmd in key_commands(k, action, mods, g, getattr(self, "_deck_info", None)):
                submit(cmd)

    def close(self):
        try:
            self.glfw.destroy_window(self.win)
        finally:
            if getattr(self, "owns_glfw", True):             # an extra output window leaves glfw to the main one
                _hubs.pop(id(self.glfw), None)
                self.glfw.terminate()


class GlfwPipeline:
    """Decoding, the clip cache and the compositor, drawing into the output window."""

    def __init__(self, ctx, cache, loader, comp, preview_fbo, preview_tex):
        self.ctx, self.cache, self.loader, self.comp = ctx, cache, loader, comp
        self.preview_fbo, self.preview_tex = preview_fbo, preview_tex
        self.recorder = None
        self._hold = None                    # (texture, framebuffer, (w, h)): the picture a freeze holds
        self._painter = None                 # the help overlay's painter, made at first use
        self._qr_painter = None              # the pairing QR overlay's painter, made at first use
        self._focus_painter = None           # the focus chart's painter, made at first use
        self.spout = None                    # the Spout output (stage.spout_out.SpoutOutput), set by the backend
        self._shown = None                   # (framebuffer, (w, h)) the last render drew its output into
        self._in_program = False             # ... and it drew the program picture into the mapping's program texture
        self._aside = None                   # (texture, framebuffer): the output's place while the window is minimised

    def capture(self, drawn):
        """Right after the screen render, before the preview (which may reuse the output's buffers): hand the
        compositor's final pass to the recorder. drawn False (minimised): no picture, the recorder still keeps time."""
        if self.recorder is None:
            return
        fo = self.comp.final_output if drawn else None
        self.recorder.frame({"output": fo} if fo is not None else {})

    lights = None                            # a stage.lights.LightsControl (start_lights sets it)
    _light_sampler = None

    def sample_lights(self, dt):
        """After the screen render: a tiny copy of the picture for the lights, read back without waiting. Nothing is done
        (or made) while no light follows the picture."""
        if self._light_sampler is None:
            if not self.lights.wants_picture():
                return
            from .render.lightsample import LightSampler
            self._light_sampler = LightSampler(self.ctx, self.lights)
        self._light_sampler.step(self.comp.final_output, dt, self.ctx.screen)

    def pin(self, ids):
        self.cache.pin(ids)

    def service(self):
        if getattr(self, "_forget", False):                 # asked for from another thread: done here, on the render thread
            self._forget = False
            fn = getattr(self.cache, "forget_failed", None)
            if fn is not None:
                fn()
        self.cache.service()

    def note_dt(self, dt):
        """This frame's time step (the loop calls it every frame, also while frozen, when render() is skipped)."""
        self._dt = dt

    # ---- freeze: the last picture is kept in a texture and blitted to the window while the compositor is skipped
    @property
    def holding(self):
        return self._hold is not None

    def _shared(self):
        m = getattr(self, "mapping", None)
        return m is not None and bool(getattr(m, "extra_outputs", None))

    def hold(self, fw, fh):
        """Keep what the window's back buffer holds now (call right after the screen render, before the swap). With
        several output windows the program texture itself is what a freeze holds (the compositor is skipped), so
        nothing needs copying."""
        if self._shared():
            return
        self.release_hold()
        src = self.ctx.screen
        if fw <= 0 or fh <= 0:                              # minimised, drawn for the Spout output only
            if self._shown is None:
                return
            src, (fw, fh) = self._shown
        tex = self.ctx.texture((fw, fh), 4)
        fbo = self.ctx.framebuffer([tex])
        self.ctx.copy_framebuffer(tex, src)
        self._hold = (tex, fbo, (fw, fh))

    def present_held(self, fw, fh):
        """Draw the held picture into the back buffer. False when there is none. A window that changed size gets the
        held picture scaled to it (never a live frame: that would leak through the freeze)."""
        if self._shared():
            m = self.mapping
            if not m.program_frames:
                return False
            m.redraw(self.ctx.screen, fw, fh, getattr(self, "_dt", 1.0 / 60.0))
            if fw > 0 and fh > 0:
                self._shown = (self.ctx.screen, (fw, fh))
            return True
        h = self._hold
        if h is None:
            return False
        if fw <= 0 or fh <= 0:
            return True                                     # minimised: held, and there is no window to show it in
        self._shown = (self.ctx.screen, (fw, fh))
        if h[2] != (fw, fh):
            from OpenGL import GL as gl
            self.ctx.screen.use()                           # first: without it Mesa loses the copy into a window that just changed size
            gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, h[1].glo)
            gl.glBindFramebuffer(gl.GL_DRAW_FRAMEBUFFER, 0)
            gl.glBlitFramebuffer(0, 0, h[2][0], h[2][1], 0, 0, int(fw), int(fh), gl.GL_COLOR_BUFFER_BIT, gl.GL_LINEAR)
            self.ctx.screen.use()
            return True
        self.ctx.copy_framebuffer(self.ctx.screen, h[1])
        return True

    def release_hold(self):
        h, self._hold = self._hold, None
        for part in (h[1], h[0]) if h else ():
            try:
                part.release()
            except Exception:
                pass

    def black_out(self):
        """The window's back buffer black, whatever was drawn into it: the last thing before the swap in a BLACKOUT."""
        self.ctx.screen.use()
        self.ctx.screen.clear(0.0, 0.0, 0.0, 1.0)

    def draw_help(self, fw, fh, lines):
        """The key list over the picture. Called after the recorder and the monitor have their frame: never recorded."""
        if self._painter is None:
            self._painter = overlay_mod.OverlayPainter(self.ctx)
        self._painter.draw(fw, fh, tuple(lines), lambda: overlay_mod.help_image(lines))

    def draw_qr(self, fw, fh, key, make_image):
        """The phone pairing QR over the picture. Drawn after recorder and monitor capture: never recorded."""
        if self._qr_painter is None:
            self._qr_painter = overlay_mod.OverlayPainter(self.ctx)
        self._qr_painter.draw(fw, fh, key, make_image)

    def draw_focus(self, fw, fh, kind, charts):
        """The focus chart over the whole window, pixel for pixel. Drawn after recorder and monitor capture: never recorded."""
        if self._focus_painter is None:
            from .focuschart import FocusPainter
            self._focus_painter = FocusPainter(self.ctx, charts)
        self._focus_painter.draw(self.ctx.screen, fw, fh, kind)

    def attach_mapping(self, store, program_size, log=_say, display=None):
        """Projection mapping (stage.mapping): from now on render() goes through the mapped output stage, which draws
        exactly as before while the window's output has no surfaces and no edge blend."""
        from .mapping.output_pass import MappingOutput
        store.program_size = tuple(program_size)
        for o in store.outputs:
            o.set.frame_aspect = program_size[0] / program_size[1]
        self.mapping = MappingOutput(self.ctx, store, program_size, log=log)
        self.mapping.surf.later = True                      # a new shape is worked out beside the show
        self.mapping_display = display

    def set_flash_limit(self, on):
        """The performer's switch for the output flash limiter (a compositor without a live switch keeps the state it
        was built with)."""
        fn = getattr(self.comp, "set_flash_limit", None)
        if fn is not None:
            fn(bool(on))

    # ---- the Spout output (stage.spout_out): off unless switched on, and then none of this runs
    @property
    def spout_active(self):
        s = getattr(self, "spout", None)
        return s is not None and s.active

    def _render_aside(self, plan, dt):
        """The window is minimised (it has no size) and the Spout output is on: the same picture, drawn into a target
        of its own of the size the window had."""
        m, size = getattr(self, "mapping", None), None
        if self._shown is not None:
            size = self._shown[1]
        elif m is not None:
            size = m.program_size
        else:
            size = (1280, 720)
        if self._aside is None or self._aside[1].size != tuple(size):
            self._release_aside()
            tex = self.ctx.texture(tuple(size), 4)
            self._aside = (tex, self.ctx.framebuffer([tex]))
        fbo = self._aside[1]
        fbo.use()
        fbo.viewport = (0, 0) + tuple(size)
        if m is not None:
            m.want_program = self._want_program(m, *size)
            n = m.program_frames
            m.render(self.comp, plan, fbo, size[0], size[1], dt)
            self._in_program = m.program_frames != n
        else:
            self.comp.render(plan, fbo, dt=dt)
        self._shown = (fbo, tuple(size))

    def _release_aside(self):
        a, self._aside = self._aside, None
        for part in (a[1], a[0]) if a else ():
            try:
                part.release()
            except Exception:
                pass

    def _want_program(self, m, fw, fh):
        """A window smaller than the program picture: draw the program at its full size (the window shows it scaled
        down), so what is sent is not the small window's picture enlarged."""
        if not self.spout_active:
            return False
        from .spout_out import same_shape
        pw, ph = m.program_size
        return self.spout.picture == "program" and fw < pw and fh < ph and same_shape((fw, fh), (pw, ph))

    def send_spout(self, drawn):
        """Right after capture(): this frame's picture to the Spout output. drawn False: the output is held (freeze)."""
        s = getattr(self, "spout", None)
        if s is None or not s.tick():
            return
        kind, m = s.picture, getattr(self, "mapping", None)
        size = m.program_size if m is not None else None
        try:
            if kind == "mapped":
                if self._shown is not None and (drawn or self._shown[0] is self.ctx.screen):
                    s.from_framebuffer(kind, self._shown[0].glo, self._shown[1])     # held: the window has it again
                elif s.has(kind):
                    s.repeat()
                elif self._hold is not None:
                    s.from_framebuffer(kind, self._hold[1].glo, self._hold[2])
            elif not drawn and s.has(kind):
                s.repeat()
            elif self._in_program:                          # the program target is this picture, finished
                s.from_texture(kind, m.program_tex.glo, size)
            elif drawn:
                fo = self.comp.final_output
                if fo is not None:
                    s.from_final(fo[0], fo[1], size)
                else:
                    s.repeat()
            elif self._hold is not None:                    # switched on during a freeze
                s.from_framebuffer(kind, self._hold[1].glo, self._hold[2], size)
        finally:
            self.ctx.screen.use()

    def render(self, plan, fw, fh, dt):
        m = getattr(self, "mapping", None)
        self._dt = dt
        if (fw <= 0 or fh <= 0) and self.spout_active:
            self._render_aside(plan, dt)
            return
        self._shown, self._in_program = (self.ctx.screen, (fw, fh)), False
        if m is not None:
            m.want_program = self._want_program(m, fw, fh)
            n = getattr(m, "program_frames", 0)
            if getattr(m, "extra_outputs", None):            # several windows: window 0 shows output 0
                if fw > 0 and fh > 0:
                    m.store.attach_window(0, (fw, fh))
            else:
                m.store.attach_output(self.mapping_display, (fw, fh))
            m.render(self.comp, plan, self.ctx.screen, fw, fh, dt)
            self._in_program = getattr(m, "program_frames", 0) != n
            return
        self.ctx.screen.use()
        self.ctx.viewport = (0, 0, fw, fh)
        self.comp.render(plan, None, dt=dt)

    def render_preview(self, plan):
        if self.preview_fbo is None:
            return
        self.comp.render_preview(plan, self.preview_fbo)

    def monitor_jpeg(self, name):
        return self.comp.monitor_jpeg(name)

    def monitor_jpeg_at(self, name):
        return self.comp.monitor_jpeg_at(name)

    def forget_failed(self):
        """Library paths changed (a scan found clips): let clips that failed for want of a path try again. Called from
        the scan and import threads, so it only raises a flag; service() (render thread) does it: the cache is never
        touched from two threads."""
        self._forget = True

    def release(self):
        parts = [self._light_sampler, getattr(self, "mapping", None), self.comp, self.cache, self.preview_fbo, self.preview_tex]
        for part in parts:
            try:
                if part is not None:
                    part.release()
            except Exception as ex:
                _say(f"[stage] closing renderer: {_one_line(ex)}")
        for fn in (self.release_hold, self._release_aside, self._painter.release if self._painter is not None else None,
                   self._focus_painter.release if self._focus_painter is not None else None,
                   self._qr_painter.release if self._qr_painter is not None else None):
            try:
                if fn is not None:
                    fn()
            except Exception as ex:
                _say(f"[stage] closing renderer: {_one_line(ex)}")
        if self.loader is not None:
            _bounded(self.loader.close, "decoder", STEP_LIMIT)


class StartupError(Exception):
    """A start-up failure whose message is already fit to show as the one line."""


def _glfw_infos(glfw):
    """(name, width, height, x, y) of every display now."""
    out = []
    for m in glfw.get_monitors():
        try:
            vm, (x, y), name = glfw.get_video_mode(m), glfw.get_monitor_pos(m), glfw.get_monitor_name(m)
            out.append((name.decode(errors="replace") if isinstance(name, bytes) else str(name), vm.size.width, vm.size.height, x, y))
        except Exception:
            pass
    return out


class GlfwBackend:
    settings = None                          # a stage.settings.Settings (read at start for the window), set by run()

    def open_window(self, args):
        import glfw
        import moderngl
        if not glfw.init():
            raise StartupError("could not start the window system (glfw)")
        win = None
        try:
            memory = getattr(self, "settings", None)
            remembered = dict(window=memory.get("window"), monitor=memory.get("monitor")) if memory is not None else {}
            if memory is not None:
                try:
                    remembered["output"] = _mo.config(memory.get("outputs"))[0] if memory.get("outputs") else None
                except ValueError:
                    pass
            plan = plan_window(args, remembered, _glfw_infos(glfw))
            if plan["note"]:
                _say(f"[stage] {plan['note']}")
            args = argparse.Namespace(**dict(vars(args), monitor=plan["monitor"]))
            width, height = plan["size"]
            mode = output_mode(args)
            glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
            glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
            glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
            glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
            glfw.window_hint(glfw.AUTO_ICONIFY, False)                 # stay up when the panel's window takes the focus
            if args.hidden:
                glfw.window_hint(glfw.VISIBLE, False)
                glfw.window_hint(glfw.FOCUSED, False)
            remembered, pos, choice = None, None, None
            if mode["fullscreen"]:
                monitors = glfw.get_monitors()
                if not 0 <= args.monitor < len(monitors):
                    raise StartupError(f"--monitor {args.monitor}: this machine has {len(monitors)} display(s)")
                mon = monitors[args.monitor]
                vm = glfw.get_video_mode(mon)
                width, height = vm.size.width, vm.size.height
                pos = glfw.get_monitor_pos(mon)
                name = glfw.get_monitor_name(mon)
                remembered = (name.decode(errors="replace") if isinstance(name, bytes) else str(name), width, height)
                choice = dict(index=args.monitor, name=remembered[0], w=width, h=height)
                glfw.window_hint(glfw.DECORATED, False)
                glfw.window_hint(glfw.FLOATING, True)
            win = glfw.create_window(width, height, "Stage output", None, None)
            if not win:
                raise StartupError("could not open the output window")
            if pos is None and not mode["fullscreen"]:
                pos = plan["pos"]
            if pos is not None:
                glfw.set_window_pos(win, *pos)
            glfw.make_context_current(win)
            glfw.swap_interval(0 if args.no_vsync or args.hidden else 1)
            ctx = moderngl.create_context()
            window = GlfwWindow(glfw, win, ctx, ctx.info.get("GL_RENDERER", "?"), mode, remembered)
            window.size = (width, height)
            window.monitor_choice = choice
            window.at = (*remembered, *pos) if remembered is not None else None
            return window
        except BaseException:
            if win:
                glfw.destroy_window(win)
            glfw.terminate()
            raise

    def make_pipeline(self, window, args, resolve_path):
        from .decode.cache import ClipCache
        from .decode.loader import LoopLoader
        from .render import Compositor
        from .sources import SourceCache
        ctx = window.ctx
        lean_gate = getattr(args, "_lean_gate", None)
        from .lean.budgets import loader_limits
        loader = LoopLoader(**loader_limits(getattr(lean_gate, "profile", None)))
        cache = comp = preview_tex = preview_fbo = None
        preview_on = getattr(getattr(lean_gate, "profile", None), "preview_enabled", True) if lean_gate is not None else True
        try:
            from .lean.budgets import stream_ring_mb
            # clips and live sources, one cache; a clip too big to hold whole (a long clip) streams through a ring
            cache = SourceCache(ClipCache(ctx, loader, vram_budget_mb=args.vram, stream_mb=stream_ring_mb(args.vram)),
                                ctx, lean=lean_gate)
            comp = Compositor(ctx, cache, size=window.size, resolve_path=resolve_path,
                              flash_limit=bool(getattr(args, "flash_limit_start", False)), lean=lean_gate)
            comp.watch_speed(getattr(getattr(lean_gate, "profile", None), "active", False))
            if preview_on:
                preview_tex = ctx.texture(PREVIEW_SIZE, 4)
                preview_fbo = ctx.framebuffer([preview_tex])
        except BaseException:
            for fn in (comp.release if comp else None, cache.release if cache else None):
                if fn:
                    try:
                        fn()
                    except Exception:
                        pass
            loader.close()
            raise
        return GlfwPipeline(ctx, cache, loader, comp, preview_fbo, preview_tex)

    def make_extras(self, window, pipeline, engine, args, submit=None, deck_info=None, rec=None):
        """The extra output windows (a second and third projector, stage.extra_outputs), opened from the `outputs`
        setting and kept in step with it live. None without projection mapping (they share its program picture)."""
        if getattr(pipeline, "mapping", None) is None or getattr(engine, "outputs", None) is None:
            return None
        from .extra_outputs import ExtraOutputs
        ex = ExtraOutputs(window.glfw, window, pipeline, engine.outputs, hidden=bool(args.hidden), log=_say, submit=submit,
                          deck_info=deck_info, rec=rec, on_monitors=lambda fn: on_monitors(window.glfw, fn))
        pipeline.extras = ex
        return ex

    def make_spout(self, window, pipeline, control):
        """The picture as a Spout sender (stage.spout_out). It opens nothing until it is switched on."""
        from .spout_out import SpoutOutput
        pipeline.spout = SpoutOutput(window.ctx, control, log=_say)
        return pipeline.spout

    def make_recorder(self, window, pipeline, args, source):
        """The performance recorder (stage.recorder): files in <state>/recordings/, sound from the analyser's capture
        (source, or None for silence)."""
        from .recorder import for_stage
        rec = for_stage(window.ctx, source, Path(args.state), window.size, log=_say)
        pipeline.recorder = rec
        return rec


# ---------------------------------------------------------------------------------------------- start and stop

def _bounded(fn, name, limit):
    """Run fn on a daemon thread and wait at most `limit` seconds. True when it finished."""
    box = {}

    def work():
        try:
            fn()
        except Exception as ex:
            box["err"] = ex

    t = threading.Thread(target=work, name=f"stage-close-{name}", daemon=True)
    t.start()
    t.join(limit)
    if t.is_alive():
        _say(f"[stage] closing {name} took too long: leaving it")
        return False
    if "err" in box:
        _say(f"[stage] closing {name}: {_one_line(box['err'])}")
    return True


def _unwind(stack):
    """Run the cleanup steps in reverse. Steps marked bounded run on a thread with a time limit; the others touch
    the window system or GL and must stay on this thread."""
    deadline = time.monotonic() + CLOSE_BUDGET
    while stack:
        name, fn, bounded = stack.pop()
        try:                                         # a second Ctrl+C here must not skip the steps that are left
            if bounded:
                _bounded(fn, name, max(0.3, min(STEP_LIMIT, deadline - time.monotonic())))
            else:
                fn()
        except KeyboardInterrupt:
            _say(f"[stage] closing {name}: interrupted, going on")
        except Exception as ex:
            _say(f"[stage] closing {name}: {_one_line(ex)}")


def make_assistant(engine, library, local_model=None):
    """The panel's Assistant (stage.assistant). It starts switched off with no back end chosen, so nothing is sent to any
    AI until the operator turns it on in the Assistant tab. Creating it also gives the Full show its AI direction hook.
    None if it cannot be made (the show goes on without it)."""
    try:
        from .assistant import Assistant
        return Assistant(engine, library, local_model=local_model)
    except Exception as ex:                                   # never let the assistant stop a show from starting
        _say(f"[stage] the assistant is not available: {_one_line(ex)}")
        return None


def format_pairing_banner(server, show_qr=True, stream=None):
    """Lines printed at startup for the control panel (and phone link + terminal QR when LAN-bound)."""
    host = getattr(server, "host", "127.0.0.1")
    lan_host = getattr(server, "lan_host", None)
    phone_url = getattr(server, "phone_url", server.url)
    lines = [f"[stage] control panel: {server.url}"]
    if host not in ("127.0.0.1", "localhost", "::1"):
        if lan_host:
            lines.append(f"[stage] phone panel: {phone_url}")
            if show_qr:
                try:
                    lines.append(pairing_mod.terminal_qr(phone_url, stream=stream))
                except ValueError:
                    pass
        else:
            lines.append("[stage] note: no LAN address found yet (connect Wi-Fi or a phone hotspot, then reload).")
    return lines


def start_server(engine, library, panel_dir, host, port, token=None, on_imported=None, assistant=None,
                 pairing=None, on_token_rotated=None):
    """Start the panel server. A port that cannot be had (in use, or refused by Windows) falls back to any free port
    and says so; any other failure raises."""
    srv = StageServer(engine, library, panel_dir, host=host, port=port, token=token, warn=_say, on_imported=on_imported,
                      assistant=assistant, pairing=pairing, on_token_rotated=on_token_rotated)
    try:
        srv.start()
    except OSError as ex:
        if not port:
            raise
        _say(f"[stage] port {port} is not available ({_reason(ex)}): using another free port instead")
        srv = StageServer(engine, library, panel_dir, host=host, port=0, token=token, warn=_say, on_imported=on_imported,
                          assistant=assistant, pairing=pairing, on_token_rotated=on_token_rotated)
        srv.start()
        _say(f"[stage] the panel is on port {srv.port} instead of {port}")
    return srv


def _reason(ex):
    return " ".join(str(getattr(ex, "strerror", None) or ex).split())[:80]


def attach_hands(engine, state_dir, lean, stack):
    """Live hands (stage.livehands): off until a person switches it on; not made at all in Lean Mode. Returns the desk, or None."""
    if lean or getattr(engine, "attach_livehands", None) is None:
        return None
    from .livehands.desk import LiveHands
    from .sources.camera import CameraSource
    desk = LiveHands(state_dir, kept=engine.settings.get("livehands"), job=engine._post_job, log=lambda m: engine._err(0, "livehands", m), keep=lambda d: engine.settings.update(livehands=d))
    stack.append(("live hands", desk.close, True))
    CameraSource.hands = desk.camera
    stack.append(("hands camera", lambda: setattr(CameraSource, "hands", None), True))      # a later Stage in this process starts clean
    engine.attach_livehands(desk)
    return desk


def run(args, backend):
    """Open everything, run the frame loop, release everything. Returns the exit code (0, or 1 after a failure)."""
    library_root = Path(args.library)
    stack, step = [], "start"
    code = 0
    try:
        new = welcome_mod.is_new(library_root, args.state)              # asked before anything here writes a file
        early = Settings(Path(args.state) / "settings.json", log=lambda m: None)    # read once: the window and the sound input
        apply_local_model_setting(args, early)
        try:
            backend.settings = early
        except AttributeError:
            pass
        step = "output window"
        window = backend.open_window(args)
        stack.append(("window", window.close, False))
        _say(f"[stage] graphics: {window.renderer}")
        lean_sel, lean_gate, lean_gl_audit, lean_mem = _resolve_lean(args, window, early)
        lean_prof = lean_sel.profile
        args._lean_gate = lean_gate
        args._lean_profile = lean_prof
        args._lean_mem = lean_mem
        if (not lean_prof.active and "nvidia" not in window.renderer.lower()
                and "geforce" not in window.renderer.lower()):
            _say("[stage] note: not running on the NVIDIA card. In Windows Settings > Display > Graphics, set python.exe "
                 "to High performance.")
        if lean_prof.active:
            _say(f"[stage] lean mode: preset={lean_prof.name} tier={lean_sel.tier} ({lean_sel.reason})")
            if not getattr(args, "vram_given", False) or args.vram > lean_prof.vram_budget_mb:
                args.vram = lean_prof.vram_budget_mb
        warn = Once(log=_say)
        step = "library"
        library = Library(library_root)
        stack.append(("library", library.close, True))
        step = "sound"
        analyzer = audio_mod.Analyzer()
        source = audio_input = sidechain_input = sidechain_analyzer = None
        if getattr(args, "test_tone", None):                       # tests: a generated sine instead of the sound card
            source = audio_mod.LoopbackSource(analyzer, capture=tone_capture(args.test_tone))
            stack.append(("sound", source.stop, True))
            _quiet(source.start, warn, "sound capture")
        elif not args.no_audio:
            audio_choice = early.get("audio_input")
            block_mic = lean_prof.active and not lean_prof.microphone_allowed
            if block_mic and isinstance(audio_choice, dict) and audio_choice.get("kind") == "input":
                audio_choice = dict(name="none", kind="none")      # Lean Mode blocks mic unless --allow-audio-input
            source = audio_input = AudioInput(analyzer, choice=audio_choice, log=_say)
            stack.append(("sound", source.stop, True))
            _quiet(source.start, warn, "sound capture")
            # the second input (for `sidechain` drivers) is off unless one was chosen: while it is "none" no capture
            # is opened, no thread runs and the engine is not given its analyzer, so it costs nothing per frame
            sc_choice = early.get("sidechain_input") or dict(name="none", kind="none")
            if block_mic and isinstance(sc_choice, dict) and sc_choice.get("kind") == "input":
                sc_choice = dict(name="none", kind="none")
            sidechain_analyzer = audio_mod.Analyzer(tempo=False)
            sidechain_input = AudioInput(sidechain_analyzer, choice=sc_choice,
                                         devices=audio_input.devices, log=_say)
            stack.append(("sidechain", sidechain_input.stop, True))
            if sidechain_input.state()["kind"] != "none":
                _quiet(sidechain_input.start, warn, "sidechain capture")
        step = "engine"
        engine = Engine(library_root, Path(args.state), analyzer=analyzer, library=library)
        stack.append(("engine", engine.close, True))
        attach_lean = getattr(engine, "attach_lean", None)
        if attach_lean is not None:
            _quiet(lambda: attach_lean(lean_sel, gate=lean_gate, gl_audit=lean_gl_audit, memory_watchdog=lean_mem),
                   warn, "lean")
            if (not getattr(args, "hidden", False) and getattr(engine, "settings", None) is not None
                    and (lean_prof.active or getattr(args, "lean", None) is not None)):
                _quiet(lambda: engine.settings.update(lean=lean_sel.to_setting()), warn, "lean setting")
        log = make_session_log(engine, args)                        # who changed what (stage.obs); the engine closes it
        if log is not None and log.status()["on"]:
            _say(f"[stage] note: the session log is on, in {log.folder} (Setup > Session log switches it off)")
        # the optional senses: a voice in the music (fed by the Analyzer), lyrics, and movement seen by a camera source
        from .senses import Senses
        from .sources.camera import CameraSource
        attach_senses = getattr(engine, "attach_senses", None)
        if attach_senses is not None and lean_prof.senses_enabled:
            senses = Senses(early.get("senses"), state_dir=args.state)
            stack.append(("senses", senses.close, True))
            if hasattr(analyzer, "feed"):
                analyzer.voice = senses.voice
            CameraSource.room = senses.room
            stack.append(("room", lambda: setattr(CameraSource, "room", None), True))   # a later Stage in this process starts clean
            _quiet(lambda: attach_senses(senses), warn, "senses")
        _quiet(lambda: attach_hands(engine, args.state, lean_prof.active, stack), warn, "live hands")
        def _select_audio(inp, c):
            dev, kind = c["device"], c.get("kind")
            if lean_prof.active and not lean_prof.microphone_allowed:
                if kind == "input":
                    raise ValueError("microphones are disabled in Lean Mode")
                if kind is None:
                    resolve = getattr(inp, "resolve", None)
                    if callable(resolve):
                        resolved = resolve(dev, None)
                        if resolved.get("kind") == "input":
                            try:
                                lb = resolve(dev, "loopback")
                            except ValueError:
                                raise ValueError("microphones are disabled in Lean Mode") from None
                            return inp.select(lb["name"], lb["kind"])
                        return inp.select(resolved["name"], resolved["kind"])
                    if isinstance(dev, str) and dev.strip().lower() not in ("loopback", "none"):
                        return inp.select(dev, "loopback")
            return inp.select(dev, kind)

        if audio_input is not None:                                # the sound input picker: panel command, route and packet
            engine.audio_input_command = lambda c: _select_audio(audio_input, c)
            engine.audio_input_state = audio_input.state
            engine.audio_devices_fn = (
                (lambda: [d for d in audio_input.devices() if d.get("kind") != "input"])
                if (lean_prof.active and not lean_prof.microphone_allowed) else audio_input.devices
            )
        if sidechain_input is not None:
            def sidechain_select(c):                               # runs on the render thread, like every command
                choice = _select_audio(sidechain_input, c)
                engine.sidechain_analyzer = sidechain_analyzer if choice["kind"] != "none" else None
                return choice
            engine.sidechain_input_command = sidechain_select
            engine.sidechain_input_state = sidechain_input.state
            engine.sidechain_analyzer = sidechain_analyzer if sidechain_input.state()["kind"] != "none" else None
        _attach_play(engine, args, lean_prof, warn, _say)
        remember = RememberWindow(window, engine, args)
        stack.append(("window place", remember.save, False))        # before the window goes (it is read from the window)
        midi = start_midi(engine, Path(args.state),
                          enabled=(not getattr(args, "no_midi", False)) and lean_prof.midi_enabled, warn=warn)
        if midi is not None:
            stack.append(("midi", midi.close, True))

        def scan():
            _quiet(library.rescan, warn, "library scan")
            refresh = getattr(engine, "refresh_paths", None)       # clips the show uses may be known now
            if refresh is not None:
                _quiet(refresh, warn, "clip paths")

        threading.Thread(target=scan, daemon=True, name="stage-rescan").start()

        def resolve_path(clip_id):
            """The clip's video path from the engine's dict (filled off this thread); a miss is asked for again later.
            A live source id (live:spout:..., live:camera:...) has no file: the id itself goes to the source cache."""
            if isinstance(clip_id, str) and clip_id.startswith(LIVE_PREFIX):
                return clip_id
            path = engine.clip_paths.get(clip_id)
            if path is None:
                engine.request_path(clip_id)
            return path

        step = "renderer"
        apply_flash_flags(engine, args)
        if getattr(args, "tempo_match", None):                      # this run only; the setting file is not changed
            from .tempomatch import parse_mode
            engine.tempo_match = parse_mode(args.tempo_match)
        if getattr(args, "reactivity", None) is not None:           # this run only; the setting file is not changed
            from .reactivity import parse_level
            engine.reactivity = parse_level(args.reactivity)
            engine.reactor.set_level(engine.reactivity)
        if getattr(args, "footage_pulse", None):                    # this run only; the setting file is not changed
            engine.reactor.set_footage_pulse(args.footage_pulse)
        if getattr(args, "reactive", None) == "rich":
            from .reactivity import preset as _rx_preset
            for _c in _rx_preset("rich"):
                engine.submit(_c, source="startup")
        args.flash_limit_start = bool(getattr(engine, "flash_limit", False))
        pipeline = backend.make_pipeline(window, args, resolve_path)
        stack.append(("renderer", pipeline.release, False))
        if getattr(pipeline, "comp", None) is not None and getattr(engine, "models_dir", None) is not None:
            pipeline.comp.models_dir = engine.models_dir           # 3D model clips are read from the library's models folder
            pipeline.comp.wall_room = getattr(getattr(engine, "mapping", None), "room", None)
        _quiet(lambda: isf_live.attach(engine, pipeline, analyzer, _say), warn, "ISF shaders")
        engine.monitor_jpeg = pipeline.monitor_jpeg
        engine.monitor_jpeg_at = getattr(pipeline, "monitor_jpeg_at", None)     # the session log's pictures (never an old one)
        watch = make_output_watch(engine, args, lean_prof)          # frozen or black output: a warning, never a change
        if watch is not None:
            stack.append(("output watch", watch.close, True))
        _attach_local_model(engine, args, warn)
        _attach_anchor_agent(engine, args, warn)
        live_sources = getattr(getattr(pipeline, "cache", None), "sources", None)
        if callable(live_sources):                                 # which live sources are open (cameras in use are not probed)
            engine.live_source_ids_fn = lambda: list(live_sources())
        attach = getattr(pipeline, "attach_mapping", None)        # projection mapping (stage.mapping)
        store = getattr(engine, "mapping", None)
        if attach is not None and store is not None:
            rem = getattr(window, "remembered", None)
            if lean_prof.active and lean_prof.output_size and not getattr(args, "program_size_given", False):
                psize = tuple(lean_prof.output_size)
            else:
                psize = program_size(args, early.get("program_size"))
            _quiet(lambda: attach(store, psize, log=lambda m: warn("mapping", RuntimeError(m)), display=rem[0] if rem else None),
                   warn, "mapping")
            if getattr(engine, "outputs", None) is not None:
                engine.outputs.program_size = tuple(psize)
            if lean_prof.active and getattr(pipeline, "mapping", None) is not None:
                _quiet(lambda: _attach_lean_map(engine, pipeline, lean_prof), warn, "lean mapping")
            if lean_prof.active and getattr(store, "room", None) is not None:
                store.room.lean = {"off": "off", "cheap-only": "simple"}.get(lean_prof.post_fx_mode, "")
        control = getattr(engine, "spout_out", None)             # the picture to other programs over Spout (off by default)
        if control is not None:
            apply_spout_flags(control, args, lean_gate)
            make_spout = getattr(backend, "make_spout", None)
            spout = _quiet(lambda: make_spout(window, pipeline, control), warn, "Spout output") if make_spout else None
            if spout is not None:
                stack.append(("Spout output", spout.close, False))  # GL: on this thread, before the renderer goes
        placer = _quiet(lambda: make_placer(window, engine, pipeline), warn, "choosing a screen")
        guard = make_guard(engine, pipeline, args)
        if hasattr(pipeline, "forget_failed"):
            engine.on_paths_changed = pipeline.forget_failed
        step = "recorder"
        by_key = labelled(engine, "keyboard") if hasattr(engine, "submit") else None   # a key on an output window
        make_recorder = getattr(backend, "make_recorder", None) if lean_prof.recorder_enabled else None
        recorder = _quiet(lambda: make_recorder(window, pipeline, args, source), warn, "recorder") if make_recorder else None
        if recorder is not None:                                   # a recorder that cannot start never stops the show
            stack.append(("recorder", lambda: recorder.close(budget=REC_CLOSE), False))      # GL: on this thread
            engine.recorder_command, engine.recorder_state, engine.recorder_private = recorder.command, recorder.state, getattr(recorder, "private_note", None)
            engine.recorder_ready = getattr(recorder, "ready", None)      # (a stand-in recorder may have none)
            engine.recorder_timing = getattr(recorder, "timing", None)     # the session log maps its lines into the video
            on_key = getattr(window, "on_record_key", None)
            if on_key is not None:
                on_key(lambda: by_key({"cmd": "rec", "op": "toggle"}))
        if (getattr(args, "text", None) or "").strip():            # --text: a title from the start, as the Text button would
            engine.submit({"cmd": "text_show", "text": args.text.replace("\\n", "\n"), "unit": "now"}, source="startup")
        if getattr(args, "record_seconds", None):
            if recorder is None:
                raise RuntimeError("--record-seconds needs the recorder, and it is switched off in this mode "
                                   "(Lean Mode turns local video recording off): run with --lean off")
            engine.submit({"cmd": "rec", "op": "start", "seconds": float(args.record_seconds)})
        keys = getattr(window, "on_key_commands", None)               # B F Space ... work with no browser connected
        deck_info = lambda: (engine.comp.deck, len(engine.comp.decks))   # noqa: E731
        if keys is not None and hasattr(engine, "submit"):
            keys(by_key, deck_info)
        fly_keys = getattr(window, "on_fly_keys", None)             # V: fly the 3D model by hand (stage.humanfly)
        if fly_keys is not None and hasattr(engine, "submit") and hasattr(engine, "humanfly"):
            fly_keys(by_key, lambda: engine.humanfly.on)
        make_extras = getattr(backend, "make_extras", None) if lean_prof.extra_outputs_enabled else None          # a second and third projector (the outputs setting)
        if make_extras is not None and hasattr(engine, "submit"):
            step = "output windows"
            rec_key = (lambda: by_key({"cmd": "rec", "op": "toggle"})) if recorder is not None else None
            extras = _quiet(lambda: make_extras(window, pipeline, engine, args, by_key, deck_info, rec_key), warn, "output windows")
            if extras is not None:
                stack.append(("output windows", extras.close, False))   # GL: on this thread, before the renderer goes
        if hasattr(engine, "attach_osc"):                             # OSC in and out (off unless asked for)
            osc_bridge = start_osc(engine, args, deck_info, warn)
            if osc_bridge is not None:
                stack.append(("osc", osc_bridge.close, True))
        _quiet(lambda: apply_link_flag(engine, args), warn, "Ableton Link")     # shared tempo (off unless switched on)
        if hasattr(engine, "attach_lights"):                          # lighting fixtures (off unless switched on)
            start_lights(engine, args, pipeline, warn)
        step = "control panel"
        def imported():
            """Videos were imported and the library rescanned: find their paths and let failed clips try again."""
            refresh = getattr(engine, "refresh_paths", None)
            if refresh is not None:
                refresh()
            forget = getattr(pipeline, "forget_failed", None)
            if forget is not None:
                forget()

        assistant = make_assistant(engine, library, local_model=getattr(args, "local_model", None)) if lean_prof.assistant_enabled else None
        if assistant is not None:
            stack.append(("assistant", assistant.close, True))       # closed after the server (the stack unwinds last first)
        pairing_state = pairing_mod.PairingState(overlay=bool(getattr(args, "qr_overlay", False)))
        on_qr = getattr(window, "on_qr_key", None)
        if on_qr is not None:
            on_qr(pairing_state.toggle_overlay)
        show_qr = not getattr(args, "no_qr", False)

        def on_rotated(srv):
            link = srv.phone_url if srv.lan_host else srv.url
            _say(f"[stage] panel token rotated: {link}")
            if srv.lan_host and show_qr:
                try:
                    _say(pairing_mod.terminal_qr(srv.phone_url))
                except ValueError:
                    pass

        server = start_server(engine, library, HERE / "panel", args.host, args.port, on_imported=imported,
                              assistant=assistant, pairing=pairing_state, on_token_rotated=on_rotated)
        stack.append(("server", server.stop, True))
        if hasattr(engine, "bake_command"):                        # scenes as loops, drawn beside the show (stage.bake.job)
            from .bake.job import HarvestJob
            harvest = HarvestJob(library_root, busy=getattr(engine, "_performing", lambda: ""), lean=lambda: bool(getattr(engine, "lean_active", False)), after=getattr(server, "start_rescan", lambda: None),
                                 look=getattr(engine, "room_look_now", dict))
            engine.bake_command, engine.bake_state = harvest.command, harvest.state
            stack.append(("harvest", harvest.close, True))
        server.welcome = welcome_mod.Welcome(new)
        for line in format_pairing_banner(server, show_qr=show_qr):
            _say(line)
        if not (args.no_browser or args.hidden):
            srv_host = getattr(server, "host", "127.0.0.1")
            open_url = getattr(server, "local_url", server.url) if srv_host in ("0.0.0.0", "") else server.url
            if getattr(args, "touch", False):
                open_url += "&phone=1"
            _quiet(lambda: webbrowser.open(open_url), warn, "open browser")
        if not args.hidden:                                           # the screen timeout must not stall a show
            stack.append(("keep awake", awake.keep_awake(), False))    # False: Windows releases on the asking thread only
        lights = getattr(pipeline, "lights", None)
        if lights is not None:
            stack.append(("lights", lights.close, True))             # on the way out: the fixtures go dark first
        step = "running"
        _loop(args, window, engine, pipeline, warn, guard, remember, pairing=pairing_state, server=server, placer=placer)
    except KeyboardInterrupt:
        _say("[stage] stopping (Ctrl+C)")
    except StartupError as ex:
        _say(f"[stage] could not start: {ex}")
        code = 1
    except Exception as ex:
        _say(f"[stage] could not start ({step}): {_one_line(ex)}" if step != "running" else f"[stage] stopped by an error: {_one_line(ex)}")
        code = 1
    finally:
        _unwind(stack)
    return code


def make_placer(window, engine, pipeline):
    """Choosing the screen from the panel (stage.placement), for a window that can be moved."""
    control = getattr(engine, "outputs", None)
    if control is None or not hasattr(window, "place"):
        return None
    from .placement import Placer

    def moved(name):                                         # the mapping output shown is chosen by the display's name
        if hasattr(pipeline, "mapping_display"):
            pipeline.mapping_display = name
    control.placer = Placer(window, control, getattr(engine, "settings", None), on_moved=moved,
                            busy=lambda: bool(getattr(getattr(engine, "automap", None), "running", None)),
                            dark=lambda: _blacked_out(engine))
    return control.placer


class RememberWindow:
    """Saves where the windowed output sits (and which display a full screen one is on) in settings.json, so the next
    start puts it back. Nothing is saved by a hidden test run or when the engine has no settings. `--monitor` is
    remembered, `--windowed` forgets it."""

    def __init__(self, window, engine, args, now=time.monotonic):
        self.window, self.settings, self._now = window, getattr(engine, "settings", None), now
        self.on = self.settings is not None and not getattr(args, "hidden", False)
        self._last, self._at = None, -1e9
        if not self.on:
            return
        try:
            choice = getattr(window, "monitor_choice", None)
            if choice:
                self.settings.update(monitor=choice)
            elif getattr(args, "windowed", False):
                self.settings.update(monitor=None)
        except Exception as ex:
            _say(f"[stage] could not remember the display: {_one_line(ex)}")

    def tick(self):
        if self.on and self._now() - self._at >= REMEMBER_EVERY:
            self._at = self._now()
            self.save()

    def save(self):
        """Remember the window now (every couple of seconds while running, and once more on the way out)."""
        if not self.on:
            return
        geo = getattr(self.window, "geometry", lambda: None)()
        if geo is not None and geo != self._last:
            try:
                self.settings.update(window=geo)
                self._last = geo
            except ValueError:
                pass


def _resolve_lean(args, window, early):
    """Resolve Lean Mode selection, capability gate, OpenGL 4.3 audit, and memory watchdog (never flashes a window)."""
    from .lean import bench as _lb
    from .lean import budgets as _lbud
    from .lean import gate as _lg
    from .lean import gl_audit as _la
    from .lean import profile as _lp

    saved = early.get("lean") if early is not None else None
    mode = getattr(args, "lean", None)
    preset = getattr(args, "lean_preset", None)
    fps_cap = getattr(args, "fps_cap", None)
    ctx = getattr(window, "ctx", None)
    probe = None
    eff_mode = mode if mode is not None else (saved.get("mode", "auto") if isinstance(saved, dict) else "auto")
    if eff_mode != "off":
        if ctx is not None:
            probe = _lb.probe_hardware(ctx=ctx, max_seconds=0.15)
        else:
            rend = str(getattr(window, "renderer", "") or "")
            soft = _lb.is_software_renderer(rend)
            weak = _lb.is_weak_integrated_renderer(rend)
            probe = _lb.HardwareProbe(
                renderer=rend, vendor="", gl_version="", version_code=430 if not soft else 0,
                software_gl=soft, usable_gpu=not soft, ram_mb=_lb.system_memory_mb(),
                logical_cores=max(1, int(os.cpu_count() or 1)),
                gpu_score=0.10 if soft else (0.20 if weak else 1.0),
                cpu_score=1.0, bench_ms=0.0,
            )
    sel = _lp.select_profile(
        mode=mode,
        preset=preset,
        probe=probe,
        saved=saved,
        fps_cap=fps_cap,
        allow_audio_input=bool(getattr(args, "allow_audio_input", False)),
    )
    gate = _lg.CapabilityGate(sel.profile, probe=probe)
    gl_rep = _la.audit_gl_context(ctx, profile=sel.profile) if ctx is not None else None
    mem = _lbud.MemoryWatchdog(sel.profile.process_memory_mb, log=_say) if sel.profile.process_memory_mb > 0 else None
    return sel, gate, gl_rep, mem


def make_guard(engine, pipeline, args):
    """The frame loop's safety net (fallback clip, clip issues, health, watchdog). The watchdog only runs on a real
    display with vsync: a hidden or unpaced run has no frame-time worth warning about."""
    cache = getattr(pipeline, "cache", None)
    paths = getattr(engine, "clip_paths", None)
    probe = safety_mod.ClipProbe(cache, paths.get, request=getattr(engine, "request_path", None), background=True,
                                 models_dir=getattr(engine, "models_dir", None)) \
        if cache is not None and paths is not None else None
    isf_live.watch(probe, pipeline)
    lean_prof = getattr(args, "_lean_profile", None)
    p95_lim = None
    late_lim = None
    if lean_prof is not None and getattr(lean_prof, "fps_cap", None):
        from .lean.budgets import late_ms_for_fps, p95_limit_for_fps
        p95_lim = p95_limit_for_fps(lean_prof.fps_cap)
        late_lim = late_ms_for_fps(lean_prof.fps_cap)
    health = safety_mod.Health(log=_say, watchdog=not (args.hidden or args.no_vsync),
                               cpu=cpu_speed.CpuSpeed().value,
                               p95_limit_ms=p95_lim, late_ms=late_lim,
                               memory_watchdog=getattr(args, "_lean_mem", None))
    return safety_mod.Guard(engine, pipeline, health, probe)


class FrameLog:
    """Where each frame's time goes, one JSON line a second: {t, frames, ms: {step: [mean, max]}}. Switched on by the
    STAGE_FRAME_LOG environment variable (a file path); costs a few perf_counter calls a frame."""

    def __init__(self, path, clock=time.perf_counter, wall=time.time):
        self.path, self.clock, self.wall = path, clock, wall
        self.acc, self.n, self.t0, self.last = {}, 0, clock(), clock()

    def start(self):
        self.last = self.clock()

    def mark(self, name):
        now = self.clock()
        a = self.acc.setdefault(name, [0.0, 0.0])
        d = now - self.last
        a[0] += d
        a[1] = max(a[1], d)
        self.last = now

    def end(self):
        self.n += 1
        now = self.clock()
        if now - self.t0 < 1.0:
            return
        row = dict(t=round(self.wall(), 3), frames=self.n,
                   ms={k: [round(1000 * v[0] / self.n, 2), round(1000 * v[1], 2)] for k, v in self.acc.items()})
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        except OSError:
            pass
        self.acc, self.n, self.t0 = {}, 0, now


def _blacked_out(engine):
    """Is BLACKOUT on? False when the engine cannot say (it never raises for this)."""
    state = getattr(engine, "safety_state", None)
    try:
        return bool(state()["blackout"]) if state is not None else False
    except Exception:
        return False


def _attach_lean_map(engine, pipeline, profile):
    """Lean Mode: how large a mapped picture is drawn, and what is turned down when pictures come late."""
    from .lean.mapping_out import LeanMapping
    from .mapping.outputs import blend_active
    store = engine.mapping

    def mapped():
        o = store.output()
        return bool(o.set.surfaces) or blend_active(o.blend)
    engine.lean_map = LeanMapping(profile.fps_cap or 30, engine.settings.get("lean_map"), mapped=mapped,
                                  loading=lambda: pipeline.cache.stats()["loading"] > 0, log=_say,
                                  scanning=lambda: getattr(engine.automap, "working", bool)(), free=pipeline.cache.clear,
                                  room=getattr(store, "room", None))


def _loop(args, window, engine, pipeline, warn, guard=None, remember=None, pairing=None, server=None, placer=None):
    flog = FrameLog(os.environ["STAGE_FRAME_LOG"]) if os.environ.get("STAGE_FRAME_LOG") else None
    mark = flog.mark if flog is not None else (lambda name: None)
    follow_limiter = Follow(getattr(pipeline, "set_flash_limit", None), log=_say)   # the flash limiter switch
    rec_timed, rec_seen = bool(getattr(args, "record_seconds", None)), False       # --record-seconds: leave when the take is written
    lean_prof = getattr(args, "_lean_profile", None)
    preview_on = getattr(lean_prof, "preview_enabled", True) if lean_prof is not None else True
    fps_cap = getattr(lean_prof, "fps_cap", None) if lean_prof is not None else getattr(args, "fps_cap", None)
    lean_map = getattr(engine, "lean_map", None)
    frames, prev, qr_said = 0, time.perf_counter(), False
    if fps_cap:
        pace = 1.0 / float(fps_cap)
    else:
        pace = 1.0 / 60.0 if (args.hidden or args.no_vsync) else 0.0
    while not window.should_close():
        now = time.perf_counter()
        raw = max(now - prev, 0.0)
        dt = min(raw, 0.25)
        prev = now
        if flog is not None:
            flog.start()
        try:
            plan = engine.frame(dt)
        except Exception as ex:                             # the engine promises not to raise; belt and braces
            warn("engine", ex)
            plan = dict(beat=0.0, master=0.0, layers=[], preview=[])
        mark("engine")
        extras = getattr(pipeline, "extras", None)           # extra output windows (a second and third projector)
        if extras is not None:
            _quiet(extras.tick, warn, "output windows")      # opens / closes windows when the outputs setting changed
        shared = extras is not None and extras.active
        rest = lean_map.stopped(plan) if lean_map is not None else None      # Lean Mode: a camera scan stops the show meanwhile
        if rest is not None:
            plan = rest
        shown = plan if guard is None else guard.plan(plan)  # a clip that cannot be shown is replaced by the fallback clip
        if lean_map is not None:                            # Lean Mode with mapping: what is turned down so that it keeps up
            shown = lean_map.plan(shown)
        try:
            ids = clip_ids(plan)
            if shown is not plan:
                ids |= clip_ids(shown)                      # the broken clip stays pinned so the cache's retry can still work
            fb = getattr(engine, "fallback_clip", None)
            if isinstance(fb, str) and fb and rest is None:
                ids.add(fb)                                 # loaded and kept before it is needed, never decoded in a hurry
            pipeline.pin(ids)
            pipeline.service()
        except Exception as ex:
            warn("clip cache", ex)
        mark("clips")
        fw, fh = window.framebuffer_size()
        if lean_map is not None and getattr(pipeline, "mapping", None) is not None:
            lean_map.window = (fw, fh)
            pipeline.mapping.limit = lean_map.limit()
        visible = fw > 0 and fh > 0                         # a minimised window has no size: draw nothing, do not spin
        capture = getattr(pipeline, "capture", None)
        dark = _blacked_out(engine)
        frozen = bool(getattr(engine, "frozen", False)) and not dark     # F: the last picture is held, the engine keeps running; a blackout shows no held picture
        if not frozen and getattr(pipeline, "holding", False):
            _quiet(pipeline.release_hold, warn, "freeze")
        spout_on = bool(getattr(pipeline, "spout_active", False))   # the picture goes to other programs: drawn even minimised
        send_spout = getattr(pipeline, "send_spout", None)
        shown_any = spout_on or (shared and extras.any_visible())   # an extra window shows something (not minimised, not parked)
        note = getattr(pipeline, "note_dt", None)
        if note is not None:
            _quiet(lambda: note(dt), warn, "freeze")        # a frozen frame's aids fade with THIS frame's time step
        if visible or shown_any:                            # several windows: the program is drawn even if this one is not
            held = False
            present = getattr(pipeline, "present_held", None) if frozen else None
            if present is not None:
                try:
                    held = bool(present(fw, fh))
                except Exception as ex:
                    warn("freeze", ex)
            if held:
                if capture is not None:                     # the recorder keeps time and repeats its last picture
                    _quiet(lambda: capture(False), warn, "recording")
                if send_spout is not None:
                    _quiet(lambda: send_spout(False), warn, "Spout output")
            else:
                drew = True
                try:
                    in_force = getattr(engine, "flash_limit_in_force", None)   # the saved switch (or the auto setting and a pilot)
                    follow_limiter(in_force() if in_force is not None else getattr(engine, "flash_limit", False))
                    pipeline.render(shown, fw, fh, dt)
                except Exception as ex:
                    drew = False
                    warn("draw", ex)
                mark("render")
                hold = getattr(pipeline, "hold", None) if frozen and drew else None   # never hold a broken frame
                if hold is not None:
                    _quiet(lambda: hold(fw, fh), warn, "freeze")
                if capture is not None:                     # after the screen render, before the preview
                    _quiet(lambda: capture(True), warn, "recording")
                if getattr(pipeline, "lights", None) is not None and drew:   # the colours the lights follow
                    _quiet(lambda: pipeline.sample_lights(dt), warn, "lights")
                mark("record")
                if send_spout is not None:                  # after the output stage: blackout and the limiter are in it
                    _quiet(lambda: send_spout(drew), warn, "Spout output")
                    mark("spout")
            if preview_on:
                try:
                    pipeline.render_preview(plan)
                except Exception as ex:
                    warn("draw preview", ex)
            show = getattr(getattr(engine, "figures", None), "show", None)
            if show is not None and hasattr(getattr(pipeline, "comp", None), "figures_monitor"):       # the Figures tab is open somewhere
                _quiet(lambda: pipeline.comp.figures_monitor(show), warn, "figures")
            mark("preview")
            help_ = getattr(window, "help", None)
            draw_help = getattr(pipeline, "draw_help", None)
            if visible and draw_help is not None and help_ is not None and help_.visible and not dark:
                _quiet(lambda: draw_help(fw, fh, HELP_LINES), warn, "help")      # last: never in a recording or the monitor
            elif visible and draw_help is not None and not dark:  # the sign comes by itself with the flying: not in a blackout
                hfly = getattr(engine, "humanfly", None)          # the FLY sign: only when its setting puts it on the output
                if hfly is not None and hfly.on and hfly.on_output:
                    sign = "FLY: " + ("MODEL" if hfly.mode == "model" else "CAMERA")
                    _quiet(lambda: draw_help(fw, fh, (sign,)), warn, "fly sign")
            draw_qr = getattr(pipeline, "draw_qr", None)
            if visible and not dark and draw_qr is not None and pairing is not None and pairing.overlay and server is not None:
                qr_key = (pairing.token_version, server.display_host, server.port)
                _quiet(lambda: draw_qr(fw, fh, qr_key, lambda: pairing_mod.qr_image(
                    server.phone_url, label=pairing_mod.overlay_label(server.display_host, server.port))), warn, "qr overlay")
            focus = getattr(engine, "focus", None)
            draw_focus = getattr(pipeline, "draw_focus", None)
            if visible and not dark and draw_focus is not None and focus is not None and focus.kind(0) is not None:
                _quiet(lambda: draw_focus(fw, fh, focus.kind(0), focus.charts), warn, "focus chart")       # over everything but a blackout
            if visible and dark:                             # the last word: whatever is ever drawn over the picture, a blackout is black
                _quiet(getattr(pipeline, "black_out", lambda: None), warn, "blackout")
            if dark and pairing is not None and pairing.overlay:
                if not qr_said:
                    qr_said = True
                    _say("[stage] the pairing QR code is hidden while BLACKOUT is on. It appears when the blackout ends (B in the output window, or "
                         "BLACKOUT in a panel). To pair now, use the link printed above.")
            else:
                qr_said = False
            if shared:
                _quiet(lambda: extras.frame(dt), warn, "output windows")          # each extra draws and swaps (no vsync)
            if visible:
                window.swap()                                                     # the main window waits for vsync
            if visible or shown_any:
                _quiet(gpu_wait.finish, warn, "graphics wait")      # here, not inside a draw call: see stage/gpu_wait.py
            mark("swap")
        elif capture is not None:                           # no picture: the recorder still keeps time
            _quiet(lambda: capture(False), warn, "recording")
        if send_spout is not None and not (visible or shown_any):
            _quiet(lambda: send_spout(False), warn, "Spout output")     # nothing is drawn: it still notices being switched off
        try:
            window.service()
        except Exception as ex:
            warn("display change", ex)
        if extras is not None:
            _quiet(extras.service, warn, "display change")
        if placer is not None:
            _quiet(placer.service, warn, "choosing a screen")     # a screen that was only tried goes back by itself
        if guard is not None:
            guard.frame(raw, visible and frames > 0)         # the time between two frames, as the audience sees it
        if lean_map is not None:
            lean_map.frame(raw, visible and frames > 0)
        if remember is not None:
            _quiet(remember.tick, warn, "window place")      # a glfw error while displays change must not end the show
        others = not visible and (spout_on or (shared and extras.any_visible()))   # the main window is minimised, an extra one is not
        window.poll(None if visible or others else IDLE_WAIT)
        mark("poll")
        if (pace and visible) or others:                    # no vsync to wait on: do not spin a whole core
            time.sleep(max(0.0, (pace or 1.0 / 60.0) - (time.perf_counter() - now)))
        mark("sleep")
        if flog is not None:
            flog.end()
        frames += 1
        if args.frames and frames >= args.frames:
            break
        recorder = getattr(pipeline, "recorder", None)
        if rec_timed and recorder is not None:
            if recorder.auto_pending():
                rec_seen = True
            elif rec_seen:
                break


def _attach_anchor_agent(engine, args, warn):
    """The vision agent that places morph anchors (stage.anchor_desk, --anchor-agent). It is opt-in: by default the
    desk only gets the agent for a person's click in the panel and nothing is ever placed unasked; `on` also lets
    models that join a morph chain, and an AI's asking, use it. Nothing is called here (only looked for on PATH).
    A run of a fixed number of frames (tests) never has an agent."""
    desk = getattr(engine, "anchor_desk", None)
    if desk is None:
        return
    try:
        desk.auto, desk.agent = False, None
        if getattr(args, "frames", 0):
            return
        on = getattr(args, "anchor_agent", "off") == "on"
        from . import anchor_agent as _ag
        cli = _ag.ClaudeCLI()
        if cli.exe:
            desk.agent, desk.auto = cli, on
        elif on:
            warn("anchor agent", "the claude command line was not found: no anchors are placed unasked")
    except Exception as ex:
        warn("anchor agent", ex)


def apply_local_model_setting(args, settings):
    """No --local-model given: the `local_model` setting (`entheoloom model --use NAME`) names the local model."""
    if getattr(args, "local_model", None) is None:
        try:
            args.local_model = settings.get("local_model")
        except Exception:                                  # the default model then
            pass


def _attach_local_model(engine, args, warn):
    """The co-pilot's local model (stage.localmodel). Nothing is asked, loaded or downloaded until the operator chooses
    "From: Local model" in the co-pilot; a problem here never stops the show."""
    if not hasattr(engine, "attach_local_model"):
        return
    try:
        from . import audio as _audio
        from . import localmodel as _lm
        engine.audio_glitches_fn = _audio.discontinuities
        if getattr(args, "hidden", False) or getattr(args, "no_vsync", False):
            engine.target_fps = 60.0                  # the loop is paced to 60 then; with vsync the run's usual rate is used
        engine.attach_local_model(_lm.LocalPicker(model=getattr(args, "local_model", None) or _lm.DEFAULT_MODEL))
    except Exception as ex:
        warn("local model", ex)


def main(argv=None):
    args = parse_args(argv)
    if args.size is not None:
        _size(args.size)
    _size(args.program_size)
    library_root = Path(args.library)
    if not library_root.is_dir():
        raise SystemExit(f"the loop library folder does not exist: {library_root}")
    if hasattr(signal, "SIGBREAK") and threading.current_thread() is threading.main_thread():
        def stop(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGBREAK, stop)                 # Ctrl+Break (and a console close) end the show cleanly too
    return run(args, GlfwBackend())


def labelled(engine, source):
    """`engine.submit` for one door (the keyboard, OSC): its commands say where they came in, for the session log."""
    def submit(cmd):
        try:
            return engine.submit(cmd, source=source)
        except TypeError:                                    # an engine whose submit has no `source`
            return engine.submit(cmd)
    return submit


def make_session_log(engine, args):
    """Attach the session log (stage.obs) to the engine. On unless the human switched it off in the Setup sheet;
    --session-log on|off decides for this run only and changes no setting. None when this engine has no log. A log
    that cannot be started never stops the show."""
    attach = getattr(engine, "attach_obs", None)
    if attach is None:
        return None
    try:
        from .obs import SessionLog
        saved = getattr(engine, "settings", None)
        on = saved is None or saved.get("session_log") is not False
        thumbs = (saved is not None and saved.get("session_thumbs") is True) or bool(getattr(args, "session_thumbs", False))
        if getattr(args, "session_log", None) in ("on", "off"):
            on = args.session_log == "on"
        log = SessionLog(Path(args.state) / "sessions", enabled=on, thumbs=thumbs)
        attach(log)
        return log
    except Exception as ex:
        _say(f"[stage] the session log could not start: {_one_line(ex)}")
        return None


def make_output_watch(engine, args, lean_prof=None):
    """The background look at the output (stage.quality.OutputWatch), as `engine.output_watch`. Off in Lean Mode (no
    monitor pictures there), when the `output_check` setting is false, or with --output-check off (this run only; the
    command line wins over the setting). None when it is off or this renderer makes no monitor pictures."""
    if lean_prof is not None and (getattr(lean_prof, "active", False) or not getattr(lean_prof, "monitor_enabled", True)):
        return None
    saved = getattr(engine, "settings", None)
    on = saved is None or saved.get("output_check") is not False
    if getattr(args, "output_check", None) in ("on", "off"):
        on = args.output_check == "on"
    grab = getattr(engine, "monitor_jpeg_at", None)
    if not on or not callable(grab):
        return None
    try:
        from .quality import OutputWatch

        def paused():
            st = engine.safety_state()
            return bool(st.get("frozen") or st.get("blackout"))

        def emit(kind, who=None, **f):
            ob = getattr(engine, "obs", None)
            if ob is not None:
                ob.emit(kind, who, **f)
        watch = OutputWatch(lambda: grab("output"), paused=paused, emit=emit, log=_say)
        engine.output_watch = watch
        return watch
    except Exception as ex:
        _say(f"[stage] the output watch could not start: {_one_line(ex)}")
        return None


def start_osc(engine, args, deck_info=None, warn=None):
    """OSC in and out (stage.osc), from the `osc` setting and --osc-in. The bridge is attached even when both are off,
    so the panel's osc_settings command can switch them on live. None when it could not be made."""
    try:
        from .osc import OscBridge
        bridge = OscBridge(labelled(engine, "osc"), engine.live, settings=getattr(engine, "settings", None), deck_info=deck_info,
                           in_port_override=getattr(args, "osc_in", None), log=_say)
        engine.attach_osc(bridge)
        return bridge
    except Exception as ex:
        if warn is not None:
            warn("osc", ex)
        return None


def start_lights(engine, args, pipeline=None, warn=None):
    """The lighting output (stage.lights), attached even when it is off so the Setup sheet can switch it on. None when it
    could not be made (the show goes on without it)."""
    try:
        from .lights import LightsControl
        flag = getattr(args, "lights", None)
        lights = LightsControl(engine.settings, submit=labelled(engine, "artnet"), override=None if flag is None else flag == "on", log=_say)
        engine.attach_lights(lights)
        if lights.on():
            p = lights.packet()
            _say(f"[stage] lights: sending {p['protocol']} ({p['mode']}), {p['fixtures']} fixtures")
        if pipeline is not None:
            pipeline.lights = lights
        return lights
    except Exception as ex:
        if warn is not None:
            warn("lights", ex)
        return None


def _attach_play(engine, args, lean_prof, warn, log):
    """Play along (stage.playalong): what it may start when a person asks for it. Nothing is started or opened here."""
    play = getattr(engine, "play", None)
    if play is None:
        return
    if not getattr(args, "midi_refused", getattr(args, "no_midi", False)):
        play.start_midi = lambda: start_midi(engine, Path(args.state), warn=warn)
    if not args.no_audio and not getattr(args, "test_tone", None):
        play.open_sound = lambda follower: AudioInput(follower, choice=dict(name="none", kind="none"), log=log)


def start_midi(engine, state_dir, backend=None, enabled=True, warn=None):
    """Give the engine its MIDI controller: every input port opened and rescanned in the background (a controller plugged
    in later just works). Without mido and python-rtmidi installed it still starts and says how to install them.
    Returns the controller, or None when MIDI is switched off or could not start (the program runs without it)."""
    if not enabled:
        return None
    try:
        from .midi import MidiControl
        ctl = MidiControl(state_dir, backend=backend)
        engine.attach_midi(ctl)
        return ctl
    except Exception as ex:
        if warn is not None:
            warn("midi", ex)
        return None


def _quiet(fn, warn, where):
    try:
        return fn()
    except Exception as ex:
        warn(where, ex)
        return None


if __name__ == "__main__":
    sys.exit(main())
