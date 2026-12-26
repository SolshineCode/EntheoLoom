"""The Stage engine: one object that owns the composition, the transport, the clock and the sound analyser.

Only the render thread touches those objects. Every other thread talks to the engine through `submit`, which
queues a command dict, and reads results through `structure()` and `live()`, which return snapshots published at
the end of each `frame`. Show files are read, parsed and written, and the library is asked for clip paths, by a
worker thread, never by the render thread.

What this module is not: it draws nothing, opens no audio device (the app starts capture) and has no HTTP code
(that is stage.server). It imports only stage modules and the standard library.
"""
import collections
import contextlib
import itertools
import json
import math
import os
import queue
import re
import threading
import time
from pathlib import Path

from . import model as _md
from .audio import Analyzer
from .clock import LAUNCH_UNITS as _LAUNCH_UNITS, TAP_GAP, Clock
from .transport import Transport
from . import timeline as _tl
from .timeline_engine import TL_CMDS, TimelineMixin
from .looks_engine import LOOK_CMDS, LooksMixin
from .midi import MIDI_CMDS as _MIDI_CMDS
from . import safety as _sf
from . import tempomatch as _tmatch
from . import reactivity as _rx
from .settings import Settings
from . import senses as _senses
from . import flightpilot as _flight
from . import humanfly as _humanfly
from . import drivers as _drivers
from . import isf as _isf
from . import anchor_desk as _anchor_desk
from . import themedesk as _themedesk
from . import anchors as _anchors
from . import morph as _morph_chain
from . import looks as _lk
from . import localmodel as _lm
from . import changes as _changes
from . import focuschart as _focus
from . import ableton_link as _link
from . import obs as _obs
from .roomsense import OFF_PACKET as _ROOM_OFF, ZERO_SIGNALS as _ROOM_ZERO
from .showpilot import ShowPilot, layer_kind as _showpilot_layer_kind
from .copilot import CoPilot

MAX_PER_FRAME = 64
MAX_QUEUE = 2000
MAX_ERRORS = 8
AUTOSAVE_EVERY = 5.0
MAX_FILE_BYTES = 4 * 1024 * 1024
AUDIO_TEMPO_CONF = 0.6                 # the audio's tempo confidence from which tempo match (auto) follows it
AUDIO_TEMPO_TOL = 0.02                 # the reading must stay within 2 % of itself ...
AUDIO_TEMPO_HOLD = 4.0                 # ... for this many seconds, with no tempo set by hand
STRUCTURE_EVERY = 0.1                  # seconds: the structure text is rebuilt at most this often
PATH_RETRY = 2.0                       # seconds between two lookups of a clip path that was not found
PATHS_TRIED_MAX = 512                  # clip ids remembered as "asked, not found"
SLUG_MAX = 48
_RESERVED = {"con", "prn", "aux", "nul", "autosave"} | {f"com{i}" for i in range(10)} | {f"lpt{i}" for i in range(10)}
_UNITS = _LAUNCH_UNITS                 # one list for the whole program (stage.clock)
LIVE_PREFIX = "live:"                  # a live source id (stage.sources): never a library clip, never in clip_paths
GEN_PREFIX = "gen:"                    # a generator (stage.effects.GENERATORS): no file, never in clip_paths
THEME_WAIT_FRAMES = 60                 # frames a theme show waits for its chapters to lie in the grid before it starts anyway
THEME_ORBIT_REACH = 0.2        # while a theme show runs the camera orbits at most this far from a model's front (36 degrees)
MODEL_SIDECAR_MAX = 64 * 1024          # bytes of a model's <name>.json that are read (title, source, license, tags)
MODEL_PREFIX = "model:"                # a 3D model (stage.meshes): a .glb in models_dir, drawn by the compositor, never in clip_paths
PILOT_POOL_EVERY = 30.0               # seconds: the Full show's copy of the library is refreshed at most this often
PILOT_POOL_MAX = 400                   # library clips the Full show looks at
PILOT_NOT_OPERATOR = frozenset(("showpilot", "select", "rec", "bake", "copilot", "copilot_skip", "copilot_next", "humanfly", "anchors", "theme", "output_place", "focus_chart", "figures", "livehands", "check_picture"))   # commands that do not count as the operator taking over the Full show
CAMERA_PROBE_EVERY = 30.0              # seconds: cameras are probed (their LED lights) at most this often
AGENT_SOURCES = frozenset(("assistant", "agent", "mcp"))   # submit(source=...): commands an AI sent, not a hand
# automatic drivers: a protected clip plays to its end before their launches land (LONG_CLIPS_DESIGN.md). The demo
# pilot is one, but not an AI agent to the flash limiter (that stays the performer's opt-in switch).
AUTO_SOURCES = frozenset(("showpilot", "demopilot")) | AGENT_SOURCES
AGENT_FLASH_HOLD = 120.0               # seconds after an AI's last command during which it counts as playing (flash_limit_auto)


def slugify(name):
    """A show name -> a safe file stem (lowercase letters, digits, - and _). Raises ValueError for an empty one."""
    if not isinstance(name, str):
        raise ValueError("a show name is required")
    slug = re.sub(r"[^a-z0-9_]+", "-", name.lower()).strip("-_")[:SLUG_MAX].strip("-_")
    if not slug:
        raise ValueError("a show name is required")
    if slug in _RESERVED:
        slug += "-show"
    return slug


def _num(v, what):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"{what} must be a number")
    return float(v)


class _Loaded:
    """A show the worker has read and validated, waiting for the render thread to swap it in."""

    def __init__(self, comp, slug, gen, arr=None):
        self.comp, self.slug, self.gen, self.arr = comp, slug, gen, arr


def _r(v, n=4):
    return round(float(v), n) if isinstance(v, (int, float)) and math.isfinite(v) else 0.0


def _opacity_reach(bank):
    """(the most a layer's opacity can reach with its drivers, the sound sources that move it; "*" for a driver that is
    not sound). The Full show uses it to tell a layer that can show from one that never will."""
    from .params import evaluate
    p, base = bank.params["opacity"], bank.base("opacity")
    specs = [s for s in bank.drivers("opacity") if s.get("enabled", True)]
    if not specs:
        return float(p.clean(base)), []
    corners = itertools.product((0.0, 1.0), repeat=len(specs)) if len(specs) <= 4 else ((0.0,) * len(specs), (1.0,) * len(specs))
    top = max(float(evaluate(p, base, list(zip(specs, xs)))) for xs in corners)
    opens = []
    for s in specs:
        w = s.get("source") if s.get("kind") == "audio" and isinstance(s.get("source"), str) else "*"
        if w not in opens:
            opens.append(w)
    return top, opens


class Engine(TimelineMixin, LooksMixin):
    def __init__(self, library_root, state_dir, analyzer=None, clock=None, now=time.monotonic, library=None,
                 autosave_interval=AUTOSAVE_EVERY, sidechain_analyzer=None):
        self.library_root, self.state_dir = Path(library_root), Path(state_dir)
        self.models_dir = self.library_root / "models"      # 3D model clips (stage.meshes): <name>.glb
        self.isf_dir = self.library_root / _isf.FOLDER       # ISF shaders (stage.isf): effects and generators from .fs files
        _isf.load(self.isf_dir)                              # before a show is restored: it may use them
        self.isf_status_fn = None                            # set by the app: fn() -> {name: state} of what the renderer made of them
        self.library = library
        self._now = now
        self._own_clock = clock is None
        self.clock = clock if clock is not None else Clock(now=now)
        self.analyzer = analyzer if analyzer is not None else Analyzer(now=now)
        self.sidechain_analyzer = sidechain_analyzer
        self.autosave_interval = float(autosave_interval)
        self._lock = threading.Lock()              # guards the queue, the id counter and the error list
        self._q = collections.deque()
        self._ids = itertools.count(1)
        self._own_ids = set()                      # ids of queued commands that came from the assistant (under _lock)
        self._pilot_ids = set()                    # ids of queued commands that came from the Full show (under _lock)
        self._auto_ids = set()                     # ids from automatic drivers (Full show, AI senders): play-to-end applies
        self._after_end = []                       # automatic slot edits waiting for a protected clip's end:
        #                                            (layer uid, play, cid, cmd, ts)
        self._stale_pilot = set()                  # ... of those, the ones queued for a show that has since been replaced
        self._agent_t = None                       # when the assistant or an agent last sent a command (the engine's clock)
        self._operator_cmds = 0                    # commands applied or rejected that did not come from the assistant
        self._pilot_ops = 0                        # operator commands as the Full show counts them (no select, no showpilot)
        self._pilot_now = False                    # true while one of the Full show's own commands is being applied
        # Full show (stage.showpilot): off at every start and after a show load, never saved
        self.showpilot = ShowPilot(seed=0)
        self.showpilot_ai = None                   # fn(context, done) -> None, non-blocking; done(direction | None) from any thread
        self._pilot_pool, self._pilot_pool_t, self._pilot_pool_busy = [], -math.inf, False
        self._pilot_dirs = collections.deque(maxlen=4)
        # Co-pilot (stage.copilot): proposals in PREVIEW. Off at every start, never saved
        self.copilot = CoPilot(seed=0)
        self.copilot_local = None                  # as copilot_ai, for source "local" (attach_local_model sets it)
        self.local_model = None                    # stage.localmodel.LocalPicker, or None
        self.target_fps = None                     # the frame rate the output aims for; None: this run's usual rate (a median)
        self.audio_glitches_fn = None              # set by the app: fn() -> how many times the sound was dropped so far
        self._local_at, self._local_glitches, self._local_probed, self._local_cam_at = None, None, False, None
        self._local_fps = collections.deque(maxlen=60)       # one frame rate a second, for the last minute
        self.copilot_ai = None                     # fn(context, done) -> None, non-blocking; done(answer | None) from any thread
        self._copilot_answers = collections.deque(maxlen=4)
        self._errors = collections.deque(maxlen=MAX_ERRORS)
        self._closed = False
        # render-thread state
        self.comp = _md.Composition.new(4, 8)
        self.transport = Transport(self.comp)
        self._sel_layer_uid = self.comp.layers[0].uid if self.comp.layers else None   # selection follows uids, not indexes
        self._sel_cell_ref = None
        self._load_gen = 0                                        # only the newest show_load / show_new may swap in
        self._struct_wanted, self._values_stale = False, False
        self._shows_changed = False
        self._as_lock, self._as_payload, self._as_queued = threading.Lock(), None, False
        self._no_autosave = False
        self._own_library = False
        self.on_paths_changed = None
        self.sources_lister = None          # tests: fn(busy_cameras, include_cameras, camera_cache_s) -> [dict]; default stage.sources
        self._sources_lock = threading.Lock()  # one listing at a time: a second panel request gets the cached camera probe
        self.live_source_ids_fn = None      # set by the app: fn() -> ids of the live sources that are open (cameras in use)
        self.recorder_command = None        # set by the app: fn(cmd dict) on the render thread, ValueError when malformed
        self.recorder_state = None          # set by the app: fn() -> the `rec` dict of the live packet
        self.recorder_ready = None          # set by the app: fn() -> "" when a take can start, else why not
        self._rec_failed = False
        self.bake_command = None            # optional offline bake handler: fn(validated cmd dict)
        self.bake_state = None              # optional fn() -> the `bake` dict of the live packet
        self._bake_failed = False
        self._known_ids = set()
        self._show = None
        self._rev, self._last_comp_rev = 0, self.comp.revision     # _rev: structure revision (structural edits only)
        self._edit = 0                                            # every change of the composition, values included
        self._clean_edit = 0
        self._autosaved_edit, self._last_autosave = 0, -math.inf
        self._struct_last = -math.inf
        self._vdirty, self._values = True, {}
        self._values_next, self._last_adj = {}, self.comp.adjust_rev     # NEXT: pending-side values; adjust_rev as last seen
        self._last_shape = self.comp.adjust_shape
        self._tap_off, self._tap_last = None, None
        self.clip_paths = {}                                      # clip id -> video path, filled off the render thread
        self._paths_pending, self._paths_tried = set(), {}
        self._paths_lock = threading.Lock()
        self._lib_lock = threading.Lock()
        self._shows = set()
        self._fps, self._last_frame_t = 0.0, None
        self._plan = None
        self._wall_may = None                             # (comp revision, whether a `blocks` transition may come)
        self._last_signals = {}
        self._structure = (0, "{}")
        self._live = {}
        self.midi = None                           # a stage.midi.MidiControl, attached by attach_midi
        # worker thread for files
        self._wq = queue.Queue()
        self._worker = None
        self._wlock = threading.Lock()
        self._write_failed = False
        # show-day safety net (see stage.safety): one blackout / freeze state for the keys, MIDI and the panel
        self._black = None                         # master level kept by a BLACKOUT, or None
        self._frozen = False
        self.clip_issues, self.health = [], None   # set each frame / twice a second by the app (clips that cannot be shown, health)
        self.audio_input_command = None            # set by the app: fn(cmd dict) -> the new choice, ValueError when refused
        self.audio_input_state = None              # set by the app: fn() -> {name, kind, ok, error}
        self.audio_devices_fn = None               # set by the app: fn() -> [{name, kind, default}] (any thread)
        self.sidechain_input_command = None        # set by the app: fn(cmd dict) -> new choice
        self.sidechain_input_state = None          # set by the app: fn() -> {name, kind, ok, error}
        self.settings = Settings(self.state_dir / "settings.json", schedule=self._post_job)
        self.fallback_clip = self.settings.get("fallback_clip")
        self.launch_unit = self.settings.get("launch_unit", "bar")   # what a go / launch with no unit of its own waits for
        # the output flash limiter is the performer's switch and starts off (the owner's decision, 2026-12-06); the
        # app's render loop hands it to the compositor. The assistant can never change it (`settings` is refused).
        # flash_limit_auto, also off by default, additionally limits while an automatic performer plays (the owner's
        # decision, 2026-12-18: nothing ever switches the limiter on by itself).
        self.flash_limit = self.settings.get("flash_limit") is True
        # tempo match (stage.tempomatch): off unless switched on. Only acts once the music's tempo is known.
        self.tempo_match = _tmatch.parse_mode(self.settings.get("tempo_match"))
        # reactivity (stage.reactivity): 0..2, default 1. The Reactor turns the frame's sound and beat into the rx.* signals
        # that the reactive preset's drivers read; it never touches the flash limiter.
        self.reactivity = _rx.parse_level(self.settings.get("reactivity"))
        self.reactor = _rx.Reactor(self.reactivity)
        self._tempo_src = None                     # how the tempo became known: tap, ctl, midi, link, audio, soundtrack
        self._audio_tempo = None                   # (bpm, since) of the steady audio reading being watched
        self.vision = None                         # stage.visionjobs.VisionJobs, made on first use (opt-in vision events)
        self._vision_beatmap = None                # the last `vision` op beatmap result, for the live packet
        self._vision_shown = None                  # what the last `vision` op show printed, for the live packet
        self._motion_cache = {}                    # clip id -> (read at, the sidecar's motion block or None)
        self.flash_limit_auto = self.settings.get("flash_limit_auto") is True
        # Optional senses (stage.senses.Senses: voice, lyrics, the room through a camera). The app attaches one with
        # attach_senses; without it the room signals are 0 and the packet says so. The assistant cannot change them.
        self.senses = None
        self.livehands = None                      # a stage.livehands.desk.LiveHands, attached by the app (attach_livehands); None in Lean Mode
        self.senses_config = _senses.clean(self.settings.get("senses"))
        # projection mapping (stage.mapping): the venue's surfaces, kept in mapping.json, never in a show
        from .mapping.outputs import MappingStore
        self.mapping = MappingStore(self.state_dir / "mapping.json", post=self._post_job,
                                    now=now, log=lambda m: self._err(0, "surf", m))
        self.mapping.models_dir = self.models_dir
        from .play.desk import Desk
        self.figures = Desk(self, self.state_dir / "figures.json")       # figures that play with the room (stage.play)
        from .scenes.desk import Desk as ScenesDesk
        self.scenes = ScenesDesk(self, self.state_dir / "scenes")        # what is on the wall, kept by role, for any other room (stage.scenes)
        self.mapping.room.room_file = self.state_dir / "room3d.json"      # the measured room, put there by `entheoloom rig room --use`
        self.mapping.room.form_file = self.state_dir / "form.npz"        # the measured form of trunks and the like: `entheoloom rig form --use`
        self._wall_look_rev = None
        self.mapping.room.space_file = self.state_dir / "space.npz"      # the whole room, for the illusions: `entheoloom rig space --use`
        self.mapping.seen.set_ = lambda v: self.submit(dict(cmd="batch", cmds=[dict(cmd="set", path=f"comp/{k}", value=round(x, 4), adjust="live") for k, x in v.items()]))
        self._objects_init()                                  # calibrated real objects (stage.mapping.objects)
        from .mapping.multiout import OutputsControl          # output windows (several projectors), in settings.json
        self.outputs = OutputsControl(self.settings, self.mapping)
        self.focus = self.mapping.focus = _focus.FocusChart()      # the chart to turn a projector's lens by: never saved, off at every start
        from .spout_out import SpoutControl                    # the picture as a Spout sender (off by default)
        self.spout_out = SpoutControl(self.settings)
        self.link = _link.LinkControl(self.settings, self.clock)     # Ableton Link: joins nothing until the app calls link.start()
        self.osc = None                                        # a stage.osc.OscBridge, attached by the app (attach_osc)
        self.lights = None                                     # a stage.lights.LightsControl, attached by the app (attach_lights)
        self.lean_selection = None                             # Lean Mode (stage.lean), attached by the app (attach_lean)
        self.lean_gate = None
        self.lean_gl_audit = None
        self.lean_memory = None
        self.lean_map = None                                   # how mapping keeps up in Lean Mode (stage.lean.mapping_out)
        from .playalong import PlayAlong                       # a person plays an instrument and the picture follows (off until chosen)
        self.play = PlayAlong(self, now)
        # the session log (stage.obs.SessionLog), attached by the app (attach_obs); None: nothing is logged, at no cost
        self.obs = None
        self._who = {}                             # queued command id -> (source, who) for the log (under _lock)
        self._sent = {}                            # ... -> the command as it was sent, when submit() rewrote it (slot_from_*)
        self.changes = _changes.Changes()          # the last few changes and who made them, for the panel (stage.changes)
        self._obs_cp_by = None                     # who sent the last GO or co-pilot command while an idea was offered
        self.flight = _flight.FlightPilot()        # the Full show flies playing 3D models (stage.flightpilot)
        self.humanfly = _humanfly.HumanFly()       # a human flies the playing 3D model by hand (stage.humanfly)
        # morph anchors (stage.anchors): the `anchors` command and placing them in the background. No agent here and
        # nothing placed unasked: the app sets the agent, and `--anchor-agent on` opts in to the automatic way
        self.anchor_desk = _anchor_desk.AnchorDesk(lambda: self.models_dir, post=self._post_job, emit=self._anchors_emit)
        self._anchors_at, self._anchors_seen = None, frozenset()
        self.theme_desk = _themedesk.ThemeDesk(self._theme_sources, post=self._post_job, emit=self._theme_emit)
        self._theme_wait = None                    # a theme show that starts once its chapters lie in the grid
        self._hf_held, self._hf_dt, self._hf_who, self._ai_ids = False, 0.0, None, set()
        self._flight_hold, self._flight_hold_beat = {}, None
        self._flight_ok = set()                    # (deck, layer, column) of model clips that came on with a taken co-pilot idea
        self._flight_was, self._flight_taken = False, 0
        self._cur_who = None                       # ... of the command being applied now
        self.recorder_timing = None                # set by the app: fn() -> {file, ago, fps, source} while a take records, else None
        self._obs_rec, self._obs_rec_t0 = None, 0.0
        self._obs_sp = None
        self._obs_cp, self._obs_cp_n = None, (0, 0, 0, 0)
        self._tl_init()
        self._looks_init()
        self._scan_shows()
        self._restore()
        self._publish_structure()
        self._tl_publish()
        self._publish_live()
        self._queue_paths(set(self._known_ids) | ({self.fallback_clip} if self.fallback_clip else set()))

    # ------------------------------------------------------------------ any thread
    def submit(self, cmd, source=None, who=None):
        """Queue one command. Never raises. Returns its id. A full queue drops the command and records an error.
        `source="assistant"` marks the assistant's own commands: every other command counts toward the live packet's
        `operator_commands`. `source` also says where a command came in for the session log (stage.obs.actor: panel,
        keyboard, osc, agent, assistant; None is "unknown", never a guess) and `who` is what the sender said about
        itself (an MCP server's name, its client and the tool; the assistant's request)."""
        try:
            t = self._now()
        except Exception:
            t = None
        if isinstance(cmd, dict) and cmd.get("cmd") == "loopset" and "steps" not in cmd:
            return self._submit_loopset(cmd, source, who)
        sent = cmd                                        # as it was sent: the session log writes this, not what it became
        if isinstance(cmd, dict) and cmd.get("cmd") == "slot_from_library":
            cmd = self._resolve_library_cmd(cmd)
        elif isinstance(cmd, dict) and cmd.get("cmd") == "slot_from_source":
            cmd = self._resolve_source_cmd(cmd)
        elif isinstance(cmd, dict) and cmd.get("cmd") == "slot_from_generator":
            cmd = self._resolve_generator_cmd(cmd)
        elif isinstance(cmd, dict) and cmd.get("cmd") == "slot_from_model":
            cmd = self._resolve_model_cmd(cmd)
        elif isinstance(cmd, dict) and cmd.get("cmd") == "slot_skin":
            cmd = self._resolve_skin_cmd(cmd)
        elif isinstance(cmd, dict) and cmd.get("cmd") == "slot_scene":
            cmd = self._resolve_scene_cmd(cmd)
        elif isinstance(cmd, dict) and cmd.get("cmd") == "slot_morph":
            cmd = self._resolve_morph_cmd(cmd)
        elif isinstance(cmd, dict) and cmd.get("cmd") == "play":
            cmd = self.play.resolve(cmd)
        elif isinstance(cmd, dict) and cmd.get("cmd") == "slot_text":
            cmd = self._resolve_text_cmd(cmd)
        with self._lock:
            cid = next(self._ids)
            if len(self._q) >= MAX_QUEUE:
                name = cmd.get("cmd") if isinstance(cmd, dict) else None
                self._errors.append(dict(id=cid, cmd=str(name)[:32], error="queue full: command dropped"))
                if self.obs is not None:
                    self._obs_cmd(self.obs, cid, cmd, (source, who), "queue full: command dropped", None, None, sent)
            else:
                self._q.append((cid, cmd, t))
                # who sent it: for the live packet's `changes`, the session log, and for `anchors`, whose rules depend on
                # the sender (stage.anchor_desk), with or without a log
                self._who[cid] = (source, who)
                if self.obs is not None:
                    if sent is not cmd:
                        self._sent[cid] = sent
                if source in AGENT_SOURCES and t is not None:
                    self._agent_t = t
                if source in AGENT_SOURCES and self.humanfly.on:
                    self._ai_ids.add(cid)                # an AI's command while a human may be flying (see frame())
                if source in ("assistant", "showpilot"):
                    self._own_ids.add(cid)
                if source == "showpilot":
                    self._pilot_ids.add(cid)
                if source in AUTO_SOURCES:
                    self._auto_ids.add(cid)              # an automatic driver: protected clips play to their end first
        return cid

    def _submit_loopset(self, c, source, who):
        """Sender's thread: {cmd: loopset, id, column?, launch?} becomes the ordinary commands that put a set of loops into an empty column, each clip with its
        mix and what it listens to (stage.loopsets), so each is checked, logged and undone like one sent by hand."""
        from . import loopsets as LS
        try:
            d = LS.get(self.library_root, c.get("id"))
            layers = [i for i, l in enumerate(self.comp.layers) if not l.fx_layer][:len(d["layers"])]
            deck = self.comp.deck
            col = c.get("column")
            if col is None:
                col = LS.free_column(self.comp, layers, deck)
                if col is None:
                    raise ValueError("no column is empty on these layers: say which one")
            elif isinstance(col, bool) or not isinstance(col, int) or not 0 <= col < self.comp.decks[deck].columns:
                raise ValueError("there is no such column")
            steps = LS.commands(d, layers, col, deck, launch=c.get("launch", True) is True)
        except (ValueError, IndexError, AttributeError) as ex:
            return self.submit(dict(cmd="loopset", steps=0, error=str(ex)[:200]), source, who)
        return [self.submit(s, source, who) for s in steps][-1]

    def _cmd_loopset(self, cid, c, ts):
        """Only reached when a set could not be put in place; what went well arrived as ordinary commands."""
        raise ValueError(c.get("error") or "the set could not be loaded")

    def room_look_now(self):
        """The Room look as its controls stand, for harvesting: {room_...: number, model}, without the place it is seen from."""
        from .mapping import room as R
        d = {k: self.comp.bank.base(k) for k in R.NAMES if k not in R.PLACE}
        return dict(d, model=self.mapping.room.model) if self.mapping.room.model else d

    def list_loopsets(self):
        """Any thread: the sets of loops in the library, with how many of their clips are missing. Never raises."""
        from . import loopsets as LS
        try:
            lib = self._get_library()
            return LS.listed(self.library_root, has=lambda i: lib.get(i) is not None)
        except Exception:                                      # noqa: BLE001
            return []

    def _resolve_library_cmd(self, c):
        """HTTP thread: look the clip up in the library and turn the command into a `slot_set` the render thread can
        apply without touching SQLite. A clip that cannot be found keeps the original command, which the render
        thread then rejects with an error."""
        try:
            clip_id = c.get("clip_id")
            if not isinstance(clip_id, str):
                return c
            rec = self._get_library().get(clip_id)
            if rec is None:
                return c
            if not rec.missing:
                with self._paths_lock:
                    self.clip_paths[clip_id] = str(rec.video)
            cmd = dict(cmd="slot_set", deck=c.get("deck"), layer=c.get("layer"), column=c.get("column"),
                       clip=rec.slot_clip(), _as="slot_from_library")
            for k in ("g", "target", "adjust", "only_empty"):                  # the gesture id and the LIVE / NEXT choice carry over
                if k in c:
                    cmd[k] = c[k]
            return cmd
        except Exception:
            return c

    def _check_live_source(self, sid):
        """Reject live sources blocked by the active Lean Mode capability gate."""
        if not self.lean_active or not isinstance(sid, str) or not sid.startswith(LIVE_PREFIX):
            return
        kind = sid[len(LIVE_PREFIX):].split(":", 1)[0]
        gate = self.lean_gate
        if gate is not None:
            entry = gate.classify_source({"id": sid, "kind": kind})
            if entry.cost != "live-ok":
                raise ValueError(entry.reason or "live source is disabled in Lean Mode")
        elif kind == "camera":
            raise ValueError("webcams are disabled in Lean Mode")

    def _resolve_source_cmd(self, c):
        """HTTP thread: validate the live source id with stage.sources.parse and turn the command into a `slot_set` whose
        clip is the source's clip dict. A live id is never a library clip: nothing is added to `clip_paths`. An id that
        does not parse keeps the original command, which the render thread rejects (as `slot_from_source`)."""
        try:
            sid = c.get("source_id")
            self._check_live_source(sid)
            from .sources import clip_dict
            cmd = dict(cmd="slot_set", deck=c.get("deck"), layer=c.get("layer"), column=c.get("column"),
                       clip=clip_dict(sid), _as="slot_from_source")
            for k in ("g", "target", "adjust", "only_empty"):
                if k in c:
                    cmd[k] = c[k]
            return cmd
        except Exception:
            return c

    def _resolve_generator_cmd(self, c):
        """`slot_from_generator {deck, layer, column, generator}` -> a `slot_set` whose clip is the generator's clip dict
        (id "gen:<name>", stage.effects.gen_clip). A generator has no file: nothing goes into `clip_paths`. An unknown name
        keeps the original command, which the render thread rejects (as `slot_from_generator`)."""
        try:
            from .effects import gen_clip
            cmd = dict(cmd="slot_set", deck=c.get("deck"), layer=c.get("layer"), column=c.get("column"),
                       clip=gen_clip(c.get("generator")), _as="slot_from_generator")
            for k in ("g", "target", "adjust", "only_empty"):
                if k in c:
                    cmd[k] = c[k]
            return cmd
        except Exception:
            return c

    @staticmethod
    def _model_id_of(c):
        m = c.get("model")
        if isinstance(m, str) and not m.startswith(MODEL_PREFIX):
            m = MODEL_PREFIX + m
        return m

    def _resolve_model_cmd(self, c):
        """`slot_from_model {deck, layer, column, model}` (a name, or an id "model:<name>") -> a `slot_set` whose clip is
        the model's clip dict (stage.meshes.clip_dict), when <models_dir>/<name>.glb exists. The compositor reads the
        file itself: nothing goes into `clip_paths`. Anything else keeps the original command, which the render thread
        rejects with the reason (as `slot_from_model`)."""
        try:
            from .meshes import clip_dict, path_of
            mid = self._model_id_of(c)
            p = path_of(self.models_dir, mid)
            if p is None or not p.is_file():
                return c
            cmd = dict(cmd="slot_set", deck=c.get("deck"), layer=c.get("layer"), column=c.get("column"),
                       clip=clip_dict(mid), _as="slot_from_model")
            for k in ("g", "target", "adjust", "only_empty"):
                if k in c:
                    cmd[k] = c[k]
            return cmd
        except Exception:
            return c

    def _resolve_skin_cmd(self, c):
        """`slot_skin {deck, layer, column, clip_id}`: wrap a library loop onto the 3D model in that cell (no clip_id, or
        null, takes the skin off). Looked up here like slot_from_library and turned into a `slot_opts` with `skin`, so
        NEXT, undo and saving work as for any clip option. A clip the library does not know keeps the original
        command, which the render thread refuses (as `slot_skin`)."""
        try:
            clip_id = c.get("clip_id")
            if clip_id in (None, ""):
                skin = None
            else:
                if not isinstance(clip_id, str) or clip_id.startswith((LIVE_PREFIX, GEN_PREFIX, MODEL_PREFIX)):
                    return c
                rec = self._get_library().get(clip_id)
                if rec is None:
                    return c
                if not rec.missing:
                    with self._paths_lock:
                        self.clip_paths[clip_id] = str(rec.video)
                skin = rec.slot_clip()
            cmd = dict(cmd="slot_opts", deck=c.get("deck"), layer=c.get("layer"), column=c.get("column"), skin=skin,
                       _as="slot_skin")
            for k in ("g", "target", "adjust"):
                if k in c:
                    cmd[k] = c[k]
            return cmd
        except Exception:
            return c

    def _scene_ids(self, c, most=None, what="scene"):
        """The model ids of a `slot_scene` (or `slot_morph`) command's `models` (names or ids), checked: (ids, None) or
        (None, reason). An empty list or null is ([], None): the scene (the chain) comes off."""
        from .meshes import model_name, path_of
        from .model import SCENE_MAX
        SCENE_MAX = SCENE_MAX if most is None else most
        ms = c.get("models")
        if ms is None:
            return [], None
        if not isinstance(ms, (list, tuple)):
            return None, "models is a list of 3D model names"
        if len(ms) > SCENE_MAX:
            return None, f"at most {SCENE_MAX} more models (a {what} is the cell's model and at most {SCENE_MAX} more)"
        ids = []
        for m in ms:
            mid = self._model_id_of(dict(model=m))
            if model_name(mid) is None:
                return None, "a model name is lower case letters, digits, - and _ (the file name without .glb)"
            p = path_of(self.models_dir, mid)
            if p is None or not p.is_file():
                return None, f"no model {model_name(mid)!r} (no {model_name(mid)}.glb in the models folder)"
            ids.append(mid)
        return ids, None

    def _resolve_scene_cmd(self, c):
        """`slot_scene {deck, layer, column, models}`: up to SCENE_MAX more 3D models (names or ids) that share the
        cell's 3D space with its own model (an empty list or null takes them off). Each file must exist; checked here
        (it stats files) and turned into a `slot_opts` with `scene`, so NEXT, undo and saving work as for any clip
        option. Anything wrong keeps the original command, which the render thread refuses with the reason."""
        try:
            ids, why = self._scene_ids(c)
            if why is not None:
                return c
            cmd = dict(cmd="slot_opts", deck=c.get("deck"), layer=c.get("layer"), column=c.get("column"),
                       scene=ids or None, _as="slot_scene")
            for k in ("g", "target", "adjust"):
                if k in c:
                    cmd[k] = c[k]
            return cmd
        except Exception:
            return c

    def _resolve_morph_cmd(self, c):
        """`slot_morph {deck, layer, column, models}`: up to MORPH_MAX more 3D models (names or ids) the cell's own model
        re-forms into, in turn (an empty list or null takes the chain off). As `slot_scene`: each file is checked here
        and it becomes a `slot_opts` with `morph`, so NEXT, undo and saving work as for any clip option."""
        try:
            from .model import MORPH_MAX
            ids, why = self._scene_ids(c, MORPH_MAX, "morph chain")
            if why is not None:
                return c
            cmd = dict(cmd="slot_opts", deck=c.get("deck"), layer=c.get("layer"), column=c.get("column"),
                       morph=ids or None, _as="slot_morph")
            for k in ("g", "target", "adjust"):
                if k in c:
                    cmd[k] = c[k]
            return cmd
        except Exception:
            return c

    def _resolve_text_cmd(self, c):
        """`slot_text {deck, layer, column, text?, font?, lyrics?}`: what a text cell says -> a `slot_opts` with `text`, so NEXT,
        undo and saving work as for any clip option. The fields that are given change, the rest stay."""
        cmd = dict(cmd="slot_opts", deck=c.get("deck"), layer=c.get("layer"), column=c.get("column"),
                   text={k: c[k] for k in ("text", "font", "lyrics") if k in c}, _as="slot_text")
        for k in ("g", "target", "adjust"):
            if k in c:
                cmd[k] = c[k]
        return cmd

    def _cmd_text_show(self, cid, c, ts):
        """The Text quick action: {text, font?, preset?, size?, unit?, transition?}. The text goes into a cell of the layer
        "Text" (made on top of the others the first time; stage.model `_c_text_show`) and that cell is launched on `unit`,
        else on the launch unit, like any clip. Always LIVE. The edit is one undo step."""
        unit = c.get("unit")
        if unit is not None and unit not in _UNITS:
            raise ValueError(f"text_show: unknown launch unit {str(unit)[:20]!r}")
        tr = _md.clean_transition(c["transition"]) if c.get("transition") is not None else None
        d, l, col = self.comp.apply({k: v for k, v in c.items() if k in ("cmd", "text", "font", "preset", "size")})
        go = dict(cmd="launch_cell", deck=d, layer=l, column=col, transition=tr)
        if unit is not None:
            go["unit"] = unit
        self._cmd_launch_cell(cid, go, ts)

    def _cmd_text_hide(self, cid, c, ts):
        """Take the text off: every layer that is playing a text cell stops, on `unit` ("now" by default) through its transition."""
        from .text import CLIP_ID
        unit, n = c.get("unit", "now"), 0
        for li, p in self.transport.state()["playing"].items():
            cell = p.get("cell")
            slot = self.comp.slot(cell[0], int(li), cell[1]) if cell else None
            if slot is not None and slot.clip_id == CLIP_ID:
                self._cmd_stop_layer(cid, dict(layer=int(li), unit=unit), ts)
                n += 1
        if not n:
            raise ValueError("text_hide: no text is playing")

    def _text_lyric(self):
        """The last heard line for text cells that show lyrics ("" while the lyrics are off)."""
        sn = self.senses
        lines = sn.packet_lyrics().get("lines") if sn is not None and self.senses_config.get("lyrics") else None
        self.transport.lyric_line = str(lines[-1]) if lines else ""

    def list_fonts(self):
        """Any thread but the render thread: the fonts a text can use, {fonts, bundled, default}. Never raises."""
        try:
            from .glyphs import BUNDLED, book
            from .text import DEFAULT_FONT
            return dict(fonts=book().names(), bundled=list(BUNDLED), default=DEFAULT_FONT)
        except Exception as ex:
            return dict(fonts=[], bundled=[], default="", error=type(ex).__name__)

    def _cmd_slot_morph(self, cid, c, ts):
        """Only reached when the models could not be used on the submitting thread (a good one arrives as slot_opts)."""
        from .model import MORPH_MAX
        _, why = self._scene_ids(c, MORPH_MAX, "morph chain")
        raise ValueError(f"slot_morph: {why or 'the models could not be checked'}")

    def _cmd_slot_scene(self, cid, c, ts):
        """Only reached when the models could not be used on the submitting thread (a good one arrives as slot_opts)."""
        _, why = self._scene_ids(c)
        raise ValueError(f"slot_scene: {why or 'the models could not be checked'}")

    def _cmd_slot_skin(self, cid, c, ts):
        """Only reached when the clip was not a library clip (a good one arrives as slot_opts)."""
        raise ValueError(f"slot_skin: {c.get('clip_id')!r} is not a clip in the library (a skin is a library loop)")

    def _cmd_slot_from_model(self, cid, c, ts):
        """Only reached when the model could not be used on the submitting thread (a good one arrives as slot_set)."""
        from .meshes import model_name
        mid = self._model_id_of(c)
        if model_name(mid) is None:
            raise ValueError("slot_from_model: a model name is lower case letters, digits, - and _ (the file name "
                             "without .glb)")
        raise ValueError(f"slot_from_model: no model {model_name(mid)!r} (no {model_name(mid)}.glb in the models folder)")

    def list_models(self):
        """Any thread: the 3D models on offer, `[{id, name, size}]` (stage.meshes.list_models). Never raises."""
        try:
            from .meshes import list_models
            return list_models(self.models_dir)
        except Exception:
            return []

    def _cmd_slot_from_generator(self, cid, c, ts):
        """Only reached when the generator name was not known on the submitting thread (a good one arrives as slot_set)."""
        from .effects import GENERATORS
        raise ValueError(f"unknown generator {c.get('generator')!r}; known: {', '.join(GENERATORS)}")

    def _cmd_slot_from_source(self, cid, c, ts):
        """Only reached when the id did not parse on the submitting thread (a good one arrives as slot_set)."""
        sid = c.get("source_id")
        self._check_live_source(sid)
        from .sources import parse
        parse(sid)                                     # raises the reason as a ValueError
        raise ValueError("the live source could not be used")

    def _cmd_isf_rescan(self, cid, c, ts):
        """`isf_rescan`: read the library's isf folder again (files added, changed or taken away while Stage runs)."""
        self._post_job(lambda: _isf.load(self.isf_dir))

    def list_isf(self):
        """Any thread: the ISF shaders, `{folder, shaders: [{name, label, kind, credit, controls, state, reason?, ms?}],
        issues: [{name, file, reason}]}` (stage.isf.listing). Never raises."""
        try:
            status = self.isf_status_fn() if self.isf_status_fn is not None else None
        except Exception:
            status = None
        return _isf.listing(status)

    def list_sources(self, cameras=False):
        """Any thread (never the render thread): the live sources on offer, `[{id, name, kind, size, ok, reason?}]`. Spout
        senders are always listed; cameras only with `cameras=True`, and then at most one probe every CAMERA_PROBE_EVERY
        seconds (an opened camera lights its LED; the package keeps the last probe). A source that is open and not valid
        or not ready says why in `reason`. Never raises."""
        if self.lean_active:
            cameras = False                                    # Lean Mode never probes or opens webcams
        try:
            fn = self.sources_lister
            if fn is None:
                from .sources import list_sources as fn
            busy = []
            ids_fn = self.live_source_ids_fn
            for sid in (ids_fn() if ids_fn is not None else ()):
                kind, _, name = str(sid)[len(LIVE_PREFIX):].partition(":")
                if kind == "camera" and name.isascii() and name.isdigit():
                    busy.append(int(name))
            lh = self.livehands
            if lh is not None and lh.on:                       # looking at it again would take it away from Live hands
                busy.append(lh.camera.want or 0)
            # only a camera probe is serialised (it opens devices); a Spout-only listing never waits behind one (M19)
            with (self._sources_lock if cameras else contextlib.nullcontext()):
                items = fn(busy_cameras=tuple(sorted(set(busy))), include_cameras=bool(cameras),
                           camera_cache_s=CAMERA_PROBE_EVERY)
        except Exception:
            return []
        out = []
        for it in items:
            try:
                if self.lean_active and (it.get("kind") == "camera" or str(it.get("id", "")).startswith(LIVE_PREFIX + "camera:")):
                    continue
                row = dict(id=it.get("id"), name=str(it.get("name", ""))[:200], kind=it.get("kind"),
                           size=[int(it["size"][0]), int(it["size"][1])], ok=bool(it.get("ok")))
                if not row["ok"]:
                    row["reason"] = str(it.get("error") or "the sender has not sent a picture yet")[:200]
                out.append(row)
            except Exception:
                continue
        return out

    def request_path(self, clip_id):
        """Any thread: ask for a clip's video path to be looked up on the worker (at most every PATH_RETRY seconds
        per clip). The answer appears in `clip_paths`."""
        if not isinstance(clip_id, str) or clip_id in self.clip_paths or clip_id.startswith((LIVE_PREFIX, GEN_PREFIX, MODEL_PREFIX)):
            return
        t = time.monotonic()
        with self._paths_lock:
            if t - self._paths_tried.get(clip_id, -math.inf) < PATH_RETRY:
                return
            self._paths_tried.pop(clip_id, None)
            self._paths_tried[clip_id] = t
            while len(self._paths_tried) > PATHS_TRIED_MAX:
                del self._paths_tried[next(iter(self._paths_tried))]
        self._queue_paths([clip_id])

    def refresh_paths(self):
        """Any thread: look up again every clip the show uses and every clip that was asked for and not found (call it
        when a library scan has finished). New paths appear in `clip_paths`, then `on_paths_changed` is called."""
        with self._paths_lock:
            ids = [i for i in set(self._known_ids) | set(self._paths_tried) | {self.fallback_clip}
                   if i and i not in self.clip_paths and not i.startswith((LIVE_PREFIX, GEN_PREFIX, MODEL_PREFIX))]
        if ids:
            self._post_job(lambda: self._lookup_paths(ids, notify=True))

    # ---- safety state (blackout, freeze): read by the app loop and the MIDI controller on the render thread
    @property
    def frozen(self):
        return self._frozen

    def safety_state(self):
        """{blackout, blackout_restore, frozen}: blackout is true while the master is dark after a BLACKOUT."""
        try:
            dark = self._black is not None and float(self.comp.bank.base("master")) <= _sf.DARK
        except Exception:
            dark = False
        return dict(blackout=dark, blackout_restore=round(self._black, 6) if dark else None, frozen=self._frozen)

    def flash_limit_state(self):
        """{on, setting, auto, by}: the one rule for the output flash limiter, which is opt-in and off by default.
        `setting` is the performer's saved switch (`flash_limit`) and `auto` the optional "also limit while an automatic
        performer plays" setting (`flash_limit_auto`); nothing here changes either. `by` names the automatic performer
        playing, for display: the Full show while it is on and not paused ("showpilot"), the co-pilot while it is on
        ("copilot"), the assistant or an agent from its last command until AGENT_FLASH_HOLD seconds later
        ("assistant"), a hand flying a 3D model ("humanfly"), else None. The limiter is in force (`on`) when
        setting, or when auto and by: with both off it is never in force, whoever plays. Never raises."""
        by = None
        try:
            if self.showpilot.on and not self.showpilot.paused:
                by = "showpilot"
            elif self.copilot.on:
                by = "copilot"
            elif self._agent_t is not None and 0.0 <= self._now() - self._agent_t < AGENT_FLASH_HOLD:
                by = "assistant"
            elif self._hf_held:                            # a hand is flying a 3D model (stage.humanfly): fast close-ups
                by = "humanfly"
        except Exception:
            by = "showpilot"                               # the rule could not be read: counts as a pilot playing
        setting = self.flash_limit is True
        auto = getattr(self, "flash_limit_auto", False) is True
        return dict(on=setting or (auto and by is not None), setting=setting, auto=auto, by=by)

    def flash_limit_in_force(self):
        """What the renderer follows (the app's loop asks every frame): the saved switch, or, with the auto setting
        on, an automatic performer playing."""
        return self.flash_limit_state()["on"]

    def audio_devices(self):
        """Any thread: the sound inputs on offer (the app registers the lister), [] when there is none."""
        fn = self.audio_devices_fn
        if fn is None:
            return []
        try:
            return list(fn())
        except Exception:
            return []

    def sidechain_input(self):
        fn = self.sidechain_input_state
        if fn is None:
            return dict(name="none", kind="none", ok=True, error=None)
        try:
            return dict(fn())
        except Exception:
            return dict(name="none", kind="none", ok=False, error="sidechain state unavailable")

    def audio_input(self):
        """The current sound input as the live packet shows it."""
        fn = self.audio_input_state
        if fn is not None:
            try:
                return dict(fn())
            except Exception:
                pass
        return dict(name="none", kind="none", ok=True, error=None)

    def want_fresh_structure(self):
        """Any thread: a client is about to be sent the whole structure. If plain `set` commands have changed values
        since it was built, it is rebuilt (rate limited) under a new revision, so clients that fetched the old text
        fetch again and a newly opened panel never keeps stale fader positions."""
        self._struct_wanted = True

    def pending(self):
        with self._lock:
            return len(self._q)

    def structure(self):
        return self._structure

    def live(self):
        return self._live

    def flush(self, timeout=5.0):
        """Wait until queued file writes are done (for tests and shutdown)."""
        end = time.monotonic() + timeout
        while self._wq.unfinished_tasks and time.monotonic() < end:
            time.sleep(0.005)
        return not self._wq.unfinished_tasks

    def close(self):
        if self._closed:
            return
        try:
            if self._autosaved_edit != self._edit:
                self._autosave()
        except Exception:
            pass
        if self.vision is not None:
            self.vision.close()
        if self.local_model is not None:
            try:
                self.local_model.close()
            except Exception:
                pass
        self.anchor_desk.close()
        self.link.close()
        if self.livehands is not None:
            self.livehands.close()
        if self._worker is not None:
            self.flush(2.0)
        try:
            self.automap.close()
            self.mapping.flush()                         # unsaved mapping edits, written now (after queued writes)
        except Exception:
            pass
        try:
            self.play.close()
        except Exception:
            pass
        if self.midi is not None:
            try:
                self.midi.close()
            except Exception:
                pass
        if self.osc is not None:
            try:
                self.osc.close()
            except Exception:
                pass
        if self.lights is not None:                     # blackout frames to the fixtures
            try:
                self.lights.close()
            except Exception:
                pass
        if self.obs is not None:                        # the session log's last line, and its file closed
            try:
                self.obs.close()
            except Exception:
                pass
        self._closed = True                             # from here on no new job is accepted
        if self._worker is not None:
            self._wq.put(None)
            self._worker.join(1.0)
        lib = self.library
        if self._own_library and lib is not None:
            try:
                lib.close()
            except Exception:
                pass

    # ------------------------------------------------------------------ errors
    def _err(self, cid, cmd, error, logged=False):
        """`logged`: the caller writes this failure into the session log itself (as the command's own line)."""
        e = dict(id=cid, cmd=str(cmd)[:32], error=str(error)[:200])
        with self._lock:
            last = self._errors[-1] if self._errors else None
            if cid == 0 and last is not None and last["cmd"] == e["cmd"] and last["error"] == e["error"]:
                return
            self._errors.append(e)
        ob = self.obs
        if ob is not None and not logged:
            ob.emit("error", _SYSTEM, id=cid, where=e["cmd"], error=e["error"])

    # ------------------------------------------------------------------ the session log (stage.obs)
    def attach_obs(self, log):
        """Give the engine a stage.obs.SessionLog (or None); the engine closes it. The log's writer thread reads the
        published live packet and structure for its snapshots, so they cost the render thread nothing."""
        old, self.obs = self.obs, log
        if old is not None and old is not log:
            old.close()
        if log is not None:
            log.state_fn, log.grid_fn = self.live, self.structure
            log.camera_fn, log.thumb_fn = self._obs_camera_open, self._obs_thumb

    def _obs_camera_open(self):
        """True while any live source that is not a Spout sender is open (a camera): then no thumbnail is kept."""
        fn = self.live_source_ids_fn
        return any(not str(i).startswith("live:spout:") for i in fn()) if fn is not None else False

    def _obs_thumb(self):
        """(JPEG of the output, how many seconds old it is) or None. Each call also asks the monitor for new ones."""
        fn = getattr(self, "monitor_jpeg_at", None)
        return fn("output") if callable(fn) else None

    def _output_check(self):
        """The background output watch (stage.quality.OutputWatch, set by the app) for the panel, or None."""
        w = getattr(self, "output_watch", None)
        try:
            return w.status() if w is not None else None
        except Exception:
            return None

    def obs_status(self):
        """Any thread: the session log as the panel shows it ({available: false, on: false} without one)."""
        ob = self.obs
        if ob is None:
            return dict(available=False, on=False)
        return dict(ob.status(), available=True)

    def set_session_log(self, on=None, who=None, thumbs=None):
        """Any thread, but never a command: the human's switch (the panel's route, the command line). Remembered in
        settings.json. Nothing an assistant or an agent can send reaches this."""
        ob = self.obs
        if ob is None:
            raise ValueError("the session log is not available in this run")
        for v in (on, thumbs):
            if v is not None and not isinstance(v, bool):
                raise ValueError("on and thumbs must be true or false")
        if on is not None:
            self.settings.update(session_log=on)
            ob.set_enabled(on, who)
        if thumbs is not None:
            self.settings.update(session_thumbs=thumbs)
            ob.set_thumbs(thumbs, who)
        return self.obs_status()

    def _obs_cmd(self, ob, cid, cmd, who, failed, ts, t, sent=None):
        """One `cmd` line: the command as it was sent, who sent it, whether the engine took it. A command that
        submit() rewrote (slot_from_library and its kin become slot_set) is written as sent, with what it became."""
        src, w = who if who is not None else (None, None)
        f = dict(id=cid, ok=failed is None, cmd=dict(cmd) if isinstance(cmd, dict) else cmd)
        if isinstance(sent, dict) and sent is not cmd:
            f["cmd"] = dict(sent)
            if isinstance(cmd, dict):
                clip = cmd.get("clip") if isinstance(cmd.get("clip"), dict) else None
                f["resolved"] = dict(cmd=cmd.get("cmd"), **(dict(clip={k: clip.get(k) for k in ("id", "name", "beats") if k in clip}) if clip else {}))
        f["cmd"] = _obs.without_text(f["cmd"])                # the words of a text layer are not written
        if failed is not None:
            f["error"] = str(failed)[:200]
        if ts is not None and t is not None:
            f["wait_ms"] = round((t - ts) * 1000.0, 1)
        ob.emit("cmd", _obs.actor(src, w), **f)

    def _obs_frame(self, ob, st):
        """Render thread, once a frame, a few comparisons: the musical position for every line, and the pilots' and the
        recorder's news."""
        ob.pos = (st.bpm, st.beat, st.beats_per_bar)
        ob.hush = self.senses_config.get("share_lyrics") is True     # the AI may repeat lyric lines: its free text is not kept
        sp = self.showpilot
        key = (sp.on, sp.paused, sp.reason, sp._scenes)
        if key != self._obs_sp:
            was, self._obs_sp = self._obs_sp, key
            if sp.on or (was is not None and was[0]):
                ob.emit("showpilot", _SHOWPILOT, on=sp.on, paused=sp.paused, reason=sp.reason, scenes=sp._scenes,
                        style=sp.effective_style(), energy=round(sp.energy.energy, 3), phase=sp.energy.phase,
                        vocal=bool(sp.vocal), quiet=bool(sp.quiet), scene_bars=sp.scene_bars,
                        direction=dict(sp._direction) if (sp.ai and sp._direction) else None)
        if self.copilot.on or self._obs_cp is not None:
            self._obs_copilot(ob, None)
        fn = self.recorder_timing
        if fn is not None or self._obs_rec is not None:
            try:
                tm = fn() if fn is not None else None
            except Exception:
                tm = None
            name = tm.get("file") if isinstance(tm, dict) else None
            if name != self._obs_rec:
                if self._obs_rec is not None:
                    ob.rec_stopped(self._obs_rec, seconds=round(ob.now() - self._obs_rec_t0, 3))
                if name is not None:
                    ago = float(tm.get("ago") or 0.0)
                    self._obs_rec_t0 = ob.now() - ago
                    ob.rec_started(name, ago=ago, fps=tm.get("fps"), source=tm.get("source"))
                self._obs_rec = name

    def _auto_log_frame(self, ob):
        """The clip autopilot's launches: for the panel's `changes`, and for the session log when there is one."""
        log = getattr(self.transport, "auto_log", None)
        while log:
            e = log.popleft()
            self.changes.note("autopilot", None, dict(cmd="launch_cell", deck=e["deck"], layer=e["layer"], column=e["to"], unit="now"), True, self._now())
            if ob is not None:
                ob.emit("autopilot", _AUTOPILOT, **e)

    def _obs_copilot(self, ob, who):
        """What became of the co-pilot's idea: offered, taken, skipped, let go (it expired or was replaced), edited (the
        human changed the cue, so it is theirs). `who` is the command that decided it, when one did."""
        cp = self.copilot
        p = cp.proposal
        if p is not None and p["state"] == "placing":
            return                                               # between tick and placed: looked at again this frame
        pid = p["id"] if p is not None else None
        n = (cp.taken, cp.skipped, cp.expired, cp.edited)
        old, was = self._obs_cp, self._obs_cp_n
        if pid == old and n == was:
            return
        self._obs_cp, self._obs_cp_n = pid, n
        if old is not None and pid != old:
            what = ("taken" if n[0] > was[0] else "skipped" if n[1] > was[1] else "let_go" if n[2] > was[2]
                    else "edited" if n[3] > was[3] else "let_go")
            f = dict(what=what, idea=old, note=cp.note)
            by = who if who is not None else (self._obs_cp_by if what in ("taken", "skipped") else None)
            if by is not None:                                   # a GO for the next bar lands frames after its command
                f["by"] = _obs.actor(*by)
            ob.emit("copilot", _COPILOT, **f)
        if pid != old:
            self._obs_cp_by = None
        if pid is not None and pid != old:
            ob.emit("copilot", _COPILOT, what="offered", idea=pid, label=p["label"], why=p["why"], made_by=p["made_by"],
                    state=p["state"], cells=[list(x) for x in p["cells"]], note=cp.note,
                    energy=round(cp.brain.energy.energy, 3), phase=cp.brain.energy.phase,
                    expires_in_bars=round(max(0.0, (p["expires"] - cp._beat) / cp._bb), 2))

    # ------------------------------------------------------------------ render thread
    def frame(self, dt):
        t = self._now()
        self._hf_dt = float(dt) if isinstance(dt, (int, float)) and dt == dt else 0.0
        if self.midi is not None:
            self._midi_frame(t)
        batch = []
        with self._lock:
            while self._q and len(batch) < MAX_PER_FRAME:
                batch.append(self._q.popleft())
        ob = self.obs
        for cid, cmd, ts in batch:
            with self._lock:
                own = cid in self._own_ids
                self._own_ids.discard(cid)
                pilot = cid in self._pilot_ids
                self._pilot_ids.discard(cid)
                who = self._who.pop(cid, None) if self._who else None
                ai = cid in self._ai_ids
                self._ai_ids.discard(cid)
                auto = cid in self._auto_ids
                self._auto_ids.discard(cid)
                sent = self._sent.pop(cid, None) if self._sent else None
            failed = None
            name = cmd.get("cmd") if isinstance(cmd, dict) else None
            if not isinstance(name, str):                # anything else (a list, a dict) is not a command: rejected below
                name = None
            if pilot and cid in self._stale_pilot:       # the Full show queued it for a show that has been replaced
                self._stale_pilot.discard(cid)
                continue
            if not own and not isinstance(cmd, _Loaded):
                self._operator_cmds += 1
                if name not in PILOT_NOT_OPERATOR:
                    self._pilot_ops += 1
            self._cur_who = who
            try:
                if ai and self._hf_held and self._hand_has(cmd):
                    raise ValueError("a human is flying this model by hand: its camera and pose are theirs until they let go")
                if (ai or pilot) and isinstance(cmd, dict) and self._starts_mapping_scene(cmd) and self.picture.holds():
                    raise ValueError(f"no new mapping scene now, {self.picture.holds()} A person can press Play anyway in the Mapping tab")
                held = self._held_slot_edit(cmd) if auto else None
                if held is not None:                     # it would remove a protected clip that plays: after its end
                    self._after_end.append(held + (cid, cmd, ts))
                else:
                    self._auto_dispatch(auto, pilot, cid, cmd, ts, name)
            except Exception as ex:                      # ValueError from the model or transport, or anything else
                label = cmd.get("_as") if isinstance(cmd, dict) and isinstance(cmd.get("_as"), str) else name
                failed = f"{type(ex).__name__}: {ex}" if not isinstance(ex, ValueError) else ex
                self._err(cid, label if isinstance(label, str) else "?", failed, logged=True)
            self._cur_who = None
            self._guard("blackout", self._settle_blackout, cmd if failed is None else None)      # before the picture is planned
            if who is not None and not isinstance(cmd, _Loaded):
                self._guard("changes", self.changes.note, who[0], who[1], sent if isinstance(sent, dict) else cmd, failed is None, t)
            if name == "humanfly" and failed is None and _HF_KEYS_ONLY.issuperset(cmd):
                pass                                     # held keys (many a second): `took` / `released` say it (stage.humanfly)
            elif ob is not None and not isinstance(cmd, _Loaded):   # the session log: what, who, and whether it was applied
                self._obs_cmd(ob, cid, cmd, who, failed, ts, t, sent)
                if self.copilot.on or self._obs_cp is not None:   # GO, skip, next: the idea's fate, with who decided it
                    if who is not None and name in ("go", "copilot", "launch_cell", "launch_column") and self._obs_cp is not None:
                        self._obs_cp_by = who
                    self._guard("obs", self._obs_copilot, ob, who)
            self._guard("frame", self._sync_rev, name != "set")   # a plain value change is not a structural one
        self._guard("frame", self._release_after_end, dt)
        ticked = False
        try:
            st = self.clock.update(dt)
            sig = {}
            try:
                sig.update(self.analyzer.features())
                if hasattr(self.analyzer, "eq_bands"):
                    eq_lvl, eq_flx = self.analyzer.eq_bands()
                    sig["eq_spectrum"], sig["eq_flux"] = eq_lvl, eq_flx
            except Exception as ex:
                self._err(0, "audio", ex)
            if self.sidechain_analyzer is not None:
                try:
                    sf = self.sidechain_analyzer.features()
                    sig["sidechain.level"] = sf.get("level", 0.0)
                    sig["sidechain.flux"] = sf.get("flux", 0.0)
                    sig["sidechain.onset"] = sf.get("onset", 0.0)
                    sig["sidechain.onset_n"] = sf.get("onset_n", 0.0)
                except Exception as ex:
                    self._err(0, "sidechain", ex)
            sn = self.senses
            try:
                if sn is not None:
                    sn.set_tempo(st.bpm)
                sig.update(sn.signals() if sn is not None else _ROOM_ZERO)
            except Exception as ex:
                sig.update(_ROOM_ZERO)
                self._err(0, "senses", ex)
            lh = self.livehands
            sig.update(lh.signals() if lh is not None else _HANDS_ZERO)
            sig.update(st.signals())
            try:
                sig.update(self.play.signals())
            except Exception as ex:
                self._err(0, "play", ex)
            try:
                sig.update(self.reactor.step(sig, dt, safe=self.flash_limit_in_force()))
            except Exception as ex:
                self._err(0, "reactivity", ex)
            self._last_signals = sig
            self._clock_state = st
            self._guard("link", self.link.frame)
            self._guard("tempo_match", self._tempo_match_frame, st, sig)
            self._tl_frame(st)
            clk = dict(beat=st.beat, bpm=st.bpm, epoch=st.epoch, beats_per_bar=st.beats_per_bar, phrase_beats=st.phrase_beats)
            self.transport.launch_unit = self.launch_unit          # the autopilot and launches with no unit read it
            self._guard("text", self._text_lyric)
            self._guard("scenes", self.scenes.frame)
            self._guard("figures", self.figures.frame, st, dt, sig)
            self.transport.pose_for = self.mapping.objcal.pose_for  # `projector` on a calibrated model (objects)
            self.transport.wrap_for = self.mapping.objcal.wrap_for  # `mapping` 4: what each face shows
            self._plan = self.transport.tick(dt, clk, sig)
            self._master_out = float(self._plan.get("master", 0.0))   # what master shows before a blackout (B3)
            ticked = True
        except Exception as ex:
            self._err(0, "frame", f"{type(ex).__name__}: {ex}")
            if self._plan is None:
                self._plan = dict(beat=0.0, master=1.0, layers=[], preview=[])
        if ticked:                                       # the performers: neither can stop the frame or the blackout below
            self._guard("protect", self._protect_frame)
            self._guard("theme", self._theme_frame, st)
            self._guard("showpilot", self._showpilot_frame, st, sig)
            self._guard("humanfly", self._humanfly_frame, st)
            self._guard("livehands", self._livehands_frame, dt)
            self._guard("anchors", self._anchors_frame)
            self._guard("flight", self._flight_frame, st)
            self._guard("local model", self._local_frame, self._now())
            self._guard("copilot", self._copilot_frame, st, sig)
            if ob is not None:
                self._guard("obs", self._obs_frame, ob, st)
            self._guard("autopilot", self._auto_log_frame, ob)
        try:                                             # the last word on the plan, after the Full show and the co-pilot:
            dark = self.safety_state()["blackout"]
            self.mapping.dark = dark                     # ...and the object calibration's crosshairs go dark with it
            if dark:                                     # dark means dark, and a sound source on master cannot lift it
                self._plan["master"] = 0.0
        except Exception as ex:
            self._err(0, "frame", f"{type(ex).__name__}: {ex}")
        self._guard("room look", self._room_frame, dt, sig)
        self._guard("figures", self._figures_out, dt, sig)
        self._guard("fairies", self._fairy_frame, dt, sig)
        if self.lights is not None:
            self._guard("lights", self._lights_frame)
        self._guard("frame", self._frame_tail, t)        # publishing: a failure there costs a packet, never the picture
        return self._plan

    def _figures_out(self, dt=0.0, sig=None):
        """What of the grid is drawn over the mapped picture (stage.mapping.room_layers): the scenes that play now, with their layers. Master and blackout are the output pass's."""
        from .mapping import room_layers as _over
        from .mapping.touches import ANSWERS, Touch
        room, layers = self.mapping.room, self._plan.get("layers", ())
        if self.safety_state()["frozen"]:                                # what is laid over the picture stands with it, on every window
            if self.transport.figures_wishes:
                self.transport.figures_wishes = []
                self._figures_next()
            self.figures.publish()
            return
        got = _over.items(layers, lean=bool(room.lean))
        who = _over.answers(got.items, {2: "blocks", 6: "neon"}.get(int(round(room.values["room_kind"]))) if room.on else None)
        room.answers, out = who, []
        for x in got.items:
            if x.kind == "figures" and who is not None:                  # a look answers the touches with its own light: the figures' own marks go
                show = x.source["show"]
                for t in show.marks if x.much > 0.01 else ():
                    if t.age == 0.0 and t.answer in ANSWERS:
                        room.touches.touched(Touch(t.thing, t.x, t.y, t.how if t.how in ("knock", "drum", "land", "pluck", "brush") else "knock", t.much, t.who), t.answer)
                x = x._replace(source=dict(x.source, show=show._replace(marks=())))
            out.append(x)
        out = self._drop_hands(out, layers)
        if any(x.kind in _over.DRAWN for x in out) or room.cells is not None:
            if room.cells is None:
                from .mapping.room_cells import Cells
                room.cells = Cells(room)
            safe, sig = self.safety_state(), sig or {}
            out = room.cells.frame(out, dt, dark=safe["blackout"], frozen=safe["frozen"], limiter=self.flash_limit_in_force(), loud=sig.get("level") or 0.0, sig=sig)
        room.over, room.left_out = tuple(out), got.left_out
        kinds = {x.layer: x.kind for x in reversed(out)}
        room.below = tuple((i, k, kinds.get(k, "look")) for i, k in sorted(_over.below(layers, {x.layer for x in out}).items()))
        if self.transport.figures_wishes:
            self.transport.figures_wishes = []
            self._figures_next()
        self.figures.publish()

    def _figures_next(self):
        """A figure breaks through: the next column that has clips comes, behind a wall of blocks. The layers of figures and titles stay (`ignore_column`)."""
        d, playing = self.comp.deck, collections.Counter()
        for i, layer in enumerate(self.comp.layers):
            st = self.transport._layers.get(layer.uid)
            if st is not None and st.cur is not None and st.cur.deck == d and not layer.ignore_column:
                playing[st.cur.column] += 1
        cells = {}
        for (l, c), s in self.comp.decks[d].slots.items():
            if not self.comp.layers[l].ignore_column and not self.comp.layers[l].fx_layer:
                cells.setdefault(c, []).append(l)
        now = playing.most_common(1)[0][0] if playing else -1
        after = sorted(cells, key=lambda c: (c <= now, c))
        if not after or after[0] == now:
            return
        for l in cells[after[0]]:
            self._cmd_launch_cell(0, dict(cmd="launch_cell", deck=d, layer=l, column=after[0], unit="now", transition=dict(kind="blocks", beats=8)), None)

    def _guard(self, label, fn, *args):
        """Run one step of the frame; an exception becomes an error line (one per distinct message) and the frame goes on."""
        try:
            fn(*args)
        except Exception as ex:
            self._err(0, label, f"{type(ex).__name__}: {ex}")

    def _frame_tail(self, t):
        """Everything after the plan: revisions, the structure texts, autosave, the live packet. Each step is guarded."""
        # fps from the injected clock
        if self._last_frame_t is not None and t > self._last_frame_t:
            inst = 1.0 / (t - self._last_frame_t)
            self._fps = inst if self._fps == 0.0 else self._fps * 0.9 + inst * 0.1
        self._last_frame_t = t
        self._guard("frame", self._sync_rev, True)
        if self._shows_changed:
            self._shows_changed = False
            self._rev += 1
        if self._struct_wanted:
            self._struct_wanted = False
            if self._values_stale and self._structure[0] == self._rev:
                self._rev += 1
        if self._structure[0] != self._rev and t - self._struct_last >= STRUCTURE_EVERY:
            self._struct_last = t
            self._guard("structure", self._publish_structure)
        if self._tl_struct[0] != self._tl_rev and t - self._tl_struct_t >= STRUCTURE_EVERY:
            self._tl_struct_t = t
            self._guard("timeline", self._tl_publish)
        if self._autosaved_edit != self._edit and t - self._last_autosave >= self.autosave_interval:
            self._last_autosave = t                      # a failing autosave is tried again an interval later, not every frame
            self._guard("autosave", self._autosave, t)
        try:
            self.mapping.tick(t)                         # mapping.json autosave and the editor's JSON
            self.automap.tick(t)                         # BLACKOUT ends a wall scan
            self.picture.tick(self.mapping.window, self._performing(), bool(getattr(self.mapping, "dark", False)))      # the check at the start, where a person chose it
            self.checks.tick()
        except Exception as ex:
            self._err(0, "surf", f"{type(ex).__name__}: {ex}")
        self._guard("blackout", self._settle_blackout)
        self._guard("live", self._publish_live)

    # ---- commands
    def _dispatch(self, cid, c, ts, undo=True, hand=True):
        if isinstance(c, _Loaded):                       # posted by the worker, never by a client
            if c.gen == self._load_gen:                  # a newer load, show_new or swap has made this one obsolete
                self._swap(c.comp, c.slug, False, c.arr)
            return
        if not isinstance(c, dict) or not isinstance(c.get("cmd"), str):
            raise ValueError("not a command")
        name = c["cmd"]
        if name in _MIDI_CMDS:
            return self._midi_command(c)
        fn = getattr(self, "_cmd_" + name, None) if name.isidentifier() else None
        if fn is not None and name in _ENGINE_CMDS:
            fn(cid, c, ts)
        else:
            if name == "slot_set" and isinstance(c.get("clip"), dict):
                self._check_live_source(c["clip"].get("id"))
            if name == "set" and c.get("path") == "comp/room_hands" and isinstance(c.get("value"), (int, float)) and c["value"] >= 0.5:
                self._hands_alone(undo)
            if undo:
                self.comp.apply(c)
            else:
                self.comp.apply(c, undo=False)
            if name == "set" and hand:                   # the Full show's own moves never take a timeline lane over
                self._tl_after_set(c)                    # and are never recorded into the arrangement
            if name == "slot_set" and isinstance(c.get("clip"), dict):
                self._queue_paths([c["clip"].get("id")])

    def _cmd_undo(self, cid, c, ts):
        self.comp.undo()

    def _cmd_redo(self, cid, c, ts):
        self.comp.redo()

    def _cmd_cue_column(self, cid, c, ts):
        self.transport.cue_column(c.get("deck"), c.get("column"))

    def _cmd_cue_cell(self, cid, c, ts):
        self.transport.cue_cell(c.get("deck"), c.get("layer"), c.get("column"))

    def _cmd_cue_only(self, cid, c, ts):
        self.transport.cue_only(c.get("deck"), c.get("layer"), c.get("column"))

    def _cmd_uncue(self, cid, c, ts):
        self.transport.uncue(c.get("layer"))

    def _cmd_go(self, cid, c, ts):
        """GO: launches what is cued (if anything) on `unit`, else the launch unit setting, and also releases a held
        timeline section when the timeline is playing and holding."""
        unit = c.get("unit")                             # None: each cued cell resolves clip, column, then the setting
        self.transport.launch_unit = self.launch_unit
        state = self.transport.state() if self.copilot.proposal is not None or self.player.playing else None
        cued = state["cued"] if self.player.playing else None
        self.transport.go(unit, c.get("transition"))     # raises on a bad unit: then nothing below happens
        if self.copilot.proposal is not None:            # GO on the co-pilot's own cue: the idea is taken
            self.copilot.went(state)
        self._tl_hand_go(cued, unit if unit is not None else self.launch_unit)
        if self.player.playing and self.player.holding() and not self._pilot_now:   # the Full show's GO is not the hand that releases a hold
            self.player.release_hold()

    def _cmd_cancel(self, cid, c, ts):
        self.transport.cancel()

    def _cmd_adjust_discard(self, cid, c, ts):
        self.transport.adjust_discard()

    def _cmd_adjust_commit(self, cid, c, ts):
        self.transport.adjust_commit(c.get("unit", "now"))

    def _cmd_launch_cell(self, cid, c, ts):
        self.transport.launch_unit = self.launch_unit
        unit = self.transport.resolve_unit(c.get("deck"), c.get("layer"), c.get("column"), c.get("unit"))
        op = c.get("op")                                 # "down" | "up": a pad or key with a gate / toggle clip
        self.transport.launch_cell(c.get("deck"), c.get("layer"), c.get("column"), unit, c.get("transition"), op=op)
        if op != "up":
            self._tl_hand_launch(c.get("layer"), c.get("deck"), c.get("column"), unit)

    def _cmd_stop_layer(self, cid, c, ts):
        unit = c.get("unit", self.launch_unit)
        self.transport.stop_layer(c.get("layer"), unit, c.get("transition"))
        self._tl_hand_stop(c.get("layer"), unit)

    def _cmd_tap(self, cid, c, ts):
        """Tap tempo. With `t` (the client's performance.now() in ms) the tap is placed at the client's own time plus a
        clock offset: the smallest (arrival - t) seen in this run of taps, i.e. the arrival that had the least network
        delay. Without `t` the tap is placed at its arrival."""
        placed, t = ts, c.get("t")
        if (isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t) and abs(t) < 1e12
                and ts is not None):
            sec = t / 1000.0
            if self._tap_last is None or sec - self._tap_last > TAP_GAP or sec < self._tap_last:
                self._tap_off = None                       # a new run: the offset is measured again
            self._tap_last = sec
            d = ts - sec
            self._tap_off = d if self._tap_off is None else min(self._tap_off, d)
            placed = sec + self._tap_off
        self._tempo_is_ours()
        self.clock.tap(placed if self._own_clock and placed is not None else None)
        self._tempo_src = self._tempo_src or "tap"

    def _cmd_resync(self, cid, c, ts):
        self.clock.resync()

    def _cmd_nudge(self, cid, c, ts):
        self.clock.nudge(_num(c.get("rate"), "rate"))

    def _cmd_bpm(self, cid, c, ts):
        self._tempo_is_ours()
        self.clock.set_bpm(_num(c.get("value"), "value"))
        self._tempo_src = "ctl"

    def set_music_tempo_known(self, how="soundtrack"):
        """The caller (an offline render) has set the clock to the music's tempo: tempo match may act on it."""
        self._tempo_src = how

    def tempo_state(self):
        """{mode, known, source}: tempo match's switch and whether the music's tempo is known (and how)."""
        src = self._tempo_src
        cs = getattr(self._clock_state, "source", None) if getattr(self, "_clock_state", None) is not None else None
        if cs == "midi" or (cs == "link" and self.link.shared()):     # alone in a Link session nobody has said a tempo
            src = cs
        return dict(mode=self.tempo_match, known=src is not None, source=src)

    def _clip_motion(self, clip_id):
        """The `motion` block of a library clip's sidecar (loopkit.tempo), or None. Cached a few seconds."""
        return self._clip_field(clip_id, "motion")

    def _clip_vision(self, clip_id):
        """The `vision` block of a library clip's sidecar (loopkit.vision), or None. Cached a few seconds."""
        return self._clip_field(clip_id, "vision")

    def _clip_beatmap(self, clip_id):
        """The `beatmap` block of a library clip's sidecar (loopkit.beatmap), or None. Cached a few seconds."""
        return self._clip_field(clip_id, "beatmap")

    def _clip_field(self, clip_id, key):
        now = self._now()
        hit = self._motion_cache.get((clip_id, key))
        if hit is not None and now - hit[0] < 5.0:
            return hit[1]
        block = None
        lib = self.library
        try:
            rec = lib.get(clip_id) if lib is not None and isinstance(clip_id, str) else None
            if rec is not None:
                with open(Path(rec.video).parent / f"{rec.slug}.loop.json", "r", encoding="utf-8-sig") as f:
                    m = json.load(f).get(key)
                block = m if isinstance(m, dict) else None
        except Exception:
            block = None
        if len(self._motion_cache) > 512:
            self._motion_cache.clear()
        self._motion_cache[(clip_id, key)] = (now, block)
        return block

    def _vision_jobs(self):
        if self.vision is None:
            from .visionjobs import VisionJobs

            def resolve(clip):
                rec = self.library.get(clip) if self.library is not None else None
                return rec.slug if rec is not None else clip
            self.vision = VisionJobs(self.library_root, resolve=resolve, on_done=self._vision_done)
        return self.vision

    def _vision_done(self, job):
        """Worker thread: an analysis finished. It may have replaced a clip's beats, so the library is read again."""
        self._motion_cache.clear()
        if job.get("state") == "done" and self.library is not None:
            self.library.rescan()
            self.refresh_paths()

    def vision_state(self):
        """For the live packet: the analysis queue (newest first, a few) and what the last `show` read."""
        v = self.vision
        return dict(jobs=[] if v is None else v.jobs()[:6], shown=self._vision_shown, beatmap=self._vision_beatmap)

    def _cmd_vision(self, cid, c, ts):
        """{op: analyse | show | clear | status | beatmap | restore_bpm, clip?, keep_bpm?, points?, confirm?, bpm?, offset?, apply?, backend?: local | agy | both, confirm_external?}: vision events of a library
        clip (loopkit.vision), opt-in. analyse (re-analyse too) runs in the background: its progress is the live packet's
        `vision.jobs`. agy and both send the clip's frames to an external service, so they are refused unless
        confirm_external is true. show puts the stored result in `vision.shown`."""
        op = c.get("op", "status")
        op = "analyse" if op == "analyze" else op
        if op not in ("analyse", "show", "clear", "status", "beatmap", "restore_bpm"):
            raise ValueError("vision: op must be analyse, show, clear, status, beatmap or restore_bpm")
        jobs = self._vision_jobs()
        if op == "status":
            return
        clip = c.get("clip")
        if not isinstance(clip, str) or not clip:
            raise ValueError("vision: clip must name a library clip")
        if op == "analyse":
            jobs.submit(clip, c.get("backend", "local"), confirm_external=c.get("confirm_external"), keep_bpm=c.get("keep_bpm"))
        elif op == "beatmap":
            edits = {k: c.get(k) for k in ("points", "confirm", "bpm", "offset") if k in c}
            if c.get("apply") is True or "points" in edits or "confirm" in edits or "offset" in edits:
                bm = jobs.set_beatmap(clip, **edits)                      # stored (a bpm alone only previews unless apply is true)
            else:
                bm = jobs.beatmap(clip, edits.get("bpm"))
                if bm is None:
                    raise ValueError(f"vision: {clip[:40]} has no beat map yet: analyse it first")
            self._vision_beatmap = dict(bm, clip=clip)
        elif op == "restore_bpm":
            if not jobs.restore_bpm(clip):
                raise ValueError(f"vision: {clip[:40]} still has the BPM that was entered")
        elif op == "show":
            from .visionjobs import summary
            s = jobs.show(clip)
            if s is None:
                raise ValueError(f"vision: {clip[:40]} has no vision events yet")
            self._vision_shown = dict(s, clip=clip)
        else:
            jobs.clear(clip)
            self._vision_shown = None

    def _tempo_match_frame(self, st, sig):
        """Hand tempo match to the transport; in auto, follow a steady confident audio tempo until the performer sets one."""
        if (_tmatch.base_mode(self.tempo_match) == "auto" and self._tempo_src is None
                and (getattr(st, "source", "internal") == "internal" or self.link.alone())):
            t, conf = float(sig.get("tempo", 0.0) or 0.0), float(sig.get("tempo_confidence", 0.0) or 0.0)
            now = self._now()
            if t > 0.0 and conf >= AUDIO_TEMPO_CONF:
                if self._audio_tempo is None or abs(t - self._audio_tempo[0]) > AUDIO_TEMPO_TOL * self._audio_tempo[0]:
                    self._audio_tempo = (t, now)
                elif now - self._audio_tempo[1] >= AUDIO_TEMPO_HOLD:
                    self.clock.set_bpm(self._audio_tempo[0])
                    self._tempo_src = "audio"
            else:
                self._audio_tempo = None
        known = self.tempo_state()["known"]
        tr = self.transport
        tr.tempo_match, tr.tempo_known, tr.motion_of, tr.vision_of = self.tempo_match, known, self._clip_motion, self._clip_vision
        tr.beatmap_of = self._clip_beatmap

    def _cmd_tempo_pause(self, cid, c, ts):
        """Hold the beat (synced clips, beat drivers and pending launches wait); tempo_resume carries on from there."""
        self.clock.pause()

    def _cmd_tempo_resume(self, cid, c, ts):
        self.clock.resume()

    def _cmd_half(self, cid, c, ts):
        self._tempo_is_ours()
        self.clock.half()

    def _cmd_double(self, cid, c, ts):
        self._tempo_is_ours()
        self.clock.double()

    def _cmd_surf(self, cid, c, ts):
        """Projection mapping: validated and applied by the store (stage.mapping.outputs); refusals raise ValueError."""
        self.mapping.command(c)

    def mapping_api(self):
        """Any thread: (revision, json text) of the full mapping for the Mapping tab (`GET /api/mapping`)."""
        return self.mapping.api()

    # ---- calibrated real objects (stage.mapping.objects): the `objcal` command and a model's points to pick from
    def _objects_init(self):
        from .meshes import PointsCache
        self._points = PointsCache(self.models_dir)
        self.mapping.objcal.points_of = self._points_peek
        from .mapping.automap import AutoMap
        self.automap = AutoMap(self.mapping, _scan_home(self.state_dir), busy=self._scan_waits, log=lambda m: self._err(0, "automap", m))
        from .picturecheck import PictureCheck
        self.picture = PictureCheck(self.automap, self.state_dir, kept=self.settings.get("picture_check"), keep=lambda d: self.settings.update(picture_check=d), now=self._now)
        from .checks import Checks
        self.checks = Checks(self.picture, self.state_dir, clips=lambda: dict(self.clip_paths), used=self._clips_in_show, recordings=self.state_dir / "recordings", record=self._checks_record,
                             recording=self._recording, busy=self._performing, now=self._now)
        from .mapping.objscan import ScanBox
        self.objscan = ScanBox(self.state_dir / "objscan")     # a stripe scan to take points from (GET /api/objscan)
        cal = self.mapping.objcal
        cal.models_dir, cal.scan_of, cal.busy = self.models_dir, self._last_scan, self._performing
        cal.mesh_of = lambda model: _load_model(self.models_dir, model)

    def _last_scan(self):
        """Worker: the newest wall scan there is (the Mapping view's own, or one of tools/room_scan.py) and its webcam's lens."""
        from .mapping import objscan
        found = []
        for d in (self.automap.folder / "scan", self.state_dir / "objscan"):
            try:
                found.append(((d / "decode.npz").stat().st_mtime_ns, d))
            except OSError:
                pass
        if not found:
            raise ValueError("there is no wall scan yet: make one with Automatic... above the picture, with the object in its place")
        d = max(found)[1]
        got = objscan.load(d)
        lens = None
        try:
            from .rig.lens import Lens
            raw = json.loads((d / "lens.json").read_text("utf-8"))
            lens = Lens(float(raw["bend"]), (int(raw["size"][0]), int(raw["size"][1])))
        except (OSError, ValueError, KeyError, TypeError, IndexError, ImportError):
            pass
        return dict(px=got.px, py=got.py, ok=got.ok, size=tuple(int(v) for v in got.size)), lens

    def _points_peek(self, model):
        """Render thread: a model's points if they have been read (GET /api/model_points reads them), else None, and
        the read is started on the worker so asking again finds them. Never reads a file here."""
        got = self._points.peek(model)
        if got is None and self._points.wanted(model):
            self._post_job(lambda: self._points.load_quietly(model))
        return got

    def model_points(self, model):
        """Any thread but the render thread: {model, points, normals, landmarks, total} of a 3D model for the Mapping
        view's point picker (stage.meshes.model_points), None when there is no such model. Raises meshes.ModelError
        for a file that cannot be read."""
        return self._points.get(model)

    def _cmd_objcal(self, cid, c, ts):
        """Calibrating a real object: validated and applied by the store (stage.mapping.objects); refusals raise."""
        self.mapping.object_command(c)

    def _performing(self):
        """What is performing right now, in words, or "": a wall scan must not interrupt it."""
        if getattr(self, "frozen", False):
            return "FREEZE is on"
        if self.player.playing:
            return "the timeline is playing"
        if self.showpilot.on:
            return "the Full show is running"
        if getattr(self.transport, "autopilot_on", False):
            return "the autopilot is on"
        return "a recording is running" if self._recording() else ""

    def _recording(self):
        """Is the recorder at work? A recorder that fails is not (its own part of the live packet says what is wrong)."""
        try:
            rec = self.recorder_state() if self.recorder_state is not None else None
        except Exception:                                            # noqa: BLE001
            return False
        return isinstance(rec, dict) and bool(rec.get("active"))

    def _scan_waits(self):
        """What a wall scan must not interrupt, and the camera that Live hands has."""
        lh = self.livehands
        return self._performing() or ("Live hands uses a camera" if lh is not None and (lh.on or lh.camera.held is not None) else "")

    def _cmd_play(self, cid, c, ts):
        """Play along (stage.playalong): what a person plays, the microphone's permission, the ready scenes. A person's alone."""
        self.play.command(c, self._cur_who[0] if self._cur_who else None)

    def play_api(self):
        """Any thread: GET /api/play."""
        return self.play.api()

    def _cmd_automap(self, cid, c, ts):
        """Automatic mapping from a webcam scan (stage.mapping.automap): only ever started by a person, never by an agent."""
        self.automap.command(c)

    def _cmd_check_picture(self, cid, c, ts):
        """{do?: run|aim|stop|fix|undo|ask|allow|auto|anyway|later, on?, camera?, during_show?}: a webcam looks whether the projector shows what it should, where it should
        (stage.picturecheck says who may do what). The result is in the live packet, as words and numbers."""
        who = self._cur_who
        src = who[0] if isinstance(who, (tuple, list)) and who else None
        self.picture.command(c, src if isinstance(src, str) else None)

    def _cmd_checks(self, cid, c, ts):
        """{do: run|record|stop, what?: picture|flicker|speed|sound|all, file?}: the checks before a show (stage.checks). For persons only."""
        from .picturecheck import PERSON
        who = self._cur_who
        self.checks.command(c, (who[0] if isinstance(who, (tuple, list)) and who else None) in PERSON)

    def _checks_record(self, c):
        if self.recorder_command is None:
            raise ValueError("recording is not available")
        self.recorder_command(c)

    def _clips_in_show(self):
        return [s.clip_id for d in self.comp.decks for s in d.slots.values() if getattr(s, "clip_id", None)]

    def _starts_mapping_scene(self, c):
        """Would this command bring another look onto the mapped room? Asked of the pilots only, while the picture check is red."""
        name = c.get("cmd")
        if name == "room_go":
            return True
        if name in ("wall_look", "cue_look"):
            return c.get("name") not in (None, "off")
        if name == "set":
            return c.get("path") in ("comp/room_on", "comp/room_kind") and c.get("value") != 0
        if name in ("launch_column", "cue_column"):
            try:
                deck = c.get("deck")
                return bool(self.comp.decks[self.comp.deck if deck is None else int(deck)].column_opts(int(c.get("column", 0))).get("room"))
            except (IndexError, TypeError, ValueError, AttributeError):
                return False
        return False

    def automap_api(self):
        """Any thread: (revision, json text) for GET /api/automap."""
        return self.automap.api()

    def _cmd_output_add(self, cid, c, ts):
        """Output windows (stage.mapping.multiout): output_add / output_remove / output_set / output_span."""
        self.outputs.command(c)

    _cmd_output_remove = _cmd_output_set = _cmd_output_span = _cmd_output_place = _cmd_output_add

    def _cmd_focus_chart(self, cid, c, ts):
        """{on, output?, kind?}: the focus chart on one output or on all of them (stage.focuschart). Not an edit of the show."""
        self.focus.command(c, len(self.outputs.config()))

    def _cmd_spout_out(self, cid, c, ts):
        """The Spout output: {enabled?, name?, picture?}, checked, saved and applied live (stage.spout_out)."""
        self.spout_out.command(c)

    def _cmd_link(self, cid, c, ts):
        """Ableton Link: {enabled?, start_stop?} or {op: toggle | bar1} (stage.ableton_link). Other people see it, so only a person."""
        if self._cur_who is not None and self._cur_who[0] in AUTO_SOURCES:
            raise ValueError("only a person switches Ableton Link: other people on the network see it")
        self.link.command(c)

    def _tempo_is_ours(self):
        """Before a tempo change: in a Link session with others the automatic shows leave the tempo alone. (An AI's tempo command
        needs live control before it ever gets here: assistant.next_refusal, mcp_server.)"""
        if self._cur_who is not None and self._cur_who[0] in ("showpilot", "demopilot") and self.link.shared():
            raise ValueError("the tempo is shared over Ableton Link: only a person changes it for everybody")

    def attach_osc(self, bridge):
        """Give the engine a stage.osc.OscBridge (or None); the engine closes it."""
        old, self.osc = self.osc, bridge
        if old is not None and old is not bridge:
            old.close()

    def _cmd_osc_settings(self, cid, c, ts):
        """OSC in and out settings: saved, and applied at once when the app attached a bridge."""
        if self.osc is not None:
            return self.osc.command(c)
        from . import osc as _osc
        self.settings.update(osc=_osc.merge_settings(self.settings.get("osc"), c))

    # ---- lighting fixtures over Art-Net / sACN (stage.lights)
    def attach_lights(self, lights):
        """Give the engine a stage.lights.LightsControl (or None); the engine closes it."""
        old, self.lights = self.lights, lights
        if old is not None and old is not lights:
            old.close()

    def _cmd_lights(self, cid, c, ts):
        """The lights: output settings, the patch, their own blackout, a desk's input (stage.lights)."""
        if self.lights is None:
            raise ValueError("lights: not available here")
        self.lights.command(c)

    def _cmd_mudra(self, cid, c, ts):
        """What the hands on the wall hold (stage.mapping.mudras): one gesture, or several in turn."""
        self.mapping.mudra_command(c)
        if self.mapping.room.mudras.names and "names" in c and self.comp.bank.base("room_hands") < 0.5 and not (self.mapping.room.cells is not None and self.mapping.room.cells.hands()):
            self._hands_alone()
            self.comp.apply(dict(cmd="set", path="comp/room_hands", value=2.0))      # whoever asks for a gesture wants to see hands

    def _hands_alone(self, undo=True):
        """Hands that are about to be switched on stand alone: a 3D shape before or between them hides them. Whoever wants both switches the shape on afterwards. Done before the hands come, so that one undo
        takes only the hands away and the next one brings the shape back."""
        if self.comp.bank.base("room_hands") < 0.5 and self.comp.bank.base("room_shape") >= 0.5:
            self.comp.apply(dict(cmd="set", path="comp/room_shape", value=0.0), undo=undo)

    def _room_frame(self, dt, sig):
        """What the look drawn on the mapped surfaces needs. It lies after the show's picture, so master, blackout, freeze and the flash
        limiter's calm reach it here and not through the picture."""
        safe = self.safety_state()
        self.mapping.limited = self.flash_limit_in_force()
        room, wall = self.mapping.room, self._plan.get("wall")
        if wall is not None:
            wall["room"] = self._wall_in_room(wall)
        self.transport.wall_shows = self._wall_shows()
        if self._wall_may is None or self._wall_may[0] != self.comp.revision:
            self._wall_may = (self.comp.revision, self._wall_may_come())
        room.soon = False if wall is None and not self._wall_may[1] else "room" if self._wall_in_room(dict(shows=False)) else "picture"
        if self.transport.look_now is not None:
            room.change(*self.transport.look_now)
            self.transport.look_now = None
        if self.transport.wall_done:                       # the wall that was there broke away: the look that drew it goes off with it
            self.transport.wall_done, room.gone = False, True
            self.comp.apply(dict(cmd="set", path="comp/room_on", value=0.0))
        room.bar = (self._plan.get("beat") or 0.0) / 4.0
        room.drop.clock(self._plan.get("beat"), self.transport.bar_len, self.transport.bpm)
        self.play.on_wall(self._plan.get("room"), dt, sig)
        room.frame(self._plan.get("room") or {}, dt, wall=wall, level=self._plan.get("master", 0.0), dark=safe["blackout"], frozen=safe["frozen"],
                                limiter=self.flash_limit_in_force(), loud=sig.get("level") or 0.0, sig=sig)
        if room.due is not None:
            self._put_on_look(room)
        self._which_wall_look()
        if room.drop.broke and room.drop.hands is not None and not room.drop.hands.get("sent"):      # the chosen hands are there already, unseen (_drop_hands): now they really play
            room.drop.hands["sent"], at = True, self.comp.find_slot(room.drop.hands["uid"])
            if at is not None:
                self.transport.launch_cell(at[0], at[1], at[2], unit="now", transition=dict(kind="cut"))

    def _cmd_drop(self, cid, c, ts):
        """{unit?: bar 2bars 4bars 8bars phrase, on?}: the wall goes dark for the last two beats and bursts open on the next line, and hands come out on it (stage.mapping.drop). Again before that, or
        with on false: taken back."""
        room, unit, on = self.mapping.room, c.get("unit") or "bar", c.get("on")
        waits = room.drop.left() is not None
        if on is not None and not isinstance(on, bool):
            raise ValueError("on is true or false")
        if on is not None and on == waits:
            return
        if not waits:
            if unit not in ("bar", "2bars", "4bars", "8bars", "phrase"):
                raise ValueError("a drop lands on a bar, 2bars, 4bars, 8bars or a phrase")
            if not self.tempo_state()["known"]:
                raise ValueError("Drop: nobody knows yet where the bar is. Tap the tempo (TAP, then RESYNC on the one), or follow MIDI or Link")
            hands = self._chosen_hands()
            if hands is None and not room.on and not any(x.kind in ("neon", "blocks", "hands") for x in room.over):
                raise ValueError("Drop: no look is on the wall. Switch the Room look on, or launch one of its clips")
            room.drop.clock(self._plan.get("beat"), self.transport.bar_len, self.transport.bpm)
            room.drop.press(self.transport._unit_len(unit), hands)
        else:
            room.drop.press()

    def _chosen_hands(self):
        """A cell with hands that is selected in the panel or cued, when none are out: dict(uid). They come out on a drop."""
        room = self.mapping.room
        if room.lean or room.cells is not None and room.cells.hands() or room.on and room.sweeps.hands.on:
            return None
        cells = [self._selection()[1]] + [[q.deck, i, q.column] for i, l in enumerate(self.comp.layers) for q in (self.transport._cued.get(l.uid),) if q is not None and q.deck is not None]
        for at in cells:
            s = self.comp.decks[at[0]].slots.get((at[1], at[2])) if at is not None else None
            if s is not None and s.clip_id == "gen:room_hands":
                return dict(uid=s.uid)
        return None

    def _drop_hands(self, out, layers):
        """Adds the chosen hands to what lies over the wall, from the dark on: first unseen, while they find their place, then as they break through. Nothing is launched before the bar line."""
        drop = self.mapping.room.drop
        if drop.hands is None or drop.state not in ("dark", "open") or drop.t > 0.2 or any(x.uid == drop.hands["uid"] for x in out):
            return out
        at = self.comp.find_slot(drop.hands["uid"])
        if at is None:
            return out
        from .mapping import room_layers as _over
        i, s = at[1], at[3]
        layer = next((l for l in layers if isinstance(l, dict) and l.get("layer") == i), {})
        seen = drop.come is not None and drop.come[0] == "out" or drop.state == "open"
        much = min(max(float(layer.get("opacity") or 0.0), 0.0), 1.0) if seen else 0.0031
        x = _over.Item("hands", dict(clip_id=s.clip_id, uid=s.uid, gen=s.gen_values(0.0, {})), much, layer.get("blend") if layer.get("blend") in _over.BLENDS else "alpha", s.uid, i)
        n = sum(y.layer <= i for y in out)
        return [*out[:n], x, *out[n:]]

    def _cmd_scene_pack(self, cid, c, ts):
        """{op: save|put|back|rename|remove, ...}: room scenes (stage.scenes.desk)."""
        self.scenes.command(c, self._cur_who)

    def scenes_api(self):
        """Any thread: (revision, json text) for `GET /api/scenes`."""
        return self.scenes.text

    def _cmd_figures(self, cid, c, ts):
        """{op, ...}: the Figures tab's working scene (stage.play.desk)."""
        self.figures.command(c, self._cur_who)

    def _cmd_slot_figures(self, cid, c, ts):
        """{deck, layer, column, scene}: a scene of figures into a cell. A cell that holds one gets the new one as a clip option, so NEXT works."""
        at = {k: c[k] for k in ("deck", "layer", "column", "g", "target", "adjust") if k in c}
        d, l, k = self.comp._cell(c)
        s = d.slots.get((l, k))
        if s is not None and s.clip_id == "gen:room_scene":
            self.comp.apply(dict(at, cmd="slot_opts", figures=c.get("scene")))
        elif s is None or not c.get("only_empty"):
            self.comp.apply(dict(cmd="slot_figures", deck=c["deck"], layer=l, column=k, scene=c.get("scene")))
        else:
            raise ValueError("slot_figures: that cell is not empty")

    def figures_api(self):
        """Any thread: (revision, JSON) of what the render thread last made."""
        self.figures.watch()
        return self.figures.text

    def _fairy_frame(self, dt, sig):
        """The small ones that live behind the mapped things (stage.mapping.fairies). Drawn over the look, so what guards the picture reaches them here, too."""
        fa, safe = self.mapping.fairies, self.safety_state()
        fa.lean = self.mapping.room.lean
        o, room, v = self.mapping.output(None), self.mapping.room, self.mapping.room.values
        size, clock = tuple(o.size), self._clock_state
        neon, hands = room.on and int(round(v["room_kind"])) == 6 and v["room_on"] > 0.5, room.sweeps.hands
        tips = getattr(hands, "fingertips", None) if neon and hands.on else None
        fa.frame(self._plan.get("fairy") or {}, dt, things=lambda: fa.things(room, o.set), choices={s["id"]: s["fairy"] for s in o.set.surfaces if s.get("fairy")}, sig=sig,
                 space=lambda: room.space(size), output=size, neon=neon, tips=tips, level=self._plan.get("master", 0.0), dark=safe["blackout"], frozen=safe["frozen"],
                 limiter=self.flash_limit_in_force(), beat=getattr(clock, "beat", None), bar=getattr(clock, "beats_per_bar", 4), phrase=getattr(clock, "phrase_beats", None), away=(v["room_seen"] * v["room_vx"], v["room_seen"] * v["room_vy"]))

        if fa.on and room.on and not safe["frozen"]:                              # what one lands on may answer (stage.mapping.touches)
            from .mapping.touches import Touch
            known = fa.life.cover.things.all if fa.life.cover is not None else ()
            for t in fa.life.touches:
                if t.age == 0.0 and 0 < t.thing <= len(known):
                    room.touches.touched(Touch(known[t.thing - 1].id, t.x / size[0], t.y / size[1], t.how, t.much, t.who))

    def _cmd_fairy(self, cid, c, ts):
        """One act of a fairy, {act, at?, to?, when?}: also while they are off; then one comes, does it, hides and is gone."""
        self.mapping.fairies.ask(c.get("act"), c.get("at"), c.get("to"), c.get("when", "now"))

    def _put_on_look(self, room):
        """The look a launch brought along goes on now, at its darkest moment: like the launch itself it is no undo step."""
        from .mapping import wall_looks as _wl
        if "ready" in room.due:                                       # the whole of it: what the hands held goes, too
            room.mudras.play([])
        for k, v in _wl.whole(room.due).items():
            if k == "model":
                self.mapping.command(dict(cmd="surf", op="wall", model=v))
            else:
                self.comp.bank.set_base(k, v)
                room.values[k] = v
        self.comp.revision += 1
        self._last_comp_rev, self._vdirty, self._values_stale = self.comp.revision, True, True      # values, not structure
        room.gone = False
        if room.wall is not None:
            room.wall["looked"] = True

    def _wall_may_come(self):
        tr = [l.transition for l in self.comp.layers] + [s.transition for d in self.comp.decks for s in d.slots.values() if getattr(s, "transition", None)]
        return any(t.get("kind") == "blocks" for t in tr) or any(o.get("room") for d in self.comp.decks for o in d.cols.values())

    def _cmd_room_go(self, cid, c, ts):
        """Another Room look, {look: {room_...: number, model?: name}, unit?, transition?}: without a transition behind the wall of blocks (8 beats)."""
        from .mapping.room import clean_look
        look = clean_look(c.get("look"))
        if look is None:
            raise ValueError("room_go: look is missing")
        self.transport.launch_unit = self.launch_unit
        self.transport.launch_look(look, c.get("unit"), c.get("transition"))

    def _cmd_wall_look(self, cid, c, ts):
        """A ready-made wall look, {name, unit?, transition?}: all of the Room look and its extra light together (stage.mapping.wall_looks). It comes by dimming unless another transition is named."""
        from . import walltrans as _wt
        from .mapping.wall_looks import check
        name = check(c.get("name"))
        self.transport.launch_unit = self.launch_unit
        self.transport.launch_look(dict(ready=name), c.get("unit"), c["transition"] if c.get("transition") is not None else dict(_wt.LOOK))

    def _cmd_cue_look(self, cid, c, ts):
        """The same as a cue: it goes with the next GO. {name}; null takes it out."""
        self.transport.cue_look(c.get("name"))

    def _which_wall_look(self):
        """The name of the ready look that is on; worked out only when a control has changed."""
        if self._wall_look_rev != self.comp.revision:
            from .mapping import wall_looks as _wl
            self._wall_look_rev = self.comp.revision
            self.mapping.room.ready = _wl.which(self.comp.bank.base)

    def _cmd_hands_play(self, cid, c, ts):
        """The drawn hands play with the real room (stage.mapping.handplay): {on?: bool, things?: [names or ids, [] for all], do?: an action now, at?: thing, when?, hand?}."""
        room, want = self.mapping.room, {}
        if not any(k in c for k in ("on", "things", "do")):
            raise ValueError("hands_play needs on, things or do")
        if "on" in c:
            if not isinstance(c["on"], bool):
                raise ValueError("on is true or false")
            want = dict(room_play=1.0 if c["on"] else 0.0)
            if c["on"]:
                if self.comp.bank.base("room_on") <= 0.5:
                    want["room_on"] = 1.0
                if int(round(self.comp.bank.base("room_kind"))) not in (2, 6):
                    want["room_kind"] = 6.0
                if self.comp.bank.base("room_shape") >= 0.5:
                    want["room_shape"] = 0.0                      # hands stand alone, as in _hands_alone
        surfaces = self.mapping.output(None).set.enabled()
        ids = room.play.meant(c["things"], surfaces) if "things" in c else None
        if "do" in c and not c.get("on"):
            room.play.ask(c["do"], c.get("at"), c.get("when") or "bar", c.get("hand"), surfaces=surfaces)
        elif "do" in c:                                    # switched on with it: it waits until the hands are out
            room.play.ask(c["do"], c.get("at"), c.get("when") or "bar", c.get("hand"), early=True, surfaces=surfaces)
        if ids is not None:
            self.mapping.play_with(ids)
        for k in sorted(want, key=lambda k: k == "room_play"):              # the play itself last: the first undo takes it off again
            self.comp.apply(dict(cmd="set", path="comp/" + k, value=want[k]))

    def _wall_shows(self):
        """Is the living wall on the projector now?"""
        r = self.mapping.room
        return r.on and not r.lean and not r.gone and r.values["room_on"] > 0.5 and int(r.values["room_kind"] + 0.5) == 2

    def _wall_in_room(self, wall):
        """Does the `blocks` transition run on the mapped walls (the room is measured, or the wall was there), or over the whole picture?"""
        o, r = self.mapping.output(None), self.mapping.room
        if r.lean:
            return False
        return wall["shows"] or (any(s["content"] == "main" and s.get("role") not in ("cloth", "object") for s in o.set.enabled()) and r.geometry(tuple(o.size)).measured)

    def _lights_frame(self):
        """What the lights follow besides the picture: references only, their own thread does the work."""
        lt = self.lights
        sig = self._last_signals
        if lt.active:
            sig = dict(sig, **{k: v for k, v in self.comp.bank.peek().items() if k.startswith("macro")})
        safe = self.safety_state()
        lt.frame(sig, self._master_out, safe["blackout"], safe["frozen"], self.flash_limit_in_force())

    def _osc_packet(self):
        if self.osc is not None:
            try:
                return self.osc.packet()
            except Exception as ex:
                self._err(0, "osc", f"{type(ex).__name__}: {ex}")
        from . import osc as _osc
        return _osc.packet_from_settings(self.settings.get("osc"))

    def _cmd_rec(self, cid, c, ts):
        """Recording: handed to the recorder the app registered (the engine itself stays GL-free)."""
        fn = self.recorder_command
        if fn is None:
            raise ValueError("recording is not available")
        fn(c)

    def _cmd_bake(self, cid, c, ts):
        """Offline baking: validated by stage.bake.validate_cmd and handed to engine.bake_command."""
        from .bake import validate_cmd
        clean = validate_cmd(c)
        fn = self.bake_command
        if fn is None:
            raise ValueError("baking is not available")
        fn(clean)

    # ---- show-day safety net
    def _cmd_blackout(self, cid, c, ts):
        """BLACKOUT with the panel's rule (stage.safety.blackout_step). One state for the keys, MIDI and the panel; any
        blackout command also releases a freeze, so the picture follows the master again."""
        op = _sf.safety_op(c.get("op"))
        new, self._black = _sf.blackout_step(self._black, float(self.comp.bank.base("master")), op,
                                             level=getattr(self, "_master_out", None))   # driven master counts as lit
        self._frozen = False
        if new is not None:
            cmd = dict(cmd="set", path="comp/master", value=round(new, 6), adjust="live")
            self.comp.apply(cmd)                                  # master is a performance move: no undo step
            self._tl_after_set(cmd, record=False)                 # a lane on master is taken over, the blackout is not recorded
            self._sync_rev(False)                                 # a plain value change, not a structural one

    def _cmd_freeze(self, cid, c, ts):
        op = _sf.safety_op(c.get("op"))
        self._frozen = (not self._frozen) if op == "toggle" else op == "on"

    def _cmd_audio_input(self, cid, c, ts):
        """Choose the sound input: {device: <name> | "loopback" | "none", kind?}. The app's switcher validates it and moves
        the capture on a worker thread; the choice is remembered in settings.json."""
        fn = self.audio_input_command
        if fn is None:
            raise ValueError("no sound capture is running (started with --no-audio)")
        dev = c.get("device")
        if not isinstance(dev, str) or not dev.strip():
            raise ValueError("device must be a name, 'loopback' or 'none'")
        kind = c.get("kind")
        if kind is not None and kind not in ("loopback", "input", "none"):
            raise ValueError("kind must be loopback, input or none")
        choice = fn(dict(cmd="audio_input", device=dev, kind=kind) if kind else dict(cmd="audio_input", device=dev))
        if isinstance(choice, dict):
            try:
                self.settings.update(audio_input=dict(name=choice["name"], kind=choice["kind"]))
            except (ValueError, KeyError):
                pass


    def _cmd_sidechain_input(self, cid, c, ts):
        """Choose the external sidechain sound input: {device: <name> | "loopback" | "none", kind?}."""
        fn = self.sidechain_input_command
        if fn is None:
            raise ValueError("no sidechain capture is running (started with --no-audio)")
        dev = c.get("device")
        if not isinstance(dev, str) or not dev.strip():
            raise ValueError("device must be a name, 'loopback' or 'none'")
        kind = c.get("kind")
        if kind is not None and kind not in ("loopback", "input", "none"):
            raise ValueError("kind must be loopback, input or none")
        choice = fn(dict(cmd="sidechain_input", device=dev, kind=kind) if kind else dict(cmd="sidechain_input", device=dev))
        if isinstance(choice, dict):
            try:
                self.settings.update(sidechain_input=dict(name=choice["name"], kind=choice["kind"]))
            except (ValueError, KeyError):
                pass

    @staticmethod
    def _gen_adjust(c):
        """LIVE or NEXT for the two generator commands, read like any edit: `adjust`, else `target`."""
        v = c.get("adjust", c.get("target"))
        if v is None:
            return "live"
        if v not in ("live", "next"):
            raise ValueError(f"{c['cmd']}: adjust must be live or next")
        return v

    def _gen_batch(self, d, l, col, cmds, adj):
        """The new values as ONE undo step, in LIVE or NEXT; a lane on any of them is taken over as by a hand `set`."""
        if not cmds:
            return
        self.comp.apply(dict(cmd="batch", owner=f"clip/{d}/{l}/{col}", cmds=cmds, adjust=adj))
        for item in cmds:
            self._tl_after_set(item)

    def _cmd_slot_randomize_gen(self, cid, c, ts):
        """Randomize a generator slot's controls musically: {deck, layer, column, seed?, adjust?}."""
        import random
        from .effects import GEN_SPECS, gen_name
        d, l, col = c.get("deck"), c.get("layer"), c.get("column")
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (d, l, col)):
            raise ValueError("slot_randomize_gen: deck, layer and column must be whole numbers")
        if not (0 <= d < len(self.comp.decks) and 0 <= l < len(self.comp.layers)):
            raise ValueError("slot_randomize_gen: no such deck or layer")
        slot = self.comp.slot(d, l, col)
        if slot is None or slot.gen is None:
            raise ValueError("slot_randomize_gen: that cell does not hold a generator")
        gname = gen_name(slot.clip_id)
        if gname is None:
            raise ValueError("slot_randomize_gen: unknown generator")
        seed = c.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, (int, str))):
            raise ValueError("slot_randomize_gen: seed must be a whole number or a word")
        rng = random.Random(seed) if seed is not None else random.Random()
        adj = self._gen_adjust(c)
        cmds = []
        prefix = f"clip/{d}/{l}/{col}/gen"
        model = gname == "model"
        for p in GEN_SPECS[gname]["params"]:
            if gname == "text" and p.name not in ("glow_size", "glow_r", "glow_g", "glow_b", "shadow_x", "shadow_y"):
                continue                                  # a die roll never moves, hides or animates the words
            if model and p.name == "size":              # a 3D model stays in the frame
                val = round(rng.uniform(0.55, 1.25), 3)
            elif model and p.name == "tilt":
                val = round(rng.uniform(-0.5, 0.5), 3)
            elif model and p.name == "turn":              # any heading (roll stays as the operator set it, below)
                val = round(rng.uniform(-1.0, 1.0), 3)
                val = min(val, 0.999)
            elif model and p.name == "wobble":
                val = round(rng.uniform(0.0, 0.5), 3)
            elif model and p.name in ("fill", "edges"):   # and visible: at least one of the two is well up
                val = round(rng.uniform(0.3, 1.0), 3)
            elif model and p.name == "own_colors":
                val = 0
            elif model and p.name in ("skin", "mapping", "skin_scale", "skin_scroll", "fly", "fly_speed", "axis", "lane_x",
                                      "lane_y", "look_x", "look_y", "roll", "fov", "fog", "gap", "scene_bounce", "scene_kick",
                                      "scene_drift", "scene_glow", "scene_phase", "close", "aim_x", "aim_y", "graze", "glide",
                                      "cruise", "orbit", "projector", "fly_glide", "reach", "along", "skin_gain", "skin_floor", "unlit", "even_light",
                                      "edge_glow", "sweep", "face_beat", "inset") or (model and p.name.startswith("morph")):
                continue                                  # the skin, the fly-through and the scene are the operator's choice
            elif model and p.name in ("glow", "iridescence"):
                val = round(rng.uniform(0.0, 0.6), 3)
            elif model and p.name in ("twist", "xray"):
                val = round(rng.uniform(0.0, 0.3), 3)
            elif model and p.name not in ("speed", "hue", "saturation", "rainbow", "rim", "width"):
                val = p.default                           # explode, copies, echo...: never broken apart by a die roll
            elif p.name == "speed":
                val = round(rng.uniform(0.25, 1.4), 3)
            elif p.name == "zoom":
                val = round(rng.uniform(0.65, 2.1), 3)
            elif p.name == "tilt":
                val = round(rng.uniform(-0.45, 0.45), 3)
            elif p.name == "spin":
                val = round(rng.uniform(-0.6, 0.6), 3)
            elif p.name == "twist":
                val = round(rng.uniform(-1.5, 1.5), 3)
            elif p.name == "kaleido":
                val = rng.choice([0, 0, 3, 4, 5, 6, 8])
            elif p.name == "mirror":
                val = rng.choice([0, 0, 1, 2, 3])
            elif p.name == "layers":
                val = rng.randint(3, 7)
            elif p.name == "shockwave":
                val = round(rng.uniform(0.0, 0.35), 3)
            elif p.kind == "int":
                val = rng.randint(int(p.lo), int(p.hi))
            elif p.kind == "bool":
                val = rng.choice([0, 1])
            else:
                val = round(rng.uniform(p.lo, p.hi), 3)
            item = dict(cmd="set", path=f"{prefix}/{p.name}", value=p.clean(val))
            cmds.append(item)
        self._gen_batch(d, l, col, cmds, adj)

    def _cmd_slot_gen_preset(self, cid, c, ts):
        """Apply a factory preset to a generator slot: {deck, layer, column, preset, adjust?}."""
        from .effects import GEN_PRESETS, GEN_SPECS, gen_name
        d, l, col = c.get("deck"), c.get("layer"), c.get("column")
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (d, l, col)):
            raise ValueError("slot_gen_preset: deck, layer and column must be whole numbers")
        if not (0 <= d < len(self.comp.decks) and 0 <= l < len(self.comp.layers)):
            raise ValueError("slot_gen_preset: no such deck or layer")
        slot = self.comp.slot(d, l, col)
        if slot is None or slot.gen is None:
            raise ValueError("slot_gen_preset: that cell does not hold a generator")
        gname = gen_name(slot.clip_id)
        pid = c.get("preset")
        presets = GEN_PRESETS.get(gname, ())
        match = next((pr for pr in presets if pr["id"] == pid or pr["label"] == pid), None)
        if match is None:
            raise ValueError(f"slot_gen_preset: unknown preset {pid!r} for {gname}")
        adj = self._gen_adjust(c)
        prefix = f"clip/{d}/{l}/{col}/gen"
        by_name = {p.name: p for p in GEN_SPECS[gname]["params"]}
        cmds = []
        for k, v in match["values"].items():
            if k in by_name:
                item = dict(cmd="set", path=f"{prefix}/{k}", value=by_name[k].clean(v))
                cmds.append(item)
        self._gen_batch(d, l, col, cmds, adj)

    def _cmd_autopilot(self, cid, c, ts):
        """{on: true | false}: the global switch of the clip autopilot (layer_set / slot_opts `autopilot` say what it
        does). Off at every start and kept off by a show load; never saved."""
        on = c.get("on")
        if not isinstance(on, bool):
            raise ValueError("autopilot: on must be true or false")
        self.transport.autopilot_on = on

    # ---- Full show (stage.showpilot)
    def _cmd_showpilot(self, cid, c, ts):
        """{on, style?, scene_bars?, layers?, resume_after_bars?, ai?, resume?, pause?}: the Full show. Off at every start and after
        a show load; never saved. Switching it off puts back the values it was varying that are still its own. While it is
        paused only `resume: true` (or a bare `on: true`) hands back: a setting change does not."""
        was = self.showpilot.on
        for cmd in self.showpilot.configure(c, self._showpilot_state):   # ValueError: nothing changed
            self._pilot_submit(cmd)
        if self.showpilot.on and not was:
            self._pilot_pool_t = -math.inf
        if self.showpilot.on:
            self._pilot_refresh_pool()

    def _showpilot_frame(self, st, sig):
        """Render thread, every frame: run the pilot and queue what it decided (applied next frame, through the normal
        path). Directions from the AI arrive here too."""
        sp = self.showpilot
        while self._pilot_dirs:
            sp.set_direction(self._pilot_dirs.popleft())
        if not sp.on:
            return
        self._pilot_refresh_pool()
        try:
            cmds = sp.tick(st.beat, st.beats_per_bar, sig, self._showpilot_state, operator_commands=self._pilot_ops)
        except Exception as ex:
            self._err(0, "showpilot", f"{type(ex).__name__}: {ex}")
            return
        for c in cmds:
            self._pilot_submit(c)
        want = sp.wants_direction()
        hook = self.showpilot_ai
        if want is not None:
            if hook is None:
                sp.set_direction(None)
            else:
                try:
                    hook(want, self._pilot_dirs.append)
                except Exception as ex:
                    sp.set_direction(None)
                    self._err(0, "showpilot", f"AI direction: {type(ex).__name__}: {ex}")

    # ---- the Full show flies 3D models (stage.flightpilot)
    _FLIGHT_WHO = dict(part="flight")

    def _flight_models(self):
        """Every 3D model clip on the current deck as the flight pilot reads it (built once a beat, while it is needed)."""
        comp = self.comp
        di = min(max(int(getattr(comp, "deck", 0) or 0), 0), len(comp.decks) - 1) if comp.decks else 0
        if not comp.decks:
            return []
        playing = {}
        try:
            for k, v in self.transport.state()["playing"].items():
                cell = v.get("cell")
                if cell and cell[0] == di:
                    playing[int(k)] = cell[1]
        except Exception:
            pass
        only = None if self.showpilot.on else self._flight_ok    # (a paused Full show holds its flight where it is)
        out = []
        for (li, col), s in sorted(comp.decks[di].slots.items()):
            if s.gen is None or not s.clip_id.startswith(MODEL_PREFIX):
                continue
            plays = playing.get(li) == col
            if plays and only is not None and (di, li, col) not in only:
                plays = False                                # with the co-pilot alone: only what a taken idea brought on
            b = s.gen
            out.append(dict(key=s.uid or id(s), path=f"clip/{di}/{li}/{col}/gen", name=s.clip_id, layer=li, playing=plays,
                            values={n: float(b.base(n)) for n in ("close", "aim_x", "aim_y", "orbit", "graze", "glide", "fly")}))
        return out

    # ------------------------------------------------------------------ morph anchors (stage.anchors, stage.anchor_desk)
    def _cmd_anchors(self, cid, c, ts):
        """{model, op: set|clear|find|place, points?} or {op: more, confirm: true}: a 3D model's three anchors (a morph
        lines the next model's up with this one's), or the operator allowing more placings with the vision agent. What
        is allowed depends on who sent it (stage.anchor_desk). They are kept beside the model's file, not in the show: no undo step, and it is not the
        operator taking over the Full show."""
        who = self._cur_who
        src = who[0] if isinstance(who, (tuple, list)) and who else None
        self.anchor_desk.command(c, who=src if isinstance(src, str) else None)

    def _anchors_emit(self, kind, **fields):
        ob = self.obs
        if ob is not None:
            ob.emit(kind, None, **fields)

    def _anchors_frame(self):
        """About once a second: the models of the current deck's morph chains; those that are new are handed to the
        desk on the file worker, which places anchors for the ones that have none (once per run each)."""
        t = self._now()
        if self._anchors_at is not None and t - self._anchors_at < 1.0:
            return
        self._anchors_at = t
        desk, comp = self.anchor_desk, self.comp
        if not desk.auto or not comp.decks:
            return
        di = min(max(int(getattr(comp, "deck", 0) or 0), 0), len(comp.decks) - 1)
        ids = set()
        for s in comp.decks[di].slots.values():
            ms = _morph_chain.members(s) if s is not None else None
            if ms:
                ids.update(m for m in ms if isinstance(m, str))
        new = ids - self._anchors_seen
        if new:
            self._anchors_seen = self._anchors_seen | frozenset(new)
            names = sorted(new)
            self._post_job(lambda: desk.want(names))

    # ------------------------------------------------------------------ theme show (stage.themeshow, stage.themedesk)
    _THEME = dict(kind="showpilot", part="theme")
    _THEME_WHO = dict(part="theme")

    def _cmd_theme(self, cid, c, ts):
        """{op: plan, theme, chapters?, chapter_bars?, advance?, seed?, planner?} | {op: set, plan} | {op: start, loop?} |
        {op: stop} | {op: skip, by?} | {op: hold, on} | {op: reorder, order} | {op: record, seconds, music?}: a show on a
        stated theme. The plan is a storyboard of chapters made of what the library and the models folder hold; start
        puts its chapters into empty cells of the grid and switches the Full show on, which then plays them in order.
        A plan is made off the render thread; it is not part of the show file. Not the operator taking over."""
        who = self._cur_who
        src = who[0] if isinstance(who, (tuple, list)) and who else None
        if not isinstance(src, str):                     # a sender that named no source: "http" when it came over HTTP
            via = who[1].get("via") if isinstance(who, (tuple, list)) and len(who) > 1 and isinstance(who[1], dict) else None
            src = via if via == "http" else None
        if c.get("op") == "record":
            if self.recorder_command is None:
                raise ValueError("theme: recording is not available")
            why = self.recorder_ready() if self.recorder_ready is not None else ""
            if why:                                      # before the show is started: no themed show without its video
                raise ValueError(f"theme: not recording: {why}")
        out = self.theme_desk.command(c, who=src, ctx=self._theme_ctx)
        if not out:
            return
        sp = self.showpilot
        if out.get("clear"):
            sp.set_theme(None)
        for cmd in out.get("place") or ():
            if cmd.get("cmd") == "slot_from_library":
                self._pilot_submit(cmd)
            else:
                self.submit(cmd, source="showpilot", who=self._THEME_WHO)
        for cmd in out.get("face") or ():                # after its cell exists: the model faces the camera (stage.anchors.facing)
            self.submit(cmd, source="showpilot", who=self._THEME_WHO)
        if out.get("clear"):
            self._theme_wait = None
        if out.get("pilot_on"):                          # once the chapters lie in the grid (they are applied next frame): the
            self._theme_wait = dict(cells=[(x["layer"], x["column"]) for x in out.get("place") or ()], frames=0)   # Full show
        if out.get("rec"):
            self.recorder_command(out["rec"])

    def _theme_ctx(self):
        """Render thread, for start and record: the grid the chapters go into (the current deck, the layers the Full
        show may use and that show), and the tempo."""
        st, sp = self._showpilot_state(), self.showpilot
        lays = st.get("layers") or ()
        allowed = [i for i, l in enumerate(lays) if isinstance(l, dict) and not l.get("fx") and not l.get("ignore")
                   and (sp.layers is None or i in sp.layers)]
        shown = [i for i in allowed if _showpilot_layer_kind(lays[i]) == "shown"]
        cells = {(int(r[0]), int(r[1])): r[2] for r in st.get("cells") or ()}
        cs = self.clock.state() if hasattr(self.clock, "state") else None
        return dict(grid=dict(deck=st.get("deck", 0), columns=st.get("columns", 0), layers=shown or allowed, cells=cells),
                    bpm=getattr(cs, "bpm", None) or getattr(self.clock, "bpm", None) or 120.0,
                    bar_beats=getattr(cs, "beats_per_bar", None) or 4)

    def _theme_sources(self):
        """File worker: what a storyboard may use. The library's clips (the same copy the Full show places from, made
        fresh) and the 3D models, each with what its <name>.json beside the .glb says (title, source, license, tags)."""
        pool = self._pilot_pool_read()
        if pool is not None:
            self._pilot_pool, self._pilot_pool_t = pool, self._now()
        models = []
        from .meshes import list_models
        for m in list_models(self.models_dir):
            row = dict(name=m["name"])
            got = _anchors.load(self.models_dir, m["name"])      # which way it faces, where anchors are placed
            if got is not None:
                row["anchors"] = [[float(v) for v in p] for p in got["points"]]
            try:
                f = Path(self.models_dir) / f"{m['name']}.json"
                if f.is_file() and f.stat().st_size <= MODEL_SIDECAR_MAX:
                    side = json.loads(f.read_text(encoding="utf-8"))
                    if isinstance(side, dict):
                        for k in ("title", "tags", "themes", "source", "license", "licence", "commercial", "credit"):
                            if k in side:
                                row[k] = side[k]
            except Exception:
                pass                                         # a sidecar that cannot be read: the model is known by its name
            models.append(row)
        return [dict(id=r["id"], name=r["clip"].get("name") or r["name"], tags=r["tags"]) for r in (pool or self._pilot_pool)], models

    def _theme_emit(self, kind, **fields):
        ob = self.obs
        if ob is not None:
            ob.emit(kind, self._THEME, **fields)

    def _theme_frame(self, st):
        """Render thread, every frame, before the Full show: the chapter clock. A new chapter is told to the Full show
        (its columns, style and words); the story waits while the Full show is off or paused."""
        desk, sp = self.theme_desk, self.showpilot
        self.flight.orbit_reach = THEME_ORBIT_REACH if desk.run is not None else 1.0     # a chapter's model keeps its face in view
        if desk.run is None:
            self._theme_wait = None
            if sp.theme is not None:
                sp.set_theme(None)
            return
        w = self._theme_wait
        if w is not None:
            w["frames"] += 1
            have = {(int(r[0]), int(r[1])) for r in self._showpilot_state().get("cells") or ()} if w["cells"] else ()
            if w["frames"] < THEME_WAIT_FRAMES and not all(x in have for x in w["cells"]):
                return
            self._theme_wait = None
            sp.set_theme(desk.direction())               # before its first scene: it never plays something else first
            if not sp.on or sp.paused:
                self._cmd_showpilot(0, dict(cmd="showpilot", on=True, resume=True), None)
        bar = int(math.floor((st.beat + 1e-9) / max(float(st.beats_per_bar), 1.0)))
        d = desk.frame(bar, sp.energy.phase == "drop", sp.on and not sp.paused)
        if d is not None:
            sp.set_theme(d)
        elif sp.theme is None and sp.on:
            sp.set_theme(desk.direction())

    # ------------------------------------------------------------------ hands-on flying (stage.humanfly)
    def _cmd_humanfly(self, cid, c, ts):
        """{on?, mode?: camera|model, idle_s?, on_output?, axes?: {x y z lx ly}, fast?, slow?, stop?, reset?}: a human
        flies the playing 3D model's camera, or the model. Never saved; off at every start. It is not the operator
        taking over the Full show (PILOT_NOT_OPERATOR): the scenes go on, only the flight pilot stands by."""
        self.humanfly.configure(c, self._now())
        self._hf_who = self._cur_who                     # whose hand it is (panel, keyboard, an agent), for the session log

    def _humanfly_target(self):
        """The 3D model the hand flies: the playing one on the highest layer of the current deck."""
        comp = self.comp
        if not comp.decks:
            return None
        di = min(max(int(getattr(comp, "deck", 0) or 0), 0), len(comp.decks) - 1)
        best = None
        try:
            playing = self.transport.state()["playing"]
        except Exception:
            return None
        for k, v in playing.items():
            cell = v.get("cell")
            if not cell or cell[0] != di:
                continue
            s = comp.decks[di].slots.get((int(k), cell[1]))
            if s is None or s.gen is None or not s.clip_id.startswith(MODEL_PREFIX):
                continue
            if best is None or int(k) > best[0]:
                best = (int(k), cell[1], s)
        if best is None:
            return None
        li, col, s = best
        return dict(key=s.uid or id(s), path=f"clip/{di}/{li}/{col}/gen", name=s.clip_id, fly=s.gen.base("fly") >= 0.5,
                    values={n: float(s.gen.base(n)) for n in _humanfly.CONTROLS})

    _HUMANFLY_WHO = dict(part="humanfly")

    def _hand_has(self, cmd):
        """Would this command (from an AI) change the camera or pose of the model the hand is flying? Cells are
        compared as numbers (a path may spell 0 as 00), every command inside a batch counts, and so do the commands
        that rewrite a whole cell's controls (a preset, a randomize) and undo / redo, which would take the flight back.
        A NEXT edit counts too: it would land on the flown clip at the next GO."""
        m = _HF_LAYER_CELL.match(self.humanfly.packet(self._now())["path"] or "")
        if m is None or not isinstance(cmd, dict):
            return False
        cell = tuple(int(x) for x in m.groups())

        def flown(path):
            parts = path.split("/") if isinstance(path, str) else []
            if len(parts) != 6 or parts[0] != "clip" or parts[4] != "gen" or parts[5] not in _humanfly.CONTROLS:
                return False
            try:
                return tuple(int(x) for x in parts[1:4]) == cell
            except ValueError:
                return False

        def has(c, depth=0):
            name = c.get("cmd") if isinstance(c, dict) else None
            if name in ("set", "driver_add", "driver_update", "driver_remove"):
                return flown(c.get("path"))
            if name == "batch" and depth < 4:
                return any(has(x, depth + 1) for x in (c.get("cmds") if isinstance(c.get("cmds"), list) else []))
            if name in ("slot_gen_preset", "slot_randomize_gen"):
                return (c.get("deck"), c.get("layer"), c.get("column")) == cell
            if name in ("look_apply", "preset_apply"):         # a saved look holds the cell's camera and pose (it comes back
                try:                                           # from the worker as an internal look_ready, which is nobody's)
                    o = _lk.parse_owner(c.get("to"))
                except _lk.LookError:                          # not a place a look can go: the command fails by itself
                    return False
                return o.get("base") == "clip" and o.get("fx") is None and (o["deck"], o["layer"], o["column"]) == cell
            if isinstance(name, str) and name.startswith("tl_"):   # the timeline: a lane on a flown control writes it every frame
                if name == "tl_stop":
                    return False
                if name in ("tl_undo", "tl_redo") or flown(c.get("path")):
                    return True
                try:
                    if c.get("id") is not None and flown(self.arr._pt_index.get(c.get("id"))):
                        return True
                    return name in _HF_TL_RUN and any(flown(p) for p in self.arr.lane_paths())
                except Exception:
                    return True
            return name in ("undo", "redo")                    # one stack for the whole show: any undo may take the flight back
        return has(cmd)

    def _humanfly_frame(self, st):
        """Render thread, every frame, before the flight pilot: the hand's moves are applied at once (not queued: a
        held key is 60 small steps a second), as `set` commands of the hand's own that neither count as the operator
        taking over nor are written to the session log one by one (the log has when the hand took and let go)."""
        hf = self.humanfly
        now = self._now()
        held = hf.holding(now)
        ob = self.obs
        if not hf.on and not self._hf_held:
            return
        dt = self._hf_dt
        tg = self._humanfly_target() if hf.on else None
        cmds = hf.tick(dt, now, tg) if hf.on else []
        if tg is not None:
            for c in cmds:                               # (the log line at letting go says where the hand left them)
                tg["values"][c["path"].rsplit("/", 1)[1]] = c["value"]
        self._cur_who = self._HUMANFLY_WHO
        try:
            for c in cmds:
                self._dispatch(0, c, now)
        finally:
            self._cur_who = None
        if cmds:
            self._sync_rev(False)
        held = hf.holding(now)
        if held != self._hf_held:
            self._hf_held = held
            if not held:
                self.flight.reset()                      # the pilot starts again from where the hand left the camera
            if ob is not None:
                src, w = self._hf_who if isinstance(self._hf_who, tuple) else (None, None)
                moved = {} if held or tg is None else {n: round(tg["values"][n], 4) for n in hf.moved()}
                ob.emit("humanfly", _obs.actor(src, w), what="took" if held else "released", mode=hf.mode,
                        target=hf.packet(now)["target"], view=hf.packet(now)["view"], **(dict(moved=moved) if moved else {}))

    def _flight_frame(self, st):
        """Render thread, every frame, after the Full show: slow camera moves on a playing 3D model, as the Full show's
        own commands. Active while the Full show runs (not paused) or, with the co-pilot alone, for the models a taken
        idea brought on. Going inactive puts the clips' own values back."""
        fl, sp, cp = self.flight, self.showpilot, self.copilot
        if cp.on and cp.taken != self._flight_taken:             # the human pressed GO on an idea: its models may be flown
            self._flight_taken = cp.taken
            try:
                di = int(getattr(self.comp, "deck", 0) or 0)
                for k, v in self.transport.state()["playing"].items():
                    cell = v.get("cell")
                    if cell and cell[0] == di:
                        self._flight_ok.add((di, int(k), cell[1]))
            except Exception:
                pass
        if not cp.on and self._flight_ok:
            self._flight_ok.clear()
            self._flight_taken = cp.taken
        active = bool(sp.flight and ((sp.on and not sp.paused) or (cp.on and self._flight_ok)))
        if self._hf_held:                                # a hand is flying (stage.humanfly): the pilot writes nothing and
            m = _HF_LAYER.match(self.humanfly.packet(self._now())["path"] or "")     # puts nothing back, until idle_s after the last input
            if sp.on and m and int(m.group(1)) not in sp.keep:
                sp.keep = frozenset(sp.keep | {int(m.group(1))})     # and the Full show leaves that layer's clip on meanwhile
            return
        if not active and not self._flight_was and not fl.landing():
            return
        cmds = []
        if self._flight_was and not active and not (sp.on and sp.paused and sp.flight):
            cmds += fl.restore(self._flight_models(), math.floor(st.beat))      # switched off: the clips' own values come back
            self._flight_was = False
        elif active:
            self._flight_was = True
        e = sp.energy if sp.on else cp.brain.energy
        cmds += fl.tick(st.beat, st.beats_per_bar, self._flight_models, energy=e.energy, phase=e.phase,
                        style=sp.effective_style() if sp.on else "flow", active=active)
        for c in cmds:
            self.submit(c, source="showpilot", who=self._FLIGHT_WHO)
        self._flight_hold_frame(st, active and sp.on)
        ob = self.obs
        while fl.events:
            ev = fl.events.popleft()
            if ob is not None:
                ob.emit("flight", _FLIGHT, **ev)

    def _flight_hold_frame(self, st, on):
        """Once a beat: the layers whose playing 3D model the Full show must not change yet (`ShowPilot.keep`). A model
        is held for HOLD_BARS bars from when it was first seen playing; after that its layer is the Full show's again."""
        sp = self.showpilot
        if not on:
            if self._flight_hold or sp.keep:
                self._flight_hold, sp.keep, self._flight_hold_beat = {}, frozenset(), None
            return
        bi = math.floor(st.beat)
        if bi == self._flight_hold_beat:
            return
        last, self._flight_hold_beat = self._flight_hold_beat, bi
        if last is not None and bi < last:
            self._flight_hold = {}                               # the beat went back: a new time line
        now = {m["key"]: m["layer"] for m in self._flight_models() if m["playing"] and m["values"].get("fly", 0.0) < 0.5}
        self._flight_hold = {k: self._flight_hold.get(k, st.beat) for k in now}
        span = _flight.HOLD_BARS * max(float(st.beats_per_bar), 1.0)
        sp.keep = frozenset(now[k] for k, since in self._flight_hold.items() if st.beat - since < span)
        if self.theme_desk.run is not None:
            sp.keep = frozenset()                # a theme show: a model is held for its chapter, and the next chapter's model
            #                                      re-forms out of it (a hand that flies still keeps its layer: _flight_frame)

    # ---- play to the end (LONG_CLIPS_DESIGN.md)
    def _auto_dispatch(self, auto, pilot, cid, cmd, ts, name):
        """Apply one command; an automatic driver's is applied with the transport's `auto` set, so its launches on a
        protected clip or the stable layer wait for that clip's end (stage.transport)."""
        tp = self.transport
        was = tp.auto
        tp.auto = bool(auto)
        try:
            if pilot:
                self._pilot_dispatch(cid, cmd, ts, name)
            else:
                self._dispatch(cid, cmd, ts)
        finally:
            tp.auto = was

    def _protect_frame(self):
        """Every frame, before the Full show and the co-pilot run: the layers they must compose around (a protected
        clip that has not ended, or a stable layer that plays), as `ShowPilot.protect`."""
        prot = frozenset(self.transport.protected_layers())
        self.showpilot.protect = prot
        self.copilot.brain.protect = prot

    def _held_slot_edit(self, c):
        """(layer uid, play) when an automatic slot_set / slot_clear would remove the slot a protected clip (or the
        stable layer's clip) is playing from, else None."""
        if not isinstance(c, dict) or c.get("cmd") not in ("slot_set", "slot_clear"):
            return None
        try:
            deck, layer, col = int(c.get("deck")), int(c.get("layer")), int(c.get("column"))
            slot = self.comp.decks[deck].slots.get((layer, col))
            uid = self.comp.layers[layer].uid
        except (TypeError, ValueError, IndexError):
            return None
        play = self.transport._hold_for(uid) if slot is not None else None
        if play is None or play.uid != slot.uid:
            return None
        return (uid, play)

    def _release_after_end(self, dt):
        """Every frame: apply the waiting automatic slot edits whose clip has ended (or ends within this frame)."""
        if not self._after_end:
            return
        tp = self.transport
        frame_beats = max(float(dt) if isinstance(dt, (int, float)) else 0.0, 0.0) * tp.bpm / 60.0 + 1e-6
        keep = []
        for uid, play, cid, cmd, ts in self._after_end:
            if tp._hold_for(uid) is play:
                index = tp._index_of().get(uid)
                slot = tp._slot(play, index) if index is not None else None
                if slot is not None and tp._remaining(play, slot) > frame_beats:
                    keep.append((uid, play, cid, cmd, ts))
                    continue
            try:
                self._auto_dispatch(True, False, cid, cmd, ts, cmd.get("cmd"))
            except Exception as ex:
                self._err(cid, cmd.get("cmd", "?"), ex if isinstance(ex, ValueError) else f"{type(ex).__name__}: {ex}")
        self._after_end = keep

    def _pilot_dispatch(self, cid, cmd, ts, name):
        """Apply one of the Full show's own commands. Its small moves are not undo steps and not edits of the show (they
        never make it dirty or start an autosave), and nothing it does is a hand on the timeline (see _tl_after_set)."""
        self._pilot_now = True
        try:
            if name != "set":
                return self._dispatch(cid, cmd, ts)
            self._dispatch(cid, cmd, ts, undo=False, hand=False)
            if self.comp.revision != self._last_comp_rev:        # counted here, without `_edit`, so _sync_rev sees no edit
                self._last_comp_rev, self._vdirty, self._values_stale = self.comp.revision, True, True
        finally:
            self._pilot_now = False

    def _tl_after_set(self, c, *a, **kw):
        if not self._pilot_now:                          # the pilot's breathing takes no lane and is never recorded
            super()._tl_after_set(c, *a, **kw)

    def _tl_hand_go(self, cued, unit):
        if not self._pilot_now:                          # the pilot's launches are not hand launches
            super()._tl_hand_go(cued, unit)

    def _pilot_homes_into(self, data):
        """For what is saved and autosaved (see _show_json): the values the Full show is breathing are written at their
        homes, so its small moves never reach a file (a Save pauses it mid-breath; a quit autosaves)."""
        sp = self.showpilot
        try:                                                  # nor does the flight: a model clip is saved with its own camera
            for path, home in self.flight.held(self._flight_models()) if self.flight._mine else ():
                part = path.split("/")
                node = data["decks"][int(part[1])]["slots"][f"{part[2]}:{part[3]}"]["gen"]
                node = node["params"] if "params" in node else node
                node = node[part[5]]
                if isinstance(node, dict):
                    node["base"] = home
        except Exception as ex:
            self._err(0, "flight", f"save: {type(ex).__name__}: {ex}")
        if sp.on and sp._mine:
            try:
                for path, home in sp.held(self._showpilot_state()):
                    part = path.split("/")
                    node = data["layers"][int(part[1])]
                    node = node["params"]["opacity"] if part[2] == "opacity" else node["effects"][int(part[3])]["params"]["mix"]
                    node["base"] = home
            except Exception as ex:
                self._err(0, "showpilot", f"save: {type(ex).__name__}: {ex}")
        return data

    def _pilot_submit(self, c):
        """Queue one of the pilot's commands as its own (it never counts as the operator). A library clip is resolved from
        the pilot's copy of the library, so the render thread never reads SQLite."""
        if c.get("cmd") == "slot_from_library":
            rec = next((r for r in self._pilot_pool if r.get("id") == c.get("clip_id")), None)
            if rec is None:
                return
            if rec.get("video"):
                with self._paths_lock:
                    self.clip_paths[rec["id"]] = rec["video"]
            c = dict(cmd="slot_set", deck=c["deck"], layer=c["layer"], column=c["column"], clip=dict(rec["clip"]), _as="slot_from_library")
        self.submit(c, source="showpilot")

    def _pilot_refresh_pool(self):
        """Ask the worker for a fresh copy of the library (ids, tags, palette, slot clip, video path), at most every 30 s."""
        t = self._now()
        if self._pilot_pool_busy or t - self._pilot_pool_t < PILOT_POOL_EVERY:
            return
        self._pilot_pool_busy, self._pilot_pool_t = True, t

        def work():
            try:
                pool = self._pilot_pool_read()
            finally:
                self._pilot_pool_busy = False
            if pool is not None:
                self._pilot_pool = pool
        self._post_job(work)

    def _pilot_pool_read(self):
        """File worker: the library as the Full show (and a theme's storyboard) sees it, or None when it cannot be read."""
        pool = []
        try:
            for r in self._get_library().search(limit=PILOT_POOL_MAX):
                if getattr(r, "missing", False):
                    continue
                pool.append(dict(id=r.id, tags=list(r.tags), palette=list(r.palette), name=r.slug, clip=r.slot_clip(),
                                 video=str(r.video)))
        except Exception:
            return None
        return pool

    def _showpilot_state(self):
        """What the pilot reads (built only on the frames it needs it): the current deck's cells, the layers, what plays."""
        comp = self.comp
        di = min(max(int(getattr(comp, "deck", 0) or 0), 0), len(comp.decks) - 1) if comp.decks else 0
        d = comp.decks[di] if comp.decks else None
        layers = []
        any_solo = any(l.solo for l in comp.layers)
        xf = float(comp.bank.base("crossfade")) if not comp.bank.drivers("crossfade") else 0.5    # a driven crossfader: unknown
        side_gain = dict(a=min(1.0, 2.0 * (1.0 - xf)), b=min(1.0, 2.0 * xf), both=1.0)             # as Transport.tick
        for l in comp.layers:
            top, opens = _opacity_reach(l.bank)
            hidden = bool(l.bypass or (any_solo and not l.solo) or side_gain.get(l.side, 1.0) <= _sf.DARK)
            layers.append(dict(uid=l.uid, fx=bool(l.fx_layer), ignore=bool(getattr(l, "ignore_column", False)),
                               stable=bool(getattr(l, "stable", False)), opacity=float(l.bank.base("opacity")),
                               opacity_max=top, opens_with=opens, hidden=hidden,       # uid / key: the pilot's memory follows the control
                               effects=[dict(key=id(e), kind=e.type, enabled=bool(e.enabled), mix=float(e.bank.base("mix"))) for e in l.effects]))
        cells = []
        if d is not None:
            for (li, col), s in sorted(d.slots.items()):
                cells.append([li, col, s.clip_id, s.name])
        playing = {}
        try:
            for k, v in self.transport.state()["playing"].items():
                cell = v.get("cell")
                playing[k] = cell[1] if cell and cell[0] == di else None
        except Exception:
            pass
        return dict(deck=di, columns=d.columns if d is not None else 0, layers=layers, cells=cells, playing=playing,
                    library=self._pilot_pool)

    def attach_senses(self, senses):
        """The app's stage.senses.Senses (or None): switched to match the saved setting."""
        self.senses = senses
        if senses is not None:
            senses.apply(self.senses_config)

    # ---- Live hands (stage.livehands): a person's own hands, seen by a camera, move the drawn ones
    def attach_livehands(self, desk):
        """The app's stage.livehands.desk.LiveHands (or None). The engine closes it."""
        self.livehands = desk
        if desk is not None:
            self.mapping.room.sweeps.hands.live = desk.live
            desk.busy = self._hands_busy

    def _hands_busy(self):
        """Why the hands' camera cannot be had now, or "": the wall scan needs it for itself."""
        am = getattr(self, "automap", None)
        return "the wall scan is using it" if am is not None and am.running else ""

    def _cmd_livehands(self, cid, c, ts):
        """{on?, camera?, mode?: free|follow|mudra, mirror?, follow?: both|left|right, smoothing?, reach?, push_casts?, forecast?, mudra?, trigger?: {gesture, hand?, do, ...}, record?: <name>|false,
        play?: <name>|"", delete?, ask?}: only a person switches the camera on (stage.livehands.desk says who may do what). Off at every start; the rest is remembered."""
        if self.livehands is None:
            raise ValueError(_hands_missing(self.lean_active))
        who = self._cur_who
        src = who[0] if isinstance(who, (tuple, list)) and who else None
        self.livehands.command(c, src if isinstance(src, str) else None)

    def _livehands_frame(self, dt):
        """Render thread, every frame: the drawn hands' goals, and what a gesture was set to do. That counts as the person's own doing."""
        lh = self.livehands
        if lh is None:
            return
        room = self.mapping.room
        for hand, gesture, trigger in lh.frame(dt, room.values.get("room_hand_turn", 0.0), frozen=self.safety_state()["frozen"]):
            figures = getattr(self, "figures", None)      # scenes of figures with rules ("when my hand shows ..."), where the program has them
            if figures is not None:
                self._guard("figures", figures.event, "gesture", gesture, hand)
            if gesture == "push" and lh.c["push_casts"] or trigger is not None and trigger["do"] == "cast":
                room.sweeps.cast()
                for c in room.cells.hands() if room.cells is not None else ():
                    c.sweeps.cast()
            if trigger is not None and trigger["do"] != "cast":
                for c in self._gesture_commands(trigger):
                    self.submit(c, source="hands", who=dict(gesture=gesture, hand=hand))

    def _gesture_commands(self, t):
        """The commands of a trigger: a column is launched as its cells, so nothing that somebody else has cued goes with it."""
        if t["do"] == "look":
            return [dict(cmd="look_apply", id=t["look"], to=t["to"], adjust="live")]
        comp = self.comp
        if not comp.decks:
            return []
        di = min(max(int(getattr(comp, "deck", 0) or 0), 0), len(comp.decks) - 1)
        cells = sorted((c, l) for (l, c) in comp.decks[di].slots if l < len(comp.layers) and not getattr(comp.layers[l], "ignore_column", False))
        columns = sorted({c for c, _ in cells})
        col = t.get("column")
        if col is None:
            if not columns:
                return []
            now = [v["cell"][1] for v in self.transport.state()["playing"].values() if v.get("cell") and v["cell"][0] == di]
            at = max(set(now), key=now.count) if now else -1
            col = next((c for c in columns if c > at), columns[0])
        how = dict(transition=dict(kind=t["transition"])) if t.get("transition") else {}
        return [dict(cmd="launch_cell", deck=di, layer=l, column=c, **how) for c, l in cells if c == col]

    def _senses_packets(self):
        """(room, lyrics, voice status) for the live packet; never raises."""
        sn = self.senses
        if sn is not None:
            try:
                return sn.packet_room(), sn.packet_lyrics(), sn.voice_status()
            except Exception as ex:
                self._err(0, "senses", ex)
        return (dict(_ROOM_OFF, pose=dict(_ROOM_OFF["pose"])), dict(on=False, status="off", detail="", lines=[]),
                dict(state="off", detail="This Stage runs without the senses"))
    # ---- Co-pilot (stage.copilot)
    def _cmd_copilot(self, cid, c, ts):
        """{on, every_bars?, source?, expire_bars?}: proposals in PREVIEW. Off at every start; never saved. Switching it off
        takes back its own cue (only if it is still exactly what it cued)."""
        self._copilot_apply(self.copilot.configure(c, self.transport.state()))   # ValueError: nothing changed
        if self.copilot.on:
            self._pilot_refresh_pool()

    def _cmd_copilot_skip(self, cid, c, ts):
        """Skip the co-pilot's idea: its cue is taken back, if it is still its own."""
        self._copilot_apply(self.copilot.skip(self.transport.state()))

    def _cmd_copilot_next(self, cid, c, ts):
        """Another idea now, in place of the current one."""
        self._copilot_apply(self.copilot.next_idea(self.transport.state(), self._showpilot_state))

    def _copilot_apply(self, cmds):
        """Apply the co-pilot's cue commands at once (they are cues only, never counted as the operator), then let it
        remember the cue it made (or take back a cue that came out with no clip in it)."""
        for c in cmds:
            if not isinstance(c, dict) or c.get("cmd") not in ("cue_column", "cue_cell", "cue_only", "uncue"):
                continue
            failed = None
            try:
                self._dispatch(0, c, None)
            except Exception as ex:
                failed = f"{c.get('cmd')}: {ex}"
                self._err(0, "copilot", failed, logged=self.obs is not None)
            self._guard("changes", self.changes.note, "copilot", None, c, failed is None, self._now())
            if self.obs is not None:
                self._obs_cmd(self.obs, 0, c, ("copilot", None), failed, None, None)
        if self.copilot.proposal is not None:
            for c in self.copilot.placed(self.transport.state()) or ():
                if c.get("cmd") == "uncue":
                    self._cmd_uncue(0, c, None)

    def _copilot_frame(self, st, sig):
        """Render thread, every frame, after the Full show: run the co-pilot, apply its cues, hand it the AI's answers."""
        cp = self.copilot
        while self._copilot_answers:
            cp.set_ai(self._copilot_answers.popleft())
        if not cp.on:
            return
        self._pilot_refresh_pool()
        try:
            cmds = cp.tick(st.beat, st.beats_per_bar, sig, self._showpilot_state, self.transport.state(),
                           full_show=bool(self.showpilot.on and not self.showpilot.paused))
        except Exception as ex:
            self._err(0, "copilot", f"{type(ex).__name__}: {ex}")
            return
        self._copilot_apply(cmds)
        want = cp.wants_ai()
        if want is not None:
            local = want.get("via") == "local"
            hook = self.copilot_local if local else self.copilot_ai
            if hook is None:
                cp.set_ai(None)
            else:
                try:
                    hook(want, self._local_answer if local else self._copilot_answers.append)
                except Exception as ex:
                    cp.set_ai(None)
                    self._err(0, "copilot", f"AI: {type(ex).__name__}: {ex}")

    # ---- Lean Mode (stage.lean)
    @property
    def lean_active(self):
        return bool(self.lean_gate is not None and getattr(self.lean_gate.profile, "active", False))

    def attach_lean(self, selection, gate=None, gl_audit=None, memory_watchdog=None):
        """Attach the active Lean Mode selection, capability gate, GL audit, and memory watchdog."""
        from .lean.gate import CapabilityGate
        self.lean_selection = selection
        self.lean_gate = gate if gate is not None else CapabilityGate(selection.profile, probe=selection.probe)
        self.lean_gl_audit = gl_audit
        self.lean_memory = memory_watchdog
        if self.lean_active:                                   # a camera only behind the person's own switch, and a scan a tablet can afford
            from .lean.cammap import LeanAutoMap
            self.automap = LeanAutoMap(self.mapping, _scan_home(self.state_dir), busy=self._performing, log=lambda m: self._err(0, "automap", m))
        self._publish_live()

    def lean_packet(self):
        """Compact Lean Mode summary for the live packet and /api/meta."""
        if self.lean_gate is None:
            return dict(active=False, preset="off", mode="auto", tier="standard", auto_triggered=False,
                        reason="Lean Mode off", features={}, degraded_transitions={}, blocked_effects=[],
                        blocked_generators=[], memory=None)
        mem = None
        if self.lean_memory is not None:
            try:
                mem = self.lean_memory.sample()
            except Exception:
                mem = None
        p = self.lean_gate.packet(selection=self.lean_selection, memory=mem)
        if self.lean_map is not None:
            p["mapping"] = self.lean_map.packet()
        return p

    def lean_catalog(self):
        """Full Lean capability gate catalog for GET /api/lean (any thread)."""
        from .lean.gate import CapabilityGate
        from .lean.profile import get_preset
        gate = self.lean_gate if self.lean_gate is not None else CapabilityGate(get_preset("off"))
        clips = []
        try:
            lib = self._get_library()
            clips = [r.as_dict() for r in lib.search(limit=500)]
        except Exception:
            clips = []
        models = self.list_models()
        sources = self.list_sources(cameras=False)
        mem = None
        if self.lean_memory is not None:
            try:
                mem = self.lean_memory.sample()
            except Exception:
                mem = None
        cat = gate.catalog(clips=clips, models=models, sources=sources, selection=self.lean_selection, memory=mem)
        if self.lean_gl_audit is not None:
            cat["gl_audit"] = self.lean_gl_audit
        return cat

    # ---- the co-pilot's local model (stage.localmodel): off the render thread, never more than a pick among cues
    _LOCAL = dict(kind="copilot", part="local")

    def attach_local_model(self, picker):
        """Give the co-pilot a local model to ask (source "local"). It is asked only while that source is chosen; the
        show's health is told to its governor all the time, for anything else that uses the model (the Assistant)."""
        self.local_model = picker
        picker.log = self._local_log
        if picker.still is None:
            picker.still = self._local_still
        if getattr(picker, "clip_folder", "") is None:
            picker.clip_folder = self._local_clip_folder
        self.copilot_local = picker.ask
        if hasattr(picker, "pick_one"):
            self.theme_desk.chooser = picker.pick_one    # a theme's storyboard may ask it too: one pick from a short list at a time

    def _local_log(self, ev):
        """Any thread: one line in the session log for what the local model did (pick, look, standing aside)."""
        ob = self.obs
        if ob is not None:
            ob.emit("local", self._LOCAL, **ev)

    def _local_answer(self, d):
        """Any thread: the local model's answer for the co-pilot. No pick: say why, so the bar can show it."""
        if d is None:
            p = self.local_model
            st = p.status() if p is not None else {}
            note = {"missing": "the local model is not installed (" + _lm.SETUP_HINT + ")",
                    "no_ollama": "Ollama is not running (" + _lm.SETUP_HINT + ")",
                    "aside": "the local model is standing aside (" + str(st.get("reason", "")).split(": ", 1)[-1] + ")",
                    "memory": "not enough free memory for the local model",
                    "thinking": "the local model is still busy"}.get(st.get("state"), "the local model gave no answer")
            if "battery" in str(st.get("reason", "")):
                note = "on battery the local model is asked every other time"
            d = dict(note=note)
        self._copilot_answers.append(d)

    def _local_still(self):
        """The JPEG of the OUTPUT for the local model to look at, or None (it is decoded on the model's thread). Never
        while a camera is open, never a picture older than two seconds, and never one made less than two seconds after a
        camera was last open (a camera may be in it)."""
        if self._obs_camera_open():
            return None
        fn = getattr(self, "monitor_jpeg_at", None)
        got = fn("output") if callable(fn) else None
        if not got or not got[0] or got[1] is None or got[1] > 2.0 or len(got[0]) > _lm.STILL_MAX:
            return None
        if self._local_cam_at is not None and self._now() - self._local_cam_at < 2.0 + got[1]:
            return None
        return got[0]

    def _local_clip_folder(self, clip_id):
        """The folder of a library clip (where its thumbnail and description live), or None. On the model's thread."""
        try:
            rec = self._get_library().get(clip_id)
            thumb = getattr(rec, "thumbnail", None) if rec is not None else None
            return Path(thumb).parent if thumb else None
        except Exception:
            return None

    def _local_status(self):
        cp, p = self.copilot, self.local_model
        if p is None or not cp.on or cp.source != "local":
            return dict(state="off", reason="", model=p.model if p is not None else _lm.DEFAULT_MODEL, hint="", latency_s=None, wait_s=0, picks=0)
        return p.status()

    def _local_frame(self, t):
        """Render thread. Every frame: note an open camera. About once a second: tell the local model's governor how the
        show is doing (whoever is using the model), and, while the co-pilot's model may look, keep the monitor making
        pictures of the output so that one is there when it is asked."""
        p, cp = self.local_model, self.copilot
        if p is None:
            return
        cam = self._obs_camera_open()
        if cam:
            self._local_cam_at = t
        first = self._local_at is None
        if not first and t - self._local_at < 1.0:
            return
        self._local_at = t
        on = bool(cp.on and cp.source == "local")
        p.look = bool(on and cp.look)
        p.describe = bool(on and getattr(cp, "describe", False))
        if on and not self._local_probed:
            p.probe()                                            # so the panel says at once when the model is missing
        self._local_probed = on
        if p.look and not cam:
            fn = getattr(self, "monitor_jpeg_at", None)
            if callable(fn):
                fn("output")                                     # asking is what keeps the pictures coming
        if self._fps > 0:
            self._local_fps.append(self._fps)
        # "dropped" is measured against the target, or against what this run usually holds: the median of the last
        # minute, which one fast moment cannot raise and which follows a show that settles at another rate
        target = float(self.target_fps) if self.target_fps else (sorted(self._local_fps)[len(self._local_fps) // 2] if self._local_fps else 0.0)
        if target > 0:
            p.gov.target_fps = target
        n = None
        try:
            n = (self.audio_glitches_fn() if self.audio_glitches_fn is not None else 0) + int(getattr(self.analyzer, "dropped", 0) or 0)
        except Exception:
            pass
        behind = 1.0 if (n is not None and self._local_glitches is not None and n > self._local_glitches) else 0.0
        self._local_glitches = n
        if first:
            return
        p.sample(self._fps if target > 0 and self._fps > 0 else None, behind)

    def _cmd_settings(self, cid, c, ts):
        """{fallback_clip?: <library clip id> | null, launch_unit?: now | beat | bar | 4bars | phrase, flash_limit?: bool,
        flash_limit_auto?: bool, lean?: ...}: remembered. Every key is checked before any is applied."""
        keys = [k for k in c if k not in ("cmd", "g", "target", "adjust")]
        if not keys:
            raise ValueError("settings: nothing to set")
        bad = [k for k in keys if k not in ("fallback_clip", "launch_unit", "flash_limit", "flash_limit_auto", "senses", "lean", "lean_map", "tempo_match", "reactivity")]
        if bad:
            raise ValueError(f"settings: unknown field {str(bad[0])[:32]!r}")
        clean = {}
        if "senses" in c:                                          # {voice?, lyrics?, room?, pose?}: the ones named change
            if not isinstance(c["senses"], dict) or not c["senses"]:
                raise ValueError("senses must name at least one of voice, lyrics, room, pose")
            clean["senses"] = _senses.clean(c["senses"], self.senses_config)
        if "fallback_clip" in c:
            clean["fallback_clip"] = c["fallback_clip"]
        if "launch_unit" in c:
            if c["launch_unit"] is None:
                raise ValueError("launch_unit must be one of " + ", ".join(_UNITS))
            clean["launch_unit"] = c["launch_unit"]
        if "flash_limit" in c:
            if not isinstance(c["flash_limit"], bool):
                raise ValueError("flash_limit must be true or false")
            clean["flash_limit"] = c["flash_limit"]
        if "flash_limit_auto" in c:
            if not isinstance(c["flash_limit_auto"], bool):
                raise ValueError("flash_limit_auto must be true or false")
            clean["flash_limit_auto"] = c["flash_limit_auto"]
        if "lean" in c:
            clean["lean"] = c["lean"]
        if "lean_map" in c:                                        # {size?, ladder?}: the ones named change
            if not isinstance(c["lean_map"], dict) or not c["lean_map"]:
                raise ValueError("lean_map must name size or ladder")
            clean["lean_map"] = {**(self.settings.get("lean_map") or {}), **c["lean_map"]}
        if "tempo_match" in c:
            clean["tempo_match"] = _tmatch.parse_mode(c["tempo_match"])
        if "reactivity" in c:
            clean["reactivity"] = _rx.parse_level(c["reactivity"])
        self.settings.update(**clean)                              # ValueError for a bad value, and then nothing changed
        if "flash_limit" in clean:
            self.flash_limit = clean["flash_limit"]
        if "lean_map" in clean and self.lean_map is not None:
            self.lean_map.configure(clean["lean_map"])
        if "tempo_match" in clean:
            self.tempo_match = clean["tempo_match"]
            self._audio_tempo = None
        if "reactivity" in clean:
            self.reactivity = clean["reactivity"]
            self.reactor.set_level(self.reactivity)
        if "flash_limit_auto" in clean:
            self.flash_limit_auto = clean["flash_limit_auto"]
        if "senses" in clean:
            self.senses_config = clean["senses"]
            if self.senses is not None:
                self.senses.apply(self.senses_config)
        if "fallback_clip" in clean:
            self.fallback_clip = clean["fallback_clip"]
            if self.fallback_clip:
                self._queue_paths([self.fallback_clip])
        if "launch_unit" in clean:
            self.launch_unit = clean["launch_unit"]

    def _tl_skip_paths(self):
        """While blacked out no timeline lane writes master: dark stays dark until the operator restores it."""
        return ("comp/master",) if self.safety_state()["blackout"] else ()

    def _show_json(self):
        """What a show file and the autosave keep. A blackout is never saved: master is written as the level Restore
        would bring back, so a show saved (or a crash) while dark comes back lit."""
        d = self._pilot_homes_into(super()._show_json())      # nor are the Full show's small moves
        st = self.safety_state()
        if st["blackout"]:
            d["params"]["master"]["base"] = st["blackout_restore"]
        return d

    def _settle_blackout(self, cmd=None):
        """Only the blackout command ends a blackout. Whatever moves the master meanwhile (a fader, a MIDI knob, a script's fade, an undo)
        sets the level that comes back afterwards, and the wall stays dark. Runs after every command and at the end of the frame."""
        if self._black is None:
            return
        level = float(self.comp.bank.base("master"))
        if level > _sf.DARK:
            self._black = level
            self.comp.apply(dict(cmd="set", path="comp/master", value=0.0, adjust="live"))
        elif isinstance(cmd, dict) and cmd.get("cmd") == "set" and cmd.get("path") == "comp/master":
            self._black = 0.0                            # pulled down by hand: it comes back down

    def _rec_live(self):
        fn = self.recorder_state
        if fn is not None:
            try:
                return fn()
            except Exception as ex:
                if not self._rec_failed:
                    self._rec_failed = True
                    self._err(0, "rec", f"{type(ex).__name__}: {ex}")
        return dict(active=False, starting=False, saving=False, elapsed=0.0, mb=0.0, file=None, dropped=0,
                    encoder=None, settings=None, notice=None)

    def _bake_live(self):
        fn = self.bake_state
        if fn is not None:
            try:
                return fn()
            except Exception as ex:
                if not self._bake_failed:
                    self._bake_failed = True
                    self._err(0, "bake", f"{type(ex).__name__}: {ex}")
        return dict(active=False, total=0, pending=0, done=0, skipped=0, failed=0, refused_budget=0)

    def _get_library(self):
        with self._lib_lock:
            if self.library is None:
                from .library import Library
                try:
                    self.library = Library(self.library_root)
                    self._own_library = True
                except Exception as ex:
                    raise ValueError(f"library unavailable: {ex}") from None
            return self.library

    def _cmd_slot_from_library(self, cid, c, ts):
        """Only reached when the lookup on the submitting thread found nothing (a found clip arrives as slot_set)."""
        clip_id = c.get("clip_id")
        if not isinstance(clip_id, str):
            raise ValueError("clip_id must be text")
        raise ValueError(f"no such clip {clip_id[:40]!r}")

    def _comp_clip_ids(self, comp):
        return ({s.clip_id for d in comp.decks for s in d.slots.values()}
                | {s.skin["id"] for d in comp.decks for s in d.slots.values() if getattr(s, "skin", None)})

    def _queue_paths(self, ids):
        """Have the worker look these clip ids up in the library and fill `clip_paths` (never a live source id)."""
        with self._paths_lock:
            ids = [i for i in ids if isinstance(i, str) and not i.startswith((LIVE_PREFIX, GEN_PREFIX, MODEL_PREFIX)) and i not in self.clip_paths
                   and i not in self._paths_pending]
            self._paths_pending.update(ids)
        if ids:
            self._post_job(lambda: self._lookup_paths(ids, notify=True))

    def _lookup_paths(self, ids, notify=False):
        ids = [i for i in ids if isinstance(i, str) and not i.startswith((LIVE_PREFIX, GEN_PREFIX, MODEL_PREFIX))]
        found = False
        try:
            lib = self._get_library()
            for i in ids:
                try:
                    rec = lib.get(i)
                    if rec is not None and not rec.missing:
                        with self._paths_lock:
                            if self.clip_paths.get(i) != str(rec.video):
                                self.clip_paths[i] = str(rec.video)
                                found = True
                except Exception:
                    pass
        except Exception:
            pass
        finally:
            with self._paths_lock:
                self._paths_pending.difference_update(ids)
        cb = self.on_paths_changed
        if found and notify and cb is not None:
            try:
                cb()
            except Exception:
                pass
        return found

    def _cmd_select(self, cid, c, ts):
        layer_uid, ref = self._sel_layer_uid, self._sel_cell_ref
        if "layer" in c:
            v = c["layer"]
            if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < len(self.comp.layers):
                raise ValueError("no such layer")
            layer_uid = self.comp.layers[v].uid
        if "cell" in c:
            v = c["cell"]
            if v is None:
                ref = None
            else:
                if (not isinstance(v, (list, tuple)) or len(v) != 3
                        or any(isinstance(x, bool) or not isinstance(x, int) for x in v)):
                    raise ValueError("cell must be [deck, layer, column] or null")
                d, l, col = v
                if not (0 <= d < len(self.comp.decks) and 0 <= l < len(self.comp.layers)
                        and 0 <= col < self.comp.decks[d].columns):
                    raise ValueError("no such cell")
                slot = self.comp.decks[d].slots.get((l, col))
                ref = dict(slot=slot.uid) if slot is not None else dict(deck=d, layer_uid=self.comp.layers[l].uid, col=col)
        self._sel_layer_uid, self._sel_cell_ref = layer_uid, ref
        self._vdirty = True

    def _selection(self):
        """(layer index or None, [deck, layer, column] or None) of the selection now. The selection is kept by layer uid
        and slot uid, so it follows its layer and clip through moves and removals; a target that is gone gives None."""
        layer = next((i for i, l in enumerate(self.comp.layers) if l.uid == self._sel_layer_uid), None)
        ref, cell = self._sel_cell_ref, None
        if ref is not None:
            if "slot" in ref:
                f = self.comp.find_slot(ref["slot"])
                cell = [f[0], f[1], f[2]] if f is not None else None
            else:
                li = next((i for i, l in enumerate(self.comp.layers) if l.uid == ref["layer_uid"]), None)
                if li is not None and ref["deck"] < len(self.comp.decks) and ref["col"] < self.comp.decks[ref["deck"]].columns:
                    cell = [ref["deck"], li, ref["col"]]
        return layer, cell

    # ---- MIDI (stage.midi): the controller object does the work, these are the engine's three doors into it
    def attach_midi(self, ctl):
        """Give the engine a stage.midi.MidiControl (or None). Render thread, before or between frames."""
        from .midi import EngineHost
        old, self.midi = self.midi, ctl
        if old is not None and old is not ctl:
            old.close()
        if ctl is not None:
            ctl.host = EngineHost(self)

    def _midi_frame(self, t):
        """Drain the MIDI queue and run what the controllers did, as the same commands the panel sends."""
        try:
            self.midi.frame(self._midi_emit, t)
        except Exception as ex:
            self._err(0, "midi", f"{type(ex).__name__}: {ex}")

    def _midi_emit(self, cmd):
        name = cmd.get("cmd")
        self._operator_cmds += 1                         # a hand on a controller is the operator, not the assistant
        if name not in PILOT_NOT_OPERATOR:               # as in frame(): a co-pilot or REC button is not taking over
            self._pilot_ops += 1
        failed = None
        self._cur_who = _MIDI
        try:
            self._dispatch(0, cmd, self._now())
        except Exception as ex:
            failed = ex if isinstance(ex, ValueError) else f"{type(ex).__name__}: {ex}"
            self._err(0, name if isinstance(name, str) else "?", failed, logged=self.obs is not None)
        self._cur_who = None
        self._guard("changes", self.changes.note, "midi", None, cmd, failed is None, self._now())
        ob = self.obs
        if ob is not None:
            self._obs_cmd(ob, 0, cmd, _MIDI, failed, None, None)
            if self.copilot.on or self._obs_cp is not None:
                self._guard("obs", self._obs_copilot, ob, _MIDI)
        self._sync_rev(name != "set")

    def _midi_command(self, c):
        if self.midi is None:
            raise ValueError("MIDI is not available (install mido and python-rtmidi, or start without --no-midi)")
        self.midi.command(c)

    def midi_api(self):
        """Any thread: bindings, profiles and targets for the panel's mapping view (`GET /api/midi`)."""
        if self.midi is None:
            return dict(available=False, error="MIDI is not available", install_hint="pip install mido python-rtmidi",
                        settings={}, profiles=[], ports=[], global_bindings=[], targets={}, modes={}, generic_plan={})
        return self.midi.api()

    def _midi_packet(self):
        if self.midi is None:
            return dict(available=False, error="", ports=[], learning=None, setup=None, last=None, clock=False,
                        adjust="live", blackout=False, follow_clock="auto", launch_unit="bar", notice=None)
        return self.midi.packet()

    # ---- show files
    def _shows_dir(self):
        return self.state_dir / "shows"

    def _scan_shows(self):
        try:
            names = set()
            for p in self._shows_dir().glob("*.json"):
                try:
                    if slugify(p.stem) == p.stem:                  # a name `show_load` can open again
                        names.add(p.stem)
                except ValueError:
                    pass
            self._shows = names
        except OSError:
            self._shows = set()

    def _cmd_show_save(self, cid, c, ts):
        slug = slugify(c.get("name"))
        self._write_failed = False                       # before the write is queued: the worker may fail at once
        self._write(self._shows_dir() / f"{slug}.json", self._show_json(), "show_save", cid, on_ok=lambda: self._listed(slug))
        self._show = slug
        self._sync_rev()
        self._tl_count_edit()                            # a timeline edit of this same frame is in the file too
        self._rev += 1                                   # the structure's meta (name, list) changed
        self._clean_edit = self._edit

    def _listed(self, slug):
        """Worker thread: the show file is on disk, so it may appear in the list of shows."""
        self._shows = self._shows | {slug}                         # a new set: the render thread may be iterating the old
        self._shows_changed = True

    def _sync_rev(self, structural=True):
        """Count composition changes made so far into the edit counter and the values flag. A structural change also
        moves the structure revision; a plain `set` does not (the panel gets values from the live packet)."""
        self.comp.pending_count()                                   # forget pending copies whose layer or slot is gone
        if self.comp.revision != self._last_comp_rev:
            self._last_comp_rev = self.comp.revision
            self._edit += 1
            self._vdirty = True
            if structural:
                self._rev += 1
            else:
                self._values_stale = True
        if self.comp.adjust_rev != self._last_adj:                  # pending (NEXT) copies changed: not an edit of the show
            self._last_adj = self.comp.adjust_rev
            self._vdirty = True
            shape, self._last_shape = self.comp.adjust_shape != self._last_shape, self.comp.adjust_shape
            if structural or shape:
                self._rev += 1
            else:
                self._values_stale = True

    def _read_comp(self, path):
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            raise ValueError("no such show") from None
        except OSError as ex:
            raise ValueError(f"corrupt or unreadable show file ({type(ex).__name__})") from None
        if size > MAX_FILE_BYTES:
            raise ValueError(f"show file is too large (the limit is {MAX_FILE_BYTES // (1024 * 1024)} MB)")
        try:
            data = json.loads(path.read_bytes().decode("utf-8"))
        except FileNotFoundError:
            raise ValueError("no such show") from None
        except (ValueError, OSError) as ex:
            raise ValueError(f"corrupt or unreadable show file ({type(ex).__name__})") from None
        if not isinstance(data, dict) or data.get("format") != _md.FORMAT:
            raise ValueError("not a Stage show file")
        return _md.Composition.from_json(data), data      # a newer version raises ValueError

    def _prev_sel_index(self):
        i = self._selection()[0]
        return 0 if i is None else i

    def _swap(self, comp, show, dirty, arr=None):
        self._sync_rev()
        prev_index = self._prev_sel_index()
        dark = self.safety_state()["blackout"]
        self.comp = comp
        self.transport = Transport(comp)
        self._tl_reset(arr if arr is not None else _tl.Arrangement())
        self._last_comp_rev, self._last_adj, self._last_shape = comp.revision, comp.adjust_rev, comp.adjust_shape
        self._rev += 1
        self._edit += 1
        self._vdirty = True
        self._show = show
        self._clean_edit = self._edit if not dirty else -1
        self._autosaved_edit = -1                        # the autosave must now describe this composition
        self._last_autosave = -math.inf
        self._load_gen += 1                                # loads still in flight are now obsolete
        idx = min(prev_index, len(comp.layers) - 1)
        self._sel_layer_uid = comp.layers[idx].uid
        self._sel_cell_ref = None
        self._known_ids = self._comp_clip_ids(comp)
        self._black = None                               # a stored blackout level belongs to the old show
        if dark:                                         # ... but dark stays dark: the new show arrives blacked out, and
            self._black = float(comp.bank.base("master"))   # its own master level is what Restore brings back
            comp.bank.set_base("master", 0.0)
        with self._lock:                                 # what the Full show queued for the old show is not for this one
            self._stale_pilot = set(self._pilot_ids)
        if self.showpilot.on:                            # the Full show does not carry over into another show
            self.showpilot.off("off: a show was loaded")
        self.flight.reset()                              # nor does a flight: the old show's clips, values and holds are gone
        self._flight_ok.clear()
        self._flight_hold, self._flight_hold_beat, self._flight_was = {}, None, False
        self._flight_taken = self.copilot.taken
        self.showpilot.keep = frozenset()
        self.theme_desk.reset_run()                      # a theme's run was built into the old show's grid (the plan stays)
        self.showpilot.set_theme(None)
        self.copilot.drop("a show was loaded: the idea went with the old cue")

    def _cmd_show_load(self, cid, c, ts):
        slug = slugify(c.get("name"))
        path = self._shows_dir() / f"{slug}.json"
        self._load_gen += 1
        gen = self._load_gen
        self._post_job(lambda: self._load_job(path, slug, cid, gen))

    def _load_job(self, path, slug, cid, gen):
        """Worker thread: read, parse and validate a show, then hand it to the render thread to swap in."""
        try:
            comp, data = self._read_comp(path)
            arr = self._read_arr(data)
            self._lookup_paths([i for i in self._comp_clip_ids(comp) if i not in self.clip_paths], notify=True)
        except Exception as ex:
            self._err(cid, "show_load", ex)
            return
        with self._lock:
            self._q.append((cid, _Loaded(comp, slug, gen, arr), None))

    def _cmd_show_new(self, cid, c, ts):
        self._swap(_md.Composition.new(4, 8), None, False)

    # ---- files: worker thread
    def _post_job(self, fn):
        with self._wlock:
            if self._closed:
                return
            if self._worker is None:
                self._worker = threading.Thread(target=self._work, name="stage-engine-files", daemon=True)
                self._worker.start()
        self._wq.put(fn)

    def _write(self, path, data, label, cid, on_ok=None):
        """Queue an atomic file write. `data` is text, or a dict that the worker serialises."""
        self._post_job(lambda: self._write_now(path, data, label, cid, on_ok))

    def _write_now(self, path, data, label, cid, on_ok=None):
        try:
            text = data if isinstance(data, str) else json.dumps(data)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
            with open(tmp, "wb") as f:
                f.write(text.encode("utf-8"))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except Exception as ex:
            self._write_failed = True
            self._err(cid, label, f"could not write {path.name}: {ex}")
            return False
        if on_ok is not None:
            on_ok()
        return True

    def _work(self):
        while True:
            job = self._wq.get()
            try:
                if job is None:
                    return
                try:
                    job()
                except Exception:
                    pass
            finally:
                self._wq.task_done()

    def _autosave(self, t=None):
        """Queue an autosave of the composition as it is now. Jobs coalesce: while one waits for the disk only the
        newest state is kept. `_autosaved_edit` moves only when the file was really written, so a failed write is
        tried again at the next interval and on close."""
        self._last_autosave = self._now() if t is None else t
        if self._no_autosave:
            return
        payload = (self._edit, dict(self._show_json(), show=self._show))
        with self._as_lock:
            self._as_payload = payload
            queue_job = not self._as_queued
            self._as_queued = True
        if queue_job:
            self._post_job(self._autosave_job)

    def _autosave_job(self):
        with self._as_lock:
            payload, self._as_payload, self._as_queued = self._as_payload, None, False
        if payload is None:
            return
        edit, data = payload
        self._write_now(self.state_dir / "autosave.json", data, "autosave", 0, on_ok=lambda: self._autosaved(edit))

    def _autosaved(self, edit):
        if edit > self._autosaved_edit or self._autosaved_edit == -1:
            self._autosaved_edit = edit

    def _move_aside(self, path):
        """Rename an autosave that could not be read so the first new autosave does not destroy it."""
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for n in range(100):
            dest = path.with_name(f"{path.name}.bak-{stamp}" + (f"-{n}" if n else ""))
            if not dest.exists():
                try:
                    os.replace(path, dest)
                    return f"the old file was moved aside as {dest.name}"
                except OSError as ex:
                    self._no_autosave = True
                    return f"it could not be moved aside ({type(ex).__name__}), autosave is off"
        self._no_autosave = True
        return "it could not be moved aside, autosave is off"

    def _restore(self):
        path = self.state_dir / "autosave.json"
        if not path.exists():
            return
        try:
            comp, data = self._read_comp(path)
            arr = self._read_arr(data)
        except Exception as ex:
            self._err(0, "restore", f"{ex}; {self._move_aside(path)}")
            return
        self.comp, self.transport = comp, Transport(comp)
        self._sel_layer_uid, self._sel_cell_ref = comp.layers[0].uid if comp.layers else None, None
        self._tl_reset(arr)
        self._last_comp_rev, self._last_adj, self._last_shape = comp.revision, comp.adjust_rev, comp.adjust_shape
        show = data.get("show")
        self._show = show if isinstance(show, str) and re.fullmatch(r"[a-z0-9_-]{1,60}", show) else None
        self._clean_edit = -1                             # restored work counts as unsaved
        self._autosaved_edit = self._edit

    # ------------------------------------------------------------------ publishing
    def _publish_structure(self):
        d = self.comp.to_json()
        self._values_stale = False
        self._known_ids = self._comp_clip_ids(self.comp)
        meta = dict(show=self._show, shows=sorted(self._shows))
        text = json.dumps(dict(revision=self._rev, comp=dict(d, revision=self._rev), meta=meta, next=self.comp.adjust_json()))
        self._structure = (self._rev, text)

    def _banks(self, nxt=False):
        """(path prefix, bank) for the comp, every layer's opacity bank is separate; this yields the banks of the
        selected layer and the selected clip, including their effects and selections. With `nxt`, a layer or slot
        that has a pending (NEXT) copy is read from the copy."""
        out = [("comp", self.comp.bank)]
        pl = self.comp.pending_layer if nxt else (lambda uid: None)
        ps = self.comp.pending_slot if nxt else (lambda uid: None)

        def owner(prefix, o):
            out.append((prefix, o.bank))
            if hasattr(o, "selection"):
                out.append((prefix + "/sel", o.selection.bank))
            if hasattr(o, "motion"):
                out.append((prefix + "/motion", o.motion.bank))
            if getattr(o, "gen", None) is not None:                 # a generator slot's own controls
                out.append((prefix + "/gen", o.gen))
            for j, e in enumerate(o.effects):
                out.append((f"{prefix}/fx/{j}", e.bank))
                out.append((f"{prefix}/fx/{j}/sel", e.selection.bank))

        for j, e in enumerate(getattr(self.comp, "effects", [])):  # the composition's effect chain: always in values
            out.append((f"comp/fx/{j}", e.bank))
            out.append((f"comp/fx/{j}/sel", e.selection.bank))
        try:
            layer, cell = self._selection()
            if layer is not None:
                lyr = self.comp.layers[layer]
                owner(f"layer/{layer}", pl(lyr.uid) or lyr)
            if cell is not None:
                d, l, col = cell
                slot = self.comp.decks[d].slots.get((l, col))
                if slot is not None:
                    owner(f"clip/{d}/{l}/{col}", ps(slot.uid) or slot)
        except (IndexError, KeyError):
            pass
        return out

    def _meters(self):
        out = {}
        for prefix, b in self._banks():
            for name, vals in b.meters().items():
                out[f"{prefix}/{name}"] = [_r(v, 3) for v in vals]
        return out

    def _build_values(self, nxt=False):
        """{path: base value} for the comp controls, every layer's opacity, and every control of the selection. With
        `nxt` (the values_next of the live packet) pending copies are read where they exist."""
        out = {}
        for i, l in enumerate(self.comp.layers):
            p = self.comp.pending_layer(l.uid) if nxt else None
            out[f"layer/{i}/opacity"] = round((p or l).bank.base("opacity"), 6)
        for prefix, b in self._banks(nxt):
            for n in b.params:
                out[f"{prefix}/{n}"] = round(b.base(n), 6)
        return out

    def _publish_live(self):
        st = getattr(self, "_clock_state", None) or self.clock.state()
        sig = self._last_signals
        try:
            transport = self.transport.state()
        except Exception as ex:
            self._err(0, "transport", ex)
            transport = dict(playing={}, pending=None, cued={}, live_column=None)
        rec = self._rec_live()
        with self._lock:
            errors = list(self._errors)
        sel = self._selection()
        if self._vdirty:
            self._vdirty = False
            try:
                self._values = self._build_values()
                self._values_next = self._build_values(True) if self.comp.pending_count() else self._values
            except Exception as ex:
                self._err(0, "values", ex)
        audio = {k: _r(sig.get(k, 0.0)) for k in ("level", "low", "mid", "high", "kick", "snare", "hat", "stale", "silence")}
        audio["bands"] = [_r(sig.get(f"band{i}", 0.0)) for i in range(8)]
        eq_sp = sig.get("eq_spectrum")
        audio["spectrum"] = [_r(x, 3) for x in eq_sp] if isinstance(eq_sp, (list, tuple)) else [0.0] * 64
        audio["input"] = self.audio_input()
        audio["sidechain"] = dict(input=self.sidechain_input(), level=_r(sig.get("sidechain.level", 0.0)))
        room, lyrics, vstat = self._senses_packets()
        audio["voice"], audio["voice_on"] = _r(sig.get("voice", 0.0)), bool(sig.get("voice_on", 0.0))
        audio["voice_status"] = vstat
        self._live = dict(
            revision=self._structure[0],
            clock=dict(bpm=_r(st.bpm, 3), beat=_r(st.beat, 3), beat_phase=_r(st.beat_phase), bar_phase=_r(st.bar_phase),
                       phrase_phase=_r(st.phrase_phase), source=st.source, paused=bool(getattr(st, "paused", False))),
            audio=audio, transport=transport, meters=self._meters(), values=self._values,
            adjust=dict(pending=self.comp.pending_count()), values_next=self._values_next,
            selected=dict(layer=sel[0], cell=sel[1]),
            midi=self._midi_packet(),
            timeline=self._tl_live(),
            looks=self._looks_live(),
            operator_commands=self._operator_cmds, rec=rec, bake=self._bake_live(),
            safety=self.safety_state(), clip_issues=list(self.clip_issues)[:_sf.MAX_ISSUES], health=self.health,
            settings=dict(fallback_clip=self.fallback_clip, launch_unit=self.launch_unit, flash_limit=self.flash_limit,
                          flash_limit_auto=self.flash_limit_auto, senses=dict(self.senses_config)),
            flash_limit=self.flash_limit_state(),
            tempo_match=self.tempo_state(),
            vision=self.vision_state(),
            reactivity=dict(level=self.reactivity, section=self.reactor.section),
            room=room, lyrics=lyrics,
            picture=self.picture.packet(), checks=self.checks.packet(),
            livehands=self.livehands.packet() if self.livehands is not None else _hands_without(self.lean_active),
            autopilot=dict(on=bool(getattr(self.transport, "autopilot_on", False))), changes=self.changes.packet(self._now()),
            obs=self.obs.brief() if self.obs is not None else None,
            output_check=self._output_check(),
            showpilot=self.showpilot.packet(),
            humanfly=self.humanfly.packet(self._now()),
            anchors=self.anchor_desk.status(),
            theme=self.theme_desk.status(),
            flight=dict(self.flight.packet(), on=bool(self.showpilot.flight and self._flight_was), holding=sorted(self.showpilot.keep)),
            copilot=dict(self.copilot.packet(), local=self._local_status()),
            mapping=dict(self.mapping.packet(), auto=self.automap.packet()), figures=self.figures.packet(), scenes=self.scenes.packet(),
            outputs=self.outputs.packet(), osc=self._osc_packet(), focus_chart=self.focus.packet(),
            lights=self.lights.packet() if self.lights is not None else None, spout_out=self.spout_out.packet(), link=self.link.packet(),
            lean=self.lean_packet(), play=self.play.packet(),
            errors=errors, show=dict(name=self._show, dirty=self._edit != self._clean_edit or self._write_failed),
            fps=_r(self._fps, 1))


_SYSTEM, _SHOWPILOT, _COPILOT, _AUTOPILOT = (dict(kind=k) for k in ("system", "showpilot", "copilot", "autopilot"))
_FLIGHT = dict(kind="showpilot", part="flight")
_MIDI = ("midi", None)
_ENGINE_CMDS = frozenset(["undo", "redo", "cue_column", "cue_cell", "cue_only", "uncue", "go", "cancel", "launch_cell", "stop_layer", "tap",
                          "resync", "nudge", "bpm", "half", "double", "slot_from_library", "select", "show_save", "adjust_discard", "adjust_commit",
                          "show_load", "show_new", "rec", "blackout", "freeze", "audio_input", "settings", "slot_from_source"]) | TL_CMDS | LOOK_CMDS \
    | frozenset(["surf", "tempo_pause", "tempo_resume", "autopilot", "slot_from_generator", "slot_from_model", "slot_skin", "slot_scene", "slot_morph", "showpilot", "copilot", "copilot_skip",
                 "copilot_next"])
# output windows (stage.mapping.multiout) and OSC (stage.osc)
_ENGINE_CMDS = _ENGINE_CMDS | frozenset(["output_add", "output_remove", "output_set", "output_span", "output_place", "osc_settings", "spout_out", "link",
                                         "sidechain_input", "slot_randomize_gen", "slot_gen_preset", "bake"])
_HF_LAYER = re.compile(r"clip/\d+/(\d+)/\d+/gen\Z")
_HF_LAYER_CELL = re.compile(r"clip/(\d+)/(\d+)/(\d+)/gen\Z")
_HF_TL_RUN = frozenset(("tl_play", "tl_seek", "tl_jump", "tl_loop", "tl_rec", "tl_release", "tl_hold_release"))   # they start or move the playhead
_HF_KEYS_ONLY = frozenset(("cmd", "g", "axes", "for_s", "fast", "slow"))    # a humanfly command that is only key state: not a session log line
_ENGINE_CMDS = _ENGINE_CMDS | frozenset(["fairy"])         # one act of a fairy (stage.mapping.fairies)
_ENGINE_CMDS = _ENGINE_CMDS | frozenset(["wall_look", "cue_look"])       # a ready-made wall look now, or with the next GO (stage.mapping.wall_looks)
_ENGINE_CMDS = _ENGINE_CMDS | frozenset(["room_go", "hands_play"])       # another Room look, through a transition (stage.transport.launch_look)
_ENGINE_CMDS = _ENGINE_CMDS | frozenset(["drop"])          # the wall goes dark and bursts open on a bar line (stage.mapping.drop)
_ENGINE_CMDS = _ENGINE_CMDS | frozenset(["mudra"])         # what the hands on the wall hold (stage.mapping.mudras)
_ENGINE_CMDS = _ENGINE_CMDS | frozenset(["lights"])        # lighting fixtures (stage.lights)
_ENGINE_CMDS = _ENGINE_CMDS | frozenset(["vision"])        # vision events of a library clip (stage.visionjobs)
_ENGINE_CMDS = _ENGINE_CMDS | frozenset(["humanfly"])     # hands-on flying (stage.humanfly)
_ENGINE_CMDS = _ENGINE_CMDS | frozenset(["focus_chart"])  # the chart to focus a projector by (stage.focuschart)
_ENGINE_CMDS = _ENGINE_CMDS | frozenset(["anchors"])      # morph anchors (stage.anchors)
_ENGINE_CMDS = _ENGINE_CMDS | frozenset(["theme"])        # a show on a stated theme (stage.themeshow, stage.themedesk)
_ENGINE_CMDS = _ENGINE_CMDS | frozenset(["figures", "slot_figures"])     # figures that play with the room (stage.play)
_ENGINE_CMDS = _ENGINE_CMDS | frozenset(["scene_pack"])   # room scenes (stage.scenes)
_ENGINE_CMDS = _ENGINE_CMDS | frozenset(["text_show", "text_hide"])      # the Text quick action (stage.text)
_ENGINE_CMDS = _ENGINE_CMDS | frozenset(["isf_rescan"])   # ISF shaders from the library's isf folder (stage.isf)
_ENGINE_CMDS = _ENGINE_CMDS | frozenset(["objcal"])       # calibrating a real object (stage.mapping.objects), next to surf
_ENGINE_CMDS = _ENGINE_CMDS | frozenset(["play"])         # Play along (stage.playalong)
_ENGINE_CMDS = _ENGINE_CMDS | frozenset(["livehands"])    # a person's own hands move the drawn ones (stage.livehands)
_ENGINE_CMDS = _ENGINE_CMDS | frozenset(["automap", "loopset"])      # mapping from a webcam scan (stage.mapping.automap)
_ENGINE_CMDS = _ENGINE_CMDS | frozenset(["checks"])             # the checks before a show (stage.checks)
_ENGINE_CMDS = _ENGINE_CMDS | frozenset(["check_picture"])      # is the picture where it belongs? (stage.picturecheck)


_HANDS_ZERO = dict.fromkeys(_drivers.HAND_SOURCES, 0.0)


def _hands_missing(lean):
    return "Live hands needs the full program: Lean Mode leaves it out." if lean else "Live hands is not available in this run"


def _hands_without(lean):
    seen = dict(seen=False)                          # as stage.livehands.desk.without: written out here, so that a program without that folder works
    return dict(available=False, on=False, status=_hands_missing(lean), hands=dict(left=dict(seen), right=dict(seen)), triggers=[], moves=[], recent=[], asked=None, person_has_hands=False, recording=None, check=None, checked=None, reference={})


def _load_model(models_dir, model):
    """Worker: a model's triangles as they are drawn (n x 3, radius 1)."""
    from . import meshes
    path = meshes.path_of(models_dir, model)
    if path is None or not path.is_file():
        raise ValueError("the model's file is gone")
    return meshes.load_glb(path).positions


def _scan_home(state_dir):
    """Where a wall scan's photo and numbers are kept: beside the state, unless that lies in a git checkout. Photos of a
    room do not belong in one, so then in the user's folder, apart for each state folder."""
    import zlib
    p = Path(state_dir).resolve()
    if any((d / ".git").exists() for d in (p, *p.parents)):
        return Path.home() / "EntheoLoom_rig" / f"stage-{zlib.crc32(str(p).encode()):08x}"
    return p / "wall_scan"
