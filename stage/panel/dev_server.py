"""A small stand-in for the Stage server, so the panel can be opened and clicked through without the engine.

    python stage/panel/dev_server.py --port 8771

Standard library only, plus the pure-Python stage.model / stage.transport / stage.effects / stage.drivers modules
(no numpy, no GL, no audio device). The routes, the token handling and every JSON shape follow stage/server.py and
stage/engine.py: every /api/* request and every POST needs the X-Token header; the stage_token cookie or ?k= is
honoured only for GET /, /static/*, /thumb/* and /monitor/*. The live packet carries `values` (base values), and a
plain `set` does not change the structure revision. `--stall-after N` (or `mock.stall = True` in a test) makes every
API, thumbnail and monitor request hang and never be answered, like a half-open connection. The sound, the clock and the library are fake:
the clock runs on the wall time, the meters wiggle, a handful of made-up loops stand in for the library.
Every command that arrives is appended to `mock.log` and printed (use --quiet to stop that).
Projection mapping is the engine's own pure-Python store (stage.mapping.outputs: surfaces, undo, blend, aids, autosave into a temporary
folder), so `surf` commands, `GET /api/mapping?rev=N` and the live key `mapping` behave as in Stage. Live sources are made-up rows
(`mock.sources`, `mock.cameras` only for `?cameras=1`); `slot_from_source` parses the id with the real stage/sources/registry.py.
The server listens with a backlog of 64 like stage/server.py (see `Httpd`).
"""
import argparse
import collections
import hmac
import importlib.util
import json
import math
import random
import re
import secrets
import struct
import sys
import tempfile
import threading
import time
import types
import zlib
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from stage import drivers as _dr  # noqa: E402
from stage import effects as _fx  # noqa: E402
from stage import model as _md  # noqa: E402
from stage.mapping.outputs import MappingStore  # noqa: E402     the real pure-Python mapping model: surfaces, undo, blend, aids, autosave
from stage.mapping.multiout import OUTPUT_CMDS, OutputsControl  # noqa: E402     the engine's output windows door (pure)
from stage.placement import Placer  # noqa: E402     choosing the screen (pure: no window here)
from stage.spout_out import SpoutControl  # noqa: E402     the Spout output's setting and live packet (pure Python)
from stage import osc as _osc  # noqa: E402     OSC settings and the live packet's `osc` key (standard library only)
from stage.pairing import PairingState  # noqa: E402     phone pairing state (standard library only)
from stage import timeline as _tl  # noqa: E402
from stage.safety import DARK as _DARK, blackout_step as _blackout_step, safety_op as _safety_op  # noqa: E402
from stage.timeline_engine import TL_CMDS, TimelineMixin  # noqa: E402
from stage.transport import Transport  # noqa: E402
from stage import senses as _senses  # noqa: E402
from stage.themedesk import ThemeDesk  # noqa: E402     the real theme desk (pure Python): storyboards from the mock's clips and models
from stage.showpilot import ShowPilot  # noqa: E402     the real Full show (pure Python): it runs here as in the engine
from stage.humanfly import HumanFly  # noqa: E402    hands-on flying: the real switchboard (pure Python)
from stage.changes import Changes  # noqa: E402     who changed what, as in the engine
from stage.focuschart import FocusChart  # noqa: E402     the chart to focus a lens by
from stage.copilot import CoPilot  # noqa: E402     the real co-pilot (pure Python): proposals in PREVIEW, as in the engine
try:
    from .dev_looks_midi import LooksMidiMixin  # noqa: E402
except ImportError:                       # run as a script: this folder is on sys.path
    from dev_looks_midi import LooksMidiMixin  # noqa: E402

from stage.clock import LAUNCH_UNITS as _LAUNCH_UNITS  # noqa: E402
UNITS = list(_LAUNCH_UNITS)              # the nine launch units, as stage/server.py lists them


def _live_registry():
    """stage/sources/registry.py loaded by its file: the package's __init__ pulls in numpy, the parser and clip_dict need nothing."""
    spec = importlib.util.spec_from_file_location("stage_dev_sources_registry", HERE.parent / "sources" / "registry.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
COLORS = ["none", "red", "orange", "yellow", "green", "blue", "purple", "pink"]
ORDERS = ["recent", "name", "stars"]
MAX_STARS, COMMANDS_MAX, BODY_MAX = 5, 64, 256 * 1024
ENGINE_CMDS = {"undo", "redo", "cue_column", "cue_cell", "cue_only", "uncue", "go", "cancel", "launch_cell", "stop_layer", "tap", "link", "resync", "nudge",
               "bpm", "half", "double", "slot_from_library", "select", "show_save", "show_load", "show_new", "adjust_discard", "adjust_commit",
               "rec", "blackout", "freeze", "audio_input", "settings", "surf", "slot_from_source", "autopilot", "slot_from_generator", "slot_from_model", "slot_skin", "slot_scene", "slot_morph", "slot_text", "text_show", "text_hide", "tempo_pause", "tempo_resume", "osc_settings", "lights", "spout_out", "showpilot", "copilot", "copilot_skip", "copilot_next", "humanfly", "anchors", "theme", "focus_chart", "figures",
               "room_go", "wall_look", "cue_look", "drop", "livehands", "mudra", "hands_play", "fairy", "sidechain_input", "slot_randomize_gen", "slot_gen_preset",
               "objcal", "automap", "scene_pack", "loopset", "bake", "check_picture", "checks", "play"} | OUTPUT_CMDS
REC_OPS = ("toggle", "start", "stop", "set", "save_replay", "open_folder")          # stage.recorder (which needs numpy, so not imported here)
REC_CHOICES = dict(source=("output",), res=("native", "1080p"), audio=("off", "input"), quality=("draft", "standard", "high"))
REC_DEFAULTS = dict(source="output", fps=30, res="native", audio="input", quality="standard", replay=False, replay_s=30)
CLIPS = [("neon-city", 4, ["neon", "city"], "loopkit.ingest", 20), ("ocean-waves", 8, ["water", "blue"], "loopkit.ingest", 200),
         ("tunnel-gates", 4, ["tunnel", "blue"], "loopkit.from_recording", 210), ("ember-ring", 8, ["fire", "ring"], "loopkit.ingest", 25),
         ("fern-spiral", 8, ["plants", "spiral"], "loopkit.ingest", 120), ("star-gate", 16, ["space", "tunnel"], "loopkit.from_recording", 260),
         ("mandala-city", 16, ["mandala", "city"], "loopkit.ingest", 280), ("bead-vortex", 8, ["beads", "spiral"], "loopkit.ingest", 330),
         ("kene-slow", 4, ["kene", "slow"], "loopkit.ingest", 150), ("prism-fall", 4, ["prism"], "loopkit.ingest", 300)]


def slugify(name):
    slug = re.sub(r"[^a-z0-9_]+", "-", str(name).lower()).strip("-_")[:48].strip("-_")
    if not slug:
        raise ValueError("a show name is required")
    return slug


def png(hue, w=64, h=40):
    """A small gradient picture in a hue, as PNG bytes (the real server sends JPEG; browsers do not mind)."""
    import colorsys
    rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            r, g, b = colorsys.hsv_to_rgb(hue / 360.0, 0.5, 0.25 + 0.5 * (x / w) * (1 - 0.4 * y / h))
            row += bytes((int(r * 255), int(g * 255), int(b * 255)))
        rows.append(bytes(row))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b""))


class _DevSettings:
    """The few calls the engine's settings object answers for OutputsControl and OSC: get and update, in memory."""

    def __init__(self):
        self.data = {}

    def get(self, key, default=None):
        return self.data.get(key, default)

    def update(self, **kw):
        self.data.update(json.loads(json.dumps(kw)))


class DevWindow:
    """What stage.placement asks of the output window, with two made-up screens (a test sets `infos` and calls `changed`)."""

    def __init__(self):
        self.infos = [("Generic PnP Monitor", 1920, 1080, 0, 0), ("EPSON EB-W06", 1280, 800, 1920, 0)]
        self.at, self.changed, self.shown = None, lambda: None, 0

    def displays(self):
        return list(self.infos)

    def on_displays(self, fn):
        self.changed = fn

    def on_display(self):
        return self.at

    def geometry(self):
        return None if self.at else dict(x=60, y=60, w=1280, h=720)

    def place(self, index, geometry=None):
        self.at = None if index is None else self.infos[index]

    def numbers(self):
        self.shown += 1
        return types.SimpleNamespace(poll=lambda: 0)


class _PlayHost:
    """What stage.playalong.PlayAlong needs of the engine, answered by the mock."""

    def __init__(self, mock):
        self.m, self.lean_gate, self.models_dir = mock, None, Path(mock._map_dir.name) / "models"

    comp = property(lambda s: s.m.comp)
    transport = property(lambda s: s.m.transport)
    showpilot = property(lambda s: s.m.showpilot)
    mapping = property(lambda s: s.m.mapping)
    midi = property(lambda s: s.m.midi, lambda s, v: setattr(s.m, "midi", v))

    def live(self):
        return self.m.live

    def _cmd_stop_layer(self, cid, c, ts):
        self.m.dispatch(dict(c, cmd="stop_layer"))

    def _cmd_launch_cell(self, cid, c, ts):
        self.m.dispatch(dict(c, cmd="launch_cell"))

    def _cmd_showpilot(self, cid, c, ts):
        self.m.dispatch(dict(c, cmd="showpilot"))

    def _cmd_wall_look(self, cid, c, ts):
        self.m.dispatch(dict(c, cmd="wall_look"))


class Mock(TimelineMixin, LooksMidiMixin):
    """The fake engine: a real Composition and Transport, a wall-clock beat clock and made-up sound.

    The timeline is the real one: the engine's own `TimelineMixin` (stage.timeline_engine) runs a real Arrangement and
    Player here, so the `tl_*` commands, the live packet's `timeline` key and `GET /api/timeline` behave as in Stage.
    """

    def __init__(self, silent=False, monitors=False):
        self.silent, self.monitors = silent, monitors
        self._edit, self._vdirty = 0, False
        self._clock_state = None
        self.lock = threading.Lock()
        self.queue = collections.deque()
        self.errors = collections.deque(maxlen=8)
        self.log = []
        self.ids = 0
        self.clips = []
        for i, (slug, beats, tags, src, hue) in enumerate(CLIPS):
            self.clips.append(dict(id=f"clip{i:02d}-{slug}", slug=slug, video=f"{slug}/{slug}.mov", thumbnail=f"{slug}/thumb.jpg",
                                   width=1920, height=1080, fps=[24, 1], frames=beats * 12, beats=float(beats), bpm=120.0,
                                   duration_s=beats * 0.5, loop_closure=0.02, alpha=False, codec="hap", tags=list(tags), user_tags=[],
                                   palette=["#112233"], source=src, source_name=None, stars=i % 4, color="none", missing=False,
                                   mtime=1000.0 + i, hue=hue))
        self.comp = _md.Composition.new(4, 8)
        self.transport = Transport(self.comp)
        self._sel_layer_uid, self._sel_ref = self.comp.layers[0].uid, None      # kept by uid, like the engine
        self.show, self.shows = None, {}
        self.rev, self.last_comp_rev = 1, self.comp.revision
        self.bpm, self.beat, self.epoch, self.nudge, self.taps = 120.0, 0.0, 0, 0.0, []
        self.t_last = time.monotonic()
        self.scan = dict(running=False, result=None, error=None)
        self.clean_rev = 1
        self.fps = 60.0
        self.struct = (0, "{}")
        self.live = {}
        self.text_dirty, self.val_dirty = False, False
        self.hits = collections.Counter()          # requests seen per route (tests count /api/structure)
        # the session log's switch (stage.obs; the real Stage writes a file, the mock only keeps the switch) and what
        # agents said about themselves: senders [{path, agent, info}], obs_events [{body, info}] (the MCP tests read them)
        self.obs = dict(available=True, on=True, thumbs=False, session="mock", file="session_mock.jsonl", folder="(mock)",
                        events=0, dropped=0, bytes=0, waiting=0, error=None, schema=1)
        self.senders, self.obs_events, self.obs_broken = [], [], False
        self.stall, self.stall_after, self.requests = False, None, 0
        self.stall_only = None                     # a tuple of path prefixes: stall only those (None: every route)
        self.imports, self.import_log = [], []     # fake import jobs (newest last) and what each upload carried
        self.import_chunk_delay = 0.0              # seconds per 32 KB chunk read, so a test can see the upload progress
        self.import_error = None                   # an HTTP status to answer the next upload with (429, 507, ...)
        self.import_steps = (0.6, 1.2)             # seconds queued, seconds running
        self.vision_calls, self.vision_bpm = [], 140.2    # beat-map editor calls the panel made; the tempo the fake key points gave
        self.vision_jobs, self.vision_steps = [], (0.4, 1.6)   # fake key-moment analyses (stage.visionjobs): what was asked; seconds queued, running
        # the starter pack ("Get starter loops"): GET /api/library/starter, POST /api/library/starter/start; fake downloads
        self.starter_n, self.starter_step = 50, 0.25       # how many fake clips, seconds per clip
        self.loopsets, self.bake = [], dict(active=False, scene="", words="", made=[], failed=False)      # sets of loops (GET /api/loopsets) and a harvest
        self.starter_groups, self.starter_groups_got, self.starter_asked = [], set(), None      # further groups: [{id, title, words, lean, clips, mb}]; what the last start asked for
        self.starter_offline = False                       # True: the pack cannot be reached (the manifest check is 502, a run fails)
        self.starter_free_mb = 90000.0                     # the free disk space the manifest check reports
        self.starter_stop = False                          # POST .../cancel
        self.starter = self.starter_blank("idle")
        self.welcome_pending = False                       # GET /api/welcome (stage/welcome.py): True = a new installation
        self.no_thumbs = set()                     # clip ids whose thumbnail answers 404 (a thumbnail not generated yet)
        for layer, col, ci in [(0, 0, 8), (0, 1, 1), (0, 2, 8), (1, 0, 2), (1, 2, 5), (2, 1, 3), (2, 3, 4), (3, 2, 9)]:
            self.comp.apply(dict(cmd="slot_set", deck=0, layer=layer, column=col, clip=self.slot_clip(self.clips[ci])))
        self.comp._undo.clear()
        self.last_comp_rev = self.comp.revision
        self.rev = 2
        self.clean_rev = self.rev
        self.sig = {}
        # recording, blackout, health: the engine's packet keys (stage.recorder state(), stage.safety). with_safety=False leaves
        # out `safety`, `health` and `clip_issues`, like an engine from before they existed; a test may change any of them.
        self.with_safety, self.frozen, self.black_stored = True, False, None
        self.rec = dict(active=False, starting=False, saving=False, elapsed=0.0, mb=0.0, file=None, dropped=0, encoder="h264_nvenc",
                        cpu_encode=False, settings=dict(REC_DEFAULTS), notice=None, replay=dict(on=False, ready=False, secs=0))
        self.rec_start_s, self.rec_save_s, self._rec_t0, self._rec_ready, self._rec_done = 0.4, 0.4, 0.0, 0.0, 0.0
        self.recordings, self.rec_n = [], 0
        self.health = dict(fps=60.0, frame_ms_p95=8.0, late_frames=0, cache=dict(clips=10, loading=0, failed=0, vram_mb=120.0, budget_mb=2048.0),
                           flash_limit=dict(engaged=False, engaged_s=0.0), uptime_s=1.0)
        self.clip_issues = []
        self.audio_input = dict(name="Speakers (loopback)", kind="loopback", ok=True, error=None)
        self.sidechain_input = dict(name="none", kind="none", ok=True, error=None)      # the second input, for `sidechain` drivers
        self.models = [dict(id="model:lattice", name="lattice", size=48_000), dict(id="model:temple", name="temple", size=9_000)]   # the 3D models folder
        self.audio_devices = [dict(name="Speakers (loopback)", kind="loopback", default=True), dict(name="Headphones (loopback)", kind="loopback", default=False),
                              dict(name="Microphone (USB)", kind="input", default=True), dict(name="Line in", kind="input", default=False)]
        self.fallback_clip = None
        self.launch_unit = "bar"
        self.paused = False                              # tempo_pause / tempo_resume
        self.flash_limit = False                         # settings.flash_limit
        self.flash_limit_auto = False                    # settings.flash_limit_auto
        # the senses (stage.senses): a made-up voice in the second half of every four bars; the room reads as "no camera"
        # until a camera source is put in a cell (or a test sets mock.room_on); lyrics show two made-up lines when on
        self.senses = dict(_senses.DEFAULTS)
        self.room_on = False
        self.lean = None
        # projection mapping: the engine's own store (stage.mapping.outputs), saved to a folder of its own
        self._map_dir = tempfile.TemporaryDirectory(prefix="stage-dev-mapping-")
        self.mapping = MappingStore(Path(self._map_dir.name) / "mapping.json", program_size=(1280, 720))
        self.mapping.attach_output(None, (1280, 800))
        self.mapping.objcal.points_of = self.model_points       # as the engine: the calibration reads a model's points
        self.mapping.objcal.models_dir = tempfile.mkdtemp(prefix="stage-mock-models-")     # shapes made in the panel
        self.objscan = None                                     # a test sets {size, photo}: GET /api/objscan (a stripe scan to take points from)
        # automatic mapping: the engine's own job over a simulated room (no projector, no webcam); a test may set `wall_scene`
        from stage.mapping.automap import AutoMap
        self.wall_scene, self.wall_kw, self.wall_busy = "objects", {}, ""
        self.automap = AutoMap(self.mapping, Path(self._map_dir.name) / "wall_scan", devices=self.wall_devices, names=lambda: ["Simulated webcam"], busy=lambda: self.wall_busy)
        self.mapping.publish(force=True)
        # output windows and OSC: the engine's own pure parts over a settings dict of the mock's (no window opens here, so
        # every output change says "next_start", as the engine does without a running app); tests may set the OSC counters
        self.dev_settings = _DevSettings()
        self.outputs = OutputsControl(self.dev_settings, self.mapping, program_size=(1280, 720))
        self.dev_window = DevWindow()                            # the real stage.placement over a window that is only numbers
        self.outputs.placer = Placer(self.dev_window, self.outputs, self.dev_settings, spawn=self.dev_window.numbers, panel_on=lambda infos: 0)
        self.osc_in_state, self.osc_out_state = {}, {}
        from stage.lights import LightsControl                  # the real patch and look, but no socket is ever opened here
        self.lights = LightsControl(self.dev_settings, network=False)
        from stage.ableton_link import LinkControl               # the real switch; never started, so nothing joins (a test sets .shown)
        from stage.clock import Clock
        self.link, self.link_shown = LinkControl(self.dev_settings, Clock(), installed=lambda: True), {}
        self.spout_out = SpoutControl(self.dev_settings)         # the engine's own; nothing is sent (a test sets .status)
        # live sources, the rows of GET /api/sources (the engine's shape: id, name, kind, size, ok, reason?)
        self.sources = [dict(id="live:spout:Generative Engine", name="Generative Engine", kind="spout", size=[1280, 720], ok=True),
                        dict(id="live:spout:Resolume Arena", name="Resolume Arena", kind="spout", size=[1920, 1080], ok=True),
                        dict(id="live:spout:Warming Up", name="Warming Up", kind="spout", size=[0, 0], ok=False,
                             reason="the sender has not sent a picture yet")]
        self.cameras = [dict(id="live:camera:0", name="Integrated Camera", kind="camera", size=[1280, 720], ok=True)]
        self.camera_probes = 0
        self._registry = _live_registry()
        self._pub_t = 0.0
        self.last_adj, self.last_shape = self.comp.adjust_rev, self.comp.adjust_shape
        self.assistant = MockAssistant(self)
        self.pairing = PairingState()
        # the Full show: the engine's own pilot over the mock's grid; its commands go straight into the queue, never into the
        # log, and do not count as the operator (select and showpilot do not either, as in the engine)
        self.showpilot, self.pilot_ops = ShowPilot(seed=0), 0
        self.who, self._cur_who = {}, None
        self.focus = FocusChart()
        from stage.play.desk import Desk                         # figures that play with the room: the real desk, without its picture
        self.lean_active, self._fps, self.target_fps, self._post_job = False, 60.0, None, lambda fn: fn()
        self._cmd_launch_cell = lambda cid, c, ts: self.dispatch(dict(c, unit=c.get("unit", "now")))
        self._cmd_stop_layer = lambda cid, c, ts: self.dispatch(dict(c, unit="now"))
        self.figures = Desk(self, Path(self._map_dir.name) / "figures.json")
        self.changes, self.pilot_ids = Changes(), set()      # who changed what (stage.changes), as the engine keeps it
        self.theme_desk = ThemeDesk(lambda: ([dict(id=r["id"], name=r["slug"], tags=r["tags"]) for r in self.clips],
                                             [dict(name=m["name"]) for m in self.models]), post=lambda fn: fn(), spawn=lambda fn: fn())
        self.copilot = CoPilot(seed=0)                   # the co-pilot: its cues are applied at once, never logged, never the operator
        self.humanfly = HumanFly()                       # hands-on flying: the real switchboard, nothing to fly
        self._hands_dir = tempfile.TemporaryDirectory(prefix="stage-dev-hands-")
        from stage.picturecheck import PictureCheck
        self.picture = PictureCheck(self.automap, Path(self._map_dir.name))       # the real one, in the simulated room of the automatic mapping
        from stage.checks import Checks
        self.checks = Checks(self.picture, self._map_dir.name, clips=dict, used=list, recordings=Path(self._map_dir.name) / "recordings", record=lambda c: None, recording=lambda: False, busy=lambda: "",
                             speed=lambda s, wait, say: dict(state="good", words="Your map holds 60 pictures a second in all four parts.", parts=[]))      # made up: the mock starts no second Stage
        from stage.livehands import pretend as _pretend  # Live hands: the real desk, with made-up hands and no camera (needs numpy)
        self._pretend, self.livehands, self._hands_t = _pretend, _pretend.make(self._hands_dir.name), time.monotonic()
        self.anchor_files, self.anchor_recent = {}, []   # morph anchors: model name -> {points, provenance}
        self.anchor_agent, self.anchor_used, self.anchor_limit = None, 0, 15      # (a test sets an agent's name to try the allowance)
        self._tl_init()
        from stage.playalong import PlayAlong
        self.play = PlayAlong(_PlayHost(self), time.monotonic)      # Play along: the real thing, on the made-up MIDI below; a test gives it a sound input
        self._lm_init()                                  # looks, sound presets and MIDI (dev_looks_midi.py)
        self._tl_publish()
        self.publish_structure()
        self.publish_live()

    def _hands_packet(self):
        t = time.monotonic()
        self._pretend.step(self.livehands, t - self._hands_t)
        self._hands_t = t
        return self.livehands.packet()

    def _err(self, cid, cmd, error):
        """The name the engine's timeline code uses for reporting a problem."""
        self.err(cid, cmd, error)

    @property
    def sel_layer(self):
        """Index of the selected layer, or None when it is gone (the selection follows its layer through moves and removals)."""
        return next((i for i, l in enumerate(self.comp.layers) if l.uid == self._sel_layer_uid), None)

    @property
    def sel_cell(self):
        """[deck, layer, column] of the selected cell, or None (a cleared or removed clip leaves no selection)."""
        ref = self._sel_ref
        if ref is None:
            return None
        if "slot" in ref:
            f = self.comp.find_slot(ref["slot"])
            return [f[0], f[1], f[2]] if f is not None else None
        li = next((i for i, l in enumerate(self.comp.layers) if l.uid == ref["layer_uid"]), None)
        if li is not None and ref["deck"] < len(self.comp.decks) and ref["col"] < self.comp.decks[ref["deck"]].columns:
            return [ref["deck"], li, ref["col"]]
        return None

    @staticmethod
    def slot_clip(rec):
        return dict(id=rec["id"], name=rec["slug"].replace("-", " ").title(), beats=rec["beats"], frames=rec["frames"], fps=24.0)

    # ---- any thread
    def wall_devices(self, wall, size, stopped, camera):
        from stage.rig import sim
        self.room = sim.Room(self.wall_scene, projector=size, camera=(960, 540), **self.wall_kw)
        return self.room.display, self.room.camera, self.room.clock

    def model_points(self, model):
        """GET /api/model_points for a model the mock lists (stage.meshes.model_points' shape): every model here is a box
        with its 8 corners and 6 face centres as landmarks and a few points on each face. None for any other id."""
        from stage import meshes
        got = meshes.PointsCache(self.mapping.objcal.models_dir).get(model)
        if got is not None:                                     # a shape made in the panel: the real thing
            return got
        if model not in {x["id"] for x in self.models}:
            return None
        half = [0.6694, 0.5578, 0.4912]                    # corners at radius 1
        pts, nrm = [], []
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    pts.append([sx * half[0], sy * half[1], sz * half[2]])
                    nrm.append([round(v * 0.5774, 4) for v in (sx, sy, sz)])
        faces = [(a, s) for a in range(3) for s in (-1, 1)]
        for a, s in faces:
            pts.append([s * half[a] if i == a else 0.0 for i in range(3)])
            nrm.append([float(s) if i == a else 0.0 for i in range(3)])
        for a, s in faces:
            b, c = [i for i in range(3) if i != a]
            for u in (-0.5, 0.5):
                for v in (-0.5, 0.5):
                    p = [0.0, 0.0, 0.0]
                    p[a], p[b], p[c] = s * half[a], u * half[b], v * half[c]
                    pts.append(p)
                    nrm.append([float(s) if i == a else 0.0 for i in range(3)])
        return dict(model=model, points=[[round(v, 5) for v in p] for p in pts], normals=nrm, landmarks=14, total=len(pts), stamp=20261214, **self._box_about())

    def _box_about(self):
        """The faces and lines of that box."""
        from stage import meshes, shapes
        data = shapes.glb("box", dict(width=1338.8, height=1115.6, depth=982.4))
        about = meshes._about(meshes.load_glb(data), meshes.glb_extras(data))
        return {k: about[k] for k in ("faces", "edges", "edge_sides")}

    def submit(self, c, who=None):
        with self.lock:
            self.ids += 1
            self.queue.append((self.ids, c))
            self.log.append(c)
            if who is not None:                              # as the engine: who sent it ("agent" for an MCP server)
                self.who[self.ids] = who
            if not (isinstance(c, dict) and c.get("cmd") in ("showpilot", "select", "rec", "copilot", "copilot_skip", "copilot_next", "humanfly", "anchors", "theme", "output_place", "focus_chart", "figures", "livehands")):
                self.pilot_ops += 1
            return self.ids

    def pilot_submit(self, c):
        with self.lock:
            self.ids += 1
            self.pilot_ids.add(self.ids)
            self.queue.append((self.ids, c))

    def _flash_limit_state(self):
        """As Engine.flash_limit_state: opt-in. In force with the switch on, or with the auto setting on while a pilot plays."""
        by = "showpilot" if self.showpilot.on and not self.showpilot.paused else "copilot" if self.copilot.on else None
        auto = bool(self.flash_limit_auto)
        return dict(on=bool(self.flash_limit or (auto and by)), setting=bool(self.flash_limit), auto=auto, by=by)

    def local_status(self):
        """The mock has no local model: with that source chosen it says what the real program says when none is installed."""
        on = self.copilot.on and self.copilot.source == "local"
        model = "hf.co/LiquidAI/LFM3-VL-2B-GGUF:Q4_K_M"         # stage.localmodel.DEFAULT_MODEL (a test checks they agree)
        return dict(state="missing" if on else "off", model=model, hint="run: entheoloom model" if on else "", latency_s=None, wait_s=0, picks=0,
                    reason=f"the model is not on this computer. run: entheoloom model  (or: ollama pull {model})" if on else "")

    def anchors_apply(self, c):
        """The `anchors` command as the real desk takes it (stage.anchor_desk), kept in memory; find and place "find"
        a fixed face at once."""
        from stage import anchors as _an
        name = c.get("model")
        name = name[len("model:"):] if isinstance(name, str) and name.startswith("model:") else name
        if c.get("op") not in ("set", "clear", "find", "place", "more"):
            raise ValueError("anchors: op must be one of set, clear, find, place, more")
        if c["op"] == "more":
            if c.get("confirm") is not True:
                raise ValueError("anchors: op more needs confirm: true")
            self.anchor_limit += 15
            self.anchor_recent.append(dict(status="allowed", note=f"{self.anchor_limit} placings with the vision agent are allowed this run now"))
            return
        if not any(x["name"] == name for x in self.models):
            raise ValueError("anchors: model must be a 3D model in the models folder")
        if c["op"] == "clear":
            self.anchor_files.pop(name, None)
            self.anchor_recent.append(dict(model=name, status="cleared"))
            return
        if c["op"] == "set":
            try:
                names, pts = _an.clean(c.get("points"))
            except _an.AnchorError as ex:
                raise ValueError(f"anchors: {ex}") from None
            points, prov = {n: [float(v) for v in pts[i]] for i, n in enumerate(names)}, dict(method="hand", date="2026-12-15")
        else:
            points = dict(eye_l=[-0.25, 0.3, 0.6], eye_r=[0.25, 0.3, 0.6], mouth=[0.0, -0.2, 0.65])
            prov = dict(method="geometry", confidence=0.4, date="2026-12-15", notes=["found from the shape alone: check them by eye"])
            if c["op"] == "place" and self.anchor_agent:
                if self.anchor_used >= self.anchor_limit:
                    raise ValueError(f"anchors: {self.anchor_limit} placings with the vision agent were made this run already")
                self.anchor_used += 1
                prov = dict(method="agent", agent=self.anchor_agent, confidence=0.9, date="2026-12-15")
        self.anchor_files[name] = dict(points=points, provenance=prov)
        self.anchor_recent.append(dict(model=name, status="placed", method=prov["method"],
                                       **({"confidence": prov["confidence"]} if "confidence" in prov else {})))

    def anchor_row(self, name, full=False):
        got = self.anchor_files.get(name)
        row = dict(model=name, anchored=got is not None)
        if got is not None:
            p = got["provenance"]
            if full:
                row.update(points=got["points"], provenance=p)
            else:
                row.update(names=list(got["points"]), **{k: p[k] for k in ("method", "confidence", "date") if k in p})
        return row

    def copilot_apply(self, cmds):
        """As Engine._copilot_apply: the co-pilot's cues at once (cues only), then it remembers the cue it made."""
        for c in cmds:
            if isinstance(c, dict) and c.get("cmd") in ("cue_column", "cue_cell", "cue_only", "uncue"):
                try:
                    self.dispatch(c)
                except Exception as ex:
                    self.err(0, "copilot", ex)
                self.changes.note("copilot", None, c, True, time.monotonic())
        if self.copilot.proposal is not None:
            for c in self.copilot.placed(self.transport.state()) or ():   # an empty cue is taken back, as in the engine
                if isinstance(c, dict) and c.get("cmd") == "uncue":
                    try:
                        self.dispatch(c)
                    except Exception as ex:
                        self.err(0, "copilot", ex)

    def pilot_state(self):
        d = self.comp.decks[min(self.comp.deck, len(self.comp.decks) - 1)]
        di = self.comp.decks.index(d)
        playing = {k: (v["cell"][1] if v.get("cell") and v["cell"][0] == di else None) for k, v in self.transport.state()["playing"].items()}
        return dict(deck=di, columns=d.columns, cells=[[l, c, s.clip_id, s.name] for (l, c), s in sorted(d.slots.items())], playing=playing,
                    layers=[dict(fx=bool(l.fx_layer), ignore=bool(getattr(l, "ignore_column", False)), opacity=float(l.bank.base("opacity")),
                                 effects=[dict(kind=e.type, enabled=e.enabled, mix=float(e.bank.base("mix"))) for e in l.effects]) for l in self.comp.layers],
                    library=[dict(id=r["id"], tags=r["tags"], palette=r["palette"], name=r["slug"]) for r in self.clips])

    def err(self, cid, name, msg):
        with self.lock:
            self.errors.append(dict(id=cid, cmd=str(name)[:32], error=str(msg)[:400]))

    # ---- frame
    def frame(self):
        now = time.monotonic()
        dt = min(0.25, max(0.0, now - self.t_last))
        self.t_last = now
        with self.lock:
            batch = [self.queue.popleft() for _ in range(min(64, len(self.queue)))]
        for cid, c in batch:
            name = c.get("cmd") if isinstance(c, dict) else None
            self._cur_who = self.who.pop(cid, None)
            source = "showpilot" if cid in self.pilot_ids else self._cur_who or "panel"
            self.pilot_ids.discard(cid)
            ok = True
            try:
                self.dispatch(c)
            except Exception as ex:
                ok = False
                self.err(cid, name if isinstance(name, str) else "?", ex)
            finally:
                self._cur_who = None
            self.changes.note(source, None, c, ok, now)
        if not self.paused:                              # tempo_pause holds the beat (stage.clock.Clock.pause)
            self.beat += dt * self.bpm / 60.0 * (1.0 + self.nudge)
        b = self.beat
        k = math.floor(b)
        s = 0.0 if self.silent else 1.0
        sig = dict(level=s * (0.55 + 0.3 * math.sin(now * 2.1)), low=s * max(0.0, 1 - (b % 1) * 2.2), mid=s * (0.4 + 0.3 * math.sin(now * 3.3)),
                   high=s * (0.35 + 0.3 * math.sin(now * 5.1 + 1)), flux=s * 0.3, silence=1.0 if self.silent else 0.0, stale=0.0,
                   kick=s * max(0.0, 1 - (b % 1) * 6), snare=s * (max(0.0, 1 - (b % 1) * 6) if k % 2 else 0.0),
                   hat=s * (max(0.0, 1 - ((b + 0.5) % 1) * 8)), onset=0.0,
                   kick_n=float(k if not self.silent else 0), snare_n=float(k // 2 if not self.silent else 0), hat_n=float(k * 2 if not self.silent else 0),
                   onset_n=float(k), beats_per_bar=4.0)
        for i in range(8):
            sig[f"band{i}"] = s * (0.5 + 0.4 * math.sin(now * (1 + i * 0.7)))
        von = s > 0 and self.senses["voice"] and (b % 16) >= 8
        sig.update(voice=0.85 if von else 0.05 * s, voice_on=1.0 if von else 0.0, voice_start=1.0 if von and (b % 16) < 8.25 else 0.0,
                   voice_start_n=float(int((b + 8) // 16)) if self.senses["voice"] else 0.0)
        room = self.room_on and self.senses["room"]
        m = 0.45 + 0.35 * math.sin(now * 1.3)
        sig.update({"room.motion": m if room else 0.0, "room.crowd": 0.4 if room else 0.0, "room.x": 0.5 + 0.4 * math.sin(now * 0.7) if room else 0.0,
                    "room.y": 0.5 if room else 0.0, "room.sway": 0.3 if room else 0.0, "room.hands": 0.0, "room_on": 1.0 if room else 0.0})
        sig["beat"], sig["bpm"] = b, self.bpm
        sig.update(self.play.signals())
        self.sig = sig
        st = types.SimpleNamespace(beat=b, bpm=self.bpm, epoch=self.epoch, beats_per_bar=4.0, phrase_beats=16.0)
        self._clock_state = st
        self._tl_frame(st)
        self.lm_frame()                                  # MIDI: scan, drain, run what the controller did
        self.figures.frame(types.SimpleNamespace(beat=b, beats_per_bar=4.0, phrase_beats=16.0), dt, sig)
        self.transport.tick(dt, dict(beat=b, bpm=self.bpm, epoch=self.epoch), sig)
        self.figures.publish()
        if self.theme_desk.run is not None:              # as the engine: the chapter clock tells the Full show its chapter
            d = self.theme_desk.frame(int(b // 4), False, self.showpilot.on and not self.showpilot.paused)
            if d is not None or (self.showpilot.theme is None and self.showpilot.on):
                self.showpilot.set_theme(d or self.theme_desk.direction())
        elif self.showpilot.theme is not None:
            self.showpilot.set_theme(None)
        if self.showpilot.on:
            for c in self.showpilot.tick(b, 4.0, sig, self.pilot_state, operator_commands=self.pilot_ops):
                self.pilot_submit(c)
            if self.showpilot.wants_direction() is not None:      # no AI in the mock: a request is answered with nothing
                self.showpilot.set_direction(None)
        if self.copilot.on:
            self.copilot_apply(self.copilot.tick(b, 4.0, sig, self.pilot_state, self.transport.state(),
                                                 full_show=bool(self.showpilot.on and not self.showpilot.paused)))
            if self.copilot.wants_ai() is not None:              # no AI in the mock: the co-pilot falls back to the pilot
                self.copilot.set_ai(None)
        if self._tl_struct[0] != self._tl_rev and now - self._tl_struct_t >= 0.1:     # like the engine: at most every 100 ms
            self._tl_publish()
            self._tl_struct_t = now
        self.comp.pending_count()                        # forget copies whose layer or slot is gone
        if self.comp.revision != self.last_comp_rev:
            self.last_comp_rev = self.comp.revision
            self.rev += 1
        if self.comp.adjust_rev != self.last_adj:       # NEXT copies changed: a new shape moves the revision, a plain value does not
            self.last_adj = self.comp.adjust_rev
            if self.comp.adjust_shape != self.last_shape:
                self.last_shape = self.comp.adjust_shape
                self.rev += 1
            else:
                self.text_dirty = True
        if self.struct[0] != self.rev or self.text_dirty:
            self.publish_structure()
        self.fps = self.fps * 0.9 + (1.0 / dt if dt > 0 else 60.0) * 0.1
        if self.black_stored is not None and float(self.comp.bank.base("master")) > _DARK:
            self.black_stored = None                      # a master lit by anything but the restore forgets the stored level
        self.rec_tick(now)
        self.mapping.tick(now)
        self.mapping.dark = self.black_stored is not None
        self.automap.tick(now)
        self.picture.tick()
        self.mapping.wall.frame(0, (1280, 800), self.mapping.dark)      # as the output window would, so a preview gets on
        if batch or now - self._pub_t >= 0.033:           # 30 packets a second is plenty (the panel polls at 15) and keeps the mock light
            self._pub_t = now
            self.publish_live()

    def dispatch(self, c):
        if not isinstance(c, dict) or not isinstance(c.get("cmd"), str):
            raise ValueError("not a command")
        name, tr = c["cmd"], self.transport
        if name in TL_CMDS:
            getattr(self, "_cmd_" + name)(0, c, None)
        elif self.lm_dispatch(c):                        # looks, presets and midi_* commands
            pass
        elif name == "set":
            before = self.comp.revision
            self.comp.apply(c)
            self._tl_after_set(c)
            self.last_comp_rev += self.comp.revision - before      # a plain `set` does not change the structure revision
            self.text_dirty = self.val_dirty = True                 # (the cached text is refreshed at the same revision)
        elif name not in ENGINE_CMDS:
            self.comp.apply(c)
        elif name == "undo":
            self.comp.undo()
        elif name == "redo":
            self.comp.redo()
        elif name == "cue_column":
            tr.cue_column(c.get("deck"), c.get("column"))
        elif name == "cue_cell":
            tr.cue_cell(c.get("deck"), c.get("layer"), c.get("column"))
        elif name == "cue_only":
            tr.cue_only(c.get("deck"), c.get("layer"), c.get("column"))
        elif name == "uncue":
            tr.uncue(c.get("layer"))
        elif name == "go":
            if self.copilot.proposal is not None:        # as the engine: GO on the co-pilot's own cue takes the idea
                self.copilot.went(tr.state())
            cued = tr.state()["cued"] if self.player.playing else None
            tr.launch_unit = self.launch_unit                    # as stage/engine.py: no unit = each cued cell resolves its own
            tr.go(c.get("unit"), c.get("transition"))
            self._tl_hand_go(cued, c.get("unit") if c.get("unit") is not None else self.launch_unit)
        elif name == "cancel":
            tr.cancel()
        elif name == "adjust_discard":
            tr.adjust_discard()
        elif name == "adjust_commit":
            tr.adjust_commit(c.get("unit", "now"))
        elif name == "launch_cell":                    # as stage/engine.py: no unit = the clip's, else its column's, else the setting
            tr.launch_unit = self.launch_unit
            unit = tr.resolve_unit(c.get("deck"), c.get("layer"), c.get("column"), c.get("unit"))
            tr.launch_cell(c.get("deck"), c.get("layer"), c.get("column"), unit, c.get("transition"), op=c.get("op"))
            if c.get("op") != "up":
                self._tl_hand_launch(c.get("layer"), c.get("deck"), c.get("column"), unit)
        elif name == "stop_layer":
            tr.stop_layer(c.get("layer"), c.get("unit", "bar"), c.get("transition"))
            self._tl_hand_stop(c.get("layer"), c.get("unit", "bar"))
        elif name == "tap":
            t = c.get("t")                  # the panel's own clock in milliseconds: removes the network jitter
            now = t / 1000.0 if isinstance(t, (int, float)) and not isinstance(t, bool) else time.monotonic()
            self.taps = [t for t in self.taps if now - t < 2.0] + [now]
            if len(self.taps) > 1:
                self.bpm = min(300.0, max(20.0, 60.0 * (len(self.taps) - 1) / (self.taps[-1] - self.taps[0])))
        elif name == "resync":
            self.beat, self.epoch = 0.0, self.epoch + 1
        elif name == "nudge":
            self.nudge = max(-0.5, min(0.5, float(c.get("rate"))))
        elif name == "bpm":
            self.bpm = min(300.0, max(20.0, float(c.get("value"))))
        elif name == "half":
            self.bpm = max(20.0, self.bpm / 2)
        elif name == "double":
            self.bpm = min(300.0, self.bpm * 2)
        elif name == "slot_from_library":
            rec = next((r for r in self.clips if r["id"] == c.get("clip_id")), None)
            if rec is None:
                raise ValueError("no such clip")
            cmd = dict(cmd="slot_set", deck=c.get("deck"), layer=c.get("layer"), column=c.get("column"), clip=self.slot_clip(rec))
            for k in ("g", "target", "adjust", "only_empty"):
                if k in c:
                    cmd[k] = c[k]
            self.comp.apply(cmd)
        elif name == "fairy":                           # as stage/engine.py: checked, nobody is drawn here
            from stage.mapping.fairies import State
            State().ask(c.get("act"), c.get("at"), c.get("to"), c.get("when", "now"))
        elif name == "drop":                            # as stage/engine.py; the mock's bar stands still
            self.mapping.room.drop.press()
        elif name == "room_go":                         # as stage/engine.py, at once: the mock draws no wall
            from stage.mapping.room import clean_look
            from stage.mapping.wall_looks import whole
            for k, v in whole(clean_look(c.get("look"))).items():
                if k != "model":
                    self.comp.apply(dict(cmd="set", path="comp/" + k, value=v))
        elif name == "wall_look":                       # as stage/engine.py, at once
            from stage.mapping.wall_looks import values
            for k, v in values(c.get("name")).items():
                self.comp.apply(dict(cmd="set", path="comp/" + k, value=v))
        elif name == "cue_look":
            tr.cue_look(c.get("name"))
        elif name == "hands_play":                      # as stage/engine.py; the mock draws no hands
            if isinstance(c.get("on"), bool):
                self.comp.apply(dict(cmd="set", path="comp/room_play", value=float(c["on"])))
            if isinstance(c.get("things"), list):
                self.mapping.play_with(c["things"])
        elif name == "slot_skin":                       # as stage/engine.py: a slot_opts with the library clip as skin
            cid = c.get("clip_id")
            if cid in (None, ""):
                skin = None
            else:
                rec = next((r for r in self.clips if r["id"] == cid), None)
                if rec is None:
                    raise ValueError(f"slot_skin: {cid!r} is not a clip in the library (a skin is a library loop)")
                skin = self.slot_clip(rec)
            cmd = dict(cmd="slot_opts", deck=c.get("deck"), layer=c.get("layer"), column=c.get("column"), skin=skin)
            for k in ("g", "target", "adjust"):
                if k in c:
                    cmd[k] = c[k]
            self.comp.apply(cmd)
        elif name in ("slot_scene", "slot_morph"):      # as stage/engine.py: a slot_opts with the model ids (no file check here)
            ms = c.get("models")
            ids = [m if str(m).startswith("model:") else "model:" + str(m) for m in (ms or [])] if isinstance(ms, list) or ms is None else ms
            cmd = dict(cmd="slot_opts", deck=c.get("deck"), layer=c.get("layer"), column=c.get("column"), **{name[len("slot_"):]: ids or None})
            for k in ("g", "target", "adjust"):
                if k in c:
                    cmd[k] = c[k]
            self.comp.apply(cmd)
        elif name == "slot_text":                       # as stage/engine.py: a slot_opts with the words, the font, the lyrics switch
            cmd = dict(cmd="slot_opts", deck=c.get("deck"), layer=c.get("layer"), column=c.get("column"),
                       text={k: c[k] for k in ("text", "font", "lyrics") if k in c})
            for k in ("g", "target", "adjust"):
                if k in c:
                    cmd[k] = c[k]
            self.comp.apply(cmd)
        elif name == "text_show":                       # as stage/engine.py: the cell, then its launch
            d, l, col = self.comp.apply({k: v for k, v in c.items() if k in ("cmd", "text", "font", "preset", "size")})
            self.dispatch(dict(cmd="launch_cell", deck=d, layer=l, column=col, unit=c.get("unit", "now")))
        elif name == "text_hide":
            for l, p in self.transport.state()["playing"].items():
                slot = self.comp.slot(p["cell"][0], int(l), p["cell"][1]) if p.get("cell") else None
                if slot is not None and slot.clip_id == "gen:text":
                    self.dispatch(dict(cmd="stop_layer", layer=int(l), unit="now"))
        elif name == "select":
            if "layer" in c:
                v = c["layer"]
                if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < len(self.comp.layers):
                    raise ValueError("no such layer")
                self._sel_layer_uid = self.comp.layers[v].uid
            if "cell" in c:
                v = c["cell"]
                if v is None:
                    self._sel_ref = None
                else:
                    if (not isinstance(v, (list, tuple)) or len(v) != 3 or any(isinstance(x, bool) or not isinstance(x, int) for x in v)):
                        raise ValueError("cell must be [deck, layer, column] or null")
                    d, l, col = v
                    if not (0 <= d < len(self.comp.decks) and 0 <= l < len(self.comp.layers) and 0 <= col < self.comp.decks[d].columns):
                        raise ValueError("no such cell")
                    slot = self.comp.decks[d].slots.get((l, col))
                    self._sel_ref = dict(slot=slot.uid) if slot is not None else dict(deck=d, layer_uid=self.comp.layers[l].uid, col=col)
        elif name == "rec":
            self.rec_command(c)
        elif name == "blackout":
            op = _safety_op(c.get("op"))                      # the engine's rule (stage.safety), one state for every client
            new, self.black_stored = _blackout_step(self.black_stored, float(self.comp.bank.base("master")), op)
            self.frozen = False
            if new is not None:
                cmd = dict(cmd="set", path="comp/master", value=round(new, 6), adjust="live")
                before = self.comp.revision
                self.comp.apply(cmd)
                self._tl_after_set(cmd)
                self.last_comp_rev += self.comp.revision - before
                self.text_dirty = self.val_dirty = True
        elif name in ("audio_input", "sidechain_input"):
            dev, kind = c.get("device"), c.get("kind")
            if not isinstance(dev, str) or not dev.strip():
                raise ValueError("device must be a name, 'loopback' or 'none'")
            if dev == "none":
                choice = dict(name="none", kind="none", ok=True, error=None)
            else:
                hit = next((d for d in self.audio_devices if d["name"] == dev and (kind is None or d["kind"] == kind)), None)
                if hit is None:
                    raise ValueError("no such sound input")
                choice = dict(name=hit["name"], kind=hit["kind"], ok=True, error=None)
            setattr(self, name, choice)
        elif name == "settings":
            keys = [k for k in c if k not in ("cmd", "g", "target", "adjust")]
            if not keys:
                raise ValueError("settings: nothing to set")
            bad = [k for k in keys if k not in ("fallback_clip", "launch_unit", "flash_limit", "flash_limit_auto", "senses", "lean_map")]
            if bad:
                raise ValueError(f"settings: unknown field {str(bad[0])[:32]!r}")
            if "senses" in c:
                if not isinstance(c["senses"], dict) or not c["senses"]:
                    raise ValueError("senses must name at least one of voice, lyrics, room, pose")
                new_senses = _senses.clean(c["senses"], self.senses)
            if "launch_unit" in c and c["launch_unit"] not in UNITS:        # everything is checked before anything is applied
                raise ValueError("launch_unit must be one of " + ", ".join(UNITS))
            if "flash_limit" in c and not isinstance(c["flash_limit"], bool):
                raise ValueError("flash_limit must be true or false")
            if "flash_limit_auto" in c and not isinstance(c["flash_limit_auto"], bool):
                raise ValueError("flash_limit_auto must be true or false")
            if "fallback_clip" in c:
                clip = c["fallback_clip"]
                if clip is not None and not any(r["id"] == clip for r in self.clips):
                    raise ValueError("fallback_clip must be a library clip id or null")
                self.fallback_clip = clip
            if "launch_unit" in c:
                self.launch_unit = c["launch_unit"]
            if "flash_limit" in c:                         # the output flash limiter switch (off by default, kept between runs)
                self.flash_limit = c["flash_limit"]
            if "flash_limit_auto" in c:                    # also limit while a pilot plays (off by default, kept)
                self.flash_limit_auto = c["flash_limit_auto"]
            if "senses" in c:
                self.senses = new_senses
        elif name == "mudra":                           # as stage/engine.py: what the hands on the wall hold
            self.mapping.mudra_command(c)
        elif name == "surf":
            self.mapping.command(c)
        elif name == "play":
            self.play.command(self.play.resolve(c))
        elif name == "loopset":
            if c.get("id") not in {d["id"] for d in self.loopsets}:
                raise ValueError("no such set")
        elif name == "bake":                            # the checks are the engine's; nothing is drawn
            from stage.bake.cli import validate_cmd
            got = validate_cmd(c)
            self.bake = dict(active=got["op"] == "harvest", scene=got.get("scene", ""), words="Harvesting" if got["op"] == "harvest" else "", made=[], failed=False)
        elif name == "automap":                         # as stage/engine.py: the job itself, in a simulated room
            self.automap.command(c)
        elif name == "objcal":                          # as stage/engine.py: the store's own object calibration
            self.mapping.object_command(c)
        elif name == "slot_from_source":
            reg = self._registry
            sid = reg.parse(c.get("source_id"))            # raises the parser's reason, as the engine does
            if getattr(sid, "kind", None) == "camera":       # a camera in the grid: the room sensing has something to see
                self.room_on = True
            cmd = dict(cmd="slot_set", deck=c.get("deck"), layer=c.get("layer"), column=c.get("column"), clip=reg.clip_dict(c["source_id"]))
            for k in ("g", "target", "adjust", "only_empty"):
                if k in c:
                    cmd[k] = c[k]
            self.comp.apply(cmd)
        elif name == "slot_from_generator":             # as stage/engine.py: a slot_set whose clip is the generator's clip dict
            cmd = dict(cmd="slot_set", deck=c.get("deck"), layer=c.get("layer"), column=c.get("column"), clip=_fx.gen_clip(c.get("generator")))
            for k in ("g", "target", "adjust", "only_empty"):
                if k in c:
                    cmd[k] = c[k]
            self.comp.apply(cmd)
        elif name == "slot_from_model":                 # as stage/engine.py: only a model the mock lists
            mid = c.get("model")
            mid = mid if isinstance(mid, str) and mid.startswith("model:") else "model:" + str(mid)
            if mid not in {x["id"] for x in self.models}:
                raise ValueError(f"slot_from_model: no model {mid[6:]!r} (no {mid[6:]}.glb in the models folder)")
            from stage.meshes import clip_dict
            cmd = dict(cmd="slot_set", deck=c.get("deck"), layer=c.get("layer"), column=c.get("column"), clip=clip_dict(mid))
            for k in ("g", "target", "adjust", "only_empty"):
                if k in c:
                    cmd[k] = c[k]
            self.comp.apply(cmd)
        elif name in ("slot_randomize_gen", "slot_gen_preset"):   # as stage/engine.py: one batch of sets on the cell's gen controls
            d, l, col = c.get("deck"), c.get("layer"), c.get("column")
            if any(isinstance(v, bool) or not isinstance(v, int) for v in (d, l, col)):
                raise ValueError(f"{name}: deck, layer and column must be whole numbers")
            if not (0 <= d < len(self.comp.decks) and 0 <= l < len(self.comp.layers)):
                raise ValueError(f"{name}: no such deck or layer")
            slot = self.comp.slot(d, l, col)
            gname = _fx.gen_name(slot.clip_id) if slot is not None and slot.gen is not None else None
            if gname is None:
                raise ValueError(f"{name}: that cell does not hold a generator")
            params = _fx.GEN_SPECS[gname]["params"]
            if name == "slot_gen_preset":
                pid = c.get("preset")
                match = next((pr for pr in _fx.GEN_PRESETS.get(gname, ()) if pid in (pr["id"], pr["label"])), None)
                if match is None:
                    raise ValueError(f"slot_gen_preset: unknown preset {pid!r} for {gname}")
                values = {p.name: match["values"][p.name] for p in params if p.name in match["values"]}
            else:                                           # the mock spreads each control over its whole range
                rng = random.Random(c.get("seed"))
                values = {p.name: rng.uniform(p.lo, p.hi) for p in params}
            by_name = {p.name: p for p in params}
            cmds = [dict(cmd="set", path=f"clip/{d}/{l}/{col}/gen/{k}", value=by_name[k].clean(v), **({"adjust": c["adjust"]} if c.get("adjust") is not None else {}))
                    for k, v in values.items()]
            if cmds:
                self.comp.apply(dict(cmd="batch", owner=f"clip/{d}/{l}/{col}", cmds=cmds))
        elif name in ("tempo_pause", "tempo_resume"):
            self.paused = name == "tempo_pause"
        elif name in OUTPUT_CMDS:
            self.outputs.command(c)
        elif name == "lights":
            self.lights.command(c)
        elif name == "figures":
            self.figures.command(c, (self._cur_who or "panel", None))
        elif name == "focus_chart":
            self.focus.command(c, len(self.outputs.config()))
        elif name == "spout_out":
            self.spout_out.command(c)
        elif name == "link":
            self.link.command(c)
        elif name == "osc_settings":
            self.dev_settings.update(osc=_osc.merge_settings(self.dev_settings.get("osc"), c))
        elif name == "copilot":                         # the co-pilot (stage.copilot), off at every start, never saved
            self.copilot_apply(self.copilot.configure(c, tr.state()))
        elif name == "anchors":                         # morph anchors (stage.anchor_desk): the mock keeps them in memory
            self.anchors_apply(c)
        elif name == "theme":                           # a show on a stated theme (stage.themedesk): the real desk, the mock's grid
            out = self.theme_desk.command(c, who=self._cur_who, ctx=self.theme_ctx)
            if out:
                if out.get("clear"):
                    self.showpilot.set_theme(None)
                for c2 in out.get("place") or ():
                    self.dispatch(c2)
                if out.get("pilot_on"):
                    self.showpilot.set_theme(self.theme_desk.direction())
                    if not self.showpilot.on or self.showpilot.paused:
                        for c2 in self.showpilot.configure(dict(cmd="showpilot", on=True, resume=True)):
                            self.pilot_submit(c2)
                if out.get("rec"):
                    self.rec_command(out["rec"])
        elif name == "humanfly":                        # hands-on flying (stage.humanfly): the mock keeps the mode, it flies nothing
            self.humanfly.configure(c, time.monotonic())
            self.humanfly.axes = dict.fromkeys(self.humanfly.axes, 0.0)
        elif name == "check_picture":                    # as stage/engine.py
            self.picture.command(c, "agent" if self._cur_who == "agent" else "panel")
        elif name == "checks":
            self.checks.command(c, self._cur_who != "agent")
        elif name == "livehands":                        # the server passes no word for the panel: whoever is not an agent is the person
            self.livehands.command(c, "agent" if self._cur_who == "agent" else "panel")
        elif name == "copilot_skip":
            self.copilot_apply(self.copilot.skip(tr.state()))
        elif name == "copilot_next":
            self.copilot_apply(self.copilot.next_idea(tr.state(), self.pilot_state))
        elif name == "showpilot":                       # the Full show (stage.showpilot), off at every start, never saved
            for c2 in self.showpilot.configure(c):
                self.pilot_submit(c2)
        elif name == "autopilot":                       # the engine's global switch (off at every start, never saved)
            if not isinstance(c.get("on"), bool):
                raise ValueError("autopilot: on must be true or false")
            tr.autopilot_on = c["on"]
        elif name == "freeze":
            op = _safety_op(c.get("op"))
            self.frozen = (not self.frozen) if op == "toggle" else op == "on"
        elif name == "show_save":
            slug = slugify(c.get("name"))
            self.shows[slug] = json.dumps(self.comp.to_json())
            self.show = slug
            self.rev += 1
            self.clean_rev, self.val_dirty = self.rev, False
        elif name == "show_load":
            slug = slugify(c.get("name"))
            if slug not in self.shows:
                raise ValueError("no such show")
            self.swap(_md.Composition.from_json(json.loads(self.shows[slug])), slug)
        elif name == "show_new":
            self.swap(_md.Composition.new(4, 8), None)

    def theme_ctx(self):
        st = self.pilot_state()
        lays = [i for i, l in enumerate(st["layers"]) if not l["fx"] and not l["ignore"]]
        return dict(grid=dict(deck=st["deck"], columns=st["columns"], layers=lays, cells={(r[0], r[1]): r[2] for r in st["cells"]}),
                    bpm=self.bpm, bar_beats=4)

    # ---- recording (the shape of stage.recorder's command and state: the encoder takes a moment to start and to finish)
    def rec_notice(self, msg, level="info"):
        self.rec["notice"] = dict(msg=msg, level=level, t=time.time())

    def _checks_packet(self):
        self.checks.tick()
        return self.checks.packet()

    def rec_command(self, c):
        op = c.get("op")
        if op not in REC_OPS:
            raise ValueError("unknown rec op")
        r, now = self.rec, time.monotonic()
        if op == "toggle":
            op = "stop" if r["active"] else "start"
        if op == "start" and not r["active"]:
            self.rec_n += 1
            name = f"stage_20261206_12{self.rec_n:02d}00.mp4"
            r.update(active=True, starting=True, file=name, elapsed=0.0, mb=0.0, dropped=0)
            self._rec_t0, self._rec_ready = now, now + self.rec_start_s
        elif op == "stop" and r["active"]:
            self.recordings.insert(0, dict(name=r["file"], bytes=int(r["mb"] * 2 ** 20), mb=r["mb"], secs=round(r["elapsed"], 2), mtime=round(time.time(), 3)))
            r.update(active=False, starting=False, saving=True)
            self._rec_done = now + self.rec_save_s
        elif op == "set":
            new = {}
            for k, ok in REC_CHOICES.items():
                if k in c:
                    if c[k] not in ok:
                        raise ValueError(f"bad {k}")
                    new[k] = c[k]
            if "fps" in c:
                if isinstance(c["fps"], bool) or c["fps"] not in (30, 60):
                    raise ValueError("bad fps")
                new["fps"] = int(c["fps"])
            r["settings"].update(new)
        elif op == "open_folder":
            self.rec_opened = getattr(self, "rec_opened", 0) + 1

    def rec_tick(self, now):
        r = self.rec
        if r["starting"] and now >= self._rec_ready:
            r["starting"] = False
            self.rec_notice(f"recording {r['file']} ({r['settings']['fps']} fps, {r['settings']['res']}, h264_nvenc)")
        if r["active"] and not r["starting"]:
            r["elapsed"] = round(now - self._rec_ready, 1)
            r["mb"] = round(r["elapsed"] * 0.8, 1)
        if r["saving"] and now >= self._rec_done:
            r["saving"] = False
            self.rec_notice(f"saved {self.recordings[0]['name']}" if self.recordings else "saved")

    def swap(self, comp, show):
        self.comp, self.transport = comp, Transport(comp)
        self._tl_reset(_tl.Arrangement())
        self.last_adj, self.last_shape = comp.adjust_rev, comp.adjust_shape
        self.last_comp_rev = comp.revision
        self.rev += 1
        self.show, self.clean_rev, self.val_dirty = show, self.rev, False
        self._sel_layer_uid, self._sel_ref = comp.layers[0].uid, None
        if self.showpilot.on:                            # as the engine: the Full show does not carry over into another show
            self.showpilot.off("off: a show was loaded")
        self.theme_desk.reset_run()
        self.showpilot.set_theme(None)
        self.copilot.drop("a show was loaded: the idea went with the old cue")

    # ---- publishing
    def publish_structure(self):
        self.text_dirty = False
        d = self.comp.to_json()
        self.struct = (self.rev, json.dumps(dict(revision=self.rev, comp=dict(d, revision=self.rev), meta=dict(show=self.show, shows=sorted(self.shows)),
                                                             next=self.comp.adjust_json())))

    def meters(self):
        out = {}

        def bank(prefix, b):
            for name, vals in b.meters().items():
                out[f"{prefix}/{name}"] = [round(v, 3) for v in vals]

        def owner(prefix, o):
            bank(prefix, o.bank)
            if hasattr(o, "selection"):
                bank(prefix + "/sel", o.selection.bank)
            if hasattr(o, "motion"):
                bank(prefix + "/motion", o.motion.bank)
            if getattr(o, "gen", None) is not None:          # a generator slot's own controls
                bank(prefix + "/gen", o.gen)
            for j, e in enumerate(o.effects):
                bank(f"{prefix}/fx/{j}", e.bank)
                bank(f"{prefix}/fx/{j}/sel", e.selection.bank)
        bank("comp", self.comp.bank)
        for j, e in enumerate(self.comp.effects):             # the composition's effect chain (comp/fx/...), always
            bank(f"comp/fx/{j}", e.bank)
            bank(f"comp/fx/{j}/sel", e.selection.bank)
        try:
            sl, sc = self.sel_layer, self.sel_cell
            if sl is not None:
                owner(f"layer/{sl}", self.comp.layers[sl])
            if sc is not None:
                d, l, col = sc
                slot = self.comp.decks[d].slots.get((l, col))
                if slot is not None:
                    owner(f"clip/{d}/{l}/{col}", slot)
        except (IndexError, KeyError):
            pass
        return out

    def values(self, nxt=False):
        """{path: base value}: the comp controls, every layer's opacity, and every control of the selected layer and clip."""
        out = {}

        def bank(prefix, b):
            for name in b.params:
                out[f"{prefix}/{name}"] = round(float(b.base(name)), 6)

        pl = self.comp.pending_layer if nxt else (lambda uid: None)
        ps = self.comp.pending_slot if nxt else (lambda uid: None)

        def owner(prefix, o):
            bank(prefix, o.bank)
            if hasattr(o, "selection"):
                bank(prefix + "/sel", o.selection.bank)
            if hasattr(o, "motion"):
                bank(prefix + "/motion", o.motion.bank)
            if getattr(o, "gen", None) is not None:          # a generator slot's own controls
                bank(prefix + "/gen", o.gen)
            for j, e in enumerate(o.effects):
                bank(f"{prefix}/fx/{j}", e.bank)
                bank(f"{prefix}/fx/{j}/sel", e.selection.bank)
        bank("comp", self.comp.bank)
        for j, e in enumerate(self.comp.effects):             # the composition's effect chain (comp/fx/...), always
            bank(f"comp/fx/{j}", e.bank)
            bank(f"comp/fx/{j}/sel", e.selection.bank)
        for i, layer in enumerate(self.comp.layers):
            out[f"layer/{i}/opacity"] = round(float((pl(layer.uid) or layer).bank.base("opacity")), 6)
        try:
            sl, sc = self.sel_layer, self.sel_cell
            if sl is not None:
                lyr = self.comp.layers[sl]
                owner(f"layer/{sl}", pl(lyr.uid) or lyr)
            if sc is not None:
                d, l, col = sc
                slot = self.comp.decks[d].slots.get((l, col))
                if slot is not None:
                    owner(f"clip/{d}/{l}/{col}", ps(slot.uid) or slot)
        except (IndexError, KeyError):
            pass
        return out

    def lights_look(self):
        """A made-up picture for the lights' preview: a slow drift of colours (no compositor runs here)."""
        import numpy as np
        from stage.lights.look import GRID
        x, y = np.meshgrid(np.linspace(0, 1, GRID[0]), np.linspace(0, 1, GRID[1]))
        t = time.monotonic() * 0.15
        g = np.stack([0.5 + 0.5 * np.sin(6.283 * (0.8 * x + 0.3 * y + t + k / 3.0)) for k in range(3)], -1).astype(np.float32)
        self.lights.push_grid(g ** 2.2)
        dark = self.black_stored is not None
        self.lights.frame({}, float(self.comp.bank.base("master")), dark, self.frozen, self.flash_limit)

    def publish_live(self):
        sig, b = self.sig, self.beat
        audio = {k: round(float(sig.get(k, 0.0)), 4) for k in ("level", "low", "mid", "high", "kick", "snare", "hat", "stale", "silence")}
        audio["bands"] = [round(float(sig.get(f"band{i}", 0.0)), 4) for i in range(8)]
        audio["input"] = dict(self.audio_input)
        audio["spectrum"] = [0.0] * 64                     # the 64 EQ bands the `eq_band` driver sheet draws
        audio["sidechain"] = dict(input=dict(self.sidechain_input), level=0.0)
        sn = self.senses
        audio["voice"], audio["voice_on"] = round(float(sig.get("voice", 0.0)), 4), bool(sig.get("voice_on", 0.0))
        audio["voice_status"] = dict(state="ready", detail="listening for a voice") if sn["voice"] else dict(state="disabled", detail="Voice detection is switched off in Setup")
        ron = bool(sig.get("room_on", 0.0))
        room = dict(on=ron, enabled=sn["room"], motion=round(float(sig.get("room.motion", 0.0)), 4), motion_x=round(2 * float(sig.get("room.x", 0.5)) - 1, 4) if ron else 0.0,
                    motion_y=0.0, crowd=float(sig.get("room.crowd", 0.0)), beat_sway=float(sig.get("room.sway", 0.0)), hands_up=0.0,
                    pose=dict(on=sn["pose"] and sn["room"], status="unavailable" if sn["pose"] else "off", detail="The mock has no pose model" if sn["pose"] else ""))
        lyr_on = sn["lyrics"] and sn["voice"]
        lyrics = dict(on=lyr_on, status="listening" if lyr_on else "off", detail="", lines=["a made-up first line", "and a second one"] if lyr_on else [])
        with self.lock:
            errors = list(self.errors)
        values = self.values()
        values_next = self.values(True) if self.comp.pending_count() else values
        self.live = dict(
            revision=self.struct[0],
            clock=dict(bpm=round(self.bpm, 3), beat=round(b, 3), beat_phase=round(b % 1.0, 4), bar_phase=round((b % 4) / 4, 4),
                       phrase_phase=round((b % 16) / 16, 4), source="internal", paused=self.paused),
            audio=audio, transport=self.transport.state(), meters=self.meters(), values=values,
            adjust=dict(pending=self.comp.pending_count()), values_next=values_next,
            selected=dict(layer=self.sel_layer, cell=self.sel_cell), errors=errors, timeline=self._tl_live(),
            **(dict(lean=self.lean) if self.lean else {}),          # a test may set it: the live packet's `lean`
            bake=dict(self.bake),
            show=dict(name=self.show, dirty=self.rev != self.clean_rev or self.val_dirty), fps=round(self.fps, 1),
            rec=json.loads(json.dumps(self.rec)), settings=dict(fallback_clip=self.fallback_clip, launch_unit=self.launch_unit, flash_limit=self.flash_limit, flash_limit_auto=self.flash_limit_auto, senses=dict(sn)),
            flash_limit=self._flash_limit_state(),
            room=room, lyrics=lyrics,
            obs=dict(on=bool(self.obs["on"]), dropped=0),
            humanfly=self.humanfly.packet(time.monotonic()), livehands=self._hands_packet(), picture=self.picture.packet(), checks=self._checks_packet(),
            theme=self.theme_desk.status(),
            anchors=dict(agent=self.anchor_agent, auto=False, busy=None, queued=0, recent=list(self.anchor_recent[-8:]), auto_used=self.anchor_used, auto_limit=self.anchor_limit),
            flight=dict(flying=None, move=None, reason="", on=False, holding=[]),     # the mock flies nothing (stage.flightpilot)
            mapping=dict(self.mapping.packet(), auto=self.automap.packet()), autopilot=dict(on=bool(self.transport.autopilot_on)), changes=self.changes.packet(time.monotonic()), showpilot=self.showpilot.packet(), copilot=dict(self.copilot.packet(), local=self.local_status()),
            outputs=json.loads(json.dumps((self.outputs.placer.service(), self.outputs.packet())[1])), spout_out=self.spout_out.packet(), link=dict(self.link.packet(), **self.link_shown), focus_chart=self.focus.packet(), figures=self.figures.packet(),
            osc=_osc.packet_from_settings(self.dev_settings.get("osc"), self.osc_in_state, self.osc_out_state),
            lights=self.lights.packet(), play=self.play.packet())
        self.live.update(self.lm_live())
        if self.with_safety:
            dark = self.black_stored is not None and float(self.comp.bank.base("master")) <= _DARK
            self.live.update(safety=dict(blackout=dark, blackout_restore=round(self.black_stored, 6) if dark else None, frozen=self.frozen),
                             clip_issues=list(self.clip_issues)[:8], health=json.loads(json.dumps(self.health)))

    # ---- live sources
    def list_sources(self, cameras=False):
        """Spout senders always; the cameras only when asked (the real probe opens each device and lights its LED)."""
        rows = [dict(r) for r in self.sources]
        if cameras:
            self.camera_probes += 1
            rows += [dict(r) for r in self.cameras]
        return rows

    # ---- library
    def search(self, q):
        text = q.get("text", [""])[0].lower()
        tags = [t for t in q.get("tags", [""])[0].split(",") if t]
        beats = q.get("beats", [""])[0]
        order = q.get("order", ["recent"])[0] or "recent"
        if order not in ORDERS:
            raise ValueError(f"unknown order {order!r}")
        source = q.get("source", [""])[0]
        out = [r for r in self.clips if (not text or text in r["slug"] or any(text in t for t in r["tags"]))
               and all(t in r["tags"] for t in tags) and (not source or r["source"] == source) and (not beats or abs(r["beats"] - float(beats)) < 1e-6)]
        key = {"recent": lambda r: -r["mtime"], "name": lambda r: r["slug"], "stars": lambda r: (-r["stars"], r["slug"])}[order]
        out.sort(key=key)
        off, lim = int(q.get("offset", ["0"])[0] or 0), int(q.get("limit", ["200"])[0] or 200)
        return [{k: v for k, v in r.items() if k != "hue"} for r in out[off:off + lim]], len(out)

    def tags(self):
        n = collections.Counter(t for r in self.clips for t in r["tags"])
        return dict(n)

    # ---- fake video import (the contract: POST /api/library/import, GET .../imports, POST .../imports/cancel)
    def new_job(self, filename, name):
        with self.lock:
            job = dict(id=len(self.imports) + 1, filename=filename, name=name, state="uploading", clips=[], lines=[], error=None, seconds=0.0,
                       made=time.monotonic())
            self.imports.append(job)
            return job

    def run_job(self, job, query):
        """Queued, then running, then done with one fake clip per loop length; every step a timer thread's work."""
        def work():
            t_q, t_r = self.import_steps
            for state, wait in (("queued", t_q), ("running", t_r)):
                with self.lock:
                    if job["state"] == "cancelled":
                        return
                    job["state"] = state
                    job["lines"].append("waiting for its turn" if state == "queued" else "cutting loops")
                time.sleep(wait)
            with self.lock:
                if job["state"] == "cancelled":
                    return
                base = re.sub(r"[^a-z0-9]+", "-", (job["name"] or job["filename"].rsplit(".", 1)[0]).lower()).strip("-") or "video"
                tags = [t for t in query.get("tags", [""])[0].split(",") if t]
                for b in [x for x in query.get("beats", ["4,8,16"])[0].split(",") if x] or ["4"]:
                    n = len(self.clips)
                    slug = f"{base}-{b}b"
                    self.clips.append(dict(id=f"clip{n:02d}-{slug}", slug=slug, video=f"{slug}/{slug}.mov", thumbnail=f"{slug}/thumb.jpg", width=1920,
                                           height=1080, fps=[24, 1], frames=int(float(b) * 12), beats=float(b), bpm=120.0, duration_s=float(b) * 0.5,
                                           loop_closure=0.02, alpha=False, codec="hap", tags=tags, user_tags=[], palette=["#112233"],
                                           source="loopkit.ingest", source_name=job["filename"], stars=0, color="none", missing=False,
                                           mtime=5000.0 + n, hue=(n * 47) % 360))
                    job["clips"].append(slug)
                job["state"] = "done"
                job["seconds"] = round(time.monotonic() - job["made"], 1)
        threading.Thread(target=work, daemon=True).start()

    def jobs_json(self):
        with self.lock:
            return [{k: v for k, v in j.items() if k != "made"} for j in reversed(self.imports)]

    # ---- fake starter pack (the contract: stage/server.py r_starter, r_starter_start; stage/starter_job.py)
    @staticmethod
    def starter_blank(state):
        return dict(state=state, done=0, total=0, current=None, installed=[], skipped=[], failed=[], licence=None,
                    licence_url=None, mb=None, error=None, offline=False, reason=None, got_mb=0.0, ready=0)

    def starter_manifest(self):
        if self.starter_offline:
            raise Reply(502, "could not reach the starter pack")
        have = {c["slug"] for c in self.clips}
        n = sum(f"starter-loop-{i + 1:02d}-8b" not in have for i in range(self.starter_n))
        return dict(clips=self.starter_n, mb=round(self.starter_n * 20.6, 3), licence="CC BY-SA 4.0",
                    licence_url="https://creativecommons.org/licenses/by-sa/4.0/", missing=n, missing_mb=round(n * 20.6, 3),
                    need_mb=round(n * 23.7 + 240, 1) if n else 0, free_mb=self.starter_free_mb, groups=[dict(g, missing=0 if g["id"] in self.starter_groups_got else g["clips"], missing_mb=0 if g["id"] in self.starter_groups_got else g["mb"]) for g in self.starter_groups])

    def starter_json(self):
        with self.lock:
            return {k: (list(v) if isinstance(v, list) else v) for k, v in self.starter.items()}

    def starter_start(self, asked=None):
        with self.lock:
            if self.starter["state"] == "running":
                raise Reply(409, "the starter loops are already downloading")
            self.starter = self.starter_blank("running")
            self.starter_stop, self.starter_asked = False, asked
            self.starter_groups_got |= set((asked or {}).get("groups", []))

        def work():
            if self.starter_offline:
                time.sleep(self.starter_step)
                with self.lock:
                    self.starter.update(state="failed", error="could not reach the starter pack", offline=True, reason="offline")
                return
            info = self.starter_manifest()
            with self.lock:
                self.starter.update(total=info["clips"], mb=info["missing_mb"], licence=info["licence"], licence_url=info["licence_url"])
            have = {c["slug"] for c in self.clips}
            for i in range(info["clips"]):
                slug = f"starter-loop-{i + 1:02d}-8b"
                if slug in have:
                    with self.lock:
                        self.starter["skipped"].append(slug)
                    continue
                with self.lock:
                    self.starter.update(current=slug, done=i)
                time.sleep(self.starter_step)
                if self.starter_stop:
                    with self.lock:
                        self.starter.update(state="cancelled", reason="cancelled", current=None)
                    return
                with self.lock:
                    n = len(self.clips)
                    self.clips.append(dict(id=f"clip{n:02d}-{slug}", slug=slug, video=f"{slug}/{slug}.mov", thumbnail=f"{slug}/thumb.jpg", width=1920,
                                           height=1080, fps=[24, 1], frames=96, beats=8.0, bpm=120.0, duration_s=4.0, loop_closure=0.02, alpha=False,
                                           codec="hap", tags=["starter"], user_tags=[], palette=["#112233"], source="loopstudio", source_name=None,
                                           stars=0, color="none", missing=False, mtime=6000.0 + n, hue=(n * 47) % 360))
                    self.starter["installed"].append(slug)
                    got = len(self.starter["installed"])
                    self.starter.update(got_mb=round(got * 20.6, 3), ready=got if got >= 4 else 0)
            with self.lock:
                self.starter.update(state="done", current=None, done=info["clips"])
        threading.Thread(target=work, daemon=True).start()

    def start_scan(self):
        with self.lock:
            if self.scan["running"]:
                return
            self.scan = dict(running=True, result=None, error=None)

        def done():
            time.sleep(1.2)
            with self.lock:
                self.scan = dict(running=False, error=None, result=dict(added=0, updated=0, unchanged=len(self.clips), missing=0,
                                                                         indexed=len(self.clips), errors=[], warnings=[], problems=[],
                                                                         db_reset=None, root_missing=False, elapsed_s=1.2))
        threading.Thread(target=done, daemon=True).start()

    def meta(self):
        meta = _fx.meta()
        kinds = {k: _dr.validate(_dr.default_spec(k)) for k in _dr.KINDS}
        meta.update(drivers=dict(kinds=kinds, modes=list(_dr.MODES), curves=list(_dr.CURVES), audio_sources=list(_dr.AUDIO_SOURCES),
                                 trigger_sources=list(_dr.TRIGGER_SOURCES), lfo_shapes=list(_dr.LFO_SHAPES), macros=_dr.MACROS, max_per_control=4,
                                 eq_presets=[dict(id=k, lo_hz=lo, hi_hz=hi) for k, lo, hi in _dr.EQ_PRESETS],
                                 moves_with=list(_dr.MOVES_WITH), lfo_directions=list(_dr.LFO_DIRECTIONS)),
                    transitions=list(_md.TRANSITIONS), units=list(UNITS), syncs=list(_md.SYNCS), directions=list(_md.DIRECTIONS),
                    sides=list(_md.SIDES), action_on=list(_md.ACTION_ON), action_do=list(_md.ACTION_DO), colors=COLORS, orders=ORDERS,
                    limits=dict(commands_per_post=COMMANDS_MAX, body_bytes=BODY_MAX, layers=_md.MAX_LAYERS, columns=_md.MAX_COLUMNS,
                                decks=_md.MAX_DECKS, effects=_md.MAX_EFFECTS, stars=MAX_STARS, library_page=500))
        # the launch options and the transition driver lists, as stage/server.py adds them (meta_extra and drivers)
        meta["drivers"].update(transition_sources=list(_dr.TRANSITION_SOURCES), transition_shapes=list(_dr.TRANSITION_SHAPES))
        meta.update(play_modes=list(_md.PLAYS), transition_units=list(_md.TRANSITION_UNITS), triggers=list(_md.TRIGGERS),
                    trigger_ops=["down", "up"], rate=[_md.RATE_MIN, _md.RATE_MAX])
        return meta


class Reply(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status, self.message = status, message


NOTICE = ("When you use the assistant, the clip names and tags in your library, a summary of your show and the words you type are "
          "sent to the AI service behind the chosen tool, under your own login. Nothing is sent while it is off.")


class MockAssistant:
    """A stand-in for stage.assistant.Assistant: the same state shape and routes, with canned answers after `think_s` seconds."""

    def __init__(self, mock):
        self.mock, self.lock = mock, threading.Lock()
        self.enabled, self.backend = False, None
        self.asks, self.applied_indexes, self.stops = [], [], 0
        self.think_s = 0.6
        self.conv, self.next_id, self.ap, self.ap_stopped = [], 1, None, ""

    def state(self):
        with self.lock:
            busy = any(e["status"] == "thinking" for e in self.conv)
            conv = [dict(e, seconds=0.0, commands=[dict(c) for c in e["commands"]]) for e in self.conv[-20:]]
            return dict(enabled=self.enabled, backend=self.backend,
                        backends=[dict(name="claude", label="Claude Code", available=True), dict(name="antigravity", label="Antigravity", available=False)],
                        busy=busy, notice=NOTICE, conversation=conv, autopilot=dict(self.ap) if self.ap else None, autopilot_stopped=self.ap_stopped,
                        timeout_s=120.0, target_supported=True,
                        limits=dict(commands_per_answer=40, commands_per_minute=120, request_chars=1000, repeat_bars_max=64, history=6),
                        modes=["coach", "suggest", "do"], targets=["next", "live"])

    def route(self, name, d):
        if name == "settings":
            if "backend" in d and d["backend"] not in ("claude",):
                raise Reply(400, "that tool is not available")
            with self.lock:
                if "backend" in d:
                    self.backend = d["backend"]
                if "enabled" in d:
                    self.enabled = bool(d["enabled"])
                    if self.enabled and not self.backend:
                        self.backend = "claude"
                    if not self.enabled:
                        self.ap = None
            return dict(ok=True, state=self.state())
        if name == "ask":
            return dict(ok=True, id=self.ask(d))
        if name == "apply":
            return self.apply(d)
        if name == "stop":
            return dict(ok=True, stopped=self.stop())
        raise Reply(404, "not found")

    def ask(self, d):
        text, mode, target, rep = d.get("text"), d.get("mode", "suggest"), d.get("target", "next"), d.get("repeat_bars")
        if not self.enabled:
            raise Reply(409, "The assistant is off. Turn it on first.")
        if not isinstance(text, str) or not text.strip() or len(text) > 1000:
            raise Reply(400, "The request must be 1 to 1000 characters.")
        if mode not in ("coach", "suggest", "do") or target not in ("next", "live"):
            raise Reply(400, "unknown mode or target")
        if rep is not None and (mode != "do" or isinstance(rep, bool) or not isinstance(rep, int) or not 1 <= rep <= 64):
            raise Reply(400, "repeat_bars needs Do it and a whole number from 1 to 64")
        with self.lock:
            if any(e["status"] == "thinking" for e in self.conv):
                raise Reply(409, "The assistant is busy with another request.")
            rec = dict(id=self.next_id, text=text, mode=mode, target=target, status="thinking", say="", steps=[], highlight=[], notes=[], commands=[])
            self.next_id += 1
            self.conv.append(rec)
            ask = dict(text=text, mode=mode, target=target)
            if rep is not None:
                ask["repeat_bars"] = rep
                self.ap, self.ap_stopped = dict(text=text, repeat_bars=rep, runs=1, target=target), ""
            self.asks.append(ask)
        threading.Timer(self.think_s, self.finish, args=(rec["id"],)).start()
        return rec["id"]

    def finish(self, rid):
        with self.lock:
            rec = next((e for e in self.conv if e["id"] == rid), None)
            if rec is None or rec["status"] != "thinking":
                return
            amount = next((k for k, v in _fx.EFFECTS.items() if any(p.name == "amount" for p in v["params"])), None)
            if rec["mode"] == "coach":
                rec.update(say="The tempo is the big number in the middle bar. Tap it to type one.",
                           steps=["Tap TAP in time with the music", "Or tap the BPM number"], highlight=["midbar.tempo", "layer/0/opacity"])
            else:
                rec.update(say="Dims layer 1 and adds a glow. <b>This is text, not markup.</b>", steps=["Dim layer 1", "Add the effect and make it follow the kick"])
                cmds = [dict(cmd="set", path="layer/0/opacity", value=0.5), dict(cmd="fx_add", target="layer/0", type=amount or "tint"),
                        dict(cmd="driver_add", path=f"layer/0/fx/0/{'amount'}", spec=dict(kind="trigger", source="kick", mode="add", amount=0.5))]
                rec["commands"] = [dict(cmd=c, status="pending", reason="") for c in cmds]
                rec["commands"].append(dict(cmd=dict(cmd="mystery", x=1), status="rejected", reason="not allowed: mystery is not a command the assistant may send"))
                if rec["mode"] == "do":
                    self._send(rec, range(len(rec["commands"])))
            rec["status"] = "ready"

    def _send(self, rec, idx):
        out = []
        for i in idx:
            c = rec["commands"][i]
            if c["status"] != "pending":
                continue
            send = dict(c["cmd"], adjust=rec["target"])
            self.mock.submit(send, "assistant")
            c["status"] = "applied"
            out.append(i)
        return out

    def apply(self, d):
        rid, idx = d.get("id"), d.get("indexes")
        with self.lock:
            if not self.enabled:
                raise Reply(409, "The assistant is off.")
            rec = next((e for e in self.conv if e["id"] == rid), None)
            if rec is None:
                raise Reply(404, "no such answer")
            self.applied_indexes.append(idx)
            done = self._send(rec, idx if idx is not None else range(len(rec["commands"])))
            left = sum(1 for c in rec["commands"] if c["status"] == "pending")
        return dict(ok=True, applied=len(done), rejected=0, remaining=left)

    def stop(self):
        with self.lock:
            self.stops += 1
            was = self.ap is not None or any(e["status"] == "thinking" for e in self.conv)
            self.ap, self.ap_stopped = None, "you pressed STOP"
            for e in self.conv:
                if e["status"] == "thinking":
                    e["status"] = "stopped"
            return was


class Handler(BaseHTTPRequestHandler):
    mock = None
    token = ""
    quiet = False
    server_version = "StageDev"
    sys_version = ""

    def log_message(self, *a):
        pass

    def do_GET(self):
        self.serve("GET")

    def do_POST(self):
        self.serve("POST")

    def send(self, status, ctype, data, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def js(self, obj, status=200):
        self.send(status, "application/json; charset=utf-8", json.dumps(obj, separators=(",", ":")).encode())

    def authorised(self, method, path, query):
        """The header for everything; the cookie or ?k= only for GET of the page, /static, /thumb and /monitor."""
        if hmac.compare_digest((self.headers.get("X-Token") or "").encode(), self.token.encode()):
            return True
        if method != "GET" or not (path == "/" or path.startswith(("/static/", "/thumb/", "/monitor/"))):
            return False
        given = list(query.get("k", []))
        try:
            c = SimpleCookie(self.headers.get("Cookie") or "")
            if "stage_token" in c:
                given.append(c["stage_token"].value)
        except Exception:
            pass
        return any(hmac.compare_digest(g.encode(), self.token.encode()) for g in given)

    def do_import(self, m, q):
        """Raw bytes in the body. The body is counted and thrown away; a job is created and run on a timer."""
        n = self.headers.get("Content-Length", "")
        if not n.isdigit():
            raise Reply(411, "a valid Content-Length is required")
        size = int(n)
        name = unquote(self.headers.get("X-Filename") or "")
        m.import_log.append(dict(query={k: v[0] for k, v in q.items()}, filename=name, length=0, declared=size,
                                 content_type=self.headers.get("Content-Type"), token=self.headers.get("X-Token")))
        entry = m.import_log[-1]
        if size > 2 * 1024 ** 3:
            raise Reply(413, "that file is too large")
        refuse = None
        if not name.lower().endswith((".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi",
                                      ".png", ".webp", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif")):
            refuse = (415, "that kind of file cannot be imported")
        elif q.get("origin", [""])[0] not in ("", "made", "owned", "external"):
            refuse = (400, "origin must be one of made, owned, external")   # as stage.importer.parse_origin
        elif m.import_error:
            refuse = (m.import_error, "refused")
        elif sum(1 for j in m.imports if j["state"] in ("queued", "running")) >= 4:
            refuse = (429, "too many videos are waiting")
        if refuse:
            if size <= 8 * 1024 * 1024:
                self.rfile.read(size)                      # a small refused body is read first, so the browser sees the answer
            self.close_connection = True
            raise Reply(*refuse)
        job = m.new_job(name, q.get("name", [""])[0] or None)
        got = 0
        while got < size:
            chunk = self.rfile.read(min(32768, size - got))
            if not chunk:
                break
            got += len(chunk)
            entry["length"] = got
            if m.import_chunk_delay:
                time.sleep(m.import_chunk_delay)
        if got < size:                                     # the browser gave up: cancelled
            job["state"] = "cancelled"
            self.close_connection = True
            return
        job["vision"] = q.get("vision_events", ["off"])[0]
        m.run_job(job, q)
        self.js(dict(ok=True, job=job["id"]))

    def maybe_stall(self, path):
        """Hang like a half-open connection: never answer, and never act on the request when it finally ends."""
        m = self.mock
        if not path.startswith(("/api/", "/thumb/", "/monitor/")):
            return False
        m.requests += 1
        if m.stall_after is not None and m.requests > m.stall_after:
            m.stall = True
        if not m.stall or (m.stall_only is not None and not path.startswith(m.stall_only)):
            return False
        end = time.monotonic() + 60
        while m.stall and time.monotonic() < end:
            time.sleep(0.05)
        self.close_connection = True
        return True

    def serve(self, method):
        m = self.mock
        try:
            parts = urlsplit(self.path)
            q = parse_qs(parts.query, keep_blank_values=True)
            if not self.authorised(method, parts.path, q):
                self.close_connection = True          # never read an unauthorised body: a huge or missing one cannot hold us
                return self.js({"error": "forbidden"}, 403)
            path = parts.path
            m.hits[path.split("?")[0] if path.startswith("/api/") else path.split("/")[1] if path != "/" else "/"] += 1
            if self.maybe_stall(path):
                return
            if path == "/":
                text = (HERE / "index.html").read_text("utf-8").replace("__STAGE_TOKEN__", self.token)
                return self.send(200, "text/html; charset=utf-8", text.encode(),
                                 {"Set-Cookie": f"stage_token={self.token}; Path=/; HttpOnly; SameSite=Strict"})
            if path.startswith("/static/"):
                rel = unquote(path[8:])
                f = (HERE / rel).resolve()
                kinds = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
                         ".html": "text/html; charset=utf-8", ".png": "image/png", ".svg": "image/svg+xml", ".webp": "image/webp"}
                if ".." in rel or f.parent not in (HERE, HERE / "figures") or f.suffix not in kinds or not f.is_file():
                    raise Reply(404, "not found")
                return self.send(200, kinds[f.suffix], f.read_bytes())
            if path.startswith("/thumb/"):
                rec = next((r for r in m.clips if r["id"] == path[7:]), None)
                if rec is None or rec["id"] in m.no_thumbs:
                    raise Reply(404, "not found")
                return self.send(200, "image/png", png(rec["hue"]), {"Cache-Control": "private, max-age=3600"})
            if path == "/monitor/figures.jpg":                        # drawn by tools/figures_tab.py, when somebody wants real pictures
                m.figures.watch()
                if getattr(m, "figures_jpg", None):
                    return self.send(200, "image/jpeg", m.figures_jpg)
            if path.startswith("/monitor/"):
                if not m.monitors or path[9:] not in ("output.jpg", "preview.jpg"):
                    raise Reply(404, "not found")
                return self.send(200, "image/png", png(int(m.beat * 20) % 360, 160, 100))
            if method == "GET" and path == "/api/meta":
                return self.js(m.meta())
            if method == "GET" and path == "/api/structure":
                rev, text = m.struct
                raw = q.get("rev", [""])[0]
                if raw and int(raw) == rev:
                    return self.js({"unchanged": True})
                return self.send(200, "application/json; charset=utf-8", text.encode())
            if method == "GET" and path == "/api/timeline":
                rev, text = m.timeline_structure()
                raw = q.get("rev", [""])[0]
                if raw and int(raw) == rev:
                    return self.js({"unchanged": True})
                return self.send(200, "application/json; charset=utf-8", text.encode())
            if method == "GET" and path == "/api/live":
                return self.js(m.live)
            if method == "GET" and path == "/api/looks":
                return self.js(m.looks_json())
            if method == "GET" and path.startswith("/api/looks/"):
                try:
                    return self.js(m.look_one(unquote(path[len("/api/looks/"):])))
                except Exception as ex:               # a stage.looks.LookError: unknown, damaged or bad id
                    raise Reply(404, str(ex)[:200])
            if method == "GET" and path == "/api/midi":
                return self.js(m.midi_api())
            if method == "GET" and path == "/api/lights":
                return self.js(dict(m.lights.api(), interfaces=["127.0.0.1", "192.168.1.20"]))
            if method == "GET" and path == "/api/lights/preview":
                m.lights_look()
                m.lights.watch()
                return self.js(m.lights.preview())
            if method == "GET" and path == "/api/scenes":                 # room scenes: the mock has none (the tests of the section use the real engine)
                return self.js(dict(scenes=[], on=None, back=0, before=None, says=[], busy="", look=None))
            if method == "GET" and path == "/api/figures":
                m.figures.watch()
                rev, text = m.figures.text
                return self.js({"unchanged": True}) if rev and q.get("rev", [""])[0] == rev else self.send(200, "application/json; charset=utf-8", text.encode())
            if method == "GET" and path == "/api/mapping":
                rev, text = m.mapping.api()
                raw = q.get("rev", [""])[0]
                if raw != "" and not raw.lstrip("-").isdigit():
                    raise Reply(400, "rev must be a whole number")
                if raw != "" and int(raw) == rev:
                    return self.js({"unchanged": True})
                return self.send(200, "application/json; charset=utf-8", text.encode())
            if method == "GET" and path == "/api/play":
                return self.js(m.play.api())
            if method == "GET" and path.startswith("/api/livehands/"):   # as stage/server.py
                if self.headers.get("X-Agent"):
                    raise Reply(403, "the hands' camera belongs to the person")
                if path == "/api/livehands/cameras":
                    return self.js(dict(cameras=[dict(number=0, name="Integrated Camera"), dict(number=1, name="A phone (Windows Virtual Camera)")]))
                if path == "/api/livehands/view":
                    return self.js(m.livehands.view())
                raise Reply(404, "no picture")
            if method == "GET" and path == "/api/check_picture.jpg":
                data = m.picture.image("webcam" if "what=webcam" in self.path else "map")
                return self.send(200, "image/jpeg", data) if data else self.js({"error": "no picture"}, 404)
            if method == "GET" and path == "/api/loopsets":
                from stage.bake.harvest import SCENES
                return self.js(dict(sets=m.loopsets, scenes=[dict(id=k, title=x["title"], beats=x["beats"], tags=list(x["tags"])) for k, x in SCENES.items()]))
            if method == "GET" and path == "/api/automap":
                rev, text = m.automap.api()
                return self.js({"unchanged": True}) if q.get("rev", [""])[0] == str(rev) else self.send(200, "application/json; charset=utf-8", text.encode())
            if method == "GET" and path == "/api/automap/photo.jpg":
                which = parse_qs(urlsplit(self.path).query).get("i", ["0"])[0]
                data = m.automap.photo(-1 if which == "room" else -2 if which == "unseen" else int(which))
                if data is None:
                    raise Reply(404, "no scan yet")
                return self.send(200, "image/jpeg", data)
            if method == "POST" and path == "/api/automap/view":        # as stage/server.py
                data = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                try:
                    m.automap.add_photo(data)
                except ValueError as ex:
                    return self.send(422, "application/json", json.dumps(dict(error=str(ex))).encode())
                return self.js(dict(ok=True))
            if method == "GET" and path.startswith("/api/objscan"):      # as stage/server.py; the mock's scan doubles every coordinate
                if path == "/api/objscan":
                    return self.js(dict(m.objscan, ok=True, trusted=0.9, stamp=1) if m.objscan else dict(ok=False))
                if m.objscan is None:
                    raise Reply(404, "no scan")
                if path == "/api/objscan/photo.jpg":
                    return self.send(200, "image/png", png(200, m.objscan["photo"][0] // 4, m.objscan["photo"][1] // 4))
                if path == "/api/objscan/lookup":
                    try:
                        x, y = float(q.get("x", [""])[0]), float(q.get("y", [""])[0])
                    except ValueError:
                        raise Reply(400, "x and y must be numbers")
                    if x < 20:
                        return self.js(dict(ok=False, error="that spot is on an edge (part of it is the object, part what is behind)"))
                    return self.js(dict(ok=True, x=2 * x, y=2 * y, spread=0.5, n=49))
                raise Reply(404, "not found")
            if method == "GET" and path == "/api/model_points":
                name = q.get("model", [""])[0]
                if not re.fullmatch(r"model:[A-Za-z0-9_\-]{1,64}", name):
                    raise Reply(400, "model must be a 3D model's id, like model:box")
                got = m.model_points(name)
                if got is None:
                    raise Reply(404, "no such model")
                return self.js(got)
            if path.startswith("/api/obs") and m.obs_broken:
                raise Reply(404, "not found")
            if method == "GET" and path == "/api/obs":
                return self.js(dict(m.obs))
            if method == "GET" and path == "/api/anchors":
                one = q.get("model", [None])[0]
                if one is None:
                    return self.js(dict(models=[m.anchor_row(x["name"]) for x in m.models], status=m.live["anchors"]))
                name = one[len("model:"):] if one.startswith("model:") else one
                if not any(x["name"] == name for x in m.models):
                    raise Reply(404, "anchors: model must be a 3D model in the models folder")
                return self.js(dict(m.anchor_row(name, full=True), views=list("ABCDEF"), size=384))
            if method == "GET" and path == "/api/anchor_view":
                return self.send(200, "image/png", png(200 + 20 * "ABCDEF".find(q.get("side", ["A"])[0]), 384, 384))
            if method == "GET" and path == "/api/anchor_pick":
                x, y = float(q.get("x", ["0"])[0]), float(q.get("y", ["0"])[0])
                if not (40 <= x <= 344 and 40 <= y <= 344):
                    return self.js(dict(ok=False, error="that place is not on the model"))
                return self.js(dict(ok=True, point=[round((x - 192) / 192, 4), round((192 - y) / 192, 4), 0.5]))
            if method == "GET" and path == "/api/models":
                from stage import meshes
                return self.js(dict(models=[dict(x) for x in m.models] + meshes.list_models(m.mapping.objcal.models_dir)))
            if method == "GET" and path == "/api/fonts":
                return self.js(dict(fonts=["Montserrat", "Montserrat Bold", "Montserrat Black", "Bebas Neue", "Arial"],
                                    bundled=["Montserrat", "Montserrat Bold", "Montserrat Black", "Bebas Neue"], default="Montserrat Bold"))
            if method == "GET" and path == "/api/isf":
                return self.js(dict(getattr(m, "isf", None) or dict(folder="isf", shaders=[], issues=[])))
            if method == "GET" and path == "/api/sources":
                return self.js(dict(sources=m.list_sources(cameras=q.get("cameras", [""])[0] == "1")))
            if method == "GET" and path == "/api/audio/devices":
                return self.js(dict(devices=[dict(d) for d in m.audio_devices], current=dict(m.audio_input), sidechain=dict(m.sidechain_input)))
            if method == "GET" and path == "/api/recordings":
                return self.js(dict(recordings=[dict(r) for r in m.recordings[:20]]))
            if method == "GET" and path == "/api/assistant":
                return self.js(m.assistant.state())
            if method == "GET" and path == "/api/pairing":
                return self.js(m.pairing.snapshot("127.0.0.1", self.server.server_address[1]))
            if method == "GET" and path == "/api/lean":
                return self.js(dict(summary=dict(active=False, preset="off", tier="standard"), features={}, items={}, runnable={}))
            if method == "GET" and path == "/api/library":
                clips, total = m.search(q)
                return self.js(dict(clips=clips, total=total))
            if method == "GET" and path == "/api/tags":
                return self.js(m.tags())
            if method == "GET" and path == "/api/library/imports":
                return self.js(dict(jobs=m.jobs_json()))
            if method == "GET" and path == "/api/library/vision/beatmap":
                m.vision_calls.append(("beatmap", dict(q)))
                bpm = float(q.get("bpm", ["0"])[0] or 0) or m.vision_bpm
                pts = []
                for f, lab, kind, st in ((14, "opens", "reveal", 0.9), (47, "flash", "impact", 0.8), (83, "turns", "transition", 0.7), (121, "peaks", "peak", 0.85)):
                    pos = f / 24.0 * bpm / 60.0
                    snap = round(pos)
                    pts.append(dict(frame=f, t=round(f / 24.0, 4), beat_pos=round(pos, 4), snap_beat=float(snap), residual_ms=round((pos - snap) * 60000.0 / bpm, 2),
                                    label=lab, kind=kind, strength=st))
                return self.js(dict(beatmap=dict(method="beatmap-v1", source="vision", backend="agy", bpm=bpm, beats=int(round(bpm * 168 / 24 / 60)), offset_beats=0.0,
                                                 confirmed=False, points=pts, tempo=dict(beats=19, bpm=m.vision_bpm, confidence=0.82, points=4, usable=True,
                                                 reason="the tempo was replaced by the one the key points sit on")),
                                    tempo=dict(bpm=m.vision_bpm, beats=19, bpm_source="key-points", bpm_entered=158.15, beats_entered=22, frames=168, fps=24.0)))
            if method == "GET" and path == "/api/library/vision/strip":
                return self.send(200, "image/png", png(120, 960, 96))
            if method == "GET" and path == "/api/library/vision":
                now = time.monotonic()
                out = []
                for j in reversed(m.vision_jobs):
                    el = now - j["t0"]
                    st = "queued" if el < m.vision_steps[0] else ("running" if el < sum(m.vision_steps) else "done")
                    out.append(dict(id=j["id"], clip=j["clip"], backend=j["backend"], state=st, status="ok" if st == "done" else None,
                                    step="asking Gemini through agy (this takes a minute or two)" if j["backend"] != "local" else "asking the local model",
                                    events=5 if st == "done" else 0, title="", note="", seconds=round(el, 1)))
                return self.js(dict(jobs=out, shown=None))
            if method == "POST" and path == "/api/library/import":
                return self.do_import(m, q)
            if method == "GET" and path == "/api/library/starter":
                if q.get("manifest", [""])[0] == "1":
                    try:
                        return self.js(m.starter_manifest())
                    except Reply as r:
                        return self.js(dict(error=r.message, offline=True), r.status)
                return self.js(m.starter_json())
            if method == "GET" and path == "/api/welcome":
                return self.js(dict(pending=m.welcome_pending))
            if method == "GET" and path == "/api/library/status":
                return self.js(dict(m.scan))
            if method == "POST":
                n = self.headers.get("Content-Length", "")
                if not n.isdigit():
                    raise Reply(411, "a valid Content-Length is required")
                if int(n) > BODY_MAX:
                    raise Reply(413, "body too large")
                body = self.rfile.read(int(n))
                agent = self.headers.get("X-Agent")
                try:
                    said = json.loads(self.headers.get("X-Agent-Info") or "null")
                except ValueError:
                    said = None
                if agent:
                    m.senders.append(dict(path=path, agent=agent, info=said))
                    del m.senders[:-200]
                if path == "/api/obs":
                    if agent:
                        raise Reply(403, "the session log belongs to the human: an agent cannot switch it or delete it")
                    d = json.loads(body.decode())
                    if not isinstance(d, dict) or not d or any(k not in ("on", "thumbs") or not isinstance(v, bool) for k, v in d.items()):
                        raise Reply(400, "expected {on: true | false} and / or {thumbs: true | false}")
                    m.obs.update(d)
                    return self.js(dict(m.obs))
                if path == "/api/obs/event":
                    if not agent:
                        raise Reply(403, "only an agent's own server reports here")
                    d = json.loads(body.decode())
                    if not isinstance(d, dict) or d.get("kind") != "refused":
                        raise Reply(400, "kind must be refused")
                    m.obs_events.append(dict(body=d, info=said))
                    del m.obs_events[:-200]
                    return self.js(dict(ok=True))
                if path == "/api/cmd":
                    cmds = json.loads(body.decode())
                    if not isinstance(cmds, list) or len(cmds) > COMMANDS_MAX:
                        raise Reply(400, "body must be a JSON array of at most 64 commands")
                    for c in cmds:
                        if not isinstance(c, dict) or not isinstance(c.get("cmd"), str):
                            raise Reply(400, "every command must be an object with a text 'cmd'")
                    if not self.quiet:
                        for c in cmds:
                            print("cmd", json.dumps(c, separators=(",", ":")), flush=True)
                    who = "agent" if self.headers.get("X-Agent") else "panel" if self.headers.get("X-Stage-Client") == "panel" else "http"
                    return self.js(dict(ok=True, ids=[m.submit(c, who) for c in cmds]))
                if path.startswith("/api/assistant/"):
                    d = json.loads(body.decode())
                    if not isinstance(d, dict):
                        raise Reply(400, "body must be a JSON object")
                    return self.js(m.assistant.route(path[len("/api/assistant/"):], d))
                if path == "/api/pairing/overlay":
                    d = json.loads(body.decode())
                    if not isinstance(d, dict):
                        raise Reply(400, "body must be a JSON object")
                    if d.get("toggle") is True:
                        state = m.pairing.toggle_overlay()
                    elif "on" in d:
                        if not isinstance(d["on"], bool):
                            raise Reply(400, "on must be true or false")
                        state = m.pairing.set_overlay(d["on"])
                    else:
                        raise Reply(400, "expected {'on': true|false} or {'toggle': true}")
                    return self.js(dict(ok=True, overlay=state))
                if path == "/api/pairing/rotate":
                    if body:
                        d = json.loads(body.decode())
                        if not isinstance(d, dict):
                            raise Reply(400, "body must be a JSON object")
                    with m.lock:
                        new_tok = secrets.token_urlsafe(24)
                        type(self).token = new_tok
                        m.pairing.bump_version()
                    snap = m.pairing.snapshot("127.0.0.1", self.server.server_address[1])
                    payload = json.dumps(dict(ok=True, token=new_tok, token_version=snap["token_version"],
                                              display_url=snap["display_url"]), separators=(",", ":")).encode("utf-8")
                    return self.send(200, "application/json; charset=utf-8", payload,
                                     {"Set-Cookie": f"stage_token={new_tok}; Path=/; HttpOnly; SameSite=Strict"})
                if path == "/api/library/imports/cancel":
                    d = json.loads(body.decode())
                    for j in m.imports:
                        if j["id"] == d.get("job") and j["state"] in ("uploading", "queued", "running"):
                            j["state"] = "cancelled"
                    return self.js(dict(ok=True))
                if path == "/api/library/vision/beatmap/edit":
                    d = json.loads(body.decode())
                    m.vision_calls.append(("edit", d))
                    return self.js(dict(ok=True, beatmap=dict(points=d.get("points", [])), tempo={}))
                if path == "/api/library/vision/restore":
                    m.vision_calls.append(("restore", json.loads(body.decode())))
                    return self.js(dict(ok=True, restored=True))
                if path == "/api/library/vision/analyse":
                    d = json.loads(body.decode())
                    if d.get("backend") in ("agy", "both") and d.get("confirm_external") is not True:
                        return self.js(dict(error="the agy backend sends the clip's frames to an external service: confirm_external is required"), 403)
                    m.vision_jobs.append(dict(id=len(m.vision_jobs) + 1, clip=d.get("clip"), backend=d.get("backend"),
                                              confirm_external=d.get("confirm_external"), t0=time.monotonic()))
                    return self.js(dict(ok=True, job=len(m.vision_jobs)))
                if path == "/api/library/starter/start":
                    m.starter_start(json.loads(body.decode("utf-8")) if body else {})
                    return self.js(dict(ok=True))
                if path == "/api/library/starter/cancel":
                    m.starter_stop = True
                    return self.js(dict(ok=True))
                if path == "/api/welcome/done":
                    m.welcome_pending = False
                    return self.js(dict(ok=True))
                if path == "/api/library/rescan":
                    m.start_scan()
                    return self.js(dict(ok=True, running=True))
                if path == "/api/library/user":
                    d = json.loads(body.decode())
                    rec = next((r for r in m.clips if r["id"] == d.get("clip_id")), None)
                    if rec is None:
                        raise Reply(404, "no such clip")
                    if d.get("stars") is not None:
                        rec["stars"] = max(0, min(MAX_STARS, int(d["stars"])))
                    return self.js(dict(clip={k: v for k, v in rec.items() if k != "hue"}))
            raise Reply(404, "not found")
        except Reply as r:
            self.js({"error": r.message}, r.status)
        except (ValueError, UnicodeDecodeError) as ex:
            self.js({"error": str(ex)[:100]}, 400)
        except (BrokenPipeError, ConnectionError):
            self.close_connection = True


class Httpd(ThreadingHTTPServer):
    """socketserver listens with a backlog of 5. The panel's page is some forty module files, each a new connection (every
    answer closes it), and a browser opens several at once; on Windows the ones past the backlog are refused or wait a SYN
    retry (0.5 to 1.5 s), and one refused module leaves the page empty for good. The real server (stage/server.py) listens
    with 64; so does the mock."""
    request_queue_size = 64
    daemon_threads = True


def serve(port=0, token="dev-token", silent=False, monitors=False, quiet=True, stall_after=None):
    """Start the mock. Returns (httpd, mock, stop). Used by the tests and by main()."""
    mock = Mock(silent=silent, monitors=monitors)
    mock.stall_after = stall_after
    handler = type("H", (Handler,), dict(mock=mock, token=token, quiet=quiet))
    httpd = Httpd(("127.0.0.1", port), handler)
    running = threading.Event()
    running.set()

    def loop():
        while running.is_set():
            try:
                mock.frame()
            except Exception as ex:
                mock.err(0, "frame", ex)
            time.sleep(1 / 60)
    threading.Thread(target=loop, daemon=True).start()
    threading.Thread(target=httpd.serve_forever, kwargs=dict(poll_interval=0.1), daemon=True).start()

    def stop():
        running.clear()
        httpd.shutdown()
        httpd.server_close()
        mock.lights.close()
        mock.mapping.flush()
        try:
            mock._map_dir.cleanup()
        except OSError:
            pass
    return httpd, mock, stop


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8771)
    ap.add_argument("--token", default="dev-token")
    ap.add_argument("--silent", action="store_true", help="fake input with no sound (shows the NO SOUND state)")
    ap.add_argument("--monitors", action="store_true", help="serve fake monitor frames (default: 404, like no renderer)")
    ap.add_argument("--stall-after", type=int, default=None, metavar="N", help="after N API requests, hang every further request (a half-open connection)")
    ap.add_argument("--quiet", action="store_true", help="do not print every command")
    a = ap.parse_args()
    httpd, mock, stop = serve(a.port, a.token, a.silent, a.monitors, a.quiet, a.stall_after)
    print(f"Stage dev server: http://127.0.0.1:{httpd.server_address[1]}/?k={a.token}", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        stop()


if __name__ == "__main__":
    main()
