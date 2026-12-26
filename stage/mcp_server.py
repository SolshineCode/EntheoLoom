"""EntheoLoom Stage as an MCP server: any AI agent can see and play one or many running Stage instances.

    python -m stage.mcp --stage main=http://127.0.0.1:8770#TOKEN            stdio (Claude Code, Claude Desktop, Hermes, agy)
    python -m stage.mcp --stage a=http://10.0.0.5:8770#T1 --stage b=http://10.0.0.6:8770#T2 --fleet "side screens=a,b"
    python -m stage.mcp --local --token=TOKEN                               the Stage running on this machine
    python -m stage.mcp --config stages.json --http 8790                     streamable HTTP on 127.0.0.1:8790/mcp (bearer token)

The server is a thin client of Stage's own HTTP API (stage/server.py, DESIGN.md): `/api/live`, `/api/structure`,
`/api/library`, `/api/looks`, `POST /api/cmd`, `/monitor/output.jpg` and `/monitor/preview.jpg`, with the panel's
`X-Token`. It never touches the engine directly and holds no state of the show.

Safety, in one place (`Hub.prepare`):
  * every command goes through the assistant's allowlist and validators (`stage.assistant.check_command`): no settings,
    OSC, recording, mapping or show-file commands, and never `comp/master`;
  * the co-pilot rule (`stage.assistant.next_refusal`, shared with the assistant's Do mode): by default an agent works
    in PREVIEW / NEXT only. Cueing is always allowed; edits are sent with `adjust: "next"`; anything that changes the
    output or the show at once (GO, launches, cancel, tempo, undo, comp controls, decks, the Full show, and any edit of a
    clip that is not playing, which the engine applies to the grid at once) needs the stage's `allow_live` flag. The one
    exception: an empty cell may be filled, since that shows nothing until a human launches it;
  * a live source goes into a cell only if the Stage lists it now and it is usable; a camera (anything but a Spout
    sender) needs the stage's `allow_camera` flag as well, also to cue a cell that already holds one;
  * BLACKOUT and FREEZE are reachable only through `stage_safety`, and only on a stage started with `allow_safety`;
  * `--http` asks for a bearer token on every request, binds to this computer unless `--allow-remote` is given, and
    keeps the SDK's Host / Origin checks on;
  * a per-stage rate limit (commands per minute);
  * every failure is a tool error with a plain reason, never a crash of the server.

The Stage's session log (stage/obs.py) records what an agent does. This server says who it is with every command (the
`X-Agent-Info` header: this server's name and version, the tool, the stage, and the name the MCP client gave when it
connected, or null) and reports the commands it refuses by itself to `POST /api/obs/event`, so a refusal is in the
log too. No tool reads, switches or deletes the log: that belongs to the human.

These limits bind what goes through this server. The server holds the panel token, so an agent that can also run
shell commands or read files on the same computer could reach the panel directly (see docs/AGENTS.md).

The MCP SDK is imported only by `build_server()`, so the Hub (all the logic) is usable and testable without it.
"""
import argparse
import collections
import hmac
import io
import json
import math
import os
import re
import secrets
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import assistant as _as
from . import showpilot as _sp
from . import themedesk as _td

SERVER_NAME, VERSION = "entheoloom-stage", "1"   # what this server calls itself in the Stage's session log
PER_MINUTE = 120                       # commands per minute per stage (the assistant's own budget)
HTTP_TIMEOUT_S = 3.0
SETTLE_S = 0.6                         # how long a tool waits to see its commands land before answering
CONFIG_ENV, STAGES_ENV, TOKEN_ENV = "ENTHEOLOOM_MCP_CONFIG", "ENTHEOLOOM_STAGES", "ENTHEOLOOM_TOKEN"
HTTP_TOKEN_ENV = "ENTHEOLOOM_MCP_TOKEN"   # the bearer token of --http (not a panel token)
HTTP_TOKEN_MIN = 16
LOOPBACK = ("127.0.0.1", "localhost", "::1")
SPOUT_PREFIX = "live:spout:"              # the only live sources an agent may use without the camera grant
GRANTS = ("live", "safety", "camera", "mapping")
RUN_FILE = "entheoloom.run.json"
DARK = 0.001                           # master at or below this is "dark" (stage.safety.DARK)
LOOK_WHICH = ("output", "preview", "both")
SAFETY_ACTIONS = ("blackout_on", "blackout_off", "freeze_on", "freeze_off")
FLY_ACTIONS = ("state", "on", "off", "mode", "move", "stop", "reset", "idle")     # stage_fly (stage.humanfly)
ANCHOR_ACTIONS = ("state", "place", "find", "set", "clear")                       # stage_anchors (stage.anchors)
THEME_ACTIONS = ("state", "plan", "set", "start", "stop", "skip", "back", "hold", "release", "reorder", "record")   # stage_theme (stage.themedesk)
FIGURE_ACTIONS = ("state", "say", "change", "drop", "set")                       # stage_figures (stage.play.desk)
THEME_PLAN_WAIT_S = 20.0             # how long stage_theme waits for a storyboard before it says "still planning"
THEME_POLL_S = 0.25            # ...looking at the stage's theme state this often
# Commands an agent may always send: they only touch the PREVIEW (the cue) or what the panel shows. `cancel` and
# `adjust_discard` are not here: they also drop launches and NEXT edits the human made.
PREVIEW_CMDS = _as.CUE_CMDS
_CELL_CMDS = ("slot_clear", "slot_from_library", "slot_from_generator", "slot_from_model", "slot_from_source", "slot_skin", "slot_scene", "slot_morph", "slot_text", "slot_opts", "slot_motion",
              "slot_randomize_gen", "slot_gen_preset")
_FILL_CMDS = ("slot_from_library", "slot_from_generator", "slot_from_model", "slot_from_source")     # a preview-only agent may use these on an EMPTY cell
_CELL_PATH = re.compile(r"clip/(\d+)/(\d+)/(\d+)(?:/|\Z)")
TOOLS = ("stage_list", "stage_state", "stage_look", "stage_controls", "stage_library_search", "stage_cue", "stage_go",
         "stage_set", "stage_command", "stage_showpilot", "stage_theme", "stage_figures", "stage_fly", "stage_hands", "stage_hands_play", "stage_check", "stage_anchors", "stage_loops", "stage_safety", "stage_broadcast")
MANUAL_SECTIONS = {"paths": "CONTROL PATHS", "commands": "COMMANDS", "effects": "EFFECTS", "generators": "GENERATORS",
                   "motions": "MOTIONS", "selections": "SELECTIONS", "timeline": "TIMELINE", "blends": "BLENDS",
                   "drivers": "DRIVERS", "examples": "EXAMPLES"}

INSTRUCTIONS = (
    "EntheoLoom Stage is a live VJ instrument: loops sit in a grid of layers (rows) by columns (scenes); the output "
    "is what the audience sees, the PREVIEW is what GO will launch next. You are a co-pilot. Read the room with "
    "stage_state and stage_look, propose by cueing (stage_cue) and by editing NEXT (stage_set, stage_command), and let "
    "the human press GO unless this stage allows you to act live. Layers, columns and decks count from 0 (the panel "
    "shows them from 1). Change little at a time; never fight the human's own moves.")


def _figure_words():
    """The words of stage_figures, from the program itself (stage.play.words); without OpenCV or numpy the tool still says something true."""
    try:
        from .play.words import manual
        return manual()
    except Exception:                                                  # noqa: BLE001
        return "Example: When the bass drops the fairy hides behind the biggest plant, and it trembles."


class StageError(Exception):
    """A refusal or failure meant for the agent, as a tool error. `category` says what kind of refusal it is, for the
    Stage's session log: "invalid" (the command itself is not allowed or malformed), "permission" (this stage does not
    let agents do it: PREVIEW-only, no camera), "safety", "rate_limit"."""

    def __init__(self, *a, category=None):
        super().__init__(*a)
        self.category = category


# ------------------------------------------------------------------------------------------------ configuration
class Stage:
    """One Stage instance: where it is, its panel token and what an agent may do on it."""

    def __init__(self, name, url, token="", allow_live=False, allow_safety=False, per_minute=PER_MINUTE, allow_camera=False,
                 allow_mapping=False):
        name = str(name).strip()
        if not re.fullmatch(r"[A-Za-z0-9_.\- ]{1,40}", name):
            raise ValueError(f"stage name {name[:40]!r}: use letters, digits, space, _ . - (at most 40)")
        url = str(url).strip().rstrip("/")
        if not re.match(r"https?://[^/\s]+\Z", url):
            raise ValueError(f"stage {name}: url must look like http://host:port, got {url[:80]!r}")
        self.name, self.url, self.token = name, url, str(token or "")
        self.allow_live, self.allow_safety, self.allow_camera = bool(allow_live), bool(allow_safety), bool(allow_camera)
        self.allow_mapping = bool(allow_mapping)     # `objcal` only: calibrating a real object. Never `surf`
        self.per_minute = int(per_minute)
        self._sent = collections.deque()
        self._lock = threading.Lock()
        self._struct = (None, None)                  # (revision, parsed structure)
        self._palette = (0.0, None)                  # (time, palette dict)

    def public(self):
        return dict(name=self.name, url=self.url, allow_live=self.allow_live, allow_safety=self.allow_safety,
                    allow_camera=self.allow_camera, allow_mapping=self.allow_mapping, per_minute=self.per_minute)

    def rights(self):
        return (("live+preview" if self.allow_live else "preview only") + (", safety" if self.allow_safety else "")
                + (", cameras" if self.allow_camera else "") + (", object calibration (mapping)" if self.allow_mapping else ""))


def parse_stage_spec(spec):
    """`name=http://host:port#token` (token optional). Flags may follow the token: `#token!live!safety!camera!mapping`."""
    if "=" not in spec:
        raise ValueError(f"--stage {spec[:60]!r}: expected name=url#token")
    name, rest = spec.split("=", 1)
    url, _, tail = rest.partition("#")
    parts = tail.split("!")
    flags = {p.strip().lower() for p in parts[1:]}
    unknown = flags - set(GRANTS)
    if unknown:
        raise ValueError(f"--stage {name}: unknown flag(s) {', '.join(sorted(unknown))} (use !live, !safety, !camera and !mapping)")
    return Stage(name, url, parts[0], allow_live="live" in flags, allow_safety="safety" in flags, allow_camera="camera" in flags,
                 allow_mapping="mapping" in flags)


def discover_local(state_dir, token, name="local"):
    """The Stage that `entheoloom play` left a note about in `state_dir` (entheoloom.run.json), or None. Only reads the
    note: nothing is contacted."""
    try:
        d = json.loads((Path(state_dir) / RUN_FILE).read_text(encoding="utf-8"))
        port = int(d["port"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    host = str(d.get("host") or "127.0.0.1")
    host = "127.0.0.1" if host in ("0.0.0.0", "", "::") else host
    return Stage(name, f"http://{host}:{port}", token)


# ------------------------------------------------------------------------------------------------ palette
HANDS_ACTIONS = ("state", "ask", "off", "mode", "mudra", "gesture", "record", "stop_record", "play", "stop")      # stage_hands (stage.livehands)


def palette_from_image(data, n=5):
    """Dominant colours of an image (bytes of a JPEG or PNG): {colors: [{hex, share}], brightness, warmth}, largest share
    first. Cheap (the picture is shrunk to 64 px first). None when Pillow is missing or the bytes are not an image."""
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        im = Image.open(io.BytesIO(data)).convert("RGB")
        im.thumbnail((64, 64))
        q = im.quantize(colors=max(1, min(int(n), 16)), method=Image.Quantize.MEDIANCUT)
        pal = q.getpalette() or []
        counts = sorted(q.getcolors() or [], reverse=True)
    except Exception:
        return None
    total = float(sum(c for c, _ in counts)) or 1.0
    colors, merged = [], collections.OrderedDict()
    for count, idx in counts:
        r, g, b = pal[idx * 3: idx * 3 + 3]
        key = "#%02x%02x%02x" % (r, g, b)
        merged[key] = merged.get(key, 0) + count
    for key, count in merged.items():
        colors.append(dict(hex=key, share=round(count / total, 3)))
    from PIL import ImageStat
    r, g, b = ImageStat.Stat(im).mean[:3]
    lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
    warm = (r - b) / 255.0
    return dict(colors=colors[:n], brightness=round(lum, 3), warmth=round(warm, 3))


# ------------------------------------------------------------------------------------------------ the hub
class Hub:
    """Every tool's logic, over one or more Stage instances. Methods return text (or (text, images)) or raise
    StageError. Thread safe: tools may run on worker threads."""

    def __init__(self, stages, fleets=None, now=time.monotonic, settle_s=SETTLE_S, timeout_s=HTTP_TIMEOUT_S):
        self.stages = collections.OrderedDict()
        for s in stages:
            if s.name in self.stages:
                raise ValueError(f"two stages are called {s.name!r}")
            self.stages[s.name] = s
        self.fleets = collections.OrderedDict()
        for fname, members in (fleets or {}).items():
            members = [m.strip() for m in members if m.strip()]
            missing = [m for m in members if m not in self.stages]
            if missing or not members:
                raise ValueError(f"fleet {fname!r}: no stage called {', '.join(missing) or '(empty)'}")
            if fname in self.stages:
                raise ValueError(f"fleet {fname!r} has the name of a stage")
            self.fleets[str(fname)] = members
        self._now, self.settle_s, self.timeout_s = now, settle_s, timeout_s
        self._manual = None
        self._timers = []
        self._late, self._late_lock = [], threading.Lock()          # staggered sends that failed, told with the next answer
        self._who = threading.local()                                # the tool being run and the MCP client that asked, per thread

    # ---- who is asking (for the Stage's session log)
    def caller(self, tool=None, client=None):
        """Remember, for this thread, the tool being run and / or the MCP client that called it ({name, version} as it
        named itself when it connected). What is not given stays as it was."""
        if tool is not None:
            self._who.tool = str(tool)[:60]
        if client is not None:                                       # False: a client that gave no name
            self._who.client = client if isinstance(client, dict) else None

    def _info(self, s):
        return dict(server=SERVER_NAME, version=VERSION, tool=getattr(self._who, "tool", None), stage=s.name,
                    client=getattr(self._who, "client", None))

    def _refused(self, s, reason, commands=(), target=None, category=None):
        """Tell the stage's session log about a refusal this server made by itself (the command never reaches the
        stage otherwise), with its kind. Small: long texts are cut and at most about 2 KB of commands go along. Best
        effort: a stage that cannot take it changes nothing for the agent."""
        try:
            def short(v, depth=0):
                if isinstance(v, str):
                    return v if len(v) <= 200 else v[:200] + "..."
                if isinstance(v, dict) and depth < 4:
                    return {str(k)[:60]: short(x, depth + 1) for k, x in list(v.items())[:32]}
                if isinstance(v, (list, tuple)) and depth < 4:
                    return [short(x, depth + 1) for x in list(v)[:16]]
                return v if isinstance(v, (int, float, bool)) or v is None else str(v)[:60]
            cmds, used = [], 0
            for c in list(commands)[:64]:
                c = short(c) if isinstance(c, dict) else None
                size = len(json.dumps(c, default=str)) if c is not None else 0
                if c is None or used + size > 2048 or len(cmds) >= 16:
                    continue
                cmds.append(c)
                used += size
            cat = category or getattr(reason, "category", None) or "other"
            self._http(s, "/api/obs/event", dict(kind="refused", tool=getattr(self._who, "tool", None), reason=str(reason)[:400],
                                                 category=cat, target=target, commands=cmds))
        except Exception:
            pass

    # ---- plumbing
    def stage(self, name=None):
        if not self.stages:
            raise StageError("no stages are configured: start the server with --stage name=http://host:port#token")
        if name in (None, ""):
            return next(iter(self.stages.values()))
        s = self.stages.get(name)
        if s is None:
            raise StageError(f"no stage called {str(name)[:40]!r}; stages: {', '.join(self.stages)}")
        return s

    def resolve(self, targets):
        """Stage names from names of stages and fleets ("all" = every stage), in order, without repeats."""
        if isinstance(targets, str):
            targets = [targets]
        out = []
        for t in targets or ["all"]:
            names = list(self.stages) if t == "all" else self.fleets.get(t) or ([t] if t in self.stages else None)
            if names is None:
                raise StageError(f"no stage or fleet called {str(t)[:40]!r}; stages: {', '.join(self.stages)}; "
                                 f"fleets: {', '.join(self.fleets) or '(none)'}")
            out += [n for n in names if n not in out]
        return [self.stages[n] for n in out]

    def _open(self, req):
        return urllib.request.urlopen(req, timeout=self.timeout_s)

    def _http(self, s, path, body=None, raw=False):
        req = urllib.request.Request(s.url + path, method="GET" if body is None else "POST",
                                     data=None if body is None else json.dumps(body).encode("utf-8"),
                                     headers={"X-Token": s.token, "Content-Type": "application/json", "X-Agent": "mcp",
                                              "X-Agent-Info": json.dumps(self._info(s))})
        try:
            with self._open(req) as r:
                data = r.read()
                ctype = r.headers.get("Content-Type", "")
        except urllib.error.HTTPError as ex:
            try:
                msg = json.loads(ex.read().decode("utf-8")).get("error", "")
            except Exception:
                msg = ""
            if ex.code in (401, 403):
                raise StageError(f"stage {s.name}: the panel token was refused ({ex.code}); check the #token") from None
            raise StageError(f"stage {s.name}: {path.split('?')[0]} answered {ex.code} {msg}".strip()) from None
        except (urllib.error.URLError, OSError, ValueError) as ex:
            why = getattr(ex, "reason", ex)
            raise StageError(f"stage {s.name} is unreachable at {s.url} ({str(why)[:80]}); is Stage running?") from None
        if raw:
            return data, ctype
        try:
            return json.loads(data.decode("utf-8"))
        except ValueError:
            raise StageError(f"stage {s.name}: {path} did not answer JSON") from None

    def live(self, s):
        d = self._http(s, "/api/live")
        if not isinstance(d, dict):
            raise StageError(f"stage {s.name}: the live packet is not an object")
        return d

    def structure(self, s, live=None):
        rev = (live or {}).get("revision")
        with s._lock:
            have_rev, have = s._struct
        if have is not None and rev is not None and rev == have_rev:
            return have
        q = f"?rev={have_rev}" if have is not None and have_rev is not None else ""
        d = self._http(s, "/api/structure" + q)
        if isinstance(d, dict) and d.get("unchanged") and have is not None:
            return have
        if not isinstance(d, dict):
            return {}
        with s._lock:
            s._struct = (d.get("revision", rev), d)
        return d

    def _budget(self, s):
        t = self._now()
        with s._lock:
            while s._sent and t - s._sent[0] >= 60.0:
                s._sent.popleft()
            return s.per_minute - len(s._sent)

    def _send(self, s, cmds):
        """POST commands (already prepared). Returns their ids. Counts them against the rate limit."""
        if not cmds:
            return []
        left = self._budget(s)
        if left < len(cmds):
            why = (f"rate limit on stage {s.name}: at most {s.per_minute} commands per minute "
                   f"({max(0, left)} left now); slow down and try again shortly")
            self._refused(s, why, cmds, category="rate_limit")
            raise StageError(why, category="rate_limit")
        d = self._http(s, "/api/cmd", cmds)
        t = self._now()
        with s._lock:
            s._sent.extend([t] * len(cmds))
        ids = d.get("ids") if isinstance(d, dict) else None
        return ids if isinstance(ids, list) else []

    # ---- the co-pilot rule
    def prepare(self, s, raw, target="next", live=None):
        """One command, checked and made ready for stage `s`: the assistant's validators, the source and camera screen,
        then the LIVE / NEXT rule. Returns the command to send or raises StageError. A refusal is also reported to the
        stage's session log."""
        try:
            return self._prepare(s, raw, target, live)
        except StageError as ex:
            if ex.category is None:                              # past the validators: this stage does not let agents do it
                ex.category = "permission"
            self._refused(s, ex, [raw], target)
            raise

    def _prepare(self, s, raw, target="next", live=None):
        if not isinstance(raw, dict):
            raise StageError("a command must be an object like {\"cmd\": \"cue_cell\", ...}", category="invalid")
        if target not in _as.TARGETS:
            raise StageError("target must be next or live", category="invalid")
        if raw.get("cmd") == "objcal":
            return self._objcal(s, raw)
        try:
            c = _as.check_command(raw)
        except _as._Bad as ex:
            raise StageError(f"{str(raw.get('cmd'))[:32]}: {ex}", category="invalid") from None
        name = c["cmd"]
        if name in ("showpilot", "autopilot") and c.get("on") is False:
            return dict(cmd=name, on=False)                              # handing back control is always allowed, and nothing rides along
        if name == "humanfly":                                           # hands-on flying (stage.humanfly): no NEXT for it
            if c.get("on") is False:
                return dict(cmd=name, on=False)                          # giving the keys back is always allowed
            if set(c) == {"cmd", "stop"} and c["stop"] is True:
                return c                                                 # so is stopping a move where it is
            self._need_live(s, "humanfly (it moves the output at once and changes what the operator's keys do)")
            return c
        if name == "livehands":                                          # a person's own hands (stage.livehands): asking for the camera is always allowed
            if set(c) == {"cmd", "ask"}:
                return c
            self._need_live(s, "livehands (it changes the drawn hands, and what a person's gestures do, at once)")
            return c
        if name == "check_picture":                                      # stage.picturecheck: the Stage itself lets an agent start it only when a person has allowed that
            if set(c) - {"cmd", "do"} or c.get("do", "run") not in ("ask", "run", "stop"):
                raise StageError("check_picture: an agent may ask, run or stop. Putting the picture back is for a person, in the Mapping tab")
            return c
        if name == "slot_from_source":
            self._screen_source(s, c)
        if name in ("cue_cell", "cue_column", "cue_only") and not s.allow_camera:
            self._screen_cue(s, c, live)
        if name in PREVIEW_CMDS:
            return c
        why = _as.next_refusal(c)
        if why:
            self._need_live(s, f"{name} ({why})")
            return c
        if target == "live":
            self._need_live(s, f"{name} on LIVE")
            c["adjust"] = "live"
            return c
        if not s.allow_live:
            live = self.live(s) if live is None else live
            if "adjust" not in live:
                self._need_live(s, f"{name} (this Stage has no NEXT preview, so edits would be live)")
            cell = self._cell_of(c)
            if name in _FILL_CMDS and self._empty(s, live, cell):
                return c                                                  # filling an empty cell shows nothing: allowed, and not a NEXT edit
            if cell is not None and not self._playing(live, cell):
                self._need_live(s, f"{name} on deck {cell[0]} layer {cell[1]} column {cell[2]}: that clip is not playing, so "
                                   "there is no NEXT copy of it and the edit would change the show at once")
        c["adjust"] = "next"
        return c

    @staticmethod
    def _objcal(s, raw):
        """`objcal` (calibrating a real object: stage.mapping.objects) is the one mapping command an agent may send,
        and only on a stage with the mapping grant: its crosshairs show on the projector at once and `accept` rewrites
        the venue's mapping. Validated by the store's own validator; there is no NEXT for it."""
        if not s.allow_mapping:
            raise StageError(f"refused on stage {s.name}: calibrating an object puts crosshairs on the projector at once and "
                             "rewrites the venue's mapping, so it belongs to the operator (the Mapping view's Object card). "
                             "An agent may do it only on a stage started with the mapping grant (!mapping or --allow-mapping).")
        try:
            from .mapping.objects import validate_cmd
            c = validate_cmd(raw)
            if c["op"] in ("make", "face", "auto"):          # files, what the faces show, a minute of the processor: the operator's
                raise StageError(f"objcal: '{c['op']}' belongs to the operator (the Mapping view's Object card)")
            return c
        except ImportError:
            raise StageError("objcal: this MCP server runs without numpy, which checking a calibration command needs", category="other") from None
        except ValueError as ex:
            raise StageError(f"objcal: {ex}", category="invalid") from None

    @staticmethod
    def _cell_of(c):
        """(deck, layer, column) of the grid cell a command edits, or None (a layer, or no cell at all)."""
        if c["cmd"] in _CELL_CMDS:
            return (c.get("deck"), c.get("layer"), c.get("column"))
        for key in ("path", "target", "to"):
            m = _CELL_PATH.match(c[key]) if isinstance(c.get(key), str) else None
            if m:
                return tuple(int(x) for x in m.groups())
        return None

    def _empty(self, s, live, cell):
        """True when the show certainly has no clip in `cell` (so putting one there cannot change the output)."""
        deck, layer, column = cell
        decks = ((self.structure(s, live) or {}).get("comp") or {}).get("decks")
        if not all(isinstance(x, int) for x in cell) or not isinstance(decks, list) or not 0 <= deck < len(decks):
            return False
        slots = decks[deck].get("slots")
        return isinstance(slots, dict) and not slots.get(f"{layer}:{column}")

    @staticmethod
    def _playing(live, cell):
        p = ((live.get("transport") or {}).get("playing") or {}).get(str(cell[1])) or {}
        return list(p.get("cell") or ()) == [cell[0], cell[2]]

    def _screen_source(self, s, c):
        """slot_from_source: only a source this Stage lists now and can use (as the built-in assistant); a camera needs the
        camera grant, and only then are cameras asked for (listing them opens each device for a moment)."""
        sid = c["source_id"]
        camera = not sid.startswith(SPOUT_PREFIX)
        if camera and not s.allow_camera:
            raise StageError(f"refused on stage {s.name}: camera and capture sources belong to the human. Only Spout senders "
                             "the Stage lists may be used (or restart the server with the stage's camera flag).")
        d = self._http(s, "/api/sources" + ("?cameras=1" if camera else ""))
        rows = d.get("sources") if isinstance(d, dict) else None
        row = next((r for r in rows or [] if isinstance(r, dict) and r.get("id") == sid), None)
        if row is None:
            raise StageError(f"slot_from_source: stage {s.name} lists no such live source now")
        if not row.get("ok"):
            raise StageError("slot_from_source: that live source is not usable yet: " + str(row.get("reason") or "no picture")[:100])

    def _screen_cue(self, s, c, live=None):
        """Cueing opens a source for the PREVIEW, so a cell that holds a camera is not cued without the camera grant."""
        comp = (self.structure(s, live) or {}).get("comp") or {}
        decks = comp.get("decks") or []
        deck = c.get("deck")
        slots = (decks[deck].get("slots") or {}) if isinstance(deck, int) and 0 <= deck < len(decks) else {}
        for key, slot in slots.items():
            l, _, col = str(key).partition(":")
            cid = ((slot or {}).get("clip") or {}).get("id")
            if col == str(c.get("column")) and (c["cmd"] == "cue_column" or l == str(c.get("layer"))) \
                    and isinstance(cid, str) and cid.startswith("live:") and not cid.startswith(SPOUT_PREFIX):
                raise StageError(f"refused on stage {s.name}: layer {l} column {col} holds a camera, and cueing it would switch "
                                 "the camera on for the PREVIEW. Cameras belong to the human (or restart the server with "
                                 "the stage's camera flag).")

    def _need_live(self, s, what):
        if not s.allow_live:
            raise StageError(f"refused on stage {s.name}: {what}. This stage is PREVIEW-only for agents: cue and edit "
                             "NEXT, then ask the human to press GO (or restart the server with the stage's live flag).")

    def _late_note(self, text):
        """`text` plus, once, the staggered sends that failed since the last answer."""
        with self._late_lock:
            late, self._late = self._late, []
        return text if not late else text + "\nearlier staggered sends that FAILED: " + "; ".join(late)

    # ---- what changed
    @staticmethod
    def _cell_names(struct):
        comp = (struct or {}).get("comp") or {}
        names = {}
        for di, d in enumerate(comp.get("decks") or []):
            for key, slot in (d.get("slots") or {}).items():
                try:
                    l, c = (int(x) for x in str(key).split(":"))
                except ValueError:
                    continue
                names[(di, l, c)] = str((slot or {}).get("name") or ((slot or {}).get("clip") or {}).get("name") or "?")[:40]
        return names

    def _snap(self, live, struct, paths=()):
        tr = live.get("transport") or {}
        names = self._cell_names(struct)
        cued = ", ".join(f"layer {l}: column {v[1]} {names.get((v[0], int(l), v[1]), '')}".rstrip()
                         for l, v in sorted((tr.get("cued") or {}).items(), key=lambda kv: int(kv[0]))
                         if isinstance(v, (list, tuple)) and len(v) == 2) or "nothing"
        playing = ", ".join(f"layer {l}: {(p or {}).get('name') or '?'}"
                            for l, p in sorted((tr.get("playing") or {}).items(), key=lambda kv: int(kv[0]))) or "nothing"
        sp, sf, clk = live.get("showpilot") or {}, live.get("safety") or {}, live.get("clock") or {}
        vals = live.get("values") or {}
        nxt = live.get("values_next") or vals
        out = collections.OrderedDict(cued=cued, playing=playing, pending_next=(live.get("adjust") or {}).get("pending"),
                                      full_show=("on " + str(sp.get("style"))) if sp.get("on") else "off",
                                      blackout=bool(sf.get("blackout")), frozen=bool(sf.get("frozen")),
                                      bpm=round(float(clk.get("bpm") or 0), 1))
        for p in paths:
            out[f"live {p}"] = _fmt(vals.get(p))
            out[f"next {p}"] = _fmt(nxt.get(p))
        return out

    def _settle(self, s, ids, before, struct, paths):
        """Wait (briefly) for the commands to land; the 'what changed' line and any engine errors for our ids."""
        end = time.monotonic() + self.settle_s
        after, errors = before, []
        idset = set(ids)
        while True:
            try:
                live = self.live(s)
            except StageError:
                break
            after = self._snap(live, struct, paths)
            errors = [e for e in live.get("errors") or [] if isinstance(e, dict) and e.get("id") in idset]
            if errors or after != before or time.monotonic() >= end:
                break
            time.sleep(0.05)
        changes = [f"{k}: {before[k]} -> {after[k]}" for k in after if before.get(k) != after.get(k)]
        line = "what changed: " + ("; ".join(changes) if changes else "nothing visible yet (it may land on the next beat or bar)")
        if errors:
            line += "\nengine refused: " + "; ".join(f"{e.get('cmd')}: {str(e.get('error'))[:120]}" for e in errors)
        return line, bool(errors)

    def run(self, s, raws, target="next", paths=(), extra=None):
        """Prepare, send and report a list of commands on one stage."""
        live = self.live(s)
        cmds = [self.prepare(s, r, target, live) for r in raws]
        cmds += list(extra or [])
        struct = self.structure(s, live)
        paths = list(paths) + [c["path"] for c in cmds if isinstance(c.get("path"), str) and c["path"] not in paths]
        before = self._snap(live, struct, paths)
        ids = self._send(s, cmds)
        line, failed = self._settle(s, ids, before, struct, paths)
        sent = ", ".join(_brief_cmd(c) for c in cmds)
        return f"stage {s.name}: sent {sent}\n{line}", failed

    # ---- tools
    def tool_list(self):
        lines = []
        for s in self.stages.values():
            try:
                live = self.live(s)
                clk = live.get("clock") or {}
                status = f"up, {float(clk.get('bpm') or 0):.0f} bpm, {float(live.get('fps') or 0):.0f} fps"
            except StageError as ex:
                status = "DOWN: " + str(ex)
            lines.append(f"- {s.name} ({s.url}): {status}; agent may act: {s.rights()}")
        for f, members in self.fleets.items():
            lines.append(f"fleet {f}: {', '.join(members)}")
        return self._late_note("\n".join(lines) or "no stages configured")

    def state_dict(self, s, palette=True):
        live = self.live(s)
        struct = self.structure(s, live)
        clk, audio = live.get("clock") or {}, live.get("audio") or {}
        beat = float(clk.get("beat") or 0.0)
        tr = live.get("transport") or {}
        names = self._cell_names(struct)
        comp = (struct or {}).get("comp") or {}
        decks = comp.get("decks") or []
        deck = int(comp.get("deck") or 0)
        layers = comp.get("layers") or []
        vals = live.get("values") or {}
        per_layer = []
        for i, L in enumerate(layers):
            p = (tr.get("playing") or {}).get(str(i)) or {}
            q = (tr.get("cued") or {}).get(str(i))
            per_layer.append(dict(layer=i, name=L.get("name"), opacity=_fmt(vals.get(f"layer/{i}/opacity")),
                                  playing=p.get("name"), playing_cell=p.get("cell"),
                                  cued=names.get((q[0], i, q[1])) if isinstance(q, (list, tuple)) and len(q) == 2 else None,
                                  cued_cell=q, effects=[e.get("type") for e in L.get("effects") or []]))
        sp, sf = live.get("showpilot") or {}, live.get("safety") or {}
        warnings = []
        master = vals.get("comp/master")
        if isinstance(master, (int, float)) and master <= DARK:
            warnings.append("master is at 0: the output is dark")
        if sf.get("blackout"):
            warnings.append("BLACKOUT is on")
        if sf.get("frozen"):
            warnings.append("the output is FROZEN")
        if clk.get("paused"):
            warnings.append("the tempo is paused")
        if float(audio.get("silence") or 0) > 0.5 or float(audio.get("stale") or 0) > 0.5:
            warnings.append("no sound is coming in")
        if not (tr.get("playing") or {}):
            warnings.append("nothing is playing")
        if live.get("errors"):
            warnings.append(f"{len(live['errors'])} recent engine error(s)")
        lean = live.get("lean") if isinstance(live.get("lean"), dict) else None
        fps_warn_floor = 25
        if lean and lean.get("active"):
            cap = (lean.get("budgets") or {}).get("fps_cap")
            if isinstance(cap, (int, float)) and cap > 0:
                fps_warn_floor = max(15, int(cap * 0.75))
            mem = lean.get("memory")
            if isinstance(mem, dict) and mem.get("state") in ("warn", "over"):
                warnings.append(str(mem.get("detail") or f"memory {mem.get('state')}"))
        if 0 < float(live.get("fps") or 60) < fps_warn_floor:
            warnings.append(f"low frame rate ({float(live['fps']):.0f} fps)")
        energy = float(sp.get("energy") or 0.0) if sp.get("on") else float(audio.get("level") or 0.0)
        out = collections.OrderedDict(
            stage=s.name, bpm=round(float(clk.get("bpm") or 0), 2), beat=round(beat, 2),
            bar=int(beat // 4) + 1, beat_in_bar=int(beat % 4) + 1, phrase=int(beat // 16) + 1,
            phrase_phase=round(float(clk.get("phrase_phase") or (beat % 16) / 16), 3), energy=round(energy, 3),
            sound={k: round(float(audio.get(k) or 0), 3) for k in ("level", "low", "mid", "high", "kick", "snare", "hat")},
            deck=deck, decks=len(decks), columns=(decks[deck].get("columns") if deck < len(decks) else None),
            layers=per_layer, live_column=tr.get("live_column"),
            next_pending=(live.get("adjust") or {}).get("pending"), next_available="adjust" in live,
            full_show=dict(on=bool(sp.get("on")), style=sp.get("style"), phase=sp.get("phase"),
                           next_change_in_bars=sp.get("next_change_in_bars")),
            autopilot=bool((live.get("autopilot") or {}).get("on")), master=_fmt(master),
            blackout=bool(sf.get("blackout")), frozen=bool(sf.get("frozen")), warnings=warnings,
            agent_may=s.rights())
        ln = live.get("link") or {}
        if ln.get("enabled"):                        # Ableton Link (stage.ableton_link): read only for agents
            out["ableton_link"] = {k: ln.get(k) for k in ("state", "peers", "tempo", "in_time", "leads")}
        if lean is not None:
            out["lean"] = lean
        facing = (live.get("mapping") or {}).get("facing")
        if facing:                                   # solid things in the room: which way they look (stage.mapping.facing); faces and hands belong towards the audience
            out["facing"] = facing
        hf = live.get("humanfly") or {}                # hands-on flying (stage.humanfly): while a human has the controls, leave that model's camera and pose alone
        out["fly_by_hand"] = dict(on=bool(hf.get("on")), mode=hf.get("mode") or "camera", human_has_controls=bool(hf.get("active")),
                                  target=hf.get("target"), idle_s=hf.get("idle_s"))
        lh = live.get("livehands") or {}               # a person's hands seen by a camera (stage.livehands): words and numbers, never a picture
        if lh.get("available"):
            out["hands"] = dict(camera_on=bool(lh.get("on")), mode=lh.get("mode"), person_has_hands=bool(lh.get("person_has_hands")),
                                **{k: (h.get("gesture") if (h := (lh.get("hands") or {}).get(k) or {}).get("seen") else None) for k in ("left", "right")})
        flying = (live.get("health") or {}).get("flying")
        if flying:                                   # models being flown through: where in the segment the camera is (0..1)
            out["flying"] = flying
        speed = (live.get("health") or {}).get("cpu_speed")
        if isinstance(speed, (int, float)) and not isinstance(speed, bool) and speed > 0:
            out["cpu_speed"] = speed                 # the processor's speed, 1 nominal
            if (live.get("health") or {}).get("cpu_held") is True:
                out["cpu_held"] = True               # the Stage says the computer is holding it back (safety.HELD_BACK)
        if palette:
            out["palette"] = self.palette(s)
        return out

    def _picture(self, s, name, wait=2.0):
        """One monitor thumbnail. Stage makes them only while someone asks (the first request primes it and answers
        404), so a missing picture is asked for again for up to `wait` seconds."""
        end = time.monotonic() + wait
        while True:
            try:
                return self._http(s, f"/monitor/{name}.jpg", raw=True)
            except StageError as ex:
                if "404" not in str(ex) or time.monotonic() >= end:
                    raise
                time.sleep(0.25)

    def palette(self, s, max_age=1.0):
        with s._lock:
            t, p = s._palette
        if p is not None and time.monotonic() - t < max_age:
            return p
        try:
            data, _ = self._picture(s, "output", wait=0.6)
        except StageError:
            return None
        p = palette_from_image(data)
        with s._lock:
            s._palette = (time.monotonic(), p)
        return p

    def tool_state(self, stage=None, fmt="text", detail=False):
        s = self.stage(stage)
        d = self.state_dict(s)
        if fmt == "json":
            return json.dumps(d, separators=(",", ":"))
        L = [f"stage {s.name}: {d['bpm']} bpm, bar {d['bar']} beat {d['beat_in_bar']}, phrase {d['phrase']} "
             f"({d['phrase_phase']:.0%} through), energy {d['energy']}",
             "sound: " + " ".join(f"{k} {v}" for k, v in d["sound"].items()),
             f"deck {d['deck']} of {d['decks']}, {d['columns']} columns; full show {'on (' + str(d['full_show']['style']) + ')' if d['full_show']['on'] else 'off'}; "
             f"autopilot {'on' if d['autopilot'] else 'off'}; NEXT edits waiting: {d['next_pending']}"]
        ln = d.get("ableton_link")
        if ln:
            L.append(f"Ableton Link: {ln['state']}, {ln['peers']} other(s), leads: {ln['leads']}"
                     + ("; the tempo is shared, a change is one for everybody: only when the human asks" if ln["leads"] == "link" else ""))
        for L_ in d["layers"]:
            L.append(f"layer {L_['layer']} '{L_['name']}': playing {L_['playing'] or '-'}"
                     + (f" (column {L_['playing_cell'][1]})" if L_["playing_cell"] else "")
                     + f", cued {L_['cued'] or '-'}" + (f" (column {L_['cued_cell'][1]})" if L_["cued_cell"] else "")
                     + f", opacity {L_['opacity']}" + (f", fx {', '.join(L_['effects'])}" if L_["effects"] else ""))
        pal = d.get("palette")
        if pal:
            L.append("palette: " + " ".join(f"{c['hex']} {c['share']:.0%}" for c in pal["colors"])
                     + f"; brightness {pal['brightness']}, warmth {pal['warmth']}")
        if d.get("cpu_speed") is not None and d.get("cpu_held"):
            L.append(f"the processor is running at {d['cpu_speed']:.0%} of its speed: the computer is holding it back (heat or "
                     "power saving), so the picture is slow whatever the show does; tell the operator, do not strip the show")
        for f in d.get("flying") or []:
            L.append(f"flying through {f.get('clip_id')}: at {f.get('at')} of its segment")
        L.append(self._fly_line(d["fly_by_hand"]))
        L.append("warnings: " + ("; ".join(d["warnings"]) if d["warnings"] else "none"))
        lean = d.get("lean")
        if isinstance(lean, dict) and lean.get("active"):
            feats = lean.get("features") or {}
            deg = [k for k, v in sorted(feats.items()) if v == "DEGRADED"]
            off = [k for k, v in sorted(feats.items()) if v == "OFF"]
            bud = lean.get("budgets") or {}
            sz = bud.get("output_size")
            sz_txt = f"{sz[0]}x{sz[1]}" if isinstance(sz, list) and len(sz) == 2 else "native"
            L.append(f"lean: ON preset={lean.get('preset')} tier={lean.get('tier')} {sz_txt}@{bud.get('fps_cap')}fps "
                     f"vram<={bud.get('vram_budget_mb')}MB layers<={bud.get('max_layers')}")
            if deg:
                L.append("lean degraded: " + ", ".join(deg))
            if off:
                L.append("lean off: " + ", ".join(off))
            blk_fx = lean.get("blocked_effects") or []
            blk_gen = lean.get("blocked_generators") or []
            if blk_fx:
                L.append("lean baked-only effects: " + ", ".join(blk_fx))
            if blk_gen:
                L.append("lean baked-only scenes: " + ", ".join(blk_gen))
        L.append(f"you may: {d['agent_may']}")
        if detail:
            live = self.live(s)
            try:
                lib = self._http(s, "/api/library?limit=40").get("clips") or []
            except (StageError, AttributeError):
                lib = []
            L.append("")
            L.append(_as.summarise(self.structure(s, live), live, lib))
        return "\n".join(L)

    def tool_look(self, stage=None, which="output"):
        if which not in LOOK_WHICH:
            raise StageError("which must be output, preview or both")
        s = self.stage(stage)
        images, notes = [], []
        for name in (("output", "preview") if which == "both" else (which,)):
            try:
                data, ctype = self._picture(s, name)
            except StageError as ex:
                notes.append(f"{name}: no picture ({ex})")
                continue
            fmt = "png" if "png" in ctype or data[:4] == b"\x89PNG" else "jpeg"
            images.append((name, data, fmt))
            pal = palette_from_image(data)
            notes.append(f"{name.upper()} ({len(data) // 1024} KB)"
                         + (": " + " ".join(c["hex"] for c in pal["colors"]) + f", brightness {pal['brightness']}" if pal else ""))
        if not images:
            raise StageError(f"stage {s.name}: no monitor pictures; the renderer may not be running. " + "; ".join(notes))
        return f"stage {s.name}: " + "; ".join(notes), images

    def manual(self):
        if self._manual is None:
            self._manual = _as.build_manual()
        return self._manual

    def tool_controls(self, section="paths", filter=""):
        text = self.manual()
        if section != "all":
            head = MANUAL_SECTIONS.get(section)
            if head is None:
                raise StageError("section must be one of " + ", ".join(list(MANUAL_SECTIONS) + ["all"]))
            parts = re.split(r"(?m)^## ", text)
            found = next((p for p in parts if p.startswith(head)), None)
            text = "## " + found if found else ""
        if filter:
            words = filter.lower().split()
            keep = [ln for ln in text.splitlines() if ln.startswith("#") or all(w in ln.lower() for w in words)]
            text = "\n".join(keep)
        rules = ("Paths count from 0. comp/master and blackout are off limits (stage_safety is the only way). Edits go to "
                 "NEXT unless this stage allows live.")
        return rules + "\n" + text[:20000]

    def tool_library(self, stage=None, text="", tags=None, limit=20):
        s = self.stage(stage)
        q = dict(text=str(text or "")[:200], limit=max(1, min(int(limit), 100)))
        if tags:
            q["tags"] = ",".join(str(t)[:40] for t in tags[:20])
        d = self._http(s, "/api/library?" + urllib.parse.urlencode(q))
        clips = (d or {}).get("clips") or []
        lines = [f"{len(clips)} of {d.get('total', len(clips))} clips match on stage {s.name}"
                 " (put one in a cell: stage_cue clip_id=..., or stage_command slot_from_library)"]
        for c in clips:
            tags_ = ",".join((c.get("tags") or []) + (c.get("user_tags") or []))
            lean_note = ""
            lc = c.get("lean") if isinstance(c.get("lean"), dict) else None
            if lc is not None and lc.get("cost") and lc.get("cost") != "live-ok":
                lean_note = f" | LEAN {lc['cost']}: {lc.get('reason', '')}"
                if lc.get("baked_alternative"):
                    lean_note += f" (alt: {lc['baked_alternative']})"
            lines.append(f"- {c.get('id')} | {c.get('slug') or c.get('name')} | {c.get('beats')} beats | tags {tags_ or '-'}"
                         f" | palette {' '.join(c.get('palette') or []) or '-'} | stars {c.get('stars', 0)}{lean_note}")
        try:                                       # the 3D models (stage.meshes) are not library clips: listed apart
            models = [m.get("name") for m in (self._http(s, "/api/models") or {}).get("models") or [] if isinstance(m, dict)]
        except Exception:
            models = []
        if models:
            lines.append("3D MODELS (stage_cue clip_id=model:<name>, or stage_command slot_from_model model=<name>; "
                         "controls clip/<d>/<l>/<c>/gen/<ctl>): " + " ".join(str(n) for n in models[:100]))
        return "\n".join(lines)

    def _cue_cmds(self, s, column, layer=None, deck=None, only=False, clip_id=None, live=None):
        if deck is None:
            deck = int(((self.structure(s, live) or {}).get("comp") or {}).get("deck") or 0)
        raws = []
        if clip_id:
            if layer is None:
                raise StageError("clip_id needs a layer (the cell to put it in)")
            if str(clip_id).startswith("model:"):                     # a 3D model (stage.meshes), not a library clip
                raws.append(dict(cmd="slot_from_model", deck=deck, layer=layer, column=column, model=clip_id))
            else:
                raws.append(dict(cmd="slot_from_library", deck=deck, layer=layer, column=column, clip_id=clip_id))
        if layer is None:
            if only:
                raise StageError("only=true needs a layer (cue only this cell)")
            raws.append(dict(cmd="cue_column", deck=deck, column=column))
        else:
            raws.append(dict(cmd="cue_only" if only else "cue_cell", deck=deck, layer=layer, column=column))
        return raws

    def tool_cue(self, stage=None, column=0, layer=None, deck=None, only=False, clip_id=None):
        self.caller(tool="stage_cue")
        s = self.stage(stage)
        text, failed = self.run(s, self._cue_cmds(s, column, layer, deck, only, clip_id))
        return self._finish(text + "\nIt is in the PREVIEW; nothing on the output moved. GO launches it.", failed)

    def tool_go(self, stage=None, unit="bar"):
        self.caller(tool="stage_go")
        s = self.stage(stage)
        text, failed = self.run(s, [dict(cmd="go", unit=unit)])
        return self._finish(text, failed)

    def tool_set(self, stage=None, path="", value=0.0, target="next"):
        self.caller(tool="stage_set")
        s = self.stage(stage)
        text, failed = self.run(s, [dict(cmd="set", path=path, value=value)], target)
        return self._finish(text, failed)

    def tool_command(self, stage=None, commands=(), target="next"):
        self.caller(tool="stage_command")
        s = self.stage(stage)
        if not isinstance(commands, (list, tuple)) or not 1 <= len(commands) <= _as.COMMANDS_MAX:
            raise StageError(f"commands must be a list of 1 to {_as.COMMANDS_MAX} command objects")
        text, failed = self.run(s, list(commands), target)
        return self._finish(text, failed)

    def tool_showpilot(self, stage=None, action="start", style=None, scene_bars=None):
        self.caller(tool="stage_showpilot")
        s = self.stage(stage)
        if action not in ("start", "stop", "style"):
            raise StageError("action must be start, stop or style")
        c = dict(cmd="showpilot", on=action != "stop")
        if action == "style" and style is None:
            raise StageError("action style needs a style: " + ", ".join(_sp.STYLES))
        if style is not None and action != "stop":
            c["style"] = style
        if scene_bars is not None and action != "stop":
            c["scene_bars"] = scene_bars
        text, failed = self.run(s, [c])
        return self._finish(text, failed)

    @staticmethod
    def _fly_line(f):
        if not f.get("on"):
            return "fly by hand: off"
        who = ("a hand has the controls of " + str(f.get("target")) + ": do not set its camera or pose (refused until "
               f"{f.get('idle_s'):g} s after the last move)") if f.get("human_has_controls") else \
            ("nobody is moving " + str(f.get("target")) if f.get("target") else "no 3D model is playing")
        return f"fly by hand: on ({f.get('mode')}); {who}"

    def tool_hands_play(self, stage=None, on=None, things=None, do=None, at=None, when="bar", hand=None):
        self.caller(tool="stage_hands_play")
        s = self.stage(stage)
        c = dict(cmd="hands_play", **{k: v for k, v in (("on", on), ("things", things), ("do", do), ("at", at), ("hand", hand)) if v is not None})
        if len(c) == 1:
            line = (self.live(s).get("mapping") or {}).get("facing") or ""
            return line if "hands play" in line else (line + "; " if line else "") + "the hands do not play with the room"
        if do is not None:
            c["when"] = when
        text, failed = self.run(s, [c])
        return self._finish(text, failed)

    def tool_fly(self, stage=None, action="state", mode=None, x=0.0, y=0.0, z=0.0, look_x=0.0, look_y=0.0, seconds=2.0,
                 fast=False, slow=False, idle_s=None):
        self.caller(tool="stage_fly")
        s = self.stage(stage)
        if action not in FLY_ACTIONS:
            raise StageError("action must be one of " + ", ".join(FLY_ACTIONS))
        if action == "state":
            return self._fly_line(self.state_dict(s, palette=False)["fly_by_hand"])
        if action == "off":
            c = dict(cmd="humanfly", on=False)
        elif action == "stop":
            c = dict(cmd="humanfly", stop=True)
        elif action == "on":
            c = dict(cmd="humanfly", on=True, **(dict(mode=mode) if mode is not None else {}))
        elif action == "mode":
            if mode is None:
                raise StageError("action mode needs a mode: camera or model")
            c = dict(cmd="humanfly", on=True, mode=mode)
        elif action == "reset":
            c = dict(cmd="humanfly", reset=True)
        elif action == "idle":
            if idle_s is None:
                raise StageError("action idle needs idle_s (seconds)")
            c = dict(cmd="humanfly", idle_s=idle_s)
        else:                                            # move: these axes for `seconds`, then it comes to rest by itself
            c = dict(cmd="humanfly", on=True, axes=dict(x=float(x), y=float(y), z=float(z), lx=float(look_x), ly=float(look_y)),
                     for_s=float(seconds), fast=bool(fast), slow=bool(slow))
            if mode is not None:
                c["mode"] = mode
        text, failed = self.run(s, [c])
        return self._finish(text, failed)

    @staticmethod
    def _hands_text(s, p):
        """What Live hands sees and does, as text."""
        if not p.get("available"):
            return f"stage {s.name}: {p.get('status') or 'Live hands is not available'}"
        out = [f"stage {s.name}: camera {'on' if p.get('on') else 'off (only a person switches it on; action ask asks for it)'}. {p.get('status')}",
               f"mode {p.get('mode')}" + (f", mudra held: {p['mudra']}" if p.get("mudra") else "") + (f", plays the movement {p['playing']}" if p.get("playing") else "")
               + (", A PERSON'S HANDS MOVE THE DRAWN ONES NOW: mode, mudra, play, stop and off are refused" if p.get("person_has_hands") else "")]
        for k in ("left", "right"):
            h = (p.get("hands") or {}).get(k) or {}
            out.append(f"{k} hand: " + (f"{h['gesture']}; open {h['open']}, height {h['height']}, across {h['across']} (0 left .. 1 right), speed {h['speed']}, palm {h['palm']}; fingers "
                                        + ", ".join(f"{f} {v}" for f, v in h["fingers"].items()) if h.get("seen") else "not seen"))
        for r in p.get("recent") or ():
            out.append(f"{r['ago']} s ago: {r['hand']} {r['gesture']}" + (f" -> {r['did']}" if r.get("did") else ""))
        out.append("gestures that do something: " + ("; ".join(f"{t['gesture']} ({t['hand']} hand) -> {t['says']}" for t in p.get("triggers") or ()) or "none"))
        out.append("recorded movements: " + (", ".join(p.get("moves") or ()) or "none") + (f"; recording {p['recording']['name']}, {p['recording']['seconds']} s" if p.get("recording") else ""))
        return "\n".join(out)

    def tool_hands(self, stage=None, action="state", mode=None, mudra=None, gesture=None, hand="any", do=None, column=None, transition=None, look=None, to=None, name=None):
        self.caller(tool="stage_hands")
        s = self.stage(stage)
        if action not in HANDS_ACTIONS:
            raise StageError("action must be one of " + ", ".join(HANDS_ACTIONS))
        if action == "state":
            return self._hands_text(s, self.live(s).get("livehands") or {})
        need = dict(mode=("mode", mode), mudra=("mudra", mudra), gesture=("gesture and do", gesture and do), record=("name", name), play=("name", name)).get(action)
        if need is not None and not need[1]:
            raise StageError(f"action {action} needs {need[0]}")
        c = dict(cmd="livehands")
        if action == "ask":
            c["ask"] = True
        elif action == "off":
            c["on"] = False
        elif action == "gesture":
            t = dict(gesture=gesture, hand=hand, do=do, column=column, transition=transition, look=look, to=to)
            c["trigger"] = {k: v for k, v in t.items() if v is not None}
        elif action == "stop_record":
            c["record"] = False
        elif action == "stop":
            c.update(play="", mudra="")
        else:
            c[action] = dict(mode=mode, mudra=mudra, record=name, play=name)[action]
        text, failed = self.run(s, [c])
        return self._finish(text, failed)

    @staticmethod
    def _check_text(s, p):
        """The last picture check, as text."""
        if not p:
            return f"stage {s.name}: this version has no picture check"
        out = [f"stage {s.name}: " + (f"checked {round((p.get('ago') or 0) / 60)} min ago" + (", which is long ago" if p.get("old") else "") if p.get("lights") else "nothing checked yet")
               + (f"; {p['running']} is running" if p.get("running") else "")]
        word = dict(good="good", look="LOOK", stop="STOP", none="not checked")
        for x in p.get("lights") or ():
            n = ", ".join(f"{k} {v}" for k, v in (x.get("numbers") or {}).items() if v not in (None, ""))
            out.append(f"- {x['title']}: {word.get(x['state'], x['state'])}. {x['words']}" + (f" ({n})" if n else ""))
        if p.get("can_fix"):
            out.append("It can be put back: a person presses Fix it in the Mapping tab.")
        if p.get("holds"):
            out.append("Until then no agent or pilot starts a new mapping scene.")
        out.append("You may check: action run." if p.get("allowed") else "The webcam needs a person's yes: action ask.")
        return "\n".join(out)

    def tool_check(self, stage=None, action="state"):
        self.caller(tool="stage_check")
        s = self.stage(stage)
        if action not in ("state", "ask", "run", "stop"):
            raise StageError("action must be state, ask, run or stop")
        if action == "state":
            return self._check_text(s, self.live(s).get("picture") or {})
        text, failed = self.run(s, [dict(cmd="check_picture", do=action)])
        return self._finish(text + ("\nIt takes about 15 seconds: read the result with action state." if action == "run" and not failed else ""), failed)

    @staticmethod
    def _theme_text(s, th):
        """The theme show of one stage as text: the storyboard, what runs, what is wrong."""
        th = th if isinstance(th, dict) else {}
        lines = []
        if th.get("busy"):
            lines.append("still planning: ask again with action state")
        if th.get("error"):
            lines.append(f"the last plan failed: {th['error']}")
        plan = th.get("plan")
        if not isinstance(plan, dict):
            lines.append("no storyboard yet: action plan with a theme makes one")
        else:
            lines.append(f"storyboard for \"{plan.get('theme')}\" (planner: {plan.get('planner')}; {plan.get('matched', 0)} things on the theme, "
                         f"{plan.get('fillers', 0)} fillers; chapters advance by {plan.get('advance')}):")
            for k, ch in enumerate(plan.get("chapters") or []):
                items = ", ".join(f"{i.get('title') or i.get('id')} [{i.get('id')}]" + (" (filler)" if i.get("filler") else "") for i in ch.get("items") or [])
                lines.append(f"  {k}: {ch.get('title')} | {ch.get('style')}, {ch.get('bars')} bars | {items}")
            for n in plan.get("notes") or []:
                lines.append(f"  note: {n}")
        run = th.get("run")
        if isinstance(run, dict):
            at = run.get("chapter")
            lines.append(f"running \"{run.get('theme')}\": chapter {(at if isinstance(at, int) else 0) + 1} of {run.get('of')} ({run.get('title')})"
                         + (", held" if run.get("hold") else "") + (", the last chapter stays on" if run.get("done") else "")
                         + (f", {run.get('bars_left')} bars left" if run.get("bars_left") is not None else "")
                         + (", being recorded" if run.get("recording") else "") + f"; order {run.get('order')}")
        else:
            lines.append("no theme show is running")
        for n in th.get("notes") or []:
            lines.append(f"note: {n}")
        lines.append("local model for planning: " + ("available (planner model)" if th.get("model") else "not attached (planner rules)"))
        return f"stage {s.name}: " + "\n".join(lines)

    def tool_figures(self, stage=None, action="state", text=None, rule=None, scene=None, why=None):
        """What an agent sends becomes a suggestion in the panel, or the scene itself where the person allows it: the Stage decides (stage.play.desk). Never on the wall."""
        self.caller(tool="stage_figures")
        s = self.stage(stage)
        if action not in FIGURE_ACTIONS:
            raise StageError("action must be one of " + ", ".join(FIGURE_ACTIONS), category="invalid")
        d = self._figures_doc(s)
        if action == "state":
            return self._figures_text(d)
        c = dict(cmd="figures", op=action, base=d.get("rev"))
        try:
            if action in ("say", "change") and (not isinstance(text, str) or not text.strip()):
                raise ValueError(f"action {action} needs text: a plain sentence, e.g. When the bass drops the fairy hides behind the biggest plant")
            if action in ("change", "drop") and (isinstance(rule, bool) or not isinstance(rule, int)):
                raise ValueError(f"action {action} needs rule: the rule's number, from 1")
            if action == "set":
                from .play.scene import clean
                c["scene"] = clean(scene)
        except ValueError as ex:
            raise StageError(str(ex), category="invalid") from None
        c.update({k: v for k, v in dict(text=text, rule=rule, why=why).items() if v is not None and k in dict(say=("text", "why"), change=("text", "rule", "why"), drop=("rule", "why"), set=("why",))[action]})
        before = {i["n"] for i in d.get("ideas") or []}
        answer, failed = self.run(s, [], extra=[c])
        if failed:
            raise StageError(answer)
        d = self._figures_doc(s, not_rev=d.get("rev"))
        new = [i for i in d.get("ideas") or [] if i["n"] not in before]
        if new:
            return "suggested; the person sees it in the Figures tab and takes it or not:\n" + "\n".join(f"{k}. " + "".join(w[1] for w in r["words"]) for k, r in enumerate(new[-1]["words"], 1))
        return "done, the working scene is now:\n" + self._figures_text(d)

    def _figures_doc(self, s, not_rev=None):
        end = time.monotonic() + 3.0
        while True:
            d = self._http(s, "/api/figures")                          # the Stage makes it while somebody reads it: the first answer may be empty
            if isinstance(d, dict) and d.get("scene") and d.get("rev") != not_rev or time.monotonic() > end:
                return d if isinstance(d, dict) else {}
            time.sleep(0.1)

    @staticmethod
    def _figures_text(d):
        if not d.get("scene"):
            raise StageError("this Stage gives no figures scene (an older version, or it is still starting)")
        said = lambda words: ["".join(w[1] for w in r["words"]) for r in words]
        room = d.get("room") or {}
        things = {}
        for t in room.get("things") or []:
            things.setdefault(t["kind"], []).append(t["name"])
        L = [f"scene \u201c{d['scene']['name']}\u201d, " + ("on the wall" if d.get("wall") and d.get("same") else "on the wall in an older version" if d.get("wall") else "not on the wall")] + [f"{i}. {x}" for i, x in enumerate(said(d["words"]), 1)]
        L.append("things in the " + ("mapped room" if room.get("real") else "made-up test room") + ": " + ("; ".join(f"{k}: {', '.join(v)}" for k, v in things.items()) or "not known yet"))
        L.append("your changes go " + ("straight into the working scene, unless the person changed it in the last seconds" if d.get("allow") else "to the person as a suggestion"))
        for i in d.get("ideas") or []:
            L.append(f"waiting suggestion {i['n']}: " + " ".join(said(i["words"])))
        L.append("as data: " + json.dumps(d["scene"], separators=(",", ":")))
        return "\n".join(L)

    def tool_loops(self, stage=None, action="list", id=None, column=None, launch=True, size="small", bpm=120.0, beats=None):
        self.caller(tool="stage_loops")
        s = self.stage(stage)
        if action == "list":
            d = self._http(s, "/api/loopsets")
            b = self.live(s).get("bake") or {}
            lines = [f"set {x['id']}: {x['name']}, {x['bpm']:g} bpm, {x['beats']:g} beats, {len(x['layers'])} layers" + (f", {x['missing']} CLIPS MISSING" if x.get("missing") else "") for x in d.get("sets", [])] or ["no sets yet"]
            lines += [f"can be harvested: {x['id']} ({x['title']}, {x['beats']} beats)" for x in d.get("scenes", [])]
            lines.append("harvest: " + (b.get("words") or "none running"))
            return f"stage {s.name}:\n" + "\n".join(lines)
        if not isinstance(id, str) or not id:
            raise StageError(f"action {action} needs id (see action list)", category="invalid")
        if action == "load":
            c = dict(cmd="loopset", id=id, launch=bool(launch))
            if column is not None:
                c["column"] = column
            what = "stage_loops load (it puts clips into the grid" + (" and launches them)" if launch else ")")
        else:
            c = dict(cmd="bake", op="harvest", scene=id, size=size, bpm=bpm)
            if beats is not None:
                c["beats"] = beats
            what = "stage_loops harvest (minutes of work on the graphics card the show runs on)"
        try:
            self._need_live(s, what)
        except StageError as ex:
            self._refused(s, str(ex), [c], category="permission")
            raise
        text, failed = self.run(s, [], extra=[c])
        if failed:
            raise StageError(text)
        return text

    def tool_theme(self, stage=None, action="state", theme=None, chapters=None, chapter_bars=None, advance=None, planner=None, plan=None,
                   order=None, seconds=None, music=None, loop=None):
        self.caller(tool="stage_theme")
        s = self.stage(stage)
        if action not in THEME_ACTIONS:
            raise StageError("action must be one of " + ", ".join(THEME_ACTIONS))
        if action == "state":
            return self._theme_text(s, self.live(s).get("theme"))
        op = {"back": "skip", "release": "hold"}.get(action, action)
        c = dict(cmd="theme", op=op)
        try:
            if action == "plan":
                if not isinstance(theme, str) or not theme.strip():
                    raise ValueError("action plan needs a theme (a few words)")
                c["theme"] = theme
                for k, v in (("chapters", chapters), ("chapter_bars", chapter_bars), ("advance", advance), ("planner", planner)):
                    if v is not None:
                        c[k] = v
            elif action == "set":
                if not isinstance(plan, dict):
                    raise ValueError("action set needs plan: {theme, chapters: [{items: [ids], title?, style?, bars?, tags?}]}")
                c["plan"] = plan
            elif action in ("skip", "back"):
                c["by"] = 1 if action == "skip" else -1
            elif action in ("hold", "release"):
                c["on"] = action == "hold"
            elif action == "reorder":
                c["order"] = order
            elif action == "record":
                c["seconds"] = seconds
                if music is not None:
                    c["music"] = music
            if action == "start" and loop is not None:
                c["loop"] = loop
            for k, v in c.items():
                if k not in ("cmd", "plan"):
                    _td.clean_field(k, v)
            if action == "record" and seconds is None:
                raise ValueError("action record needs seconds (the length of the video)")
            if action == "reorder" and order is None:
                raise ValueError("action reorder needs order (the chapters' numbers, from 0)")
        except ValueError as ex:
            raise StageError(str(ex), category="invalid") from None
        if op in _td.LIVE_OPS:
            # they change what is shown (now, or at the next line), and record writes a video file: the live grant is needed
            try:
                self._need_live(s, f"stage_theme {action} (it changes what the Full show plays"
                                   + (", and records a video of a fixed length" if action == "record" else "") + ")")
            except StageError as ex:
                self._refused(s, str(ex), [c], category="permission")
                raise
        before = self.live(s).get("theme") or {}
        text, failed = self.run(s, [], extra=[c])
        if failed:
            raise StageError(text)
        th = before
        end = time.monotonic() + (THEME_PLAN_WAIT_S if op in ("plan", "set") else 1.0)
        while time.monotonic() < end:
            time.sleep(THEME_POLL_S)
            th = self.live(s).get("theme") or {}
            if op in ("plan", "set"):
                if not th.get("busy") and (th.get("rev") != before.get("rev") or th.get("error")):
                    break
            elif (th.get("run") is None) == (op == "stop") or op not in ("start", "record", "stop"):
                break
        if op in ("plan", "set") and th.get("error") and th.get("rev") == before.get("rev"):
            raise StageError(f"stage {s.name}: {th['error']}", category="invalid")
        out = self._theme_text(s, th)
        if action == "record":
            out += (f"\nrecording {seconds:g} s: the video stops by itself and is saved in the Stage's recordings folder, with its "
                    "credits beside it as <name>.credits.txt (what is shown, each licence, and a plain note when something is "
                    "non-commercial).")
        return out

    def tool_anchors(self, stage=None, action="state", model=None, points=None):
        self.caller(tool="stage_anchors")
        s = self.stage(stage)
        if action not in ANCHOR_ACTIONS:
            raise StageError("action must be one of " + ", ".join(ANCHOR_ACTIONS))
        if action == "state":
            if model is not None:
                d = self._http(s, "/api/anchors?" + urllib.parse.urlencode(dict(model=str(model)[:80])))
                if not d.get("anchored"):
                    return f"{d.get('model')}: no anchors"
                p = d.get("provenance") or {}
                pts = "; ".join(f"{k} {v}" for k, v in (d.get("points") or {}).items())
                return (f"{d.get('model')}: {pts} (placed by {p.get('method')}"
                        + (f", confidence {p.get('confidence')}" if p.get("confidence") is not None else "") + ")")
            d = self._http(s, "/api/anchors")
            st = d.get("status") or {}
            lines = [f"- {m.get('model')}: " + ((f"anchors by {m.get('method')}"
                                                + (f", confidence {m.get('confidence')}" if m.get("confidence") is not None else ""))
                                               if m.get("anchored") else "no anchors") for m in d.get("models") or []]
            head = (f"vision agent: {st.get('agent') or 'none'}, "
                    + ("on for you" if st.get("auto") and st.get("agent") else
                       "off for you (place finds them from the shape alone; the operator starts Stage with "
                       "--anchor-agent on, or presses Place anchors with an agent in the panel)")
                    + f"; placing now: {st.get('busy') or 'nothing'}; {st.get('auto_used', 0)} of "
                      f"{st.get('auto_limit', 0)} agent placings used this run")
            return "\n".join([head] + (lines or ["no 3D models"]))
        if not isinstance(model, str) or not model:
            raise StageError(f"action {action} needs a model (a 3D model's name)", category="invalid")
        c = dict(cmd="anchors", model=model, op=action)
        # anchors change how every morph of this model looks, on LIVE too, at the next change: the live grant is needed.
        # And what a person placed by hand is not an agent's to change (the Stage refuses it as well, and keeps a .bak)
        try:
            self._need_live(s, f"stage_anchors {action} (anchors change how the model morphs on LIVE)")
        except StageError as ex:
            self._refused(s, str(ex), [c], category="permission")
            raise
        d = self._http(s, "/api/anchors?" + urllib.parse.urlencode(dict(model=str(model)[:80])))
        if d.get("anchored") and (d.get("provenance") or {}).get("method") == "hand":
            why = (f"refused on stage {s.name}: the anchors of {d.get('model')} were placed by hand. An agent may not "
                   "change them; the operator can, in the model's Anchors sheet.")
            self._refused(s, why, [c], category="permission")
            raise StageError(why, category="permission")
        if action == "set":
            from . import anchors as _an
            try:
                names, pts = _an.clean(points)
            except _an.AnchorError as ex:
                raise StageError(f"anchors: {ex}", category="invalid") from None
            c["points"] = {n: [float(v) for v in pts[i]] for i, n in enumerate(names)}
        text, failed = self.run(s, [], extra=[c])
        return self._finish(text, failed)

    def tool_safety(self, stage=None, action="blackout_on"):
        self.caller(tool="stage_safety")
        s = self.stage(stage)
        if action not in SAFETY_ACTIONS:
            raise StageError("action must be one of " + ", ".join(SAFETY_ACTIONS))
        if not s.allow_safety:
            why = (f"refused on stage {s.name}: blackout and freeze belong to the human. Restart the server "
                   "with the stage's safety flag to allow it.")
            self._refused(s, why, [dict(action=action)], category="safety")
            raise StageError(why, category="safety")
        what, op = action.split("_")
        text, failed = self.run(s, [], extra=[dict(cmd="blackout" if what == "blackout" else "freeze", op=op)])
        return self._finish(text, failed)

    def tool_broadcast(self, targets=("all",), action="cue", column=None, layer=None, deck=None, only=False,
                       unit="bar", path=None, value=None, target="next", commands=None, look_id=None, to=None,
                       stagger_beats=0.0, spread=0.0, mirror=False):
        self.caller(tool="stage_broadcast")
        stages = self.resolve(list(targets or ["all"]))
        if action not in ("cue", "go", "set", "look", "command"):
            raise StageError("action must be cue, go, set, look or command")
        if not math.isfinite(float(stagger_beats)) or not 0 <= float(stagger_beats) <= 64:
            raise StageError("stagger_beats must be from 0 to 64")
        plans = []
        for i, s in enumerate(stages):                    # prepare everything first: nothing is sent if any stage refuses
            try:
                live = self.live(s)
                if action == "cue":
                    if column is None:
                        raise StageError("cue needs a column")
                    raws = self._cue_cmds(s, column, layer, deck, only, live=live)
                elif action == "go":
                    raws = [dict(cmd="go", unit=unit)]
                elif action == "set":
                    if not isinstance(value, (int, float)) or isinstance(value, bool):
                        raw_v = value
                    else:
                        raw_v = float(value) + i * float(spread or 0.0)
                        if mirror and i % 2 == 1:
                            raw_v = -raw_v
                    raws = [dict(cmd="set", path=path, value=raw_v)]
                elif action == "look":
                    raws = [dict(cmd="look_apply", id=look_id, to=to)]
                else:
                    if not isinstance(commands, list) or not commands:
                        raise StageError("command needs a list of commands")
                    raws = list(commands)
                cmds = [self.prepare(s, r, target, live) for r in raws]
                if self._budget(s) < len(cmds):
                    self._refused(s, f"rate limit: at most {s.per_minute} commands per minute", cmds, target, category="rate_limit")
                    raise StageError(f"rate limit: at most {s.per_minute} commands per minute; try again shortly")
            except StageError as ex:
                plans.append((s, None, str(ex)))
                continue
            delay = 0.0
            if stagger_beats and i:
                bpm = float((live.get("clock") or {}).get("bpm") or 120.0) or 120.0
                delay = i * float(stagger_beats) * 60.0 / bpm
            plans.append((s, cmds, delay))
        bad = [(s, why) for s, cmds, why in plans if cmds is None]
        if bad:
            raise StageError("nothing was sent; " + "; ".join(f"{s.name}: {why}" for s, why in bad))
        lines = []
        for s, cmds, delay in plans:
            if delay:
                t = threading.Timer(delay, self._send_later, args=(s, cmds, self._info(s)))
                t.daemon = True
                t.start()
                self._timers.append(t)
                lines.append(f"stage {s.name}: scheduled {', '.join(_brief_cmd(c) for c in cmds)} in {delay:.2f} s "
                             "(stagger delays the send, not the landing: each stage still lands on its own unit boundary; "
                             "a send that fails then is reported with the next answer)")
                continue
            try:
                live = self.live(s)
                struct = self.structure(s, live)
                paths = [c["path"] for c in cmds if isinstance(c.get("path"), str)]
                before = self._snap(live, struct, paths)
                ids = self._send(s, cmds)
                line, failed = self._settle(s, ids, before, struct, paths)
                lines.append(f"stage {s.name}: sent {', '.join(_brief_cmd(c) for c in cmds)}; {line}")
            except StageError as ex:
                lines.append(f"stage {s.name}: FAILED {ex}")
        text = f"broadcast {action} to {', '.join(s.name for s in stages)}\n" + "\n".join(lines)
        if any(" FAILED " in ln for ln in lines):                # a stage went away or refused between the check and the send
            raise StageError(self._late_note(text + "\nNot every stage got it: the stages before the failure keep the change."))
        return self._late_note(text)

    def _send_later(self, s, cmds, who=None):
        if who:                                                   # a timer thread: the tool and the client come along
            self.caller(tool=who.get("tool"), client=who.get("client"))
        try:
            self._send(s, cmds)
        except StageError as ex:
            with self._late_lock:
                self._late.append(f"stage {s.name}: staggered {', '.join(c.get('cmd', '?') for c in cmds)} FAILED: {ex}")
                del self._late[:-32]

    @staticmethod
    def _finish(text, failed):
        if failed:
            raise StageError(text)
        return text

    def close(self):
        for t in self._timers:
            t.cancel()


def _fmt(v):
    if isinstance(v, float):
        return round(v, 3)
    return v


def _brief_cmd(c):
    rest = " ".join(f"{k}={json.dumps(v, separators=(',', ':'))[:40]}" for k, v in c.items() if k != "cmd")
    return f"{c.get('cmd')}({rest})"


# ------------------------------------------------------------------------------------------------ the MCP server
def _context_type():
    """The SDK's Context class (a tool that names it as a parameter's type is handed the request's context)."""
    try:
        from mcp.server.mcpserver import Context
        return Context
    except ImportError:
        from mcp.server.fastmcp import Context
        return Context


def client_of(ctx):
    """{name, version} the MCP client gave when it connected, or None (no context, an SDK that does not keep it, a client
    that gave none). The name is the client's own word for itself."""
    try:
        p = ctx.session.client_params
        info = getattr(p, "client_info", None) or getattr(p, "clientInfo", None)
        name = getattr(info, "name", None)
        if not isinstance(name, str) or not name:
            return None
        return dict(name=name[:80], version=str(getattr(info, "version", "") or "")[:40])
    except Exception:
        return None


def _sdk():
    """(ServerClass, Image, ToolError) from the installed MCP SDK: version 2 (MCPServer) or 1 (FastMCP)."""
    try:
        from mcp.server.mcpserver import Image, MCPServer
        from mcp.server.mcpserver.exceptions import ToolError
        return MCPServer, Image, ToolError
    except ImportError:
        pass
    try:
        from mcp.server.fastmcp import FastMCP, Image
        from mcp.server.fastmcp.exceptions import ToolError
        return FastMCP, Image, ToolError
    except ImportError:
        raise SystemExit("The MCP server needs the MCP Python SDK:  pip install mcp") from None


def build_server(hub, name="entheoloom-stage"):
    """The MCP server for `hub`: tools, resources and prompts. Tool failures come back as tool errors."""
    from typing import Annotated, List, Literal, Optional

    from pydantic import Field

    Server, Image, ToolError = _sdk()
    Ctx = _context_type()
    server = Server(name, instructions=INSTRUCTIONS)

    def guard(fn, *a, ctx=None, **k):
        try:
            if ctx is not None:                      # for the Stage's session log: which client is asking
                hub.caller(client=client_of(ctx) or False)
            return fn(*a, **k)
        except StageError as ex:
            raise ToolError(str(ex)) from None
        except ToolError:
            raise
        except Exception as ex:                      # never crash the server: report it to the agent
            raise ToolError(f"{type(ex).__name__}: {str(ex)[:200]}") from None

    try:
        from .livehands.gesture import GESTURES, MUDRAS, TRANSITIONS, WORDS
    except ImportError:                              # a program without Live hands: the tool is there and says so
        GESTURES, MUDRAS, TRANSITIONS, WORDS = ("fist",), ("gyan",), ("fade",), {}
    StageName = Annotated[Optional[str], Field(description="Stage name from stage_list; default: the first stage.")]
    Target = Annotated[Literal["next", "live"], Field(description="next (default): edit what GO will launch, the output does not "
                                                                  "move. live: change the output now (only if this stage allows it).")]
    Unit = Annotated[Literal[tuple(_as.UNITS)], Field(description="When it lands: now or on the next beat/bar/4bars/phrase boundary.")]

    @server.tool()
    def stage_list():
        """List the Stage instances this server controls, whether each is up (tempo, frame rate), what an agent may do on
        each (preview only, or also live; safety; cameras), and the fleets (named groups of stages for stage_broadcast)."""
        return guard(hub.tool_list)

    @server.tool()
    def stage_state(stage: StageName = None,
                    format: Annotated[Literal["text", "json"], Field(description="text (default) or compact json for scripts and other tools.")] = "text",
                    detail: Annotated[bool, Field(description="Also include the full show summary (every layer, clip, effect, driver).")] = False):
        """Read the room: tempo, bar/beat/phrase position, sound levels and energy, per layer what is playing and what is
        cued in the PREVIEW, Full show and autopilot status, NEXT edits waiting, warnings (master at 0, blackout, frozen,
        no sound, nothing playing), and the output's dominant colour palette, brightness and warmth. Use the palette,
        beat and energy to sync lights (a DMX/Art-Net MCP) or a stream scene (OBS MCP) with the visuals."""
        return guard(hub.tool_state, stage, format, detail)

    @server.tool()
    def stage_look(stage: StageName = None,
                   which: Annotated[Literal["output", "preview", "both"], Field(description="output (what the audience sees), preview (what GO launches next), or both.")] = "output"):
        """See the show: small thumbnails of the OUTPUT and/or the PREVIEW as images, with their dominant colours."""
        text, images = guard(hub.tool_look, stage, which)
        return [text] + [Image(data=data, format=fmt) for _, data, fmt in images]

    @server.tool()
    def stage_controls(section: Annotated[Literal[tuple(list(MANUAL_SECTIONS) + ["all"])], Field(description="Which part of the manual: paths (control paths and ranges, default), commands, effects, generators, motions, selections, timeline, blends, drivers, examples, all.")] = "paths",
                       filter: Annotated[str, Field(description="Keep only lines containing all these words, e.g. 'kaleidoscope' or 'hue amount'.")] = ""):
        """The control manual, generated from the program itself: every control path with its range and meaning, every
        command an agent may send (for stage_command), effects, generators, motions, drivers. Paths count from 0."""
        return guard(hub.tool_controls, section, filter)

    @server.tool()
    def stage_library_search(stage: StageName = None,
                             text: Annotated[str, Field(description="Words to match in clip names and tags.")] = "",
                             tags: Annotated[Optional[List[str]], Field(description="Tags that must all be present, e.g. ['tunnel', 'blue'].")] = None,
                             limit: Annotated[int, Field(ge=1, le=100)] = 20):
        """Search the loop library by text and tags. Each line: clip id, name, length in beats, tags, palette, stars."""
        return guard(hub.tool_library, stage, text, tags, limit)

    @server.tool()
    def stage_cue(column: Annotated[int, Field(ge=0, description="Column (scene), from 0.")],
                  stage: StageName = None,
                  layer: Annotated[Optional[int], Field(ge=0, description="Layer (row), from 0. Omit to cue the whole column.")] = None,
                  deck: Annotated[Optional[int], Field(ge=0, description="Deck (grid page); default the one shown.")] = None,
                  only: Annotated[bool, Field(description="Cue only this cell: other layers stop on GO.")] = False,
                  clip_id: Annotated[Optional[str], Field(description="First put this library clip (or a 3D model, model:<name>) into the cell (needs layer).")] = None, ctx: Ctx = None):
        """Cue a cell, a whole column, or only one cell into the PREVIEW. Never changes the output: the human (or
        stage_go on a live-allowed stage) launches it. The usual co-pilot move. A ready-made look for a mapped room:
        stage_command cue_look, name eye, mandala, mandala_hands, sanctuary or off. clip_id changes the grid at once, so unless
        the cell is empty it needs a live-allowed stage."""
        return guard(hub.tool_cue, stage, column, layer, deck, only, clip_id, ctx=ctx)

    @server.tool()
    def stage_go(stage: StageName = None, unit: Unit = "bar", ctx: Ctx = None):
        """GO: launch what is cued (and the NEXT edits) on the next unit boundary. Live: only on a stage started with
        the live flag; otherwise ask the human to press GO."""
        return guard(hub.tool_go, stage, unit, ctx=ctx)

    @server.tool()
    def stage_set(path: Annotated[str, Field(description="Control path, e.g. layer/0/opacity or clip/0/1/2/speed (see stage_controls).")],
                  value: Annotated[float, Field(description="New base value (within the control's range; 0/1 for switches).")],
                  stage: StageName = None, target: Target = "next", ctx: Ctx = None):
        """Set one control's base value. Goes to NEXT (the preview) by default; target live needs a live-allowed stage.
        comp/master is never allowed (use stage_safety)."""
        return guard(hub.tool_set, stage, path, value, target, ctx=ctx)

    @server.tool()
    def stage_command(commands: Annotated[List[dict], Field(description="Command objects, e.g. [{\"cmd\": \"fx_add\", \"target\": \"layer/0\", \"type\": \"kaleidoscope\"}]. See stage_controls section=commands.")],
                      stage: StageName = None, target: Target = "next", ctx: Ctx = None):
        """Send allowlisted Stage commands (effects, drivers, clips into cells, looks, layer settings). Checked by the
        same validators as the built-in assistant; edits go to NEXT unless target is live on a live-allowed stage.
        A clip that is not playing has no NEXT copy: filling, clearing or editing such a cell changes the show at once
        and needs a live-allowed stage, as do cancel, undo and deck changes. Cameras need the stage's camera flag.
        Fairies live behind the mapped things, over any look: {"cmd": "set", "path": "comp/fairy_on", "value": 1}; one act now,
        also while they are off: {"cmd": "fairy", "act": "peek", "at": "big leaf", "when": "bar"} (acts peek, cross with "to",
        wave, land, sleep, whirl, hide, caught; for two: chase, hands, whisper; things by name or words). Seen on the projector, not in the preview.
        Show files, settings, recording, mapping, OSC, blackout and master are never accepted."""
        return guard(hub.tool_command, stage, commands, target, ctx=ctx)

    @server.tool()
    def stage_showpilot(action: Annotated[Literal["start", "stop", "style"], Field(description="start or stop the Full show, or change its style.")],
                        stage: StageName = None,
                        style: Annotated[Optional[Literal[tuple(_sp.STYLES)]], Field(description="calm, flow or peak.")] = None,
                        scene_bars: Annotated[Optional[int], Field(description="Bars per scene (the engine checks the allowed values).")] = None, ctx: Ctx = None):
        """The Full show plays the whole set by itself, following the music. Starting it or changing its style needs a
        live-allowed stage; stopping it (handing control back) is always allowed."""
        return guard(hub.tool_showpilot, stage, action, style, scene_bars, ctx=ctx)

    @server.tool()
    def stage_fly(action: Annotated[Literal[FLY_ACTIONS], Field(description="state, on, off, mode, move, stop, reset or idle.")],
                  stage: StageName = None,
                  mode: Annotated[Optional[Literal["camera", "model"]], Field(description="What is flown: the camera, or the model itself.")] = None,
                  x: Annotated[float, Field(ge=-1, le=1, description="move: left (-1) to right (1).")] = 0.0,
                  y: Annotated[float, Field(ge=-1, le=1, description="move: down (-1) to up (1).")] = 0.0,
                  z: Annotated[float, Field(ge=-1, le=1, description="move: back (-1) to forward (1).")] = 0.0,
                  look_x: Annotated[float, Field(ge=-1, le=1, description="move: look or turn left (-1) to right (1).")] = 0.0,
                  look_y: Annotated[float, Field(ge=-1, le=1, description="move: look or tilt down (-1) to up (1).")] = 0.0,
                  seconds: Annotated[float, Field(ge=0.1, le=30, description="move: how long, then it comes to rest by itself.")] = 2.0,
                  fast: Annotated[bool, Field(description="move: twice the speed.")] = False,
                  slow: Annotated[bool, Field(description="move: a third of the speed.")] = False,
                  idle_s: Annotated[Optional[float], Field(ge=1, le=120, description="idle: seconds after the last move before the Full show's camera flies again.")] = None,
                  ctx: Ctx = None):
        """Fly by hand: the operator (or you, on a live-allowed stage) steers the camera of the playing 3D model, or the
        model itself, smoothly. `state` says whether it is on, what is flown and whether a human has the controls right
        now: while one has, never set that model's camera or pose (the Stage refuses it). `off` and `stop` are always
        allowed; the rest moves the output at once and changes what the operator's keys do, so it needs a live-allowed
        stage. `move` flies for `seconds` and then comes to rest; the Full show's camera waits `idle_s` after the last move."""
        return guard(hub.tool_fly, stage, action, mode, x, y, z, look_x, look_y, seconds, fast, slow, idle_s, ctx=ctx)

    @server.tool()
    def stage_hands_play(stage: StageName = None,
                         on: Annotated[Optional[bool], Field(description="Switch it on or off. On also switches the room look on, to neon contours unless the block wall is shown.")] = None,
                         things: Annotated[Optional[List[str]], Field(description="Only touch these, by the names in the state (\"big leaf\", \"table\", \"back wall\"); [] for all of them.")] = None,
                         do: Annotated[Optional[Literal["knock", "stroke", "drum", "press", "pinch", "draw", "hold", "throw"]], Field(
                             description="One action, soon. knock: rings run through the wall's lines, blocks sink in; stroke: a leaf trembles; drum: fingers on an upper edge such as a table; press: a palm "
                                         "leaves its shape in the wall; pinch: pulls a line out and lets go; draw: a line of light; hold: a pot fills with light; throw: a ball of light bounces off the thing.")] = None,
                         at: Annotated[Optional[str], Field(description="do: the thing, by name or in words; none: it chooses.")] = None,
                         when: Annotated[Literal["now", "beat", "bar", "phrase"], Field(description="do: the first such moment the hand can reach (it needs about 1.4 s).")] = "bar",
                         hand: Annotated[Optional[Literal["left", "right"]], Field(description="do: which hand of the picture.")] = None, ctx: Ctx = None):
        """ON TRIAL: use it only when the operator asks for it, and never suggest it. Two drawn hands come out of the wall and play with the real room: they touch its walls, leaves, pots and tables on the beat, and the light on what they touch answers.
        Once on they choose by themselves, with rests; `do` asks for one action, e.g. knock on the back wall on the next bar. With no argument but the stage it says what they do and
        which things there are. How lively and how often each action comes: stage_set comp/room_play_life and comp/room_play_<action>, 0..1. Changes the output at once, so it needs a live-allowed stage."""
        return guard(hub.tool_hands_play, stage, on, things, do, at, when, hand, ctx=ctx)

    @server.tool()
    def stage_check(action: Annotated[Literal["state", "ask", "run", "stop"], Field(description="state reads the last result; ask asks the person for the webcam; run checks, once they allowed it; stop ends it.")] = "state",
                    stage: StageName = None, ctx: Ctx = None):
        """Does the projector show what it should, where it should? A webcam looks at three still pictures: seven lights in words and numbers, never a picture. The person puts the picture back."""
        return guard(hub.tool_check, stage, action, ctx=ctx)

    @server.tool()
    def stage_hands(action: Annotated[Literal[HANDS_ACTIONS], Field(description="state, ask, off, mode, mudra, gesture, record, stop_record, play or stop.")],
                    stage: StageName = None,
                    mode: Annotated[Optional[Literal["free", "follow", "mudra"]], Field(description="mode: free (the drawn hands move by themselves; gestures still count), follow (they do what the person's hands do) or mudra (they follow in place, and hold the clean form of the last mudra shown).")] = None,
                    mudra: Annotated[Optional[Literal[tuple(MUDRAS)]], Field(description="mudra: the drawn hands hold this one, without a camera, until stop. " + "; ".join(f"{k}: {v}" for k, v in WORDS.items()) + ".")] = None,
                    gesture: Annotated[Optional[Literal[GESTURES]], Field(description="gesture: what the person will show. push is a fast push of the open palm at the camera.")] = None,
                    hand: Annotated[Literal["any", "left", "right"], Field(description="gesture: whose hand, the person's own left or right.")] = "any",
                    do: Annotated[Optional[Literal["column", "next", "look", "cast", "none"]], Field(description="gesture: column launches `column`; next launches the next column that has clips; look puts a saved look on `to`; cast sends the hands' light wave out; none takes the gesture's action away.")] = None,
                    column: Annotated[Optional[int], Field(ge=0, description="gesture, do column: the column, from 0.")] = None,
                    transition: Annotated[Optional[Literal[TRANSITIONS]], Field(description="gesture, do column or next: how it comes on.")] = None,
                    look: Annotated[Optional[str], Field(description="gesture, do look: the look's id.")] = None,
                    to: Annotated[Optional[str], Field(description="gesture, do look: layer/<n> or clip/<deck>/<layer>/<column>.")] = None,
                    name: Annotated[Optional[str], Field(description="record: a name for the movement; play: which one, as a loop.")] = None,
                    ctx: Ctx = None):
        """Live hands: a camera sees a person's two hands, and the hands drawn on the wall do the same. `state` tells you in
        words and numbers what is seen (open, fist, point, two, horns, thumb up, pinch, a mudra, a push; height, speed), what
        each gesture does and which movements are recorded; you never get a picture. You cannot switch the camera on: `ask`
        puts a question on the panel, and the person presses the button (then read `state` again; do not ask repeatedly).
        `gesture` sets what happens when the person shows a gesture; it stays set, is listed in the panel, and one gesture
        does one thing. Set only what the person asked for, and tell them what you set. `record` ... `stop_record` keeps what
        their hands do; `play` repeats it as a loop and `mudra` holds one, both without a camera; `stop` ends both. The
        person's hands go first: while they move the drawn ones (person_has_hands), mode, mudra, play, stop and off are
        refused; do not retry, wait. The drawn hands are only visible with comp/room_on 1, comp/room_kind 6 and
        comp/room_hands 1 or 2, or while a clip made with the generator room_hands plays. state and ask are always allowed; the rest needs a live-allowed stage."""
        return guard(hub.tool_hands, stage, action, mode, mudra, gesture, hand, do, column, transition, look, to, name, ctx=ctx)

    @server.tool()
    def stage_loops(action: Annotated[Literal["list", "load", "harvest"], Field(description="list, load or harvest.")] = "list",
                    stage: StageName = None,
                    id: Annotated[Optional[str], Field(description="load: a set's id; harvest: a scene's id. Both are in the list.")] = None,
                    column: Annotated[Optional[int], Field(ge=0, description="load: the column (from 0); left out: the first one empty on the layers it needs.")] = None,
                    launch: Annotated[bool, Field(description="load: start it at once, on the launch unit (default), or only put it there.")] = True,
                    size: Annotated[Literal["small", "hd", "full"], Field(description="harvest: small 852x480 at 30 fps with a set that listens (Lean Mode), hd 1280x720 at 30, full 1920x1080 at 60.")] = "small",
                    bpm: Annotated[float, Field(ge=60, le=200, description="harvest: the tempo it is drawn for; Stage follows any other tempo by playing it faster or slower.")] = 120.0,
                    beats: Annotated[Optional[Literal[4, 8, 16, 32]], Field(description="harvest: its length; left out: as the scene is meant.")] = None,
                    ctx: Ctx = None):
        """Loops that belong together, and scenes that can be turned into loops. A set is two or three clips of one length that lie on each other: a calm base, a layer of
        light whose opacity follows the bass of the live music, sometimes a figure before them. The movement in the pictures was drawn to a beat and follows Stage's tempo;
        only the opacity listens. `load` puts a set into a column with its mix and its reactions. `harvest` draws one of the listed scenes (moving blocks, a jaguar, brick
        transitions, neon hands) into the library: it takes minutes, shares the graphics card with the show, is refused while a show performs and in Lean Mode, and only
        makes sense when the person asked for it. load and harvest need a live-allowed stage."""
        return guard(hub.tool_loops, stage, action, id, column, launch, size, bpm, beats, ctx=ctx)

    @server.tool()
    def stage_theme(action: Annotated[Literal[THEME_ACTIONS], Field(description="state, plan, set, start, stop, skip, back, hold, release, reorder or record.")],
                    stage: StageName = None,
                    theme: Annotated[Optional[str], Field(description="plan: the theme in a few words, e.g. Human Evolution.")] = None,
                    chapters: Annotated[Optional[int], Field(description="plan: how many chapters, 3 to 8 (default 5).")] = None,
                    chapter_bars: Annotated[Optional[int], Field(description="plan: bars per chapter: 8, 16, 32 or 64 (default 16).")] = None,
                    advance: Annotated[Optional[Literal["bars", "energy"]], Field(description="plan: chapters change after their bars, or with the music's drops.")] = None,
                    planner: Annotated[Optional[Literal["rules", "model"]], Field(description="plan: rules (default, the same every time) or model (the Stage's local model picks the theme's words from lists).")] = None,
                    plan: Annotated[Optional[dict], Field(description="set: your own storyboard, {theme, chapters: [{items: [ids from stage_library_search or model:<name>], title?, style?, bars?, tags?}]}; one 3D model per chapter at most.")] = None,
                    order: Annotated[Optional[list[int]], Field(description="reorder: the chapters' numbers (from 0) in the new order.")] = None,
                    seconds: Annotated[Optional[float], Field(description="record: the length of the video in seconds, 10 to 1800.")] = None,
                    music: Annotated[Optional[str], Field(description="record: the credit line of the music, with its licence.")] = None,
                    loop: Annotated[Optional[bool], Field(description="start: begin again after the last chapter.")] = None,
                    ctx: Ctx = None):
        """A show on a stated theme. `plan` makes a storyboard of chapters from what the library and the 3D models hold
        (never anything else) and returns it; `set` submits your own storyboard, which is checked the same way. `start`
        puts the chapters into EMPTY cells of the grid and switches the Full show on, which plays them in order (a 3D
        model re-forms into the next chapter's). `skip`, `back`, `hold`, `release`, `reorder` and `stop` steer it.
        `record` plays it once from the start, fitted to `seconds`, and records a video that stops by itself, with a
        credits file beside it. `state` shows the storyboard and where the show is. plan, set and state change nothing
        that is shown; every other action needs a live-allowed stage."""
        return guard(hub.tool_theme, stage, action, theme, chapters, chapter_bars, advance, planner, plan, order, seconds, music, loop, ctx=ctx)

    @server.tool()
    def stage_figures(action: Annotated[Literal[FIGURE_ACTIONS], Field(description="state: read the scene and the room's things; say: add rules; change: say one rule anew; drop: remove one; set: a whole scene as data.")],
                      stage: StageName = None,
                      text: Annotated[Optional[str], Field(description="say, change: plain sentences, one rule each. " + _figure_words())] = None,
                      rule: Annotated[Optional[int], Field(description="change, drop: the rule's number, from 1, as state shows it.")] = None,
                      scene: Annotated[Optional[dict], Field(description="set: the whole scene in the form that state shows as data; for sizes, colours and looks, which sentences do not say.")] = None,
                      why: Annotated[Optional[str], Field(description="One short sentence for the person: why you suggest this.")] = None,
                      ctx: Ctx = None):
        """Figures that play with the really mapped room: a fairy that hides behind a leaf, a light that knocks on the wall, a 3D model that pushes out of it. Everything is made of plain
        sentences, and the person sees exactly the same sentences. What you send becomes a suggestion in the panel's Figures tab until the person takes it (or goes straight into the working scene where
        they allow that). A person's own change always wins. It never puts anything on the wall: the person does that, or keeps the scene in a cell, which you can then cue like any clip. Read `state` first."""
        return guard(hub.tool_figures, stage, action, text, rule, scene, why, ctx=ctx)

    @server.tool()
    def stage_anchors(action: Annotated[Literal[ANCHOR_ACTIONS], Field(description="state, place, find, set or clear.")],
                      stage: StageName = None,
                      model: Annotated[Optional[str], Field(description="A 3D model's name (as in stage_state's 3D MODELS).")] = None,
                      points: Annotated[Optional[dict], Field(description="set: three points in the model's own space (radius 1), {eye_l: [x, y, z], eye_r: [...], mouth: [...]} for a face or skull, or {a, b, c} for anything else.")] = None,
                      ctx: Ctx = None):
        """Morph anchors: three points on a 3D model (two eyes and a mouth; or a, b, c) that a 3D morph lines up with
        the next model's, so faces meet eye to eye. `state` lists which models have them (with `model`: the points).
        `place` finds them for one model in the background: with the Stage's vision agent only when the operator
        started Stage with `--anchor-agent on` (a few calls each; 15 models per run at most), otherwise from the shape
        alone, as `find` does (often wrong: read the confidence, and `state` says which applies). `set` writes points
        you give; `clear` removes them. A model without anchors morphs in its own pose. Every action but `state` needs
        a live-allowed stage, and none of them changes anchors a person placed by hand (refused; ask the operator)."""
        return guard(hub.tool_anchors, stage, action, model, points, ctx=ctx)

    @server.tool()
    def stage_safety(action: Annotated[Literal[SAFETY_ACTIONS], Field(description="blackout_on, blackout_off, freeze_on or freeze_off.")],
                     stage: StageName = None, ctx: Ctx = None):
        """BLACKOUT or FREEZE the output. Belongs to the human: refused unless the stage was started with the safety
        flag. Never use it for effect."""
        return guard(hub.tool_safety, stage, action, ctx=ctx)

    @server.tool()
    def stage_broadcast(action: Annotated[Literal["cue", "go", "set", "look", "command"], Field(description="What to send to every target.")],
                        targets: Annotated[List[str], Field(description="Stage and/or fleet names; ['all'] for every stage.")] = ["all"],
                        column: Annotated[Optional[int], Field(ge=0, description="cue: column.")] = None,
                        layer: Annotated[Optional[int], Field(ge=0, description="cue: layer (omit for the whole column).")] = None,
                        deck: Annotated[Optional[int], Field(ge=0)] = None,
                        only: bool = False,
                        unit: Unit = "bar",
                        path: Annotated[Optional[str], Field(description="set: control path.")] = None,
                        value: Annotated[Optional[float], Field(description="set: value for the first stage.")] = None,
                        target: Target = "next",
                        commands: Annotated[Optional[List[dict]], Field(description="command: command objects.")] = None,
                        look_id: Annotated[Optional[str], Field(description="look: saved look id.")] = None,
                        to: Annotated[Optional[str], Field(description="look: layer/<i> or clip/<d>/<l>/<c>.")] = None,
                        stagger_beats: Annotated[float, Field(ge=0, le=64, description="Send to stage i after i x N beats. Only the send is delayed: for a chase use unit now or beat (with bar, every stage still lands on a bar line).")] = 0.0,
                        spread: Annotated[float, Field(description="set: stage i gets value + i x spread (e.g. hue offsets).")] = 0.0,
                        mirror: Annotated[bool, Field(description="set: every second stage gets the negated value (mirror x/rotation).")] = False, ctx: Ctx = None):
        """Send the same cue, GO, control value, look or commands to several stages or fleets at once (multi-screen).
        Every stage's permissions and rate limit are checked first; if any would refuse, nothing is sent. A stage that
        fails during the send is reported as an error (the stages before it keep the change). Optional stagger in beats
        (delays the send) and per-stage spread/mirror of a value."""
        return guard(hub.tool_broadcast, targets, action, column, layer, deck, only, unit, path, value, target,
                     commands, look_id, to, stagger_beats, spread, mirror, ctx=ctx)

    @server.resource("entheoloom://stages", mime_type="text/plain", description="The configured stages and fleets.")
    def res_stages():
        return guard(hub.tool_list)

    @server.resource("entheoloom://manual", mime_type="text/plain", description="The Stage control manual (paths, commands, effects).")
    def res_manual():
        return guard(hub.manual)

    @server.resource("entheoloom://stage/{name}/state", mime_type="application/json", description="Live state of one stage as JSON.")
    def res_state(name: str):
        return guard(hub.tool_state, name, "json")

    @server.prompt()
    def copilot_set(stage: str = "", vibe: str = ""):
        """Co-pilot a live set with the human on one stage."""
        return (f"You are co-piloting a live visual set on EntheoLoom Stage{' ' + stage if stage else ''}. "
                f"{'The vibe: ' + vibe + '. ' if vibe else ''}"
                "Loop: every phrase or so, call stage_state (and stage_look when the picture matters). Propose ONE next "
                "scene at a time: search the library (stage_library_search), cue it (stage_cue) and shape it in NEXT "
                "(stage_set / stage_command), then tell the human in one sentence what is cued and why, and let them GO. "
                "Follow the energy: calmer loops when it is quiet, bigger changes on a drop. If the human changes "
                "something, follow their lead. Never touch blackout, master or show files.")

    @server.prompt()
    def propose_next_scene(stage: str = ""):
        """Propose (and cue in the PREVIEW) the next scene for the current music."""
        return (f"Read EntheoLoom Stage{' ' + stage if stage else ''} with stage_state and stage_look (both). Then propose the "
                "next scene: pick a column or a library clip that fits the energy and palette, cue it with stage_cue, "
                "optionally adjust it in NEXT with stage_set, and answer in two sentences: what is cued and why. Do not GO.")

    return server


# ------------------------------------------------------------------------------------------------ command line
def load_config(path):
    """{stages: [{name, url, token, allow_live?, allow_safety?, allow_camera?, allow_mapping?, per_minute?}], fleets: {name:
    [stage names]}}."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    def yes(x, key):                      # a grant only on a real JSON true: "false", "no", 1 and the like grant nothing
        return x.get(key) is True
    stages = [Stage(x["name"], x["url"], x.get("token", ""), yes(x, "allow_live"), yes(x, "allow_safety"),
                    x.get("per_minute", PER_MINUTE), yes(x, "allow_camera"), yes(x, "allow_mapping"))
              for x in d.get("stages") or []]
    return stages, dict(d.get("fleets") or {})


def _glue(argv, names=("--token", "--http-token")):
    """`--token VALUE` as `--token=VALUE`: a token may begin with "-", which argparse would take for an option."""
    out, it = [], iter(argv)
    for x in it:
        if x in names:
            nxt = next(it, None)
            out.append(x if nxt is None else f"{x}={nxt}")
        else:
            out.append(x)
    return out


def make_hub(argv=None, environ=None):
    env = os.environ if environ is None else environ
    argv = _glue(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog="entheoloom mcp", description="EntheoLoom Stage as an MCP server for AI agents.")
    ap.add_argument("--stage", action="append", default=[], metavar="NAME=URL#TOKEN",
                    help="a Stage to control (repeatable); add !live, !safety, !camera and/or !mapping after the token to allow those")
    ap.add_argument("--fleet", action="append", default=[], metavar="NAME=a,b,c", help="a named group of stages (repeatable)")
    ap.add_argument("--config", help=f"a JSON file of stages and fleets (or set {CONFIG_ENV})")
    ap.add_argument("--local", action="store_true", help="add the Stage running on this machine (needs --token)")
    ap.add_argument("--state", help="the state folder of the local Stage (default: the project's stage_state)")
    ap.add_argument("--token", help=f"panel token for --local; write --token=TOKEN (or set {TOKEN_ENV})")
    ap.add_argument("--allow-live", action="append", default=[], metavar="NAME", help="let agents act on LIVE on this stage ('all')")
    ap.add_argument("--allow-safety", action="append", default=[], metavar="NAME", help="let agents use blackout/freeze ('all')")
    ap.add_argument("--per-minute", type=int, default=PER_MINUTE, help="commands per minute per stage")
    ap.add_argument("--allow-camera", action="append", default=[], metavar="NAME", help="let agents use camera sources on this stage ('all')")
    ap.add_argument("--allow-mapping", action="append", default=[], metavar="NAME",
                    help="let agents calibrate a real object (the objcal command) on this stage ('all'); never the mapping surfaces")
    ap.add_argument("--http", type=int, metavar="PORT", help="serve streamable HTTP on 127.0.0.1:PORT/mcp instead of stdio; "
                                                             "every request needs the bearer token")
    ap.add_argument("--http-token", help=f"bearer token for --http (or set {HTTP_TOKEN_ENV}); default: a new one, printed at start")
    ap.add_argument("--host", default="127.0.0.1", help="address for --http; anything but this computer needs --allow-remote")
    ap.add_argument("--allow-remote", action="store_true", help="let --http listen on a network address (other computers can reach it)")
    ap.add_argument("--allow-host", action="append", default=[], metavar="NAME", help="with --allow-remote: one more Host name "
                                                                                      "clients may use for this computer (repeatable)")
    a = ap.parse_args(argv)
    stages, fleets = [], {}
    cfg = a.config or env.get(CONFIG_ENV)
    if cfg:
        stages, fleets = load_config(cfg)
    specs = list(a.stage) + [x for x in re.split(r"[;\n]", env.get(STAGES_ENV, "")) if x.strip()]
    stages += [parse_stage_spec(x.strip()) for x in specs]
    if a.local:
        token = a.token or env.get(TOKEN_ENV, "")
        if not token:
            raise ValueError(f"--local needs the panel token: --token=TOKEN or the environment variable {TOKEN_ENV}")
        from entheoloom import paths as _paths
        state = a.state or str(_paths.state())
        s = discover_local(state, token)
        if s is None:
            raise SystemExit(f"--local: no running Stage found ({RUN_FILE} in {state}); start it with: entheoloom play")
        stages.append(s)
    for f in a.fleet:
        fname, _, members = f.partition("=")
        fleets[fname.strip()] = members.split(",")
    for s in stages:
        s.per_minute = a.per_minute if a.per_minute != PER_MINUTE else s.per_minute
        if "all" in a.allow_live or s.name in a.allow_live:
            s.allow_live = True
        if "all" in a.allow_safety or s.name in a.allow_safety:
            s.allow_safety = True
        if "all" in a.allow_camera or s.name in a.allow_camera:
            s.allow_camera = True
        if "all" in a.allow_mapping or s.name in a.allow_mapping:
            s.allow_mapping = True
    return Hub(stages, fleets), a


# ------------------------------------------------------------------------------------------------ streamable HTTP
class BearerGate:
    """ASGI wrapper: every HTTP request must carry `Authorization: Bearer <token>`, else 401 and nothing behind it runs."""

    def __init__(self, app, token):
        if not token:
            raise ValueError("the HTTP gate needs a token")
        self.app, self._want = app, b"Bearer " + str(token).encode("utf-8")

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http":
            got = next((v for k, v in scope.get("headers") or [] if k.lower() == b"authorization"), b"")
            if not hmac.compare_digest(got, self._want):
                body = b'{"error":"this MCP server needs its bearer token (Authorization: Bearer ...)"}'
                await send(dict(type="http.response.start", status=401,
                                headers=[(b"content-type", b"application/json"), (b"www-authenticate", b"Bearer"),
                                         (b"content-length", str(len(body)).encode())]))
                await send(dict(type="http.response.body", body=body))
                return
        elif scope.get("type") != "lifespan":
            return                                                    # no websockets here
        await self.app(scope, receive, send)


def http_plan(a, environ=None):
    """What `--http` will do, from the parsed options: {host, port, token, generated, hosts, origins}. Raises ValueError
    for a network address without --allow-remote and for a token that is too short. `hosts` / `origins` are the Host and
    Origin headers the SDK will accept (this computer's names; with --allow-remote also the bind address, this
    computer's name and --allow-host names). Browsers on other sites are always refused."""
    env = os.environ if environ is None else environ
    host = str(a.host or "127.0.0.1").strip()
    remote = host not in LOOPBACK
    if remote and not a.allow_remote:
        raise ValueError(f"--host {host[:60]} would let other computers reach this MCP server. Leave --host out to stay on "
                         "this computer, or add --allow-remote if that is what you want.")
    token, generated = a.http_token or env.get(HTTP_TOKEN_ENV, ""), False
    if not token:
        token, generated = secrets.token_urlsafe(24), True
    elif len(token) < HTTP_TOKEN_MIN:
        raise ValueError(f"the --http token must be at least {HTTP_TOKEN_MIN} characters")
    hosts = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
    if remote:
        import socket
        names = list(a.allow_host) + ([] if host in ("0.0.0.0", "::", "") else [host]) + [socket.gethostname()]
        hosts += [f"[{n}]:*" if ":" in n else f"{n}:*" for n in names if n]
    return dict(host=host, port=int(a.http), token=token, generated=generated, hosts=hosts,
                origins=["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"])


def http_app(server, plan):
    """The server's streamable-HTTP app with the SDK's Host / Origin check switched on for `plan` (also on a network
    address, where the SDK would leave it off) and the bearer gate in front."""
    from mcp.server.transport_security import TransportSecuritySettings
    sec = TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=list(plan["hosts"]),
                                    allowed_origins=list(plan["origins"]))
    try:
        app = server.streamable_http_app(transport_security=sec, host=plan["host"])
    except TypeError:                                      # SDK 1.x: the security settings live on the server
        server.settings.transport_security = sec
        app = server.streamable_http_app()
    return BearerGate(app, plan["token"])


def serve_http(server, plan, say=None):
    import uvicorn
    say = say or (lambda text: print(text, file=sys.stderr, flush=True))
    say(f"entheoloom mcp: streamable HTTP on http://{plan['host']}:{plan['port']}/mcp")
    if plan["generated"]:
        say(f"entheoloom mcp: bearer token for this run (send it as 'Authorization: Bearer ...'): {plan['token']}")
    else:
        say("entheoloom mcp: every request needs the bearer token you gave")
    if plan["host"] not in LOOPBACK:
        say("entheoloom mcp: WARNING: listening on a network address. Anyone on the network who has the token gets this "
            "server's rights on every stage, and the traffic is not encrypted.")
    uvicorn.run(http_app(server, plan), host=plan["host"], port=plan["port"], log_level="warning")


def main(argv=None):
    try:
        hub, a = make_hub(argv)
    except ValueError as ex:
        print(f"entheoloom mcp: {ex}", file=sys.stderr)
        return 2
    if not hub.stages:
        print("entheoloom mcp: no stages. Use --stage name=http://127.0.0.1:8770#TOKEN, --local --token=TOKEN, "
              f"--config FILE or {STAGES_ENV}.", file=sys.stderr)
        return 2
    plan = None
    if a.http:
        try:
            plan = http_plan(a)
        except ValueError as ex:
            print(f"entheoloom mcp: {ex}", file=sys.stderr)
            return 2
    server = build_server(hub)
    if plan:
        serve_http(server, plan)
    else:
        server.run()                                       # stdio: nothing else may print to stdout
    return 0
