"""EntheoLoom Stage as an MCP server: any AI agent can see and play one or many running Stage instances.

    python -m stage.mcp --stage main=http://127.0.0.1:8770#TOKEN            stdio (Claude Code, Claude Desktop, Hermes, agy)
    python -m stage.mcp --stage a=http://10.0.0.5:8770#T1 --stage b=http://10.0.0.6:8770#T2 --fleet "side screens=a,b"
    python -m stage.mcp --local --token TOKEN                               the Stage running on this machine
    python -m stage.mcp --config stages.json --http 8790                     streamable HTTP on 127.0.0.1:8790/mcp

The server is a thin client of Stage's own HTTP API (stage/server.py, DESIGN.md): `/api/live`, `/api/structure`,
`/api/library`, `/api/looks`, `POST /api/cmd`, `/monitor/output.jpg` and `/monitor/preview.jpg`, with the panel's
`X-Token`. It never touches the engine directly and holds no state of the show.

Safety, in one place (`Hub.prepare`):
  * every command goes through the assistant's allowlist and validators (`stage.assistant.check_command`): no settings,
    OSC, recording, mapping or show-file commands, and never `comp/master`;
  * the co-pilot rule: by default an agent works in PREVIEW / NEXT only. Cueing is always allowed; edits are sent with
    `adjust: "next"`; anything that changes the output at once (GO, launches, tempo, comp controls, the Full show)
    needs the stage's `allow_live` flag, which only the human sets when starting the server;
  * BLACKOUT and FREEZE are reachable only through `stage_safety`, and only on a stage started with `allow_safety`;
  * a per-stage rate limit (commands per minute);
  * every failure is a tool error with a plain reason, never a crash of the server.

The MCP SDK is imported only by `build_server()`, so the Hub (all the logic) is usable and testable without it.
"""
import argparse
import collections
import io
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import assistant as _as
from . import showpilot as _sp

PER_MINUTE = 120                       # commands per minute per stage (the assistant's own budget)
HTTP_TIMEOUT_S = 3.0
SETTLE_S = 0.6                         # how long a tool waits to see its commands land before answering
CONFIG_ENV, STAGES_ENV, TOKEN_ENV = "ENTHEOLOOM_MCP_CONFIG", "ENTHEOLOOM_STAGES", "ENTHEOLOOM_TOKEN"
RUN_FILE = "entheoloom.run.json"
DARK = 0.001                           # master at or below this is "dark" (stage.safety.DARK)
LOOK_WHICH = ("output", "preview", "both")
SAFETY_ACTIONS = ("blackout_on", "blackout_off", "freeze_on", "freeze_off")
# Commands an agent may always send: they only touch the PREVIEW (the cue) or what the panel shows.
PREVIEW_CMDS = {"cue_cell", "cue_column", "cue_only", "uncue", "cancel", "adjust_discard", "select"}
TOOLS = ("stage_list", "stage_state", "stage_look", "stage_controls", "stage_library_search", "stage_cue", "stage_go",
         "stage_set", "stage_command", "stage_showpilot", "stage_safety", "stage_broadcast")
MANUAL_SECTIONS = {"paths": "CONTROL PATHS", "commands": "COMMANDS", "effects": "EFFECTS", "generators": "GENERATORS",
                   "motions": "MOTIONS", "selections": "SELECTIONS", "timeline": "TIMELINE", "blends": "BLENDS",
                   "drivers": "DRIVERS", "examples": "EXAMPLES"}

INSTRUCTIONS = (
    "EntheoLoom Stage is a live VJ instrument: loops sit in a grid of layers (rows) by columns (scenes); the output "
    "is what the audience sees, the PREVIEW is what GO will launch next. You are a co-pilot. Read the room with "
    "stage_state and stage_look, propose by cueing (stage_cue) and by editing NEXT (stage_set, stage_command), and let "
    "the human press GO unless this stage allows you to act live. Layers, columns and decks count from 0 (the panel "
    "shows them from 1). Change little at a time; never fight the human's own moves.")


class StageError(Exception):
    """A refusal or failure meant for the agent, as a tool error."""


# ------------------------------------------------------------------------------------------------ configuration
class Stage:
    """One Stage instance: where it is, its panel token and what an agent may do on it."""

    def __init__(self, name, url, token="", allow_live=False, allow_safety=False, per_minute=PER_MINUTE):
        name = str(name).strip()
        if not re.fullmatch(r"[A-Za-z0-9_.\- ]{1,40}", name):
            raise ValueError(f"stage name {name[:40]!r}: use letters, digits, space, _ . - (at most 40)")
        url = str(url).strip().rstrip("/")
        if not re.match(r"https?://[^/\s]+\Z", url):
            raise ValueError(f"stage {name}: url must look like http://host:port, got {url[:80]!r}")
        self.name, self.url, self.token = name, url, str(token or "")
        self.allow_live, self.allow_safety = bool(allow_live), bool(allow_safety)
        self.per_minute = int(per_minute)
        self._sent = collections.deque()
        self._lock = threading.Lock()
        self._struct = (None, None)                  # (revision, parsed structure)
        self._palette = (0.0, None)                  # (time, palette dict)

    def public(self):
        return dict(name=self.name, url=self.url, allow_live=self.allow_live, allow_safety=self.allow_safety,
                    per_minute=self.per_minute)


def parse_stage_spec(spec):
    """`name=http://host:port#token` (token optional). Flags may follow the token: `#token!live!safety`."""
    if "=" not in spec:
        raise ValueError(f"--stage {spec[:60]!r}: expected name=url#token")
    name, rest = spec.split("=", 1)
    url, _, tail = rest.partition("#")
    parts = tail.split("!")
    flags = {p.strip().lower() for p in parts[1:]}
    unknown = flags - {"live", "safety"}
    if unknown:
        raise ValueError(f"--stage {name}: unknown flag(s) {', '.join(sorted(unknown))} (use !live and !safety)")
    return Stage(name, url, parts[0], allow_live="live" in flags, allow_safety="safety" in flags)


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

    def _http(self, s, path, body=None, raw=False):
        req = urllib.request.Request(s.url + path, method="GET" if body is None else "POST",
                                     data=None if body is None else json.dumps(body).encode("utf-8"),
                                     headers={"X-Token": s.token, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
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
            raise StageError(f"rate limit on stage {s.name}: at most {s.per_minute} commands per minute "
                             f"({max(0, left)} left now); slow down and try again shortly")
        d = self._http(s, "/api/cmd", cmds)
        t = self._now()
        with s._lock:
            s._sent.extend([t] * len(cmds))
        ids = d.get("ids") if isinstance(d, dict) else None
        return ids if isinstance(ids, list) else []

    # ---- the co-pilot rule
    def prepare(self, s, raw, target="next", live=None):
        """One command, checked and made ready for stage `s`: the assistant's validators, then the LIVE / NEXT rule.
        Returns the command to send or raises StageError."""
        if not isinstance(raw, dict):
            raise StageError("a command must be an object like {\"cmd\": \"cue_cell\", ...}")
        if target not in _as.TARGETS:
            raise StageError("target must be next or live")
        try:
            c = _as.check_command(raw)
        except _as._Bad as ex:
            raise StageError(f"{str(raw.get('cmd'))[:32]}: {ex}") from None
        name = c["cmd"]
        spec = _as.COMMANDS.get(name, {})
        if name in PREVIEW_CMDS:
            return c
        if name in ("showpilot", "autopilot") and c.get("on") is False:
            return c                                                     # handing back control is always allowed
        comp_edit = str(c.get("path", "")).startswith("comp/") or c.get("target") == "comp"
        if spec.get("adjust") and not comp_edit:
            if target == "live":
                self._need_live(s, f"{name} on LIVE")
                c["adjust"] = "live"
                return c
            if live is not None and "adjust" not in live:
                self._need_live(s, f"{name} (this Stage has no NEXT preview, so edits would be live)")
            c["adjust"] = "next"
            return c
        why = "comp controls are always live" if comp_edit else f"{name} changes the output at once"
        self._need_live(s, f"{name} ({why})")
        return c

    def _need_live(self, s, what):
        if not s.allow_live:
            raise StageError(f"refused on stage {s.name}: {what}. This stage is PREVIEW-only for agents: cue and edit "
                             "NEXT, then ask the human to press GO (or restart the server with the stage's live flag).")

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
            rights = "live+preview" if s.allow_live else "preview only"
            rights += ", safety allowed" if s.allow_safety else ""
            lines.append(f"- {s.name} ({s.url}): {status}; agent may act: {rights}")
        for f, members in self.fleets.items():
            lines.append(f"fleet {f}: {', '.join(members)}")
        return "\n".join(lines) or "no stages configured"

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
        if 0 < float(live.get("fps") or 60) < 25:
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
            agent_may=("live+preview" if s.allow_live else "preview only") + (", safety" if s.allow_safety else ""))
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
        for L_ in d["layers"]:
            L.append(f"layer {L_['layer']} '{L_['name']}': playing {L_['playing'] or '-'}"
                     + (f" (column {L_['playing_cell'][1]})" if L_["playing_cell"] else "")
                     + f", cued {L_['cued'] or '-'}" + (f" (column {L_['cued_cell'][1]})" if L_["cued_cell"] else "")
                     + f", opacity {L_['opacity']}" + (f", fx {', '.join(L_['effects'])}" if L_["effects"] else ""))
        pal = d.get("palette")
        if pal:
            L.append("palette: " + " ".join(f"{c['hex']} {c['share']:.0%}" for c in pal["colors"])
                     + f"; brightness {pal['brightness']}, warmth {pal['warmth']}")
        L.append("warnings: " + ("; ".join(d["warnings"]) if d["warnings"] else "none"))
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
            lines.append(f"- {c.get('id')} | {c.get('slug') or c.get('name')} | {c.get('beats')} beats | tags {tags_ or '-'}"
                         f" | palette {' '.join(c.get('palette') or []) or '-'} | stars {c.get('stars', 0)}")
        return "\n".join(lines)

    def _cue_cmds(self, s, column, layer=None, deck=None, only=False, clip_id=None, live=None):
        if deck is None:
            deck = int(((self.structure(s, live) or {}).get("comp") or {}).get("deck") or 0)
        raws = []
        if clip_id:
            if layer is None:
                raise StageError("clip_id needs a layer (the cell to put it in)")
            raws.append(dict(cmd="slot_from_library", deck=deck, layer=layer, column=column, clip_id=clip_id))
        if layer is None:
            if only:
                raise StageError("only=true needs a layer (cue only this cell)")
            raws.append(dict(cmd="cue_column", deck=deck, column=column))
        else:
            raws.append(dict(cmd="cue_only" if only else "cue_cell", deck=deck, layer=layer, column=column))
        return raws

    def tool_cue(self, stage=None, column=0, layer=None, deck=None, only=False, clip_id=None):
        s = self.stage(stage)
        text, failed = self.run(s, self._cue_cmds(s, column, layer, deck, only, clip_id))
        return self._finish(text + "\nIt is in the PREVIEW; nothing on the output moved. GO launches it.", failed)

    def tool_go(self, stage=None, unit="bar"):
        s = self.stage(stage)
        text, failed = self.run(s, [dict(cmd="go", unit=unit)])
        return self._finish(text, failed)

    def tool_set(self, stage=None, path="", value=0.0, target="next"):
        s = self.stage(stage)
        text, failed = self.run(s, [dict(cmd="set", path=path, value=value)], target)
        return self._finish(text, failed)

    def tool_command(self, stage=None, commands=(), target="next"):
        s = self.stage(stage)
        if not isinstance(commands, (list, tuple)) or not 1 <= len(commands) <= _as.COMMANDS_MAX:
            raise StageError(f"commands must be a list of 1 to {_as.COMMANDS_MAX} command objects")
        text, failed = self.run(s, list(commands), target)
        return self._finish(text, failed)

    def tool_showpilot(self, stage=None, action="start", style=None, scene_bars=None):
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

    def tool_safety(self, stage=None, action="blackout_on"):
        s = self.stage(stage)
        if action not in SAFETY_ACTIONS:
            raise StageError("action must be one of " + ", ".join(SAFETY_ACTIONS))
        if not s.allow_safety:
            raise StageError(f"refused on stage {s.name}: blackout and freeze belong to the human. Restart the server "
                             "with the stage's safety flag to allow it.")
        what, op = action.split("_")
        text, failed = self.run(s, [], extra=[dict(cmd="blackout" if what == "blackout" else "freeze", op=op)])
        return self._finish(text, failed)

    def tool_broadcast(self, targets=("all",), action="cue", column=None, layer=None, deck=None, only=False,
                       unit="bar", path=None, value=None, target="next", commands=None, look_id=None, to=None,
                       stagger_beats=0.0, spread=0.0, mirror=False):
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
                t = threading.Timer(delay, self._send_later, args=(s, cmds))
                t.daemon = True
                t.start()
                self._timers.append(t)
                lines.append(f"stage {s.name}: scheduled {', '.join(_brief_cmd(c) for c in cmds)} in {delay:.2f} s "
                             f"(stagger)")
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
        return f"broadcast {action} to {', '.join(s.name for s in stages)}\n" + "\n".join(lines)

    def _send_later(self, s, cmds):
        try:
            self._send(s, cmds)
        except StageError:
            pass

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
    server = Server(name, instructions=INSTRUCTIONS)

    def guard(fn, *a, **k):
        try:
            return fn(*a, **k)
        except StageError as ex:
            raise ToolError(str(ex)) from None
        except ToolError:
            raise
        except Exception as ex:                      # never crash the server: report it to the agent
            raise ToolError(f"{type(ex).__name__}: {str(ex)[:200]}") from None

    StageName = Annotated[Optional[str], Field(description="Stage name from stage_list; default: the first stage.")]
    Target = Annotated[Literal["next", "live"], Field(description="next (default): edit what GO will launch, the output does not "
                                                                  "move. live: change the output now (only if this stage allows it).")]
    Unit = Annotated[Literal[tuple(_as.UNITS)], Field(description="When it lands: now or on the next beat/bar/4bars/phrase boundary.")]

    @server.tool()
    def stage_list():
        """List the Stage instances this server controls, whether each is up (tempo, frame rate), what an agent may do on
        each (preview only, or also live; safety), and the fleets (named groups of stages for stage_broadcast)."""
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
                  clip_id: Annotated[Optional[str], Field(description="First put this library clip into the cell (needs layer).")] = None):
        """Cue a cell, a whole column, or only one cell into the PREVIEW. Never changes the output: the human (or
        stage_go on a live-allowed stage) launches it. The usual co-pilot move."""
        return guard(hub.tool_cue, stage, column, layer, deck, only, clip_id)

    @server.tool()
    def stage_go(stage: StageName = None, unit: Unit = "bar"):
        """GO: launch what is cued (and the NEXT edits) on the next unit boundary. Live: only on a stage started with
        the live flag; otherwise ask the human to press GO."""
        return guard(hub.tool_go, stage, unit)

    @server.tool()
    def stage_set(path: Annotated[str, Field(description="Control path, e.g. layer/0/opacity or clip/0/1/2/speed (see stage_controls).")],
                  value: Annotated[float, Field(description="New base value (within the control's range; 0/1 for switches).")],
                  stage: StageName = None, target: Target = "next"):
        """Set one control's base value. Goes to NEXT (the preview) by default; target live needs a live-allowed stage.
        comp/master is never allowed (use stage_safety)."""
        return guard(hub.tool_set, stage, path, value, target)

    @server.tool()
    def stage_command(commands: Annotated[List[dict], Field(description="Command objects, e.g. [{\"cmd\": \"fx_add\", \"target\": \"layer/0\", \"type\": \"kaleidoscope\"}]. See stage_controls section=commands.")],
                      stage: StageName = None, target: Target = "next"):
        """Send allowlisted Stage commands (effects, drivers, clips into cells, looks, layer settings). Checked by the
        same validators as the built-in assistant; edits go to NEXT unless target is live on a live-allowed stage.
        Show files, settings, recording, mapping, OSC, blackout and master are never accepted."""
        return guard(hub.tool_command, stage, commands, target)

    @server.tool()
    def stage_showpilot(action: Annotated[Literal["start", "stop", "style"], Field(description="start or stop the Full show, or change its style.")],
                        stage: StageName = None,
                        style: Annotated[Optional[Literal[tuple(_sp.STYLES)]], Field(description="calm, flow or peak.")] = None,
                        scene_bars: Annotated[Optional[int], Field(description="Bars per scene (the engine checks the allowed values).")] = None):
        """The Full show plays the whole set by itself, following the music. Starting it or changing its style needs a
        live-allowed stage; stopping it (handing control back) is always allowed."""
        return guard(hub.tool_showpilot, stage, action, style, scene_bars)

    @server.tool()
    def stage_safety(action: Annotated[Literal[SAFETY_ACTIONS], Field(description="blackout_on, blackout_off, freeze_on or freeze_off.")],
                     stage: StageName = None):
        """BLACKOUT or FREEZE the output. Belongs to the human: refused unless the stage was started with the safety
        flag. Never use it for effect."""
        return guard(hub.tool_safety, stage, action)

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
                        stagger_beats: Annotated[float, Field(ge=0, le=64, description="Send to stage i after i x N beats (a chase across screens).")] = 0.0,
                        spread: Annotated[float, Field(description="set: stage i gets value + i x spread (e.g. hue offsets).")] = 0.0,
                        mirror: Annotated[bool, Field(description="set: every second stage gets the negated value (mirror x/rotation).")] = False):
        """Send the same cue, GO, control value, look or commands to several stages or fleets at once (multi-screen).
        Every stage is checked first; if any would refuse, nothing is sent. Optional stagger in beats and per-stage
        spread/mirror of a value."""
        return guard(hub.tool_broadcast, targets, action, column, layer, deck, only, unit, path, value, target,
                     commands, look_id, to, stagger_beats, spread, mirror)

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
    """{stages: [{name, url, token, allow_live?, allow_safety?, per_minute?}], fleets: {name: [stage names]}}."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    stages = [Stage(x["name"], x["url"], x.get("token", ""), x.get("allow_live", False), x.get("allow_safety", False),
                    x.get("per_minute", PER_MINUTE)) for x in d.get("stages") or []]
    return stages, dict(d.get("fleets") or {})


def make_hub(argv=None, environ=None):
    env = os.environ if environ is None else environ
    ap = argparse.ArgumentParser(prog="entheoloom mcp", description="EntheoLoom Stage as an MCP server for AI agents.")
    ap.add_argument("--stage", action="append", default=[], metavar="NAME=URL#TOKEN",
                    help="a Stage to control (repeatable); add !live and/or !safety after the token to allow those")
    ap.add_argument("--fleet", action="append", default=[], metavar="NAME=a,b,c", help="a named group of stages (repeatable)")
    ap.add_argument("--config", help=f"a JSON file of stages and fleets (or set {CONFIG_ENV})")
    ap.add_argument("--local", action="store_true", help="add the Stage running on this machine (needs --token)")
    ap.add_argument("--state", help="the state folder of the local Stage (default: the project's stage_state)")
    ap.add_argument("--token", help=f"panel token for --local (or set {TOKEN_ENV})")
    ap.add_argument("--allow-live", action="append", default=[], metavar="NAME", help="let agents act on LIVE on this stage ('all')")
    ap.add_argument("--allow-safety", action="append", default=[], metavar="NAME", help="let agents use blackout/freeze ('all')")
    ap.add_argument("--per-minute", type=int, default=PER_MINUTE, help="commands per minute per stage")
    ap.add_argument("--http", type=int, metavar="PORT", help="serve streamable HTTP on 127.0.0.1:PORT/mcp instead of stdio")
    ap.add_argument("--host", default="127.0.0.1", help="host for --http")
    a = ap.parse_args(argv)
    stages, fleets = [], {}
    cfg = a.config or env.get(CONFIG_ENV)
    if cfg:
        stages, fleets = load_config(cfg)
    specs = list(a.stage) + [x for x in re.split(r"[;\n]", env.get(STAGES_ENV, "")) if x.strip()]
    stages += [parse_stage_spec(x.strip()) for x in specs]
    if a.local:
        token = a.token or env.get(TOKEN_ENV, "")
        state = a.state or str(Path(__file__).resolve().parents[1] / "stage_state")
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
    return Hub(stages, fleets), a


def main(argv=None):
    try:
        hub, a = make_hub(argv)
    except ValueError as ex:
        print(f"entheoloom mcp: {ex}", file=sys.stderr)
        return 2
    if not hub.stages:
        print("entheoloom mcp: no stages. Use --stage name=http://127.0.0.1:8770#TOKEN, --local --token TOKEN, "
              f"--config FILE or {STAGES_ENV}.", file=sys.stderr)
        return 2
    server = build_server(hub)
    if a.http:
        try:
            server.run("streamable-http", host=a.host, port=a.http)
        except TypeError:                                  # SDK 1.x: host and port are settings
            server.settings.host, server.settings.port = a.host, a.http
            server.run("streamable-http")
    else:
        server.run()                                       # stdio: nothing else may print to stdout
    return 0
