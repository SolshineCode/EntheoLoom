"""The unattended demo pilot: a local model picks clips for a Stage that records itself (`entheoloom demo-pilot`).

A small local model is weak at following a list: asked for one numbered move it tends to say "1". So the pilot does not
trust it with the outcome. What it does instead:

  menu      a short numbered list, shuffled on every tick (seeded), with "do nothing" at a random place, so "always 1"
            lands on a different clip each time. An unseen required clip is always on the list.
  coverage  the plan names the required clips. Any the model has not picked for `force_after` ticks, or too few ticks
            remain to show them all, the pilot picks itself and logs it as forced. The run reports what did not play.
  focus     a required ("hero") clip is shown with the other layers dimmed (default 0.25, 0 clears them), so a layer
            of mandala cannot bury it.
  answers   constrained (the default): the options are clip NAMES and the model answers through Ollama's structured
            output, a JSON schema whose answer is an enum of exactly this menu's names, so it cannot answer anything
            else; an answer outside them is rejected. An Ollama too old for a schema is asked in plain text, and then
            (as with --no-constrained, a numbered list) a number, a number in a sentence or the option's own text are
            all read. An invalid answer is asked once more, strictly, then the tick is skipped and logged.
  vision    opt-in (--vision): each clip gets a few words from its thumbnail, made once by the local vision model and
            cached beside the clip (stage.clipdesc); the menu then reads "name: description". No picture on a tick.
  quiet     the model runs on the processor on a few threads below normal priority (stage.localmodel), Stage starts
            with no sound capture, and the model is asked once per segment, never while a clip is being changed.
  silent    the take is recorded with its audio off and, as a safety net, any audio stream is stripped at the end.
  pre-roll  the model is warmed and the first required clip is launched and seen on the output (a still that is not
            black) before the recording starts; when the picture never comes up nothing is recorded.
  checked   the finished file gets a report card (stage.quality): repeated frames and the longest freeze, leading
            black (at most 1 s), black frames in all (at most 10%), frames measured against the take's length (at least
            80%), required clips played and how visible each required clip was; any failed gate fails the run.

Lean Mode (venue11) switches the recorder off, so a recorded demo cannot run in it: the command says so and stops."""
import argparse
import dataclasses
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

MENU_SIZE = 5                    # options on one list, "do nothing" included
OFFER_UNSEEN = 2                 # unseen required clips offered on each list (when there are that many)
FORCE_AFTER = 2                  # ticks without an unseen required pick before the pilot picks one itself
FOCUS_OPACITY = 0.25             # the other layers' opacity while a hero clip is shown
MIN_FPS = 24.0                   # Stage must render at least this fast before a recording starts
REC_FPS = 30                     # the frame rate the pilot records at (stage.quality.REC_FPS)


# ------------------------------------------------------------------------------------------------ the menu
@dataclasses.dataclass(frozen=True)
class Option:
    kind: str                    # "play" or "nothing"
    clip: str = None

    @property
    def label(self):
        return self.clip if self.kind == "play" else "do nothing"


def build_menu(library, scene, todo, rng, size=MENU_SIZE, allow_nothing=True):
    """A shuffled short list of Options. `scene`: {layer: clip on screen}; `todo`: required clips not shown yet.
    `allow_nothing` False leaves "do nothing" out (the pilot does that while the screen is still empty)."""
    on_screen = set(scene.values())
    unseen = [c for c in todo if c not in on_screen]
    offer = rng.sample(unseen, min(OFFER_UNSEEN, len(unseen), size - 1))
    pool = [c for c in library if c not in on_screen and c not in offer]
    offer += rng.sample(pool, min(len(pool), size - 1 - len(offer)))
    menu = [Option("play", c) for c in offer] + ([Option("nothing")] if allow_nothing else [])
    rng.shuffle(menu)
    return menu


def scene_text(scene):
    if not scene:
        return "Nothing is showing yet."
    return "Now showing: " + ", ".join(f"{c} on layer {l}" for l, c in sorted(scene.items())) + "."


def prompt_for(scene, menu, strict=False):
    lines = "\n".join(f"{i}. {o.label}" for i, o in enumerate(menu, 1))
    if strict:
        return (f"{scene_text(scene)}\nOptions:\n{lines}\nReply with one digit from 1 to {len(menu)} and nothing else.")
    return (f"You choose the next clip for a live visuals show. {scene_text(scene)}\nOptions:\n{lines}\n"
            "Answer with only the number.")


def prompt_named(scene, menu, strict=False, descriptions=None):
    """The menu by name (the constrained path): one "- name" line per option, "- name: description" with vision."""
    d = descriptions or {}
    lines = "\n".join(f"- {o.label}: {d[o.clip]}" if o.kind == "play" and d.get(o.clip) else f"- {o.label}" for o in menu)
    if strict:
        return f"{scene_text(scene)}\nOptions:\n{lines}\nReply with the exact name of one option and nothing else."
    return (f"You choose the next clip for a live visuals show. {scene_text(scene)}\nOptions:\n{lines}\n"
            "Answer with the name of one option.")


def parse_answer(raw, menu):
    """The 1-based place of the option the answer means, or None. Order: a bare number, an option's own text (when
    exactly one is named), then the first number in the text."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    n = len(menu)
    bare = re.fullmatch(r"\W*(\d+)\W*", text)
    if bare:
        k = int(bare.group(1))
        return k if 1 <= k <= n else None
    low = text.lower()
    named = [i for i, o in enumerate(menu, 1) if o.label.lower() in low]
    if len(named) == 1:
        return named[0]
    for m in re.finditer(r"(?<![\w-])(\d+)(?![\w-])", text):
        if 1 <= int(m.group(1)) <= n:
            return int(m.group(1))
    return None


def focus_cmds(layer, layers, hero, opacity, keep=()):
    """Opacity commands: the chosen layer full; the others at `opacity` for a hero clip, else full again. Layers in
    `keep` (a protected clip playing to its end) are left as they are."""
    return [dict(cmd="set", path=f"layer/{l}/opacity", value=1.0 if (l == layer or not hero) else float(opacity))
            for l in range(layers) if l == layer or l not in keep]


ONCE_PLAYS = ("once_clear", "once_hold", "once_next")      # (stage.transport.ONCE) a clip that plays to its end once


# ------------------------------------------------------------------------------------------------ the pilot
@dataclasses.dataclass
class Report:
    required: list
    played: list
    forced: list
    skipped: int = 0

    @property
    def missing(self):
        return [c for c in self.required if c not in self.played]

    @property
    def ok(self):
        return not self.missing


def _fps_of(live):
    v = live.get("fps") if isinstance(live, dict) else None
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


class Pilot:
    """`ask(prompt, strict=False) -> text` (the model), `post(cmds) -> bool` (Stage's /api/cmd), `live() -> dict` (Stage's
    /api/live, optional: with it a launch counts as played only when the clip is seen playing)."""

    def __init__(self, required, extras, ask, post, live=None, layers=2, rng=None, log=print, sleep=time.sleep,
                 settle=1.0, focus_opacity=FOCUS_OPACITY, force_after=FORCE_AFTER, clock=time.monotonic, ids=None,
                 constrained=True, descriptions=None, prefer=None):
        self.prefer = prefer             # callable(clips) -> the ones that suit this moment, best first (stage.footagesync)
        self.required = list(required)
        self.library = self.required + [c for c in extras if c not in self.required]
        if len(self.library) > layers * 8:
            raise ValueError(f"{len(self.library)} clips do not fit {layers} layers of 8 columns")
        self.ask, self.post, self.live, self.layers = ask, post, live, int(layers)
        self.rng, self._log, self.sleep, self.settle, self.clock = rng or random.Random(0), log, sleep, settle, clock
        self.focus_opacity, self.force_after = focus_opacity, force_after
        self.slot = {c: (i % self.layers, i // self.layers) for i, c in enumerate(self.library)}    # clip -> (layer, column)
        self.ids = ids or {}
        self.constrained, self.descriptions = bool(constrained), dict(descriptions or {})
        self.scene, self.played, self.forced, self.skipped, self.misses = {}, [], [], 0, 0
        self.pending = {}                # layer -> clip whose launch waits for a protected clip's end (the engine holds it)
        self._t0 = None                  # when run() began: each tick's `t` is seconds since then (the recording's time)

    def log(self, rec):
        self._log(json.dumps(rec, sort_keys=True))

    def todo(self):
        waiting = set(self.pending.values())
        return [c for c in self.required if c not in self.played and c not in waiting]

    # ---- long clips: play to the end (LONG_CLIPS_DESIGN.md). The pilot is an automatic driver.
    def _playing(self):
        if self.live is None:
            return {}
        try:
            return (self.live().get("transport") or {}).get("playing") or {}
        except Exception:
            return {}

    def protected(self, playing=None):
        """{layer: {play, left_s}} of the layers whose protected clip has not ended (Stage's /api/live)."""
        out = {}
        for k, v in (self._playing() if playing is None else playing).items():
            if not isinstance(v, dict) or not v.get("protected"):
                continue
            left = v.get("left_s")
            if isinstance(left, (int, float)) and left <= 0:
                continue                                  # a once clip that has played to its end is free
            try:
                out[int(k)] = dict(play=v.get("play"), left_s=left)
            except (TypeError, ValueError):
                continue
        return out

    def blocked_layers(self, prot=None):
        """Layers the pilot leaves out of its menus: a protected clip that plays once and has not ended. A natural
        loop (play "loop") is not blocked: a launch on it is held by the engine for the loop's seam."""
        prot = self.protected() if prot is None else prot
        return {l for l, v in prot.items() if v.get("play") in ONCE_PLAYS}

    def _reconcile(self, playing):
        """A waiting launch that now plays counts as shown; one that was dropped (the layer is free and plays
        something else) is forgotten."""
        prot = self.protected(playing)
        for layer, clip in list(self.pending.items()):
            cell = (playing.get(str(layer)) or {}).get("cell") if isinstance(playing.get(str(layer)), dict) else None
            if cell and int(cell[1]) == self.slot[clip][1]:
                del self.pending[layer]
                self.scene[layer] = clip
                if clip in self.required and clip not in self.played:
                    self.played.append(clip)
            elif layer not in prot:
                del self.pending[layer]

    def setup(self):
        """Put every clip into its cell (a library id for each); returns whether Stage accepted it."""
        cmds = [dict(cmd="slot_from_library", deck=0, layer=l, column=col, clip_id=self.ids[c])
                for c, (l, col) in self.slot.items()]
        return bool(self.post(cmds))

    def _confirmed(self, layer, column):
        if self.live is None:
            return True
        for _ in range(3):
            self.sleep(self.settle)
            try:
                cell = ((self.live().get("transport") or {}).get("playing") or {}).get(str(layer), {}).get("cell")
            except Exception:
                cell = None
            if cell and int(cell[1]) == column:
                return True
        return False

    def _answer(self, menu):
        """(pick or None, raw answers, error text, held to the menu by a schema or not). One retry with the strict
        prompt on an invalid answer."""
        raws, held = [], None
        labels = [o.label for o in menu]
        for strict in (False, True):
            try:
                if self.constrained:
                    got = self.ask(prompt_named(self.scene, menu, strict, self.descriptions), strict=strict, choices=labels)
                else:
                    got = self.ask(prompt_for(self.scene, menu, strict), strict=strict)
            except Exception as ex:                                            # the model is not there: skip, say why
                return None, raws, f"{type(ex).__name__}: {ex}"[:200], held
            if isinstance(got, dict):                                          # the schema path (stage.localmodel.pick)
                held = bool(got.get("constrained"))
                raw = str(got.get("raw", ""))
                ans = got.get("answer")
                if held:                                                       # exactly one of the names, or rejected
                    pick = labels.index(ans) + 1 if isinstance(ans, str) and ans in labels else None
                else:
                    pick = parse_answer(raw, menu)
            else:
                raw, held = got, (False if self.constrained else None)
                pick = parse_answer(raw, menu)
            raws.append(raw)
            if pick is not None:
                return pick, raws, "", held
        return None, raws, "", held

    def warm(self):
        """One throwaway question before the recording, so the model's load (seconds) is not spent on the picture."""
        try:
            self.ask("Answer with only the number 1.", strict=True)
        except Exception:
            pass

    def _pool(self):
        """The clips a menu is made from: the required ones while nothing shows (a start worth watching), then all."""
        return self.library if self.scene or self.prefer is not None else self.required    # `prefer` knows what suits the start

    def preroll(self):
        """Before the recording: tick 0 puts a required clip on screen. The model picks it from the required clips;
        when it cannot, the pilot does (logged as forced). Returns the last tick record."""
        rec = self.tick(0, ticks_left=10 ** 6)
        if not self.scene:
            rec = self.tick(0, ticks_left=0)              # ticks_left 0: forced
        return rec

    def tick(self, number, ticks_left):
        playing = self._playing()
        if self.pending:
            self._reconcile(playing)
        prot = self.protected(playing)
        blocked = self.blocked_layers(prot)
        todo = self.todo()
        forced = bool(todo) and (self.misses >= self.force_after or ticks_left <= len(todo))
        raws, err, held = [], "", None
        waiting = set(self.pending.values())
        free = lambda c: self.slot[c][0] not in blocked and c not in waiting        # noqa: E731
        pool = [c for c in self._pool() if free(c)]
        if self.prefer is not None and pool:
            now = set(self.scene.values())
            pool = self.prefer([c for c in pool if c not in now] or pool)
            good = sorted((c for c in todo if c in pool), key=pool.index)
            if ticks_left > len(todo):                   # there is still time for the others: only what suits this moment is offered
                forced = forced and bool(good)
                todo = good
            else:
                todo = good + [c for c in todo if c not in good]
        if forced:
            must = next((c for c in todo if free(c)), todo[0])   # on a blocked layer only when nothing else is left
            menu = build_menu(pool if must in pool else pool + [must], self.scene, [must], self.rng,
                              allow_nothing=bool(self.scene))
            pick = next(i for i, o in enumerate(menu, 1) if o.clip == must)
        else:
            menu = build_menu(pool, self.scene, [c for c in todo if free(c)], self.rng, allow_nothing=bool(self.scene))
            pick, raws, err, held = self._answer(menu)
        live = {}
        try:
            live = self.live() if self.live else {}
        except Exception:
            pass
        t = None if self._t0 is None else round(float(self.clock() - self._t0), 2)
        rec = dict(tick=number, t=t, scene=scene_text(self.scene), menu=[o.label for o in menu], raw=raws, pick=pick,
                   forced=forced, skipped=pick is None, error=err, fps=_fps_of(live), misses=self.misses, constrained=held)
        confirmed = None
        if pick is None:
            self.skipped += 1
            self.misses += 1
        else:
            opt = menu[pick - 1]
            rec["choice"] = opt.label
            if opt.kind == "play":
                layer, column = self.slot[opt.clip]
                hero = opt.clip in self.required
                launch = [dict(cmd="launch_cell", deck=0, layer=layer, column=column)]
                if layer in prot:                 # the engine holds it for the protected clip's end: no cut, no dimming
                    accepted = bool(self.post(launch))
                    confirmed = accepted and layer not in blocked and self._confirmed(layer, column)
                    if accepted and not confirmed:
                        rec["held"] = dict(layer=layer, left_s=prot[layer].get("left_s"))
                        self.pending[layer] = opt.clip
                        rec["confirmed"] = None
                        self.log(rec)
                        return rec
                else:
                    accepted = bool(self.post(launch + focus_cmds(layer, self.layers, hero, self.focus_opacity,
                                                                  keep=set(prot))))
                    confirmed = accepted and self._confirmed(layer, column)
                if confirmed:
                    self.scene[layer] = opt.clip
                    if opt.clip in todo:
                        self.played.append(opt.clip)
                        if forced:
                            self.forced.append(opt.clip)
                if opt.clip in todo and confirmed:
                    self.misses = 0
                else:
                    self.misses += 1
            else:
                self.misses += 1
        rec["confirmed"] = confirmed
        self.log(rec)
        return rec

    def run(self, ticks, interval):
        start = self._t0 = self.clock()
        for i in range(ticks):
            self.tick(i + 1, ticks - i)
            wait = start + (i + 1) * interval - self.clock()
            self.sleep(max(0.0, wait))
        rep = Report(self.required, list(self.played), list(self.forced), self.skipped)
        self.log(dict(final=True, coverage=dict(required=self.required, played=rep.played, forced=rep.forced,
                                                skipped_ticks=rep.skipped), missing=rep.missing))
        return rep


# ------------------------------------------------------------------------------------------------ the model
class OllamaAsk:
    """The local model through stage.localmodel: on the processor, a few threads, below normal priority, loopback only."""

    def __init__(self, model, url="http://127.0.0.1:11434"):
        from . import localmodel as lm
        self.lm, self.model = lm, model
        self.client = lm.Ollama(model, url)
        self.plan = lm.plan(os.cpu_count(), lm.ram_free_gb(), lm.on_battery())

    def __call__(self, prompt, strict=False, choices=None):
        """Plain text, or with `choices` (names) the schema-held answer: {answer, raw, constrained}."""
        if choices is not None:
            return self.client.pick(prompt, choices, self.plan, temperature=0.0 if strict else 0.2)
        return self.client.complete(prompt, self.plan, temperature=0.0 if strict else 0.2)


# ------------------------------------------------------------------------------------------------ the frame check
from .quality import (BLACK, CHECK_SIZE, MAX_BLACK_PCT, MAX_FREEZE, MAX_LEAD_BLACK_S, MAX_REPEAT_PCT,  # noqa: E402,F401
                      MIN_MEASURED, SAME, check_recording, frame_verdict, repeat_stats)


# ------------------------------------------------------------------------------------------------ silent output
def silence_cmd(ffmpeg, src, dst):
    return [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-map", "0:v:0", "-c:v", "copy", "-an",
            "-movflags", "+faststart", str(dst)]


def _ffprobe(ffmpeg):
    cand = Path(ffmpeg).with_name("ffprobe" + Path(ffmpeg).suffix)
    return str(cand) if cand.exists() else (shutil.which("ffprobe") or "ffprobe")


def probe_has_audio(path, ffmpeg):
    out = subprocess.run([_ffprobe(ffmpeg), "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_type",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout
    return bool(out.strip())


def make_silent(path, ffmpeg, run=lambda cmd: subprocess.run(cmd, capture_output=True).returncode, has_audio=None):
    """Drop any audio stream from the MP4 (video copied, not re-encoded). Returns True when it had to. Raises
    RuntimeError, leaving the file as it was, when ffmpeg fails."""
    path = Path(path)
    if not (has_audio or (lambda p: probe_has_audio(p, ffmpeg)))(path):
        return False
    tmp = path.with_name(path.stem + ".silent.mp4")
    if run(silence_cmd(ffmpeg, path, tmp)) != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("could not strip the audio track from the recording")
    os.replace(tmp, path)
    return True


# ------------------------------------------------------------------------------------------------ talking to Stage
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class StageClient:
    def __init__(self, base, token):
        self.base, self.token = base.rstrip("/"), token

    def _call(self, method, path, body=None, timeout=30, pilot=False):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method=method, headers={"X-Token": self.token})
        if pilot:
            req.add_header("X-Stage-Client", "demo-pilot")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        with _DIRECT.open(req, timeout=timeout) as r:
            return json.loads(r.read())

    def post(self, cmds):
        """Marked as the demo pilot's (`X-Stage-Client: demo-pilot`): an automatic driver, so a protected clip plays
        to its end first. Not an AI agent's: it does not switch the flash limiter on."""
        return bool(self._call("POST", "/api/cmd", cmds, pilot=True).get("ok"))

    def live(self):
        return self._call("GET", "/api/live", timeout=10)

    def still(self):
        """The latest small JPEG of the output (Stage's /monitor/output.jpg), or None while there is none yet."""
        req = urllib.request.Request(self.base + "/monitor/output.jpg", headers={"X-Token": self.token})
        try:
            with _DIRECT.open(req, timeout=10) as r:
                return r.read()
        except urllib.error.HTTPError:
            return None

    def library(self):
        return self._call("GET", "/api/library")


# ------------------------------------------------------------------------------------------------ the command
def build_parser():
    ap = argparse.ArgumentParser(prog="entheoloom demo-pilot", description=__doc__.split("\n\n")[0])
    csv = lambda s: [x.strip() for x in s.split(",") if x.strip()]          # noqa: E731
    ap.add_argument("--clips", type=csv, required=True, help="required clips, by name: every one must play")
    ap.add_argument("--extra-clips", type=csv, default=[], help="more clips for variety (need not play)")
    ap.add_argument("--seconds", type=float, default=120.0, help="length of the recording (default 120)")
    ap.add_argument("--out", required=True, help="the MP4 to write")
    ap.add_argument("--library", default=None, help="a loop library (default: this project's)")
    ap.add_argument("--no-audio", dest="no_audio", action="store_true", default=True,
                    help="a silent recording (the default): no sound capture, no audio track")
    ap.add_argument("--with-audio", dest="no_audio", action="store_false", help="record the sound capture too")
    ap.add_argument("--lean", choices=("off", "on"), default="off",
                    help="Lean Mode turns recording off, so only 'off' can record (default off)")
    ap.add_argument("--model", default=None, help="the local model (default: the co-pilot's)")
    ap.add_argument("--layers", type=int, default=2, help="layers the clips are spread over (default 2)")
    ap.add_argument("--focus-opacity", type=float, default=FOCUS_OPACITY,
                    help="opacity of the other layers while a required clip shows (0 clears them; default 0.25)")
    ap.add_argument("--force-after", type=int, default=FORCE_AFTER, help="ticks before the pilot picks a missing clip itself")
    ap.add_argument("--seed", type=int, default=None, help="seed for the shuffled menus (default: from the clock)")
    ap.add_argument("--log", default=None, help="the pick log, one JSON line per tick (default: next to --out)")
    ap.add_argument("--no-constrained", dest="constrained", action="store_false", default=True,
                    help="ask with a numbered list and read the answer as text (default: names, held by a JSON schema)")
    ap.add_argument("--vision", action="store_true", default=False,
                    help="describe each clip once from its thumbnail with the local vision model (cached beside the "
                         "clip) and show the descriptions on the menu (default off)")
    ap.add_argument("--vision-model", default=None, help="the vision model for --vision (default: the co-pilot's)")
    ap.add_argument("--offline", action="store_true",
                    help="render offline instead of recording a live Stage: every frame on a fixed clock, perfectly "
                         "smooth on any machine, slower than real time (see stage/offline.py; never used live)")
    return ap


def pilot_model(o, state_dir=None):
    """--model, else the one `entheoloom model --use NAME` chose, else the default."""
    from . import localmodel as lm
    return o.model or lm.chosen_model(state_dir)


def parse_args(argv):
    return build_parser().parse_args(argv)


def _err(text):
    print(text, file=sys.stderr)


def stage_command(library, state, python=None):
    """How Stage is started. `--no-vsync` matters: with vsync a window that is behind others or not in front is held
    to a few frames a second by the desktop (measured 4 to 18 fps against 60), and the recording then repeats frames."""
    return [python or sys.executable, "-m", "entheoloom", "play", "--library", str(library), "--state", str(state),
            "--port", "0", "--no-audio", "--no-midi", "--no-browser", "--session-log", "off", "--lean", "off",
            "--windowed", "--no-vsync"]


def wait_for_fps(live, minimum=MIN_FPS, timeout=30.0, sleep=time.sleep, clock=time.monotonic):
    """The frame rate Stage reached (the best of a few looks) once it is at least `minimum`, else the last one seen."""
    end, best = clock() + timeout, 0.0
    while True:
        try:
            v = _fps_of(live())
        except Exception:
            v = None
        best = max(best, v or 0.0)
        if v is not None and v >= minimum:
            return v
        if clock() >= end:
            return best
        sleep(1.0)


VISIBLE_TIMEOUT = 60.0           # seconds the output may take to show the first clip before the take is given up


def frame_brightness(jpeg):
    """Mean brightness (0..255) of one still of the output, or None when it is not a picture."""
    if not jpeg:
        return None
    try:
        import io
        import numpy as np
        from PIL import Image
        return float(np.asarray(Image.open(io.BytesIO(jpeg)).convert("L"), dtype=np.float32).mean())
    except Exception:
        return None


def wait_visible(still, timeout=VISIBLE_TIMEOUT, sleep=time.sleep, clock=time.monotonic):
    """(True, brightness) once a still of the output is not black, else (False, the brightest seen or None)."""
    end, best = clock() + timeout, None
    while True:
        try:
            level = frame_brightness(still())
        except Exception:
            level = None
        if level is not None:
            if level >= BLACK:
                return True, level
            best = level if best is None else max(best, level)
        if clock() >= end:
            return False, best
        sleep(0.5)


def begin_take(pilot, live, post, still, seconds, audio="off", sleep=time.sleep, clock=time.monotonic,
               visible_timeout=VISIBLE_TIMEOUT):
    """Everything before the recording, in order: warm the model, check the frame rate, put the first required clip
    on screen (tick 0), look at the output until it is not black, and only then start the recording. Returns "" when
    the recording started, else why nothing was recorded."""
    pilot.warm()
    fps = wait_for_fps(live, sleep=sleep, clock=clock)
    print(f"Stage renders at {fps:.0f} fps")
    if fps < MIN_FPS:
        return (f"Stage only reaches {fps:.0f} fps here (needs {MIN_FPS:.0f}): the recording would stutter. Close "
                "other programs, plug the computer in, and check the graphics card is the one in use.")
    rec = pilot.preroll()
    if not pilot.scene:
        return f"the first clip did not start ({rec.get('choice', '-')}): nothing was recorded"
    ok, level = wait_visible(still, timeout=visible_timeout, sleep=sleep, clock=clock)
    if not ok:
        return (f"the output stayed black for {visible_timeout:.0f} s after {rec.get('choice')} was launched "
                f"(brightness {level if level is not None else 'unknown'}): nothing was recorded")
    print(f"First clip on screen: {rec.get('choice')} (brightness {level:.0f})")
    post([dict(cmd="rec", op="set", audio=audio, fps=REC_FPS, quality="standard")])
    post([dict(cmd="rec", op="start", seconds=float(seconds))])
    return ""


def _start_stage(root, library, state, log_path):
    cmd = stage_command(library, state)
    out = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(root), stdout=out, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUNBUFFERED="1"))
    end = time.time() + 180
    while time.time() < end:
        m = re.search(r"control panel: (http://127\.0\.0\.1:\d+)/\?k=([\w-]+)", Path(log_path).read_text(encoding="utf-8", errors="replace"))
        if m:
            return proc, StageClient(m.group(1), m.group(2))
        if proc.poll() is not None:
            raise RuntimeError("Stage stopped while starting: " + Path(log_path).read_text(encoding="utf-8", errors="replace")[-600:])
        time.sleep(0.5)
    proc.kill()
    raise RuntimeError("Stage did not report its control panel within 3 minutes")


def _stop_stage(proc, state):
    from entheoloom import cli
    if proc.poll() is None:
        try:
            cli._ask_to_close(state, proc.pid, False)
            proc.wait(timeout=60)
        except Exception:
            pass
    if proc.poll() is None:
        cli._end_now(proc.pid)


def run_demo(o):
    """The command. 0: the recording is written, every required clip played, the frame check passed. 1: a run that
    finished with something to report. 2: it could not start (nothing was started)."""
    from entheoloom import cli
    if o.lean == "on":
        _err("Lean Mode (venue11) switches local video recording off, so a recorded demo cannot run in it. "
             "Nothing was started. Use --lean off, or record some other way.")
        return 2
    root = cli.ROOT
    library = Path(o.library) if o.library else cli.default_library()
    names = list(dict.fromkeys(o.clips + o.extra_clips))
    missing = [c for c in names if not (library / "clips" / c).is_dir()]
    if missing or not o.clips:
        _err(f"Not in the library {library}: {', '.join(missing) or '(no clips named)'}. List them with: entheoloom library")
        return 2
    if len(names) > o.layers * 8:
        _err(f"{len(names)} clips do not fit {o.layers} layers of 8 columns: use fewer clips or --layers")
        return 2
    from . import localmodel as lm
    model = pilot_model(o)
    try:
        asker = OllamaAsk(model)
        if not asker.plan.allowed:
            _err(asker.plan.reason)
            return 2
        if not lm.has_model(lm.local_models(), model):
            _err(f"The model {model} is not on this computer. {lm.SETUP_HINT}")
            return 2
    except (OSError, ValueError) as ex:
        _err(f"Ollama is not answering on this computer ({ex}). Start it, or {lm.SETUP_HINT}")
        return 2
    from . import recorder as rec
    ffmpeg = rec.find_ffmpeg()
    if not ffmpeg:
        _err("ffmpeg was not found on the PATH: it is needed to finish and check the recording")
        return 2
    out = Path(o.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    pick_log = Path(o.log) if o.log else out.with_suffix(".picks.jsonl")
    work = Path(tempfile.mkdtemp(prefix="entheoloom_demo_"))
    state = work / "state"
    proc = None
    code = 1
    try:
        print(f"Starting Stage (silent, no sound capture, state in {work.name}) ...")
        proc, client = _start_stage(root, library, state, work / "stage.log")
        ids = {c["slug"]: c["id"] for c in client.library()["clips"]}
        gone = [c for c in names if c not in ids]
        if gone:
            _err(f"Stage's library does not list: {', '.join(gone)}")
            return 2
        lines = open(pick_log, "w", encoding="utf-8")

        def log(line):
            lines.write(line + "\n")
            lines.flush()
            r = json.loads(line)
            if "tick" in r:
                print(f"  tick {r['tick']}: {r.get('choice', '-')}{' (forced)' if r['forced'] else ''}"
                      f"{' [skipped]' if r['skipped'] else ''} fps={r['fps']}")
        descs = {}
        if o.vision:
            descs = clip_descriptions(library, names, o.vision_model or lm.DEFAULT_MODEL, asker.plan)
            print(f"Clip descriptions: {len(descs)} of {len(names)}")
        pilot = Pilot(o.clips, o.extra_clips, asker, client.post, client.live, layers=o.layers,
                      rng=random.Random(o.seed if o.seed is not None else time.time_ns()), log=log,
                      focus_opacity=o.focus_opacity, force_after=o.force_after, ids=ids,
                      constrained=o.constrained, descriptions=descs)
        if not pilot.setup():
            _err("Stage did not accept the clips")
            return 1
        time.sleep(4)
        why = begin_take(pilot, client.live, client.post, client.still, o.seconds,
                         audio="off" if o.no_audio else "input")      # recording starts only once the picture is up
        if why:
            _err("FAILED: " + why)
            return 1
        ticks = len(pilot.library) + 3          # a few spare ticks: the model gets chances before the pilot steps in
        report = pilot.run(ticks, o.seconds / ticks)
        lines.close()
        end = time.time() + 600
        while time.time() < end:                     # the take ends by itself; wait until its MP4 is written
            r = client.live().get("rec") or {}
            if not r.get("active") and not r.get("saving") and list((state / "recordings").glob("stage_*.mp4")):
                break
            time.sleep(1.0)
        files = sorted((state / "recordings").glob("stage_*.mp4"), key=lambda p: p.stat().st_mtime)
        if not files:
            _err("No recording was written")
            return 1
        shutil.copyfile(files[-1], out)
    except Exception as ex:
        _err(f"demo-pilot failed: {type(ex).__name__}: {ex}")
        return 1
    finally:
        if proc is not None:
            _stop_stage(proc, state)
        shutil.rmtree(work, ignore_errors=True)
    problems = []
    if o.no_audio:
        try:
            if make_silent(out, ffmpeg):
                print("The recorder wrote an audio track; it was stripped (video copied) so the file is silent.")
        except RuntimeError as ex:
            problems.append(str(ex))
    from . import quality
    card = quality.report_card(out, ffmpeg, picks=pick_log, library=library, seconds=o.seconds)    # gates and limits
    print(card.text())
    problems += ["report card: " + f for f in card.failures]
    if report.forced:
        print("Picked by the pilot, not the model: " + ", ".join(report.forced))
    print(f"Played {len(report.played)} of {len(report.required)} required clips. Wrote {out}")
    for p in problems:
        _err("FAILED: " + p)
    return 1 if problems else 0


def clip_descriptions(library, names, model, plan):
    """{clip: description} for --vision: cached ones are read; a missing one is made once from the thumbnail."""
    from . import clipdesc
    from . import localmodel as lm
    vl = lm.Ollama(model)
    return clipdesc.descriptions(library, names, lambda jpeg: vl.describe(jpeg, plan), model)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--offline" in argv:                          # a separate path: no Stage is started (stage.offline)
        from . import offline
        return offline.main([a for a in argv if a != "--offline"])
    return run_demo(parse_args(argv))
