"""A small model on this computer, kept out of the show's way (DESIGN.md "Local model").

The picture and the sound come first. So a local model runs on the processor (never the graphics card), on a few
threads, below normal priority, only when there is memory to spare, half as often on battery, and it stands aside
whenever the frame rate or the audio falls behind. It is asked to pick one move from a list Stage made, so whatever it
answers is either a valid move or nothing. Only a server on this computer is ever asked."""
import base64
import ctypes
import json
import math
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL = "hf.co/LiquidAI/LFM3-VL-2B-GGUF:Q4_K_M"      # the one name for the default local model (Ollama pulls it from Hugging Face)
MODEL_INFO = dict(                                         # what `entheoloom model` says before it downloads the default
    name="LFM3-VL 2B (Liquid AI), 4-bit", source="Hugging Face", page="https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF",
    size_gb=1.3, licence="LFM Open License v1.0", licence_url="https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/blob/main/LICENSE",
    condition="free to use, change and share, also commercially, unless you or your organisation has a yearly revenue of "
              "10 million US dollars or more: then commercial use is not licensed (qualified non-profits may still use it "
              "for non-commercial or research purposes)")
SETUP_HINT = "run: entheoloom model"
OLLAMA_URL = "http://127.0.0.1:11434"
CUE_ONLY = frozenset(("cue_column", "cue_cell", "cue_only", "uncue"))     # all an idea offered to the model may do: PREVIEW
# 11 of 16 closest picks here; the plainer "fits best" 7 of 16 (tools/eval/wording.py, docs/research/local_model_eval)
REQUEST = "Choose the idea whose energy is closest to the energy of the music."
LOOK_EVERY = 4               # with looking switched on: one look at the output per this many questions
SPARE_GB = 4.0               # memory left for the show and the system after the model has loaded
LOOPBACK = ("127.0.0.1", "localhost", "::1")
RUNNERS = ("llama-server", "ollama_llama_server")     # the processes that do the work (Ollama loads them on demand) ...
SERVER = "ollama"                                     # ... or a child of the server with the server's own name ("ollama runner")
LOAD_NS = 500_000_000        # a reply whose load_duration is over this loaded the model (measured: 3.2 s to load, 0.02 s loaded)
TIMEOUT_S = 60.0
STILL_MAX = 400_000          # bytes of one still of the output (a small JPEG): bigger takes too long on a processor
LOOKS = dict(busyness=("calm", "medium", "chaotic"), clear_subject=None)     # brightness is measured (`exposure`), not asked
SCHEMA_SINCE = (0, 5, 0)     # the first Ollama whose `format` takes a JSON schema (older ones take only "json")
DESC_MAX = 90                # characters of a clip's description (stage.clipdesc)
DESCRIBE = ("This is one frame of a looping video clip for a live visuals show. Say what it shows in at most ten "
            "plain words: the subject, the colours, the mood. No full sentence.")


def schema_supported(version):
    """Whether an Ollama of this version ("0.40.21") holds an answer to a JSON schema. False when it cannot be read."""
    try:
        parts = tuple(int(x) for x in str(version).split("-")[0].split(".")[:3])
    except (TypeError, ValueError):
        return False
    return len(parts) == 3 and parts >= SCHEMA_SINCE


def one_line(text, most):
    """Model text made into one short line: no control characters, cut at a word where it can be."""
    t = " ".join("".join(ch if ch.isprintable() else " " for ch in str(text)).split()).strip(" .")
    if len(t) > most:
        t = t[:most].rsplit(" ", 1)[0] if " " in t[:most] else t[:most]
    return t


@dataclass(frozen=True)
class Plan:
    allowed: bool
    reason: str
    threads: int
    num_gpu: int
    max_model_gb: float
    interval_bars: int


def plan(logical, ram_free, on_battery):
    """How a local model may run here. `logical`: processor threads; `ram_free`: GB, None when it cannot be read."""
    threads = max(1, min(4, (logical or 1) // 4))
    most = 1.0 if ram_free is None else round(max(ram_free - SPARE_GB, 0.0), 1)
    allowed = most >= 1.0
    reason = "" if allowed else f"not enough free memory ({ram_free:.1f} GB): close other programs or play without it"
    return Plan(allowed, reason, threads, 0, most, 16 if on_battery else 8)


class Governor:
    """Stands the model aside when the show is struggling. Feed it about one sample a second."""
    STRIKES = 3               # bad samples in a row before it stops asking
    FIRST = 30.0              # seconds it waits after the first stall, doubling each time
    LONGEST = 600.0
    FORGIVE = 120.0           # this long without a bad sample and the next wait is the first one again

    def __init__(self, target_fps=60.0):
        self.target_fps, self.reason = float(target_fps), ""
        self._bad, self._stalls, self._until, self._last_bad = 0, 0, 0.0, None

    def sample(self, now, fps, audio_behind):
        why = ("the sound is falling behind" if audio_behind is not None and audio_behind > 0.1 else
               "the frame rate dropped" if fps is not None and 0 < fps < 0.9 * self.target_fps else "")
        if not why:
            self._bad = 0
            if self._last_bad is not None and now - self._last_bad >= self.FORGIVE:
                self._stalls = 0
            return
        self._bad += 1
        self._last_bad = now
        if self._bad >= self.STRIKES:
            self._until = now + min(self.FIRST * 2 ** self._stalls, self.LONGEST)
            self._stalls += 1
            self._bad, self.reason = 0, why

    def wait_left(self, now):
        return max(self._until - now, 0.0)

    def may_ask(self, now):
        if self.wait_left(now) > 0.0:
            return False
        self.reason = ""
        return True


def ram_free_gb():
    try:
        if sys.platform == "win32":
            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (n, ctypes.c_ulonglong) for n in ("total", "free", "tp", "fp", "tv", "fv", "xv")]
            s = Status(length=ctypes.sizeof(Status))
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
                return None
            return s.free / 2 ** 30
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2 ** 20
    except Exception:
        pass
    return None


def on_battery():
    """True only when it is known to be running on battery."""
    try:
        if sys.platform == "win32":
            class Power(ctypes.Structure):
                _fields_ = [(n, ctypes.c_ubyte) for n in ("ac", "flag", "percent", "saver")] + [("life", ctypes.c_ulong),
                                                                                                ("full", ctypes.c_ulong)]
            p = Power()
            return bool(ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p))) and p.ac == 0
        states = [f.read_text().strip() for f in Path("/sys/class/power_supply").glob("*/status")]
        return "Discharging" in states
    except Exception:
        return False


def processes():
    """[(pid, parent pid, name)] of the processes on this computer, [] when they cannot be listed. On Windows and Linux
    the system is asked directly and no program is started: a console window must never flash over the output."""
    out = []
    try:
        if sys.platform == "win32":
            from ctypes import wintypes

            class Entry(ctypes.Structure):
                _fields_ = [("size", wintypes.DWORD), ("usage", wintypes.DWORD), ("pid", wintypes.DWORD),
                            ("heap", ctypes.c_size_t), ("module", wintypes.DWORD), ("threads", wintypes.DWORD),
                            ("parent", wintypes.DWORD), ("priority", ctypes.c_long), ("flags", wintypes.DWORD),
                            ("exe", ctypes.c_wchar * 260)]
            k = ctypes.WinDLL("kernel32")
            k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
            k.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
            k.Process32FirstW.argtypes = k.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(Entry)]
            k.CloseHandle.argtypes = [wintypes.HANDLE]
            snap = k.CreateToolhelp32Snapshot(0x2, 0)                # TH32CS_SNAPPROCESS
            if not snap or snap == ctypes.c_void_p(-1).value:
                return []
            try:
                e = Entry()
                e.size = ctypes.sizeof(Entry)
                more = k.Process32FirstW(snap, ctypes.byref(e))
                while more:
                    out.append((int(e.pid), int(e.parent), e.exe))
                    more = k.Process32NextW(snap, ctypes.byref(e))
            finally:
                k.CloseHandle(snap)
        elif sys.platform.startswith("linux"):
            for d in Path("/proc").iterdir():
                if d.name.isdigit():
                    try:
                        stat = (d / "stat").read_text()
                        out.append((int(d.name), int(stat[stat.rindex(")") + 1:].split()[1]), stat[stat.index("(") + 1:stat.rindex(")")]))
                    except (OSError, ValueError):
                        pass
        else:
            for line in subprocess.run(["ps", "-axo", "pid=,ppid=,comm="], capture_output=True, text=True, timeout=10).stdout.splitlines():
                cells = line.split(None, 2)
                if len(cells) == 3:
                    out.append((int(cells[0]), int(cells[1]), cells[2].rsplit("/", 1)[-1]))
    except Exception:
        return []
    return out


def runner_pids(procs=None):
    """The process ids doing the model's work: a runner by name, or a child of the Ollama server that has the server's
    own name (newer Ollama starts itself again as "ollama runner"). The server itself is not one of them."""
    rows = []
    for row in (processes() if procs is None else procs):
        try:
            pid, parent, name = row
            if type(pid) is int and type(parent) is int and isinstance(name, str):
                rows.append((pid, parent, name.lower().removesuffix(".exe")))
        except (TypeError, ValueError):
            pass
    servers = {pid for pid, _, name in rows if name == SERVER}
    return sorted(pid for pid, parent, name in rows if name in RUNNERS or (name == SERVER and parent in servers))


def loaded_now(reply):
    """True when this reply from Ollama says the model was loaded for it (so its process is new)."""
    d = reply.get("load_duration") if isinstance(reply, dict) else None
    return isinstance(d, (int, float)) and not isinstance(d, bool) and d >= LOAD_NS


def lower_runners():
    """Put the model's processes below normal priority, so the show is scheduled first. Called once for each load of
    the model, not for each question."""
    for pid in runner_pids():
        try:
            if sys.platform == "win32":
                k = ctypes.windll.kernel32
                handle = k.OpenProcess(0x0200, False, pid)           # PROCESS_SET_INFORMATION
                if handle:
                    k.SetPriorityClass(handle, 0x4000)               # BELOW_NORMAL_PRIORITY_CLASS
                    k.CloseHandle(handle)
            else:
                os.setpriority(os.PRIO_PROCESS, pid, 10)
        except Exception:
            pass


_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))     # this computer is never asked through a proxy


def _post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with _DIRECT.open(req, timeout=timeout) as r:
        return json.loads(r.read())


class Ollama:
    """A model served by Ollama on this computer. Call `choose` off the render thread: it blocks for seconds."""

    def __init__(self, model, url="http://127.0.0.1:11434", post=_post, lower=lower_runners, get=None):
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != "http" or parts.hostname not in LOOPBACK:
            raise ValueError("a local model must be served on this computer (http://127.0.0.1:11434)")
        self.model, self.url, self.last_error = model, url.rstrip("/"), ""
        self._post, self._lower, self._lowered = post, lower, False
        self._get, self._schema = get or _get, None       # None: not known yet; asked once (/api/version)

    def schema_ok(self):
        """Whether this Ollama holds answers to a JSON schema: its version is asked once. A server that cannot say
        is tried with a schema; one that refuses it (`pick`) is then asked in plain text from then on."""
        if self._schema is None:
            try:
                self._schema = schema_supported(self._get(self.url + "/api/version", 3.0).get("version"))
            except Exception:
                return True                                   # unknown: try; a refusal switches it off for good
        return self._schema

    def pick(self, prompt, ids, plan, temperature=0.0, num_predict=48):
        """One of `ids` (names) for `prompt`, held to them by a JSON schema: {answer, raw, constrained}. `answer` is
        exactly one of `ids`, or None (an answer outside them is rejected, never guessed at). On an Ollama too old for
        a schema it is asked in plain text: then `constrained` is False, `answer` None, and the caller reads `raw`.
        Same limits as `complete`. Raises when the model cannot be asked."""
        ids = [str(i) for i in ids]
        opts = dict(num_gpu=plan.num_gpu, num_thread=plan.threads, temperature=float(temperature), num_ctx=2048,
                    num_predict=int(num_predict))
        if self.schema_ok():
            body = dict(model=self.model, stream=False, think=False, keep_alive="2m", prompt=prompt, options=opts,
                        format={"type": "object", "required": ["answer"],
                                "properties": {"answer": {"type": "string", "enum": ids}}})
            try:
                reply = self._post(self.url + "/api/generate", body, TIMEOUT_S)
            except urllib.error.HTTPError as ex:
                if ex.code != 400:
                    raise
                self._schema = False                          # an old server that refuses a schema: plain text from now
            else:
                self._settle(reply)
                raw = str(reply.get("response", ""))
                try:
                    ans = json.loads(raw).get("answer")
                except (ValueError, AttributeError):
                    ans = None
                ok = isinstance(ans, str) and ans in ids
                self.last_error = "" if ok else "the answer is not one of the options"
                return dict(answer=ans if ok else None, raw=raw, constrained=True)
        raw = self.complete(prompt, plan, temperature=temperature, num_predict=16)
        return dict(answer=None, raw=raw, constrained=False)

    def describe(self, jpeg, plan):
        """A few words on what one picture (a clip's thumbnail, never a camera picture) shows; None if it cannot say."""
        if not jpeg or len(jpeg) > STILL_MAX:
            self.last_error = "the picture is too big" if jpeg else "no picture"
            return None
        body = dict(model=self.model, stream=False, think=False, keep_alive="2m", prompt=DESCRIBE,
                    images=[base64.b64encode(jpeg).decode()],
                    options=dict(num_gpu=plan.num_gpu, num_thread=plan.threads, temperature=0.0, num_ctx=4096,
                                 num_predict=40))
        try:
            reply = self._post(self.url + "/api/generate", body, TIMEOUT_S * 3)
            self._settle(reply)
            text = one_line(reply["response"], DESC_MAX)
        except Exception as ex:
            self.last_error = f"{type(ex).__name__}: {ex}"[:200]
            return None
        self.last_error = ""
        return text or None

    def _settle(self, reply):
        """After an answer: the first one, and any that had to load the model again, came from a new process."""
        if not self._lowered or loaded_now(reply):
            self._lowered = True
            try:
                self._lower()
            except Exception:
                pass

    def choose(self, state, moves, request, plan):
        """The index of the move the model picks, or None."""
        menu = "\n".join(f"{i}. {m}" for i, m in enumerate(moves, 1))
        body = dict(model=self.model, stream=False, think=False, keep_alive="2m",
                    prompt=f"You are the VJ.\nCurrent show:\n{state}\n\nPossible moves:\n{menu}\n\nThe request: {request}\n"
                           'Answer with the number of the one move that does it, as JSON: {"move": <number>}',
                    format={"type": "object", "required": ["move"],
                            "properties": {"move": {"type": "integer", "minimum": 1, "maximum": len(moves)}}},
                    options=dict(num_gpu=plan.num_gpu, num_thread=plan.threads, temperature=0.0, num_ctx=4096,
                                 num_predict=40))
        try:
            reply = self._post(self.url + "/api/generate", body, TIMEOUT_S)
            self._settle(reply)
            move = json.loads(reply["response"])["move"]
        except Exception as ex:
            self.last_error = f"{type(ex).__name__}: {ex}"[:200]
            return None
        self.last_error = ""
        return move - 1 if type(move) is int and 1 <= move <= len(moves) else None

    def complete(self, prompt, plan, temperature=0.2, num_predict=16):
        """The model's plain text answer to a short prompt (the demo pilot parses it itself). Same limits as `choose`:
        processor only, few threads, below normal priority. Raises when the model cannot be asked."""
        body = dict(model=self.model, stream=False, think=False, keep_alive="2m", prompt=prompt,
                    options=dict(num_gpu=plan.num_gpu, num_thread=plan.threads, temperature=float(temperature), num_ctx=2048,
                                 num_predict=int(num_predict)))
        reply = self._post(self.url + "/api/generate", body, TIMEOUT_S)
        self._settle(reply)
        self.last_error = ""
        return str(reply["response"])

    def look(self, jpeg, plan):
        """What a vision model sees in one still of the output (never a camera picture), as {busyness,
        clear_subject}; None if it cannot say."""
        if len(jpeg) > STILL_MAX:
            self.last_error = "the picture is too big"
            return None
        props = {k: {"type": "boolean"} if v is None else {"type": "string", "enum": list(v)} for k, v in LOOKS.items()}
        body = dict(model=self.model, stream=False, think=False, keep_alive="2m",
                    prompt="This is a still from a live visuals show. Judge it: "
                           "busyness (calm, medium or chaotic), clear_subject (is there a clear figure or object). "
                           "Answer as JSON.",
                    images=[base64.b64encode(jpeg).decode()],
                    format={"type": "object", "properties": props, "required": list(LOOKS)},
                    options=dict(num_gpu=plan.num_gpu, num_thread=plan.threads, temperature=0.0, num_ctx=4096,
                                 num_predict=80))
        try:
            reply = self._post(self.url + "/api/generate", body, TIMEOUT_S * 3)
            self._settle(reply)
            seen = json.loads(reply["response"])
            for key, choices in LOOKS.items():
                if type(seen[key]) is not (bool if choices is None else str) or (choices and seen[key] not in choices):
                    raise ValueError(f"{key} is not one of the choices")
        except Exception as ex:
            self.last_error = f"{type(ex).__name__}: {ex}"[:200]
            return None
        self.last_error = ""
        return {k: seen[k] for k in LOOKS}


def decode_rgb(jpeg):
    """The pixels of a JPEG (h x w x 3), or None. Slow enough to stay off the render thread."""
    try:
        import io

        import numpy as np
        from PIL import Image
        return np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))
    except Exception:
        return None


def _one_line(text, most):
    """A name from the show as it is put into the model's text: one line, no control characters, not long."""
    return " ".join("".join(ch if ch.isprintable() else " " for ch in str(text)).split())[:most]


def exposure(rgb):
    """too_dark, good or too_bright, from the pixels of a still (h x w x 3, 0..255). A small vision model guessed this
    badly (it calls any black ground too dark), and counting is exact and free."""
    lum = rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
    if float((lum >= 40).mean()) < 0.02:                  # next to nothing is lit
        return "too_dark"
    if float(lum.mean()) > 190 or float((lum >= 240).mean()) > 0.5:
        return "too_bright"
    return "good"


def _get(url, timeout):
    with _DIRECT.open(url, timeout=timeout) as r:
        return json.loads(r.read())


def chosen_model(state_dir=None):
    """The model the operator chose with `entheoloom model --use NAME` (the `local_model` setting in the state folder,
    default: this project's stage_state), else DEFAULT_MODEL. Never raises."""
    try:
        from pathlib import Path
        from .settings import Settings
        state = Path(state_dir) if state_dir is not None else Path(__file__).resolve().parents[1] / "stage_state"
        return Settings(state / "settings.json", log=lambda m: None).get("local_model") or DEFAULT_MODEL
    except Exception:
        return DEFAULT_MODEL


def local_models(url=OLLAMA_URL, get=_get, timeout=3.0):
    """The names of the models Ollama has on this computer. OSError when Ollama does not answer."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "http" or parts.hostname not in LOOPBACK:
        raise ValueError("a local model must be served on this computer (http://127.0.0.1:11434)")
    data = get(url.rstrip("/") + "/api/tags", timeout)
    return [m["name"] for m in (data.get("models") or []) if isinstance(m, dict) and isinstance(m.get("name"), str)]


def has_model(names, model):
    want = model.lower()
    return any(n.lower() in (want, want + ":latest") for n in names)


def menu(options):
    """(lines, index) for the co-pilot's options: only ideas whose every command is a cue to PREVIEW are listed, so
    whatever the model answers cannot press GO, launch, stop, switch a pilot, touch the tempo or a safety control.
    `index[i]` is the place of line i in `options`."""
    lines, index = [], []
    for i, o in enumerate(options or []):
        kinds = o.get("kinds") if isinstance(o, dict) else None
        if not kinds or not set(kinds) <= CUE_ONLY or not isinstance(o.get("label"), str):
            continue
        e = o.get("energy")
        lines.append(_one_line(o["label"], 120) + (f", energy {e:.1f}" if isinstance(e, (int, float)) and not isinstance(e, bool) else ""))
        index.append(i)
    return lines, index


PICK_ONE_MAX, PICK_LINE_MAX, PICK_QUESTION_MAX = 48, 80, 400     # `pick_one`: entries of a list, and the length of each text


class LocalPicker:
    """The co-pilot's "Local model": picks one of the pilot's own ideas. `ask` never blocks (the model answers on a
    thread of its own, one question at a time) and never raises; `done(None)` means "no pick" and the pilot's own idea
    is used. It only ever sees ideas that go to PREVIEW (`menu`), and when it is asked is the co-pilot's decision."""

    def __init__(self, model=DEFAULT_MODEL, client=None, tags=local_models, logical=os.cpu_count, ram=ram_free_gb,
                 battery=on_battery, clock=time.monotonic, log=None, still=None, thread=True, target_fps=60.0, clip_folder=None):
        self.model, self.look, self.log, self.still = model or DEFAULT_MODEL, False, log, still
        self.describe, self.clip_folder = False, clip_folder     # the co-pilot's `describe`: clip id -> its folder, or None
        self.gov = Governor(target_fps)
        self._client = client or (lambda name: Ollama(name))
        self._tags, self._logical, self._ram, self._battery, self._clock, self._thread = tags, logical, ram, battery, clock, thread
        self._lock = threading.Lock()
        self._busy, self._closed, self._worker, self._asks, self._seen = False, False, None, 0, None
        self._decode, self._made = decode_rgb, None        # one client for the model, so its process is looked up once a load
        self._state, self._reason, self._latency, self._picks, self._told_aside = "ready", "", None, 0, False

    # ---- the show's health (about once a second, from the render thread)
    def sample(self, fps, audio_behind):
        self.gov.sample(self._clock(), fps, audio_behind)

    def status(self):
        """For the panel: {state: ready | thinking | aside | missing | no_ollama | memory | error, reason, model, hint,
        latency_s (the last pick), wait_s (while standing aside), picks}."""
        now = self._clock()
        wait = self.gov.wait_left(now)
        with self._lock:
            state, reason = self._state, self._reason
            if self._busy:
                state, reason = "thinking", ""
            elif wait > 0.0:
                state, reason = "aside", f"standing aside for {math.ceil(wait)} s: {self.gov.reason}"
            elif state == "aside":
                state, reason = "ready", ""
            return dict(state=state, reason=reason, model=self.model, hint=SETUP_HINT if state in ("missing", "no_ollama") else "",
                        latency_s=self._latency, wait_s=int(math.ceil(wait)), picks=self._picks)

    def aside(self):
        """"" while the model may be asked, else why not ("standing aside for 28 s: the frame rate dropped"): for anything
        else that would use the model (the Assistant's local back end)."""
        wait = self.gov.wait_left(self._clock())
        return f"standing aside for {math.ceil(wait)} s: {self.gov.reason}" if wait > 0.0 else ""

    def _event(self, **ev):
        if self.log is not None:
            try:
                self.log(ev)
            except Exception:
                pass

    def _set(self, state, reason=""):
        with self._lock:
            self._state, self._reason = state, reason

    def _ready(self):
        """A plan when the model can be asked now, else None (and the state says why). Asks only this computer."""
        try:
            pl = plan(self._logical(), self._ram(), self._battery())
        except Exception:
            pl = plan(None, None, False)
        if not pl.allowed:
            self._set("memory", pl.reason)
            return None
        try:
            names = self._tags()
        except Exception:
            self._set("no_ollama", "Ollama is not running on this computer (it runs the local model). Start it, or " + SETUP_HINT)
            return None
        if not has_model(names, self.model):
            self._set("missing", f"the model is not on this computer. {SETUP_HINT}  (or: ollama pull {self.model})")
            return None
        return pl

    def probe(self):
        """Check, off the caller's thread, that the model can be asked, so the panel can say what is missing."""
        self._start(lambda: self._ready() and self._set("ready") and None)

    def _start(self, work):
        with self._lock:
            if self._busy or self._closed:
                return False
            self._busy = True

        def run():
            after = None
            try:
                after = work()
            except Exception as ex:
                self._set("error", f"{type(ex).__name__}: {ex}"[:200])
            finally:
                with self._lock:
                    self._busy = False
            if callable(after):                     # the answer goes out once this is no longer busy
                try:
                    after()
                except Exception:
                    pass
        if self._thread:
            self._worker = threading.Thread(target=run, name="stage-local-model", daemon=True)
            self._worker.start()
        else:
            run()
        return True

    def pick_one(self, question, options):
        """BLOCKING (seconds; never call it on the render thread): the index of the ONE entry of `options` the model
        picks for `question`, or None (the model is not here, it stands aside because the show struggles, it is busy,
        or it gave no usable answer). The model is shown the question and the entries, nothing else. Used by a theme's
        storyboard (stage.themeshow.plan_with), which checks every pick."""
        if (not isinstance(question, str) or not question.strip() or not isinstance(options, (list, tuple))
                or not 2 <= len(options) <= PICK_ONE_MAX or not all(isinstance(o, str) and o.strip() for o in options)):
            return None
        if self.gov.wait_left(self._clock()) > 0.0:
            return None
        with self._lock:
            if self._busy or self._closed:
                return None
            self._busy = True
        try:
            pl = self._ready()
            if pl is None:
                return None
            if self._made is None:
                self._made = self._client(self.model)
            t0 = time.perf_counter()
            i = self._made.choose("(a show is being planned: nothing plays yet)", [" ".join(o.split())[:PICK_LINE_MAX] for o in options],
                                  " ".join(question.split())[:PICK_QUESTION_MAX], pl)
            ok = type(i) is int and 0 <= i < len(options)
            self._event(what="choice", ok=ok, model=self.model, options=len(options), latency_s=round(max(time.perf_counter() - t0, 0.0), 3),
                        threads=pl.threads)
            return i if ok else None
        except Exception as ex:
            self._set("error", f"{type(ex).__name__}: {ex}"[:200])
            return None
        finally:
            with self._lock:
                self._busy = False

    def ask(self, context, done):
        """`context`: the co-pilot's {ask: "pick", options: [{n, label, energy, kinds}], energy, phase, playing_tags}.
        `done({pick: n, why: ""})` or `done(None)`, from another thread (or at once)."""
        now = self._clock()
        options = context.get("options") if isinstance(context, dict) else None
        lines, index = menu(options)
        may = self.gov.may_ask(now)
        if may:
            self._told_aside = False
        if not lines or not may:
            if lines and not self._told_aside:      # said once for each time it stands aside
                self._told_aside = True
                self._event(what="aside", why=self.gov.reason, wait_s=round(self.gov.wait_left(now), 1), model=self.model)
            done(None)
            return
        self._asks += 1
        shot = None
        if self.look and self.still is not None and self._asks % LOOK_EVERY == 0:
            try:
                shot = self.still()                 # the engine's JPEG of the OUTPUT (None while a camera is open)
                shot = shot[0] if isinstance(shot, tuple) else shot
                shot = bytes(shot) if isinstance(shot, (bytes, bytearray)) and shot else None
            except Exception:
                shot = None
        if shot is None and not self.look:
            self._seen = None

        def work():
            answer = None
            try:
                answer = self._pick(context, options, lines, index, shot)
            except Exception as ex:
                self._set("error", f"{type(ex).__name__}: {ex}"[:200])
            return lambda: done(answer)
        if not self._start(work):
            done(None)

    def _pick(self, context, options, lines, index, shot):
        pl = self._ready()
        if pl is None:
            return None
        if pl.interval_bars > 8 and self._asks % 2 == 0:       # on battery: half as often
            self._set("ready", "on battery: every other idea is the pilot's own")
            return None
        if self._made is None:
            self._made = self._client(self.model)
        model = self._made
        if shot is not None:
            t0 = time.perf_counter()
            seen = model.look(shot, pl)
            if seen is not None:
                rgb = self._decode(shot)                    # here, on the model's thread: never on the render thread
                seen = dict(seen, exposure=exposure(rgb)) if rgb is not None else dict(seen)
                self._event(what="look", model=self.model, seen=seen, latency_s=round(time.perf_counter() - t0, 3))
            self._seen = seen
        state = show_text(context, self._seen)
        if self.describe:
            lines = self._described(options, lines, index, model, pl)
        t0 = time.perf_counter()
        i = model.choose(state, lines, REQUEST, pl)
        latency = round(max(time.perf_counter() - t0, 0.0), 3)
        ok = type(i) is int and 0 <= i < len(lines)
        pick = index[i] + 1 if ok else None
        err = "" if ok else (getattr(model, "last_error", "") or "no usable answer")
        with self._lock:
            self._latency = latency
            self._picks += 1 if ok else 0
            self._state, self._reason = ("ready", "") if ok else ("error", "the model gave no pick: " + err)
        self._event(what="pick", ok=ok, model=self.model, pick=pick, latency_s=latency, threads=pl.threads,
                    options=[dict(n=options[j].get("n"), label=options[j].get("label"), energy=options[j].get("energy")) for j in index],
                    **({} if ok else dict(error=err)))
        return dict(pick=pick, why="") if ok else None

    def _described(self, options, lines, index, model, pl):
        """The menu lines with "(a few words)" on each idea's clips: from the cache beside the clip, else made once
        from its thumbnail (on this, the model's thread). A line stays as it was when none can be had."""
        from . import clipdesc
        say = getattr(model, "describe", None)
        folder = self.clip_folder
        if not callable(folder):
            return lines
        out = []
        for line, j in zip(lines, index):
            words = []
            for cid in (options[j].get("clip_ids") or [])[:2]:
                try:
                    where = folder(cid)
                    text = where and (clipdesc.ensure(where, (lambda jpeg: say(jpeg, pl)) if callable(say) else None, self.model))
                except Exception:
                    text = None
                if text:
                    words.append(_one_line(text, DESC_MAX))
            label, sep, rest = line.partition(", energy ")
            out.append(label + (f" ({'; '.join(words)})" if words else "") + sep + rest)
        return out

    def close(self):
        with self._lock:
            self._closed = True
        w = self._worker
        if w is not None and w.is_alive():
            w.join(1.0)


def show_text(context, seen=None):
    """The few facts the model is given about the show (never audio, lyrics or a camera picture)."""
    out = []
    e, phase = context.get("energy"), context.get("phase")
    if isinstance(e, (int, float)) and not isinstance(e, bool):
        out.append(f"Energy of the music: {round(float(e), 2)} (0 is quiet, 1 is loud).")
    if isinstance(phase, str) and phase:
        out.append(f"Part of the track: {_one_line(phase, 24)}.")
    tags = [t for t in (context.get("playing_tags") or []) if isinstance(t, str)][:8]
    if tags:
        out.append("Playing now: " + ", ".join(_one_line(t, 24) for t in tags) + ".")
    if seen:
        bits = [f"busyness {seen['busyness']}"] if seen.get("busyness") else []
        if "clear_subject" in seen:
            bits.append("a clear subject" if seen["clear_subject"] else "no clear subject")
        if seen.get("exposure"):
            bits.append(f"exposure {seen['exposure']}")
        out.append("The picture now: " + ", ".join(bits) + ".")
    return "\n".join(out) or "A live show."
