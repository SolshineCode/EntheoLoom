"""A small model on this computer, kept out of the show's way (DESIGN.md "Local model").

The picture and the sound come first. So a local model runs on the processor (never the graphics card), on a few
threads, below normal priority, only when there is memory to spare, half as often on battery, and it stands aside
whenever the frame rate or the audio falls behind. It is asked to pick one move from a list Stage made, so whatever it
answers is either a valid move or nothing. Only a server on this computer is ever asked."""
import base64
import ctypes
import json
import os
import subprocess
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

SPARE_GB = 4.0               # memory left for the show and the system after the model has loaded
LOOPBACK = ("127.0.0.1", "localhost", "::1")
RUNNERS = ("llama-server", "ollama_llama_server")     # the processes that do the work (Ollama loads them on demand)
TIMEOUT_S = 60.0
STILL_MAX = 400_000          # bytes of one still of the output (a small JPEG): bigger takes too long on a processor
LOOKS = dict(busyness=("calm", "medium", "chaotic"), clear_subject=None)     # brightness is measured (`exposure`), not asked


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


def _run(argv):
    return subprocess.run(argv, capture_output=True, text=True, timeout=10).stdout


def runner_pids(platform=sys.platform, run=_run):
    """The process ids doing the model's work."""
    try:
        if platform == "win32":
            out = []
            for line in run(["tasklist", "/FO", "CSV", "/NH"]).splitlines():
                cells = [c.strip('"') for c in line.split('","')]
                if len(cells) > 1 and cells[0].strip('"').lower().removesuffix(".exe") in RUNNERS:
                    out.append(int(cells[1]))
            return out
        return [int(x) for name in RUNNERS[:1] for x in run(["pgrep", "-x", name]).split()]
    except Exception:
        return []


def lower_runners():
    """Put the model's processes below normal priority, so the show is scheduled first."""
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


def _post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class Ollama:
    """A model served by Ollama on this computer. Call `choose` off the render thread: it blocks for seconds."""

    def __init__(self, model, url="http://127.0.0.1:11434", post=_post, lower=lower_runners):
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != "http" or parts.hostname not in LOOPBACK:
            raise ValueError("a local model must be served on this computer (http://127.0.0.1:11434)")
        self.model, self.url, self.last_error = model, url.rstrip("/"), ""
        self._post, self._lower = post, lower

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
            self._lower()
            move = json.loads(reply["response"])["move"]
        except Exception as ex:
            self.last_error = f"{type(ex).__name__}: {ex}"[:200]
            return None
        self.last_error = ""
        return move - 1 if type(move) is int and 1 <= move <= len(moves) else None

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
            self._lower()
            seen = json.loads(reply["response"])
            for key, choices in LOOKS.items():
                if type(seen[key]) is not (bool if choices is None else str) or (choices and seen[key] not in choices):
                    raise ValueError(f"{key} is not one of the choices")
        except Exception as ex:
            self.last_error = f"{type(ex).__name__}: {ex}"[:200]
            return None
        self.last_error = ""
        return {k: seen[k] for k in LOOKS}


def exposure(rgb):
    """too_dark, good or too_bright, from the pixels of a still (h x w x 3, 0..255). A small vision model guessed this
    badly (it calls any black ground too dark), and counting is exact and free."""
    lum = rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
    if float((lum >= 40).mean()) < 0.02:                  # next to nothing is lit
        return "too_dark"
    if float(lum.mean()) > 190 or float((lum >= 240).mean()) > 0.5:
        return "too_bright"
    return "good"
