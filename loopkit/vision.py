"""Vision events of a clip: an opt-in, upload-time look at the frames by a vision model, which labels the clip and names
the moments that matter (an impact, a reveal, a transition, a peak, the loop seam, a calm), tied to the beat grid so a
player can put one of them on the music.

    python -m loopkit.vision CLIP_OR_FOLDER [...] [--backend local|agy] [--write]     analyse clips already in a library
    python -m loopkit.ingest SOURCE --vision-events local|agy|off                       the same, as a clip is made

Off by default. Nothing here runs unless a backend is named for that run.

How it works (cheap, then the model):
  1. Candidates. A frame-difference series gives candidate times without any model: hard cuts, motion peaks, the
     steepest rise, the calmest point and (for a loop) the seam. The model ranks and labels candidates, so it never has to
     guess a time from nothing, and an event it names near a candidate is refined to the candidate's exact frame.
  2. Frames. Up to MAX_SAMPLES frames (uniform, plus extra frames around the biggest candidates) are put on timestamped
     contact sheets (12 frames to a sheet, each cell labelled with its frame number and time, candidates starred).
  3. Backend. `local` asks the local Ollama vision model (the default model of Stage's local pilot) with constrained
     JSON-schema answers: the frame it names must be one of the frames on the sheet. It is bounded: a timeout per call and
     a budget for the whole clip. `agy` asks Gemini through the Antigravity CLI. THAT SENDS THE CLIP'S FRAMES TO AN
     EXTERNAL SERVICE, so it is never automatic: it runs only when `agy` is named for that run.
  4. Beat grid. Each event time becomes a position in beats of the clip's own tempo (stored or given), snapped to the
     nearest beat with its residual in beats and milliseconds. The strongest event is the `anchor`: its phase inside a
     beat is what Stage's tempo match (`--tempo-match auto+vision`) can lock to the music when the motion has no
     confident peak of its own.

A failure of any kind (no Ollama, no agy, a timeout, an answer that is not JSON) never fails an ingest: the clip is kept
and the sidecar's `vision` field says `status: failed` and why. The result is an additive sidecar field (FORMAT.md,
"Vision events"): older readers ignore it. It is a model's reading of a picture, not a fact about it; see the honest
spot-check numbers in docs/vision_events.md.
"""
import argparse
import base64
import io
import json
import math
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

METHOD = "vision-v1"
BACKENDS = ("off", "local", "agy", "both")
KINDS = ("impact", "reveal", "transition", "peak", "loop-seam", "calm")
HINTS = ("transition", "peak", "rise", "calm", "loop-seam")
STATUSES = ("ok", "failed", "skipped")
DEFAULT_MODEL = "hf.co/LiquidAI/LFM3-VL-2B-GGUF:Q4_K_M"      # the same one name as stage.localmodel.DEFAULT_MODEL
OLLAMA_URL = "http://127.0.0.1:11434"
LOOPBACK = ("127.0.0.1", "localhost", "::1")

MAX_CANDIDATES = 12
MIN_SAMPLES, MAX_SAMPLES = 16, 48
SHEET_FRAMES, SHEET_COLS, CELL_W = 12, 4, 320
MAX_SHEET_BYTES = 700_000
MAX_EVENTS, MAX_TAGS, MAX_TAG_LEN, MAX_LABEL, MAX_TITLE, MAX_TEXT = 24, 8, 24, 60, 80, 240
MIN_GAP_S = 0.15                     # events closer than this are one event (the stronger one stays)
REFINE_S = 0.25                      # a model's frame is moved to a candidate this near
ANCHOR_MIN = 0.4                     # weakest strength an anchor may have
ANCHOR_TRUST = 0.5                   # confidence from which tempo match may lock to an anchor (stage.tempomatch)
ANALYSIS_WIDTH = 384                 # sheet frames come from one decode at this width; candidates use a 96 px copy
LOCAL_CALL_TIMEOUT, LOCAL_BUDGET = 90.0, 300.0
AGY_TIMEOUT, AGY_IDLE = 900, 600


class ConsentError(ValueError):
    """agy or both was asked for without saying the clip's frames may leave this computer."""


def sends_frames_out(backend: str) -> bool:
    """Whether the backend sends the clip's frames to an external service (agy, and both, which includes it)."""
    return backend in ("agy", "both")


def check_consent(backend: str, confirmed: bool, interactive: bool = False) -> None:
    """ConsentError unless the backend keeps the frames on this computer, or `confirmed` is true (the panel's consent box,
    an agent's confirm_external, the CLI's --confirm-external), or a person is at a terminal and named it themselves."""
    if sends_frames_out(backend) and not (confirmed or interactive):
        raise ConsentError(f"the {backend} backend sends the clip's frames to an external service (Google's Gemini). "
                           "Say so explicitly for this run: confirm_external true (control command, HTTP API) or --confirm-external (command line)")


class VisionError(RuntimeError):
    """A backend could not give an answer (the message says why). Never escapes ingest."""


def parse_backend(text) -> str:
    """The backend named by `text` (None or "" is off). ValueError for anything else."""
    if text is None or text is False:
        return "off"
    t = str(text).strip().lower()
    if t == "":
        return "off"
    if t not in BACKENDS:
        raise ValueError(f"vision events must be one of {', '.join(BACKENDS)}, not {text!r}")
    return t


# ---------------------------------------------------------------- 1. candidates

def _smooth(x, k):
    k = max(1, int(k))
    if k == 1 or len(x) < k:
        return np.asarray(x, float)
    pad = np.concatenate([np.full(k // 2, x[0]), x, np.full(k - 1 - k // 2, x[-1])])
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def candidates(gray, fps: float, circular: bool = False, max_n: int = MAX_CANDIDATES) -> list:
    """Candidate event times from the picture alone: [{frame, t, score 0..1, hint}] strongest first, at least a quarter
    second apart. `gray` is (n, h, w). hint: transition (a hard cut), peak (motion peak), rise (motion picks up), calm
    (motion at its lowest), loop-seam. A still or very short clip gives []."""
    g = np.asarray(gray, np.float32)
    n = len(g)
    fps = float(fps)
    if g.ndim != 3 or n < 8 or not (math.isfinite(fps) and fps > 0):
        return []
    e = np.abs(np.diff(g, axis=0)).reshape(n - 1, -1).mean(axis=1)       # e[i]: the change from frame i to i + 1
    if float(e.max()) < 1e-3:
        return []
    top = float(e.max())
    out = []
    # hard cuts: a change far above the neighbours' typical change
    for i in range(len(e)):
        lo, hi = max(0, i - 6), min(len(e), i + 7)
        nb = np.concatenate([e[lo:i], e[i + 1:hi]])
        base = float(np.median(nb)) if len(nb) else 0.0
        if e[i] >= 0.2 * top and e[i] > 6.0 * base + 1.0:
            out.append(dict(frame=i + 1, score=float(e[i] / top), hint="transition", ratio=float(e[i] / (base + 1e-6))))
    # motion peaks, the steepest rise and the calmest point of the smoothed series
    k = max(3, int(round(0.25 * fps)) | 1)
    s = _smooth(e, k)
    rng = float(s.max() - s.min())
    if rng > 1e-6:
        for i in range(1, len(s) - 1):
            if s[i] > s[i - 1] and s[i] >= s[i + 1] and (s[i] - s.min()) >= 0.3 * rng:
                out.append(dict(frame=i + 1, score=float(0.15 + 0.85 * (s[i] - s.min()) / rng) * 0.9, hint="peak"))
        d = np.diff(s)
        if len(d) and float(d.max()) > 0.05 * rng:
            out.append(dict(frame=int(np.argmax(d)) + 1, score=0.55, hint="rise"))
        out.append(dict(frame=int(np.argmin(s)) + 1, score=0.25, hint="calm"))
    if circular:
        out.append(dict(frame=0, score=0.3, hint="loop-seam"))
    out.sort(key=lambda c: -c["score"])
    gap = max(2, int(round(0.25 * fps)))
    kept = []
    for c in out:
        c["frame"] = int(min(max(c["frame"], 0), n - 1))
        if all(abs(c["frame"] - k2["frame"]) >= gap or (c["hint"] == "loop-seam") != (k2["hint"] == "loop-seam") and c["frame"] != k2["frame"]
               for k2 in kept):
            kept.append(c)
        if len(kept) >= max_n:
            break
    return [dict(frame=c["frame"], t=round(c["frame"] / fps, 4), score=round(min(1.0, c["score"]), 4), hint=c["hint"])
            for c in kept]


# ---------------------------------------------------------------- 2. frames and contact sheets

def select_frames(n: int, cands, max_samples: int = MAX_SAMPLES) -> list:
    """The frame numbers to show the model: uniform (about 20) plus every candidate, plus frames just before and after
    the strongest candidates, at most `max_samples`, sorted. A clip with few frames shows them all."""
    n = int(n)
    if n <= 0:
        return []
    if n <= max_samples and n <= MIN_SAMPLES:
        return list(range(n))
    base = int(min(n, max(MIN_SAMPLES, min(20, max_samples // 2))))
    idx = set(int(round(v)) for v in np.linspace(0, n - 1, base))
    extra = []
    for rank, c in enumerate(sorted(cands, key=lambda c: -c["score"])):
        extra.append((0, c["frame"]))
        if rank < 4:
            extra += [(1, c["frame"] - 2), (1, c["frame"] + 2)]
    extra.sort(key=lambda p: p[0])
    for _, f in extra:
        if 0 <= f < n and len(idx) < max_samples:
            idx.add(int(f))
    if len(idx) > max_samples:                       # a small cap: thin the uniform frames first, never the candidates
        keep = {c["frame"] for c in cands}
        spare = sorted(idx - keep)
        while len(idx) > max_samples and spare:
            idx.discard(spare.pop(len(spare) // 2))
        idx = set(sorted(idx)[:max_samples]) if len(idx) > max_samples else idx
    return sorted(idx)


def _font(size):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                                 # an older Pillow: the fixed small font
        return ImageFont.load_default()


def contact_sheets(frames, fps: float, marks=(), per_sheet: int = SHEET_FRAMES, cols: int = SHEET_COLS,
                   cell_w: int = CELL_W) -> list:
    """Timestamped contact sheets of `frames` (a mapping frame number -> (h, w, 3) uint8 RGB): a list of
    {jpeg, frames, name}. Each cell is labelled `#frame  seconds`; frames in `marks` (the candidates) get a star."""
    from PIL import Image, ImageDraw
    fps = float(fps)
    idx = sorted(frames)
    marks = set(marks)
    sheets = []
    for s, a in enumerate(range(0, len(idx), per_sheet)):
        part = idx[a:a + per_sheet]
        h0, w0 = frames[part[0]].shape[:2]
        cw = min(cell_w, w0)
        ch = max(2, int(round(h0 * cw / w0)))
        rows = (len(part) + cols - 1) // cols
        canvas = Image.new("RGB", (cols * cw, rows * ch), (0, 0, 0))
        font = _font(max(12, ch // 9))
        for k, f in enumerate(part):
            im = Image.fromarray(np.asarray(frames[f], np.uint8)).resize((cw, ch))
            d = ImageDraw.Draw(im)
            text = f"#{f}  {f / fps:.2f}s" + (" *" if f in marks else "")
            tw = d.textlength(text, font=font)
            d.rectangle([0, 0, tw + 8, max(14, ch // 8)], fill=(0, 0, 0))
            d.text((4, 1), text, fill=(255, 255, 80), font=font)
            canvas.paste(im, ((k % cols) * cw, (k // cols) * ch))
        for q in (85, 70, 55, 40):
            buf = io.BytesIO()
            canvas.save(buf, "JPEG", quality=q)
            if buf.tell() <= MAX_SHEET_BYTES:
                break
        sheets.append(dict(jpeg=buf.getvalue(), frames=list(part), name=f"sheet{s}.jpg"))
    return sheets


# ---------------------------------------------------------------- reading an answer

def _one_line(text, most):
    t = " ".join("".join(ch if ch.isprintable() else " " for ch in str(text)).split()).strip()
    if len(t) > most:
        t = t[:most].rsplit(" ", 1)[0] if " " in t[:most] else t[:most]
    return t


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def normalize(raw, n: int, fps: float, cands, backend: str, model: str) -> dict:
    """A backend's raw answer -> {backend, model, title, description, tags, events}, every field bounded and valid.
    An event is named by `frame` or `t_seconds` (or `t`); one outside the clip is dropped; an unknown kind becomes
    `peak`; a strength that is not a number becomes 0.5. An event within REFINE_S of a candidate moves to its exact
    frame (refined: true). Events closer than MIN_GAP_S are one (the stronger stays)."""
    raw = raw if isinstance(raw, dict) else {}
    fps = float(fps)
    tags = []
    for t in raw.get("tags") or []:
        if isinstance(t, str):
            t = _one_line(t, 99).lower()
            if t and len(t) <= MAX_TAG_LEN and t not in tags:
                tags.append(t)
    evs = []
    tol = max(2, int(round(REFINE_S * fps)))
    for e in raw.get("events") or []:
        if not isinstance(e, dict):
            continue
        if _num(e.get("frame")):
            f = int(round(e["frame"]))
        elif _num(e.get("t_seconds", e.get("t"))):
            f = int(round(float(e.get("t_seconds", e.get("t"))) * fps))
        else:
            continue
        if not 0 <= f < n:
            continue
        f_model = f
        near = min(cands, key=lambda c: abs(c["frame"] - f), default=None)
        refined = bool(near is not None and abs(near["frame"] - f) <= tol)
        if refined:
            f = near["frame"]
        kind = e.get("kind") if e.get("kind") in KINDS else "peak"
        s = float(e["strength"]) if _num(e.get("strength")) else 0.5
        label = _one_line(e.get("label", ""), MAX_LABEL) or kind
        evs.append(dict(t=round(f / fps, 4), frame=f, label=label, kind=kind, strength=round(min(1.0, max(0.0, s)), 3),
                        refined=refined, t_model=round(f_model / fps, 4)))
    evs.sort(key=lambda e: e["t"])
    merged = []
    for e in evs:
        if merged and e["t"] - merged[-1]["t"] < MIN_GAP_S:
            if e["strength"] > merged[-1]["strength"]:
                merged[-1] = e
        else:
            merged.append(e)
    if len(merged) > MAX_EVENTS:
        merged = sorted(sorted(merged, key=lambda e: -e["strength"])[:MAX_EVENTS], key=lambda e: e["t"])
    return dict(backend=backend, model=_one_line(model, 120), title=_one_line(raw.get("title", ""), MAX_TITLE),
                description=_one_line(raw.get("description", ""), MAX_TEXT), tags=tags[:MAX_TAGS], events=merged)


def extract_json(text):
    """The first JSON object in `text` that has an `events` key, else the first JSON object, else None (a reply with
    prose or a code fence around it is fine)."""
    if not isinstance(text, str):
        return None
    dec = json.JSONDecoder()
    first = None
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = dec.raw_decode(text[m.start():])
        except ValueError:
            continue
        if isinstance(obj, dict):
            if "events" in obj:
                return obj
            first = first or obj
    return first


# ---------------------------------------------------------------- 4. the beat grid

def beat_events(events, bpm: float, fps: float, downbeat_frame: int = 0) -> list:
    """Each event as a position in beats of the clip's tempo, snapped to the nearest beat: `beat_pos` (beats from the
    downbeat frame), `snap` (the whole beat it is nearest to), `offset_beats` (its residual, -0.5..0.5) and
    `offset_ms`. [] when the tempo is unusable."""
    if not (_num(bpm) and bpm > 0 and _num(fps) and fps > 0):
        return []
    out = []
    for e in events:
        pos = (e["frame"] - downbeat_frame) / float(fps) * bpm / 60.0
        snap = int(round(pos))
        off = pos - snap
        out.append(dict(frame=e["frame"], t=e["t"], label=e["label"], kind=e["kind"], strength=e["strength"],
                        refined=bool(e.get("refined", False)), **({"t_model": e["t_model"]} if "t_model" in e else {}), beat_pos=round(pos, 4), snap=snap,
                        offset_beats=round(off, 4), offset_ms=round(off * 60000.0 / bpm, 2)))
    return out


def anchor(beat_evts) -> Optional[dict]:
    """The event a clip's phase is locked on: the strongest that is not a calm or the loop seam (the seam is frame 0,
    phase 0 by definition: no information) (ties go to the one a motion peak
    confirms), if it is at least ANCHOR_MIN strong. {frame, t, label, kind, strength, beat_pos, phase_beats (0..1
    inside a beat), confidence}, or None."""
    best = None
    for e in beat_evts or []:
        if e["kind"] in ("calm", "loop-seam") or e["strength"] < ANCHOR_MIN:
            continue
        key = (e["strength"], 1 if e.get("refined") else 0)
        if best is None or key > best[0]:
            best = (key, e)
    if best is None:
        return None
    e = best[1]
    conf = min(1.0, e["strength"] * (1.0 if e.get("refined") else 0.9))
    return dict(frame=e["frame"], t=e["t"], label=e["label"], kind=e["kind"], strength=e["strength"],
                beat_pos=e["beat_pos"], phase_beats=round(e["beat_pos"] % 1.0, 4), confidence=round(conf, 3))


def vision_block(norm: dict, bpm, fps: float, downbeat_frame: int = 0, latency_s: float = 0.0, note: str = "") -> dict:
    """The additive sidecar field `vision` of a finished analysis (status ok)."""
    be = beat_events(norm["events"], bpm, fps, downbeat_frame)
    return dict(status="ok", method=METHOD, backend=norm["backend"], model=norm["model"], title=norm["title"],
                description=norm["description"], tags=list(norm["tags"]), events=[dict(e) for e in norm["events"]],
                bpm=None if not _num(bpm) else round(float(bpm), 4), beat_events=be, anchor=anchor(be),
                latency_s=round(float(latency_s), 2), note=_one_line(note, 200))


def failed_block(backend: str, model: str, why, status: str = "failed") -> dict:
    """The `vision` field of an analysis that did not happen: why, and no events."""
    return dict(status=status, method=METHOD, backend=backend if backend in BACKENDS else "local",
                model=_one_line(model or "", 120), title="", description="", tags=[], events=[], bpm=None,
                beat_events=[], anchor=None, latency_s=0.0, note=_one_line(why, 200) or "failed")


# ---------------------------------------------------------------- 3. backends

_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))     # this computer is never asked through a proxy


def _post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with _DIRECT.open(req, timeout=timeout) as r:
        return json.loads(r.read())


def _schema_overview():
    return {"type": "object", "required": ["title", "description", "tags"],
            "properties": {"title": {"type": "string", "maxLength": MAX_TITLE},
                           "description": {"type": "string", "maxLength": MAX_TEXT},
                           "tags": {"type": "array", "maxItems": MAX_TAGS, "items": {"type": "string", "maxLength": MAX_TAG_LEN}}}}


def _schema_events(frames, most=3):
    return {"type": "object", "required": ["events"],
            "properties": {"events": {"type": "array", "maxItems": most, "items": {
                "type": "object", "required": ["frame", "label", "kind", "strength"],
                "properties": {"frame": {"type": "integer", "enum": [int(f) for f in frames]},
                               "label": {"type": "string", "maxLength": MAX_LABEL},
                               "kind": {"type": "string", "enum": list(KINDS)},
                               "strength": {"type": "number", "minimum": 0, "maximum": 1}}}}}}


class LocalBackend:
    """The local Ollama vision model (on this computer, never a remote address), asked with JSON-schema answers: the
    frame it names must be one of the frames on the sheet it was shown. One overview question, then one per sheet.
    Bounded: `timeout` per call and `budget_s` for the whole clip; what was answered by then is kept."""
    name = "local"

    def __init__(self, model: str = DEFAULT_MODEL, url: str = OLLAMA_URL, post: Callable = _post,
                 timeout: float = LOCAL_CALL_TIMEOUT, budget_s: float = LOCAL_BUDGET, clock: Callable = time.monotonic,
                 num_gpu: Optional[int] = 0):
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != "http" or parts.hostname not in LOOPBACK:
            raise ValueError("a local model must be served on this computer (http://127.0.0.1:11434)")
        self.model, self.url, self._post, self.timeout, self.budget_s = model, url.rstrip("/"), post, float(timeout), float(budget_s)
        self._clock, self.num_gpu = clock, num_gpu               # num_gpu 0: the CPU, as Stage's pilot does; None lets Ollama choose

    def _ask(self, prompt, jpeg, schema, timeout, num_predict):
        opts = dict(temperature=0.0, num_ctx=4096, num_predict=num_predict)
        if self.num_gpu is not None:
            opts["num_gpu"] = int(self.num_gpu)
        body = dict(model=self.model, stream=False, think=False, keep_alive="2m", prompt=prompt, options=opts,
                    images=[base64.b64encode(jpeg).decode()], format=schema)
        try:
            reply = self._post(self.url + "/api/generate", body, timeout)
        except urllib.error.HTTPError as ex:
            if ex.code != 400:
                raise
            body.pop("format")                                   # an old server that refuses a schema: plain text, parsed
            reply = self._post(self.url + "/api/generate", body, timeout)
        text = str(reply.get("response", ""))
        try:
            obj = json.loads(text)
        except ValueError:
            obj = extract_json(text)
        if not isinstance(obj, dict):
            raise VisionError("the model's answer was not JSON")
        return obj

    def run(self, sheets, cands, fps: float, n: int, **_) -> dict:
        start = self._clock()
        raw = dict(title="", description="", tags=[], events=[], note="")
        got, notes = 0, []
        cand_f = {c["frame"] for c in cands}
        jobs = [("overview", sheets[0])] + [("events", s) for s in sheets]
        for kind, sh in jobs:
            left = self.budget_s - (self._clock() - start)
            if left <= 1.0:
                notes.append("stopped at the time budget")
                break
            to = min(self.timeout, left)
            try:
                if kind == "overview":
                    obj = self._ask("These frames come from one short looping video clip, in time order. Give a short title, "
                                    "a one sentence description of what it shows and a few tags.",
                                    sh["jpeg"], _schema_overview(), to, 160)
                    raw["title"], raw["description"], raw["tags"] = obj.get("title", ""), obj.get("description", ""), obj.get("tags", [])
                else:
                    fr = ", ".join(f"{f} ({f / float(fps):.2f}s)" for f in sh["frames"])
                    star = [f for f in sh["frames"] if f in cand_f]
                    prompt = ("This contact sheet shows frames of a short video clip in time order; each is labelled with its "
                              f"frame number and time. Frames: {fr}." +
                              (f" Frames {', '.join(map(str, star))} (starred) have the biggest change from the frame before." if star else "") +
                              " Name up to 3 key events: the frame where something important happens, a short label, its kind "
                              "(impact: a hit or flash, reveal: something appears or opens, transition: a cut or change of scene, "
                              "peak: motion at its strongest, loop-seam: where the loop restarts, calm: stillness) and a strength from 0 to 1. "
                              "If nothing happens, give an empty list.")
                    obj = self._ask(prompt, sh["jpeg"], _schema_events(sh["frames"]), to, 260)
                    raw["events"] += [e for e in obj.get("events", []) if isinstance(e, dict)]
                got += 1
            except Exception as ex:
                if got == 0:
                    raise VisionError(f"{type(ex).__name__}: {ex}"[:200]) from ex
                notes.append(f"stopped early ({type(ex).__name__})")
                break
        raw["note"] = "; ".join(notes)
        return raw


def agy_run(prompt: str, cwd: str, timeout: float, idle: float, model: Optional[str] = None) -> str:
    """Ask the Antigravity CLI (`agy --print`) through a ConPTY and return its answer text. agy shows its answer as a
    TTY animation, so a plain pipe gets nothing; a pseudo-console (pywinpty) captures it. `idle` is how long the answer
    may stay unchanged before it counts as finished (agy is slow to start dripping: use 600 or more). VisionError when
    agy or pywinpty is missing or gives nothing."""
    try:
        import winpty  # pywinpty
    except ImportError:
        raise VisionError("pywinpty is not installed (pip install pywinpty): the agy backend needs it") from None
    import threading
    exe = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "agy", "bin", "agy.exe")
    if not os.path.isfile(exe):
        import shutil
        exe = shutil.which("agy") or ""
    if not exe:
        raise VisionError("the agy command was not found")
    ansi = [re.compile(p) for p in (r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)", r"\x1b\[[0-9;?]*[ -/]*[@-~]", r"\x1b[()][0-9A-B]", r"\x1b[=>]")]
    pre = ("Warning: True color", "Ripgrep is not available", "YOLO mode", "Loaded cached", "Tips for getting started", "data is collected")

    def clean(raw):
        for rx in ansi:
            raw = rx.sub("", raw)
        lines = [ln for ln in raw.replace("\r", "").splitlines() if not any(m in ln for m in pre)]
        return "\n".join(lines).strip()
    safe = " ".join(prompt.replace('"', "'").split())
    q = f'"{exe}"' if " " in exe else exe
    cmd = f'{q} --print "{safe}" --dangerously-skip-permissions --print-timeout {int(timeout)}s' + (f" --model {model}" if model else "")
    pty = winpty.PtyProcess.spawn(cmd, cwd=str(cwd), dimensions=(50, 200))
    buf, stop = [], threading.Event()

    def reader():
        while not stop.is_set():
            try:
                data = pty.read(2048)
            except Exception:
                break
            if data:
                buf.append(data)
            else:
                time.sleep(0.03)
    threading.Thread(target=reader, daemon=True).start()
    t0, prev, grew = time.monotonic(), 0, None
    while True:
        time.sleep(0.2)
        now = time.monotonic()
        if not pty.isalive() or now - t0 > timeout:
            break
        rl = len(clean("".join(buf)))
        if rl > prev:
            prev, grew = rl, now
        if grew is not None and now - grew > idle:
            break
    stop.set()
    try:
        if pty.isalive():
            pty.terminate(force=True)
    except Exception:
        pass
    out = clean("".join(buf))
    if not out:
        raise VisionError("agy produced no output (is it signed in, or rate limited?)")
    return out


class AgyBackend:
    """Gemini through the Antigravity CLI. THE CLIP'S FRAMES LEAVE THIS COMPUTER: it runs only when named for the run.
    The same timestamped contact sheets are written to a work folder and named in the prompt; the answer is parsed
    from its text (print mode does not write files)."""
    name = "agy"

    def __init__(self, model: Optional[str] = None, runner: Callable = agy_run, timeout: float = AGY_TIMEOUT, idle: float = AGY_IDLE):
        self.model, self._runner, self.timeout, self.idle = model or "", runner, timeout, max(float(idle), 600.0)

    def run(self, sheets, cands, fps: float, n: int, workdir=None, **_) -> dict:
        wd = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="vision_agy_"))
        wd.mkdir(parents=True, exist_ok=True)
        names = []
        for s in sheets:
            (wd / s["name"]).write_bytes(s["jpeg"])
            names.append(s["name"])
        dur = n / float(fps)
        cl = ", ".join(f"{c['t']:.2f}s ({c['hint']})" for c in sorted(cands, key=lambda c: c["t"]))
        prompt = (f"Look at the image files {', '.join(names)} in the current folder (read each one). They are contact sheets of "
                  f"one short looping video clip, {dur:.2f} seconds long at {fps:g} frames per second, in time order; each cell is "
                  "labelled with its frame number and time in seconds and a star marks a frame with a large change from the one before. "
                  + (f"A motion detector suggests these candidate times: {cl}. " if cl else "") +
                  "Find the key events of the clip as precisely as you can, to a tenth of a second or better, using the candidates "
                  "where they fit and correcting them where they do not. Answer with ONLY one JSON object, no other text, with the keys "
                  "title (a few words), description (one sentence), tags (a list of up to 6 words) and events (a list). Each event has the "
                  "keys t_seconds (a number), label (a few words), kind (one of impact, reveal, transition, peak, loop-seam, calm) and "
                  "strength (a number from 0 to 1). List at most 8 events, in time order.")
        text = self._runner(prompt, str(wd), self.timeout, self.idle, self.model or None)
        obj = extract_json(text)
        if obj is None:
            raise VisionError("agy's answer had no JSON object")
        return obj


def make_backend(name: str, model: Optional[str] = None, **kw):
    """The backend object for `local` or `agy` (ValueError for off or anything else)."""
    if name == "local":
        return LocalBackend(model or DEFAULT_MODEL, **kw)
    if name == "agy":
        return AgyBackend(model, **kw)
    raise ValueError(f"no vision backend {name!r}")


# ---------------------------------------------------------------- the whole analysis

def _pick(frames, wanted):
    """`wanted` frame numbers mapped to the nearest frames `frames` (a mapping or an array) really has."""
    if isinstance(frames, dict):
        keys = sorted(frames)
        get = frames.__getitem__
    else:
        keys = list(range(len(frames)))
        get = frames.__getitem__
    if not keys:
        return {}
    arr = np.asarray(keys)
    out = {}
    for w in wanted:
        k = int(arr[int(np.argmin(np.abs(arr - w)))])
        out[k] = get(k)
    return out


def analyze_frames(rgb, gray, fps: float, backend, bpm, downbeat_frame: int = 0, circular: bool = False,
                   workdir=None) -> dict:
    """The `vision` block for a clip given as decoded frames: `rgb` (mapping or (n, h, w, 3) array) for the sheets,
    `gray` (n, h, w) for the candidates, `backend` an object with name, model and run(). Never raises: a backend
    failure is a block with status failed and the reason."""
    t0 = time.monotonic()
    name, model = getattr(backend, "name", "local"), getattr(backend, "model", "") or ""
    try:
        n = len(gray)
        cands = candidates(gray, fps, circular)
        picked = _pick(rgb, select_frames(n, cands))
        if not picked:
            return failed_block(name, model, "no frames to look at", "skipped")
        sheets = contact_sheets(picked, fps, marks={c["frame"] for c in cands})
        kw = dict(workdir=workdir) if workdir is not None else {}
        raw = backend.run(sheets, cands, float(fps), n, **kw)
        norm = normalize(raw, n, fps, cands, name, model)
        note = str(raw.get("note", "")) if isinstance(raw, dict) else ""
        if not norm["events"] and not note:
            note = "the model named no events"
        return vision_block(norm, bpm, fps, downbeat_frame, time.monotonic() - t0, note)
    except Exception as ex:                                       # an ingest must never fail because vision failed
        blk = failed_block(name, model, f"{type(ex).__name__}: {ex}" if not isinstance(ex, VisionError) else str(ex))
        blk["latency_s"] = round(time.monotonic() - t0, 2)
        return blk


def analyze_video(video, backend, bpm, ffmpeg, downbeat_frame: int = 0, circular: bool = False, workdir=None) -> dict:
    """analyze_frames on a video file (decoded once at ANALYSIS_WIDTH). Never raises."""
    name, model = getattr(backend, "name", "local"), getattr(backend, "model", "") or ""
    try:
        from . import ingest_media as im
        from . import tempo as _tempo
        info = im.probe(video, ffmpeg)
        rgb = im.read_analysis(video, ffmpeg, width=ANALYSIS_WIDTH, info=info)
        gray = _tempo.gray_small(rgb, step=max(1, rgb.shape[2] // _tempo.ANALYSIS_WIDTH))
        fps = float(info.fps)
    except Exception as ex:
        return failed_block(name, model, f"could not read the clip: {type(ex).__name__}: {ex}")
    return analyze_frames(rgb, gray, fps, backend, bpm, downbeat_frame, circular, workdir)


_STRIPS: dict = {}


def frame_strip(video, frames: int, fps: float, n: int = 12, width: int = 160, ffmpeg: Optional[str] = None) -> bytes:
    """JPEG bytes of `n` evenly spaced frames of a clip side by side, each `width` px wide: the strip behind the key-point
    editor. Decoded with ffmpeg once per file (cached)."""
    from io import BytesIO

    import numpy as np
    from PIL import Image
    video = Path(video)
    key = (str(video), video.stat().st_mtime_ns, n, width)
    if key in _STRIPS:
        return _STRIPS[key]
    from . import encode as _enc
    from . import ingest_media as im
    ff = ffmpeg or _enc.find_ffmpeg().path
    rgb = im.read_analysis(video, ff, width=max(width, 64), info=im.probe(video, ff))
    idx = [min(len(rgb) - 1, int((i + 0.5) * len(rgb) / n)) for i in range(n)]
    ims = [Image.fromarray(np.asarray(rgb[i])).resize((width, max(1, int(width * rgb.shape[1] / rgb.shape[2]))) ) for i in idx]
    sheet = Image.new("RGB", (width * n, ims[0].height))
    for i, im_ in enumerate(ims):
        sheet.paste(im_, (i * width, 0))
    buf = BytesIO()
    sheet.save(buf, "JPEG", quality=80)
    if len(_STRIPS) > 16:
        _STRIPS.clear()
    _STRIPS[key] = buf.getvalue()
    return _STRIPS[key]


def agreement(a: dict, b: dict) -> Optional[dict]:
    """How two ok blocks (two backends on one clip) compare, ignoring loop seams: for each event of `a`, the distance in
    time to the nearest event of `b`. {compared, within_0_25s, within_0_5s, median_dt_s, same_anchor}; None unless both are ok
    and have events. Both backends are shown the same motion candidates, so this is not two independent observers."""
    if not (isinstance(a, dict) and isinstance(b, dict) and a.get("status") == "ok" and b.get("status") == "ok"):
        return None
    ta = [e["t"] for e in a["events"] if e["kind"] != "loop-seam"]
    tb = [e["t"] for e in b["events"] if e["kind"] != "loop-seam"]
    if not ta or not tb:
        return None
    d = sorted(min(abs(x - y) for y in tb) for x in ta)
    aa, ba = a.get("anchor"), b.get("anchor")
    same = bool(aa and ba and abs(aa["t"] - ba["t"]) <= 0.25)
    return dict(compared=len(d), within_0_25s=sum(1 for x in d if x <= 0.25), within_0_5s=sum(1 for x in d if x <= 0.5),
                median_dt_s=round(d[len(d) // 2], 4), same_anchor=same)


def annotate_clip(sidecar_path, backend_name: str, ffmpeg: Optional[str] = None, model: Optional[str] = None,
                  write: bool = True, bpm: Optional[float] = None, backend=None, workdir=None, progress=None,
                  keep_bpm: bool = False) -> dict:
    """Analyse one library clip and (write) store the block in its sidecar's `vision` field. Returns the block. Never
    raises for a backend or decoding failure (the block says status failed); a missing sidecar is the caller's error.
    backend_name `both` runs local, then agy, and stores agy's result (local's when agy failed) with the other beside it
    as `other` and how they compare as `agreement`. `progress(text)` is told what is happening (for a status display).
    Then the key points decide the tempo (loopkit.beatmap.derive_tempo): when they fix one clearly the clip's `beats` (so its
    bpm) is replaced, the entered one kept as `bpm_entered` / `beats_entered`; `keep_bpm` keeps the entered tempo. Either way a
    `beatmap` of the key points on the tempo grid is stored."""
    from . import encode as _enc
    from . import sidecar as _sc
    say = progress or (lambda _t: None)
    sp = Path(sidecar_path)
    data = _sc.load(sp)
    names = ["local", "agy"] if backend_name == "both" else [backend_name]
    blocks = {}
    for nm in names:
        try:
            say("reading the clip's frames")
            be = backend if (backend is not None and len(names) == 1) else make_backend(nm, model if len(names) == 1 else None)
            ff = ffmpeg or _enc.find_ffmpeg().path
            if not ff:
                raise VisionError("no working ffmpeg found")
            say("asking the local model" if nm == "local" else "asking Gemini through agy (this takes a minute or two)")
            blocks[nm] = analyze_video(sp.with_name(data["video"]), be, bpm or data["bpm"], ff, data["downbeat_frame"],
                                       data["loop_closure"] != "none" and data["frames"] > 1, workdir)
        except Exception as ex:
            blocks[nm] = failed_block(nm, model or "", f"{type(ex).__name__}: {ex}")
    if backend_name == "both":
        first = blocks["agy"] if blocks["agy"]["status"] == "ok" else blocks["local"]
        second = blocks["local"] if first is blocks["agy"] else blocks["agy"]
        blk = dict(first, other=dict(second), agreement=agreement(first, second))
    else:
        blk = blocks[backend_name]
    if blk.get("status") == "ok":
        say("reading the tempo from the key points")
        blk = apply_tempo(data, blk, keep_bpm, backend_name)
    if write:
        say("saving")
        data["vision"] = blk
        _sc.save(sp, data)
    return blk


def _fps(data) -> float:
    return data["fps"]["num"] / float(data["fps"]["den"])


def apply_tempo(data: dict, blk: dict, keep_bpm: bool = False, backend: str = "") -> dict:
    """Let the key points of `blk` set the tempo of the sidecar dict `data` (changed in place: beats, bpm_entered,
    beats_entered, bpm_source, beatmap) and return `blk` with its beat events and anchor on the tempo that now stands."""
    from . import beatmap as _bm
    from . import beats as _beats
    fps, frames = _fps(data), data["frames"]
    entered = data.get("beats_entered") or data["beats"]
    d = _bm.derive_tempo(blk["events"], frames, fps, data["beats"])
    replaced = bool(d["usable"] and not keep_bpm and d["beats"] != data["beats"])
    if replaced:
        if "bpm_entered" not in data:
            data["bpm_entered"], data["beats_entered"] = data["bpm"], data["beats"]
        data["beats"] = d["beats"]
        data["bpm"] = round(_beats.derived_bpm(frames, d["beats"], data["fps"]), 6)
        data["bpm_source"] = "key-points"
        offset = d["offset_beats"]
        d["reason"] = "the tempo was replaced by the one the key points sit on"
    else:
        if keep_bpm and d["usable"] and d["beats"] != data["beats"]:
            d["reason"] = "kept the entered tempo as asked (--keep-bpm); the key points suggest " + str(d["bpm"]) + " BPM"
        data.setdefault("bpm_source", "entered")
        e = d.get("entered")
        offset = e["offset_beats"] if e else 0.0
    bpm = data["bpm"]
    if replaced or blk.get("bpm") != round(float(bpm), 4):
        be = beat_events(blk["events"], bpm, fps, data["downbeat_frame"])
        blk = dict(blk, bpm=round(float(bpm), 4), beat_events=be, anchor=anchor(be))
    data["beatmap"] = _bm.build(blk["events"], bpm, data["beats"], frames, fps, offset, "vision", backend or blk.get("backend", ""),
                                tempo=dict(d, usable=replaced))
    if data["beatmap"] is not None:
        data["beatmap"]["tempo"]["reason"] = d["reason"]
        data["beatmap"]["tempo"]["entered_beats"] = None
    if data["beatmap"] is not None:
        data["beatmap"]["tempo"].pop("entered_beats", None)
    return blk


def restore_bpm(sidecar_path) -> bool:
    """Put back the BPM entered at upload (before the key points replaced it) and re-snap the key points to it. False when
    the tempo was never replaced."""
    from . import sidecar as _sc
    sp = Path(sidecar_path)
    data = _sc.load(sp)
    if "bpm_entered" not in data:
        return False
    data["beats"] = data.pop("beats_entered")
    data.pop("bpm_entered")
    data["bpm_source"] = "entered"
    data["bpm"] = round(_derived(data), 6)
    blk = data.get("vision")
    if isinstance(blk, dict) and blk.get("status") == "ok":
        data["vision"] = apply_tempo(data, blk, keep_bpm=True, backend=blk.get("backend", ""))
    else:
        data.pop("beatmap", None)
    _sc.save(sp, data)
    return True


def _derived(data) -> float:
    from . import beats as _beats
    return _beats.derived_bpm(data["frames"], data["beats"], data["fps"])


def set_beatmap(sidecar_path, points=None, confirm=None, bpm=None, offset=None) -> dict:
    """Edit a stored beat map: `points` (a list of {frame, snap_beat?, label?, kind?, strength?}) replaces its key points,
    `confirm` sets its confirmed flag, `bpm` re-snaps the points on another tempo (and, being a person's explicit choice,
    sets the clip's beats to the whole count nearest to it), `offset` moves the grid. Returns the map written."""
    from . import beatmap as _bm
    from . import beats as _beats
    from . import sidecar as _sc
    sp = Path(sidecar_path)
    data = _sc.load(sp)
    bm = data.get("beatmap")
    if not isinstance(bm, dict):
        blk = data.get("vision")
        if not (isinstance(blk, dict) and blk.get("status") == "ok"):
            raise ValueError("this clip has no key points yet: analyse it first")
        bm = _bm.build(blk["events"], data["bpm"], data["beats"], data["frames"], _fps(data), 0.0, "vision", blk.get("backend", ""))
        if bm is None:
            raise ValueError("this clip has no key points to put on a beat")
    if bpm is not None:
        n = max(1, int(round(float(bpm) * data["frames"] / _fps(data) / 60.0)))
        if n != data["beats"]:
            if "bpm_entered" not in data:
                data["bpm_entered"], data["beats_entered"] = data["bpm"], data["beats"]
            data["beats"] = n
            data["bpm"] = round(_beats.derived_bpm(data["frames"], n, data["fps"]), 6)
            data["bpm_source"] = "entered" if data.get("bpm_entered") is None else "key-points"
        bm = _bm.resnap(bm, data["bpm"], data["frames"], _fps(data), offset)
    pts = points if points is not None else [dict(frame=p["frame"], snap_beat=p["snap_beat"], label=p["label"], kind=p["kind"],
                                                  strength=p["strength"]) for p in bm["points"]]
    new = _bm.compose(pts, data["bpm"], data["beats"], data["frames"], _fps(data), bm["offset_beats"] if offset is None else offset,
                      source="edited" if (points is not None or confirm) else bm.get("source", "vision"), backend=bm.get("backend", ""),
                      confirmed=bool(bm.get("confirmed")) if confirm is None else bool(confirm))
    if bm.get("tempo"):
        new["tempo"] = bm["tempo"]
    data["beatmap"] = new
    _sc.save(sp, data)
    return new


def show_clip(sidecar_path) -> Optional[dict]:
    """The stored `vision` block of a clip's sidecar, or None."""
    from . import sidecar as _sc
    return _sc.load(Path(sidecar_path)).get("vision")


def clear_clip(sidecar_path) -> bool:
    """Remove the `vision` field from a clip's sidecar. True if there was one."""
    from . import sidecar as _sc
    sp = Path(sidecar_path)
    data = _sc.load(sp)
    if "vision" not in data and "beatmap" not in data:
        return False
    data.pop("vision", None)
    data.pop("beatmap", None)
    _sc.save(sp, data)
    return True


# ---------------------------------------------------------------- command line

AGY_NOTICE = ("agy: the frames of each clip (as contact sheets) are sent to Google's Gemini through the Antigravity CLI. "
              "Only use it on footage you own or may share.")


def find_sidecars(paths):
    from . import tempo as _tempo
    return _tempo.find_sidecars(paths)


def summary_line(slug: str, blk: dict) -> str:
    if blk["status"] != "ok":
        return f"{slug}: vision {blk['status']} ({blk['note']})"
    a = blk.get("anchor")
    anc = "none" if not a else f"{a['label']} @ {a['t']:.2f}s (beat {a['beat_pos']:.2f}, phase {a['phase_beats']:.2f})"
    return (f"{slug}: {blk['backend']} {len(blk['events'])} events in {blk['latency_s']:.1f}s, title '{blk['title']}', "
            f"anchor {anc}")


def tempo_line(data: dict) -> str:
    bm = data.get("beatmap") or {}
    t = (bm.get("tempo") or {}).get("reason", "")
    if data.get("bpm_source") == "key-points":
        return (f"tempo: {data['bpm']:g} BPM ({data['beats']} beats) from the key points; entered {data['bpm_entered']:g} BPM "
                f"({data['beats_entered']:g} beats) is kept, restore it with --restore-bpm")
    return f"tempo: {data['bpm']:g} BPM ({data['beats']} beats) kept" + (f": {t}" if t else "")


def _sc_load(f):
    from . import sidecar as _sc
    return _sc.load(Path(f))


def _beatmap_cli(f, a) -> dict:
    """--beatmap with edits: build the new point list from the stored map, --drop and --add; written only with --write."""
    from . import beatmap as _bm
    from . import sidecar as _sc
    data = _sc.load(Path(f))
    bm = data.get("beatmap")
    if not isinstance(bm, dict):
        raise ValueError("this clip has no beat map yet: analyse it first")
    pts = [dict(frame=p["frame"], snap_beat=p["snap_beat"], label=p["label"], kind=p["kind"], strength=p["strength"]) for p in bm["points"]]
    pts = [p for p in pts if p["frame"] not in a.drop]
    for item in a.add:
        fr, _, beat = item.partition(":")
        pts.append(dict(frame=int(fr), label="key point", kind="peak", strength=0.6, **({"snap_beat": float(beat)} if beat else {})))
    if not a.write:                                           # a preview: compute on a copy, store nothing
        bpm = a.bpm or data["bpm"]
        fps = data["fps"]["num"] / float(data["fps"]["den"])
        cur = _bm.compose(pts, bpm, int(round(bpm * data["frames"] / fps / 60.0)), data["frames"], fps, bm["offset_beats"],
                          source="edited", confirmed=a.confirm)
        return _bm.resnap(cur, bpm, data["frames"], fps, None) if a.bpm is not None else cur
    return set_beatmap(f, points=pts if (a.drop or a.add) else None, confirm=True if a.confirm else None, bpm=a.bpm)


def beatmap_text(slug: str, bm) -> str:
    if not isinstance(bm, dict):
        return f"{slug}: no beat map"
    lines = [f"{slug}: {bm['bpm']:g} BPM, {bm['beats']} beats, grid offset {bm['offset_beats']:g} beat, {len(bm['points'])} key points"
             f"{', confirmed' if bm.get('confirmed') else ''}"]
    t = bm.get("tempo")
    if t:
        lines.append(f"  tempo: {t.get('reason', '')}")
    for p in bm["points"]:
        lines.append(f"  frame {p['frame']:4d}  t {p['t']:6.3f}s  beat {p['beat_pos']:7.3f}  snap {p['snap_beat']:7.3f}  "
                     f"residual {p['residual_ms']:+7.1f} ms  {p['kind']:10s} {p['strength']:.2f}  {p['label']}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m loopkit.vision",
                                 description="Label a library clip's key moments with a vision model and tie them to its beat grid. "
                                             "Analyse (and re-analyse) with --write, look at what is stored with --show, remove it with --clear.")
    ap.add_argument("paths", nargs="+", help="a .loop.json, a clip folder, a library's clips folder or a library")
    ap.add_argument("--backend", choices=("local", "agy", "both"), default="local",
                    help="local: the local Ollama vision model (default). agy: Gemini via the Antigravity CLI; this SENDS the clip's "
                         "frames to an external service. both: run both and record the two results side by side with how they agree "
                         "(includes agy). agy and both need --confirm-external unless you are at a terminal")
    ap.add_argument("--confirm-external", action="store_true",
                    help="say that the clip's frames may leave this computer (agy, both). Required when no person is at the terminal, "
                         "for example a script or an AI agent")
    ap.add_argument("--model", default=None, help="the model name (local: an Ollama model; agy: an agy model id)")
    ap.add_argument("--bpm", type=float, default=None, help="the tempo of the beat grid (default: the clip's own)")
    ap.add_argument("--write", action="store_true", help="store the result in each sidecar's additive `vision` field")
    ap.add_argument("--keep-bpm", action="store_true",
                    help="keep the BPM entered at upload. By default the key points replace it when they fix a tempo clearly "
                         "(the entered one is kept as bpm_entered)")
    ap.add_argument("--restore-bpm", action="store_true", help="put back the BPM entered at upload (undo a replacement)")
    ap.add_argument("--beatmap", action="store_true",
                    help="show the clip's beat map (its key points on the tempo grid, with the residual of each); with --bpm N it is "
                         "re-snapped on that tempo, with --drop FRAME / --add FRAME[:BEAT] / --confirm / --write it is edited and stored")
    ap.add_argument("--drop", type=int, action="append", default=[], metavar="FRAME", help="with --beatmap: remove the key point at this frame")
    ap.add_argument("--add", action="append", default=[], metavar="FRAME[:BEAT]",
                    help="with --beatmap: add a key point at this frame, snapped to the nearest beat or to BEAT")
    ap.add_argument("--confirm", action="store_true", help="with --beatmap --write: mark the beat map as checked by a person")
    ap.add_argument("--show", action="store_true", help="print what is stored in each clip's `vision` field; asks no model")
    ap.add_argument("--clear", action="store_true", help="remove the stored `vision` field from each clip")
    a = ap.parse_args(argv)
    try:
        files = find_sidecars(a.paths)
        if not files:
            print("error: no .loop.json found", file=sys.stderr)
            return 1
        if a.restore_bpm:
            for f in files:
                print(f"{f.name[:-10]}: " + ("entered BPM restored" if restore_bpm(f) else "the BPM was never replaced"))
            return 0
        if a.beatmap:
            for f in files:
                edit = a.drop or a.add or a.confirm or a.bpm is not None
                bm = _beatmap_cli(f, a) if edit else (_sc_load(f).get("beatmap"))
                print(beatmap_text(f.name[:-10], bm))
            return 0
        if a.show or a.clear:
            for f in files:
                slug = f.name[:-10]
                if a.show:
                    blk = show_clip(f)
                    print(f"{slug}: no vision field" if blk is None else summary_line(slug, blk))
                    if blk is not None and blk.get("other"):
                        print("  " + summary_line(slug, blk["other"]) + f"  agreement {blk.get('agreement')}")
                if a.clear:
                    print(f"{slug}: " + ("vision field removed" if clear_clip(f) else "no vision field"))
            return 0
        try:
            check_consent(a.backend, a.confirm_external, interactive=sys.stdin.isatty())
        except ConsentError as ex:
            print(f"error: {ex}", file=sys.stderr)
            return 2
        if sends_frames_out(a.backend):
            print(AGY_NOTICE, file=sys.stderr)
        for f in files:
            blk = annotate_clip(f, a.backend, model=a.model, write=a.write, bpm=a.bpm, keep_bpm=a.keep_bpm)
            print(summary_line(f.name[:-10], blk))
            if a.write and blk.get("status") == "ok":
                print("  " + tempo_line(_sc_load(f)))
            if blk.get("other"):
                print("  " + summary_line(f.name[:-10], blk["other"]) + f"  agreement {blk.get('agreement')}")
    except Exception as e:
        print(f"error: {' '.join(str(e).split())}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
