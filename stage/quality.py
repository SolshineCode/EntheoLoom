"""The report card for a recording, and a light watch on the output of a live show.

The report card (`entheoloom report-card FILE [--log PICKS]`, and at the end of every `entheoloom demo-pilot`) decodes
the file small and measures:

  repeated frames   the share of frames that differ from the one before by under SAME (0..255 mean), and the longest
                    such run (a freeze). Black frames are counted as black, not as repeats.
  black frames      the share of frames darker than BLACK, and the longest black run.
  lead-in           leading black frames, up to LEAD_IN_S seconds (1 s, the same as MAX_LEAD_BLACK_S), are a lead-in
                    and left out of the repeat and black-run numbers; more leading black than that fails the card.
  measured          frames after the leading black, against the frames the take should have (its length x fps).
  coverage          (with a pick log) the required clips that did not play.
  hero visibility   (with a pick log) for each required clip, a few frames from just after it was launched are compared
                    with the clip's thumbnail: a coarse colour histogram (4 levels per channel), the share that two
                    histograms have in common (1 the same colours, 0 none shared). The best segment counts. No model.

Gates (each a constant below): repeats over MAX_REPEAT_PCT %, a freeze over MAX_FREEZE frames, leading black over
the lead-in (MAX_LEAD_BLACK_S, 1 s), black over MAX_BLACK_PCT % of all frames or over MAX_BLACK_COUNTED_PCT % after the
lead-in, a black run over MAX_BLACK_RUN frames, fewer than MIN_MEASURED of the expected frames measured, any required
clip missing, a hero whose score is under HERO_MIN. A hero with no thumbnail is reported and does not fail.

The live watch (`OutputWatch`) is in this module too: see its docstring."""
import argparse
import collections
import dataclasses
import io
import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path

SAME = 0.05                      # mean absolute difference (0..255) under which two frames count as the same
BLACK = 8.0                      # mean brightness (0..255) under which a frame is black
CHECK_SIZE = (160, 90)           # frames are decoded this small
MAX_REPEAT_PCT = 5.0             # gate: share of repeated frames
MAX_FREEZE = 30                  # gate: longest run of repeated frames
MAX_LEAD_BLACK_S = 1.0           # gate: a recording fails with more leading black than this many seconds ...
MAX_BLACK_PCT = 10.0             # ... or more than this share of black frames in all (leading black included) ...
MIN_MEASURED = 0.8               # ... or fewer frames measured (after the leading black) than this share of the take
MAX_BLACK_COUNTED_PCT = 3.0      # gate: share of black frames after the lead-in
MAX_BLACK_RUN = 30               # gate: longest run of black frames (after the lead-in)
LEAD_IN_S = MAX_LEAD_BLACK_S     # leading black up to this many seconds is a lead-in, not counted
REC_FPS = 30                     # the frame rate the demo pilot records at
HERO_MIN = 0.35                  # gate: a required clip's visibility score (0..1) must reach this
HERO_SETTLE_S = 1.5              # a hero's frames are taken from this long after its tick ...
HERO_LOOK_S = 6.0                # ... over at most this long (or until the next tick)
HERO_FRAMES = 3                  # frames compared per hero segment
BINS = 4                         # histogram levels per colour channel


# ------------------------------------------------------------------------------------------------ the frame check
def repeat_stats(frames, same=SAME):
    """{frames, repeated, pct, longest, leading_black, black, black_pct, total} for an array (n, h, w) of gray frames.
    `total` is every frame decoded; `black` the black ones among them; `frames` those measured, i.e. after the leading
    black. A repeat is a frame that differs from the one before by under `same`."""
    import numpy as np
    a = np.asarray(frames)
    total = len(a)
    bright = a.reshape(total, -1).mean(axis=1) if total else np.zeros(0)
    is_black = bright < BLACK
    lit = np.nonzero(~is_black)[0]
    lead = int(lit[0]) if len(lit) else total
    blk = int(is_black.sum())
    base = dict(leading_black=lead, black=blk, black_pct=100.0 * blk / total if total else 100.0, total=total)
    a = a[lead:].astype(np.int16)
    if len(a) < 2:
        return dict(frames=len(a), repeated=0, pct=0.0, longest=0, **base)
    rep = np.abs(np.diff(a, axis=0)).mean(axis=(1, 2)) < same
    longest = run = 0
    for r in rep:
        run = run + 1 if r else 0
        longest = max(longest, run)
    return dict(frames=len(a), repeated=int(rep.sum()), pct=100.0 * float(rep.sum()) / len(rep), longest=longest, **base)


def frame_verdict(stats, expected=None, fps=REC_FPS):
    """"" when the recording passes, else why it does not. `expected`: the frames the take should have (seconds x
    fps); without it the frames decoded are used. A wholly or mostly black take fails on every black gate."""
    bad = []
    if stats["pct"] > MAX_REPEAT_PCT:
        bad.append(f"{stats['pct']:.1f}% of the frames are repeats (limit {MAX_REPEAT_PCT:g}%)")
    if stats["longest"] > MAX_FREEZE:
        bad.append(f"the longest freeze is {stats['longest']} frames (limit {MAX_FREEZE})")
    if "total" not in stats:                      # an old-style stats dict: only the repeat limits can be judged
        return "; ".join(bad)
    lead, lead_max = stats["leading_black"], int(round(MAX_LEAD_BLACK_S * fps))
    if lead > lead_max:
        bad.append(f"{lead} frames ({lead / fps:.1f} s) of leading black (limit {MAX_LEAD_BLACK_S:g} s)")
    if stats["black_pct"] > MAX_BLACK_PCT:
        bad.append(f"{stats['black_pct']:.1f}% of the frames are black (limit {MAX_BLACK_PCT:g}%)")
    want = expected if expected else stats["total"]
    if not want or stats["frames"] < MIN_MEASURED * want:
        bad.append(f"only {stats['frames']} of {want} expected frames measured (need {MIN_MEASURED:.0%})")
    return "; ".join(bad)


def _decode(cmd):
    return subprocess.run(cmd, capture_output=True, check=True).stdout


def check_recording(path, ffmpeg, decode=_decode, size=CHECK_SIZE):
    import numpy as np
    w, h = size
    raw = decode([ffmpeg, "-v", "error", "-i", str(path), "-vf", f"scale={w}:{h},format=gray", "-f", "rawvideo", "-"])
    frames = np.frombuffer(raw, np.uint8)
    frames = frames[: len(frames) // (w * h) * (w * h)].reshape(-1, h, w)
    return repeat_stats(frames)


# ------------------------------------------------------------------------------------------------ streaming statistics
class FrameStats:
    """Frame by frame (any length, constant memory): repeats, black, lead-in; keeps the frames whose index is in `keep`."""

    def __init__(self, fps, lead_in_s=LEAD_IN_S, same=SAME, keep=()):
        self.lead_max = max(0, int(round(float(fps) * float(lead_in_s))))
        self.same, self.keep = same, set(keep)
        self.kept = {}
        self.n = self.lead = self.counted = 0
        self.leading_black = self.black_all = 0      # every leading black frame (lead-in or not); black frames in all
        self._leading = True
        self.repeated = self.freeze = self.longest_freeze = 0
        self.black = self.black_run = self.longest_black = 0
        self._prev, self._prev_black, self._in_lead = None, False, True

    def add(self, rgb):
        import numpy as np
        i = self.n
        self.n += 1
        if i in self.keep:
            self.kept[i] = rgb
        gray = np.asarray(rgb, np.float32).mean(axis=2) if np.ndim(rgb) == 3 else np.asarray(rgb, np.float32)
        is_black = float(gray.mean()) < BLACK
        if is_black:
            self.black_all += 1
        if self._leading:
            if is_black:
                self.leading_black += 1
            else:
                self._leading = False
        if self._in_lead:
            if is_black and i < self.lead_max:
                self.lead += 1
                return
            self._in_lead = False
        self.counted += 1
        if is_black:
            self.black += 1
            self.black_run += 1
            self.longest_black = max(self.longest_black, self.black_run)
        else:
            self.black_run = 0
        if self._prev is not None:
            if not (is_black and self._prev_black) and float(np.abs(gray - self._prev).mean()) < self.same:
                self.repeated += 1
                self.freeze += 1
                self.longest_freeze = max(self.longest_freeze, self.freeze)
            else:
                self.freeze = 0
        self._prev, self._prev_black = gray, is_black

    def result(self):
        pairs = max(self.counted - 1, 1)
        return dict(frames=self.n, lead_in=self.lead, counted=self.counted, repeated=self.repeated,
                    repeat_pct=100.0 * self.repeated / pairs, longest_freeze=self.longest_freeze, black=self.black,
                    black_pct=100.0 * self.black / max(self.counted, 1), longest_black=self.longest_black,
                    leading_black=self.leading_black, lead_max=self.lead_max, measured=self.n - self.leading_black,
                    black_all=self.black_all, black_all_pct=100.0 * self.black_all / self.n if self.n else 100.0)


# ------------------------------------------------------------------------------------------------ the pick log
def read_picks(path):
    """{required, missing, heroes}: heroes is [(clip, t start, t of the next tick or None)] for every confirmed launch
    of a required clip. `t` is seconds since the pilot started, which is when the recording started (within a moment)."""
    ticks, final = [], {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("final"):
            final = r
        elif r.get("tick"):
            ticks.append(r)
    cov = final.get("coverage") or {}
    required = list(cov.get("required") or [])
    missing = list(final.get("missing") or [])
    heroes = []
    for i, r in enumerate(ticks):
        t = r.get("t")
        if r.get("confirmed") and r.get("choice") in required and isinstance(t, (int, float)):
            nxt = next((x.get("t") for x in ticks[i + 1:] if isinstance(x.get("t"), (int, float))), None)
            heroes.append((r["choice"], float(t), None if nxt is None else float(nxt)))
    return dict(required=required, missing=missing, heroes=heroes)


def hero_indices(heroes, fps, total=None):
    """{segment number: [frame indices]}: HERO_FRAMES frames spread over the settled part of each hero segment."""
    out = {}
    for k, (_, t0, t1) in enumerate(heroes):
        a = t0 + HERO_SETTLE_S
        b = a + HERO_LOOK_S if t1 is None else min(t1, a + HERO_LOOK_S)
        if b <= a:
            a, b = t0, t1 if t1 is not None else t0 + HERO_LOOK_S
        idx = sorted({int((a + (b - a) * (j + 0.5) / HERO_FRAMES) * fps) for j in range(HERO_FRAMES)})
        if total is not None:
            idx = [i for i in idx if i < total]
        out[k] = idx
    return out


# ------------------------------------------------------------------------------------------------ hero visibility
def histogram(rgb, bins=BINS):
    import numpy as np
    a = np.asarray(rgb, np.uint8)[..., :3].reshape(-1, 3).astype(np.int32) * bins // 256
    h = np.bincount((a[:, 0] * bins + a[:, 1]) * bins + a[:, 2], minlength=bins ** 3).astype(np.float64)
    return h / max(h.sum(), 1.0)


def visibility(frame, thumb):
    """0..1: the share of colour the frame has in common with the clip's thumbnail (histogram intersection)."""
    import numpy as np
    return float(np.minimum(histogram(frame), histogram(thumb)).sum())


def load_thumb(library, clip, size=CHECK_SIZE):
    """The clip's thumbnail as a small RGB array, or None: the sidecar's `thumbnail`, else `<clip>.jpg`."""
    import numpy as np
    from PIL import Image
    d = Path(library) / "clips" / clip
    names = []
    for side in sorted(d.glob("*.loop.json")) if d.is_dir() else []:
        try:
            t = json.loads(side.read_text(encoding="utf-8")).get("thumbnail")
            if isinstance(t, str) and t:
                names.append(t)
        except (OSError, ValueError):
            pass
    names.append(f"{clip}.jpg")
    for n in names:
        p = d / Path(n).name
        if p.is_file():
            try:
                with Image.open(p) as im:
                    return np.asarray(im.convert("RGB").resize(size))
            except OSError:
                continue
    return None


# ------------------------------------------------------------------------------------------------ the card
@dataclasses.dataclass
class Card:
    name: str
    fps: float
    stats: dict
    picks: dict = None
    hero: dict = dataclasses.field(default_factory=dict)     # clip -> best score, or None without a thumbnail
    failures: list = dataclasses.field(default_factory=list)
    expected: int = None                                     # frames the take should have (its length x fps), if known

    @property
    def passed(self):
        return not self.failures

    def text(self):
        s = self.stats
        mark = lambda ok: "PASS" if ok else "FAIL"          # noqa: E731
        lines = [f"Report card: {self.name}  ({s['frames']} frames at {self.fps:g} fps, lead-in {s['lead_in']} left out)",
                 f"  repeated frames  {s['repeat_pct']:5.1f}%  limit {MAX_REPEAT_PCT:g}%   {mark(s['repeat_pct'] <= MAX_REPEAT_PCT)}",
                 f"  longest freeze   {s['longest_freeze']:5d}   limit {MAX_FREEZE}    {mark(s['longest_freeze'] <= MAX_FREEZE)}",
                 f"  leading black    {s['leading_black'] / self.fps:5.1f} s  limit {s['lead_max'] / self.fps:g} s   "
                 f"{mark(s['leading_black'] <= s['lead_max'])}",
                 f"  black in all     {s['black_all_pct']:5.1f}%  limit {MAX_BLACK_PCT:g}%  {mark(s['black_all_pct'] <= MAX_BLACK_PCT)}",
                 f"  black frames     {s['black_pct']:5.1f}%  limit {MAX_BLACK_COUNTED_PCT:g}%   "
                 f"{mark(s['black_pct'] <= MAX_BLACK_COUNTED_PCT)}",
                 f"  longest black    {s['longest_black']:5d}   limit {MAX_BLACK_RUN}    {mark(s['longest_black'] <= MAX_BLACK_RUN)}"]
        if self.picks is not None:
            req, miss = self.picks["required"], self.picks["missing"]
            lines.append(f"  required clips   {len(req) - len(miss)} of {len(req)} played"
                         + (f" (missing {', '.join(miss)})" if miss else "") + f"   {mark(not miss)}")
            if self.hero:
                parts = [f"{c} {'no thumbnail' if v is None else f'{v:.2f}'}" for c, v in self.hero.items()]
                ok = all(v is None or v >= HERO_MIN for v in self.hero.values())
                lines.append(f"  hero visibility  {', '.join(parts)}  (min {HERO_MIN:g})   {mark(ok)}")
        if self.expected:
            lines.append(f"  frames measured  {s['measured']} of {self.expected} expected  need {MIN_MEASURED:.0%}   "
                         f"{mark(s['measured'] >= MIN_MEASURED * self.expected)}")
        lines.append("RESULT: PASS" if self.passed else "RESULT: FAIL - " + "; ".join(self.failures))
        return "\n".join(lines)


def probe_fps(path, ffmpeg):
    from .demo_pilot import _ffprobe
    out = subprocess.run([_ffprobe(ffmpeg), "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=avg_frame_rate,r_frame_rate", "-of", "json", str(path)], capture_output=True, text=True)
    for s in (json.loads(out.stdout or "{}").get("streams") or [{}])[:1]:
        for k in ("avg_frame_rate", "r_frame_rate"):
            num, _, den = str(s.get(k, "")).partition("/")
            try:
                v = float(num) / float(den or 1)
            except (ValueError, ZeroDivisionError):
                continue
            if v > 0:
                return v
    raise ValueError(f"could not read the frame rate of {Path(path).name}")


def decode_frames(path, ffmpeg, size=CHECK_SIZE):
    """Small RGB frames of the file, one at a time (memory stays flat however long the file is)."""
    import numpy as np
    w, h = size
    n = w * h * 3
    proc = subprocess.Popen([ffmpeg, "-v", "error", "-i", str(path), "-vf", f"scale={w}:{h}", "-pix_fmt", "rgb24",
                             "-f", "rawvideo", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        proc.stdout.close()
        proc.wait()


def report_card(path=None, ffmpeg=None, picks=None, library=None, lead_in_s=None, frames=None, fps=None, thumbs=None,
                seconds=None):
    """Measure a recording. A file (`path` + `ffmpeg`) or, for tests, `frames` (RGB arrays) and `fps`. `picks`: the
    demo pilot's pick log; `thumbs` {clip: RGB array} overrides reading the thumbnails from `library`. `lead_in_s`
    (default MAX_LEAD_BLACK_S): leading black allowed and left out. `seconds`: the take's length, for the measured-frames
    gate (without it the frames decoded are used)."""
    if lead_in_s is None:
        lead_in_s = MAX_LEAD_BLACK_S
    if frames is None:
        fps = fps or probe_fps(path, ffmpeg)
        frames = decode_frames(path, ffmpeg)
    pk = read_picks(picks) if picks is not None else None
    heroes = pk["heroes"] if pk else []
    seg_idx = hero_indices(heroes, fps)
    st = FrameStats(fps, lead_in_s, keep={i for v in seg_idx.values() for i in v})
    for f in frames:
        st.add(f)
    stats = st.result()
    expected = int(round(float(seconds) * float(fps))) if seconds else stats["frames"]
    card = Card(Path(path).name if path is not None else "frames", float(fps), stats, pk, expected=expected)
    s = stats
    if s["leading_black"] > s["lead_max"]:
        card.failures.append(f"{s['leading_black']} frames ({s['leading_black'] / fps:.1f} s) of leading black "
                             f"(limit {s['lead_max'] / fps:g} s)")
    if s["black_all_pct"] > MAX_BLACK_PCT:
        card.failures.append(f"{s['black_all_pct']:.1f}% of all the frames are black (limit {MAX_BLACK_PCT:g}%)")
    if not expected or s["measured"] < MIN_MEASURED * expected:
        card.failures.append(f"only {s['measured']} of {expected} expected frames measured (need {MIN_MEASURED:.0%})")
    if s["repeat_pct"] > MAX_REPEAT_PCT:
        card.failures.append(f"{s['repeat_pct']:.1f}% of the frames are repeats (limit {MAX_REPEAT_PCT:g}%)")
    if s["longest_freeze"] > MAX_FREEZE:
        card.failures.append(f"the longest freeze is {s['longest_freeze']} frames (limit {MAX_FREEZE})")
    if s["black_pct"] > MAX_BLACK_COUNTED_PCT:
        card.failures.append(f"{s['black_pct']:.1f}% of the frames after the lead-in are black "
                             f"(limit {MAX_BLACK_COUNTED_PCT:g}%)")
    if s["longest_black"] > MAX_BLACK_RUN:
        card.failures.append(f"the longest black run is {s['longest_black']} frames (limit {MAX_BLACK_RUN})")
    if pk is not None:
        if pk["missing"]:
            card.failures.append("did not play: " + ", ".join(pk["missing"]))
        for clip in pk["required"]:
            segs = [k for k, h in enumerate(heroes) if h[0] == clip]
            if not segs:
                continue
            if thumbs is not None:
                th = thumbs.get(clip)
            else:
                th = load_thumb(library, clip) if library is not None else None
            if th is None:
                card.hero[clip] = None
                continue
            best = 0.0
            for k in segs:
                got = [visibility(st.kept[i], th) for i in seg_idx[k] if i in st.kept]
                if got:
                    best = max(best, sorted(got)[len(got) // 2])
            card.hero[clip] = round(best, 3)
            if best < HERO_MIN:
                card.failures.append(f"{clip} is hardly visible (visibility {best:.2f}, min {HERO_MIN:g})")
    return card


# ------------------------------------------------------------------------------------------------ the command
def main(argv=None):
    """`entheoloom report-card FILE [--log PICKS]`. 0 pass, 1 a gate failed, 2 the file could not be read."""
    ap = argparse.ArgumentParser(prog="entheoloom report-card", description="Check a recording: repeated and black "
                                 "frames, and with a demo pilot's pick log the required clips and how visible they were.")
    ap.add_argument("file", help="the MP4")
    ap.add_argument("--log", default=None, help="the pick log (default: FILE's .picks.jsonl when it exists)")
    ap.add_argument("--library", default=None, help="the loop library the thumbnails are read from (default: this project's)")
    ap.add_argument("--lead-in", type=float, default=LEAD_IN_S,
                    help=f"leading black seconds allowed and left out (default {LEAD_IN_S:g}; more fails the card)")
    o = ap.parse_args(list(sys.argv[1:] if argv is None else argv))
    path = Path(o.file)
    if not path.is_file():
        print(f"No such file: {path.name}", file=sys.stderr)
        return 2
    log = Path(o.log) if o.log else path.with_suffix(".picks.jsonl")
    if o.log and not log.is_file():
        print(f"No such pick log: {log.name}", file=sys.stderr)
        return 2
    from entheoloom import paths as _paths
    from . import recorder
    ffmpeg = recorder.find_ffmpeg()
    if not ffmpeg:
        print("ffmpeg was not found on the PATH: it is needed to read the recording", file=sys.stderr)
        return 2
    library = Path(o.library) if o.library else _paths.library()
    try:
        card = report_card(path, ffmpeg, picks=log if log.is_file() else None, library=library, lead_in_s=o.lead_in)
    except (OSError, ValueError, subprocess.SubprocessError) as ex:
        print(f"Could not read {path.name}: {ex}", file=sys.stderr)
        return 2
    if card.stats["frames"] == 0:
        print(f"Could not read any frame from {path.name}", file=sys.stderr)
        return 2
    print(card.text())
    return 0 if card.passed else 1


# ------------------------------------------------------------------------------------------------ the live watch
WATCH_EVERY = 10.0               # seconds between two looks at the output
WATCH_WINDOW = 12                # looks kept (a rolling window: two minutes at the default)
WATCH_SIZE = (32, 18)            # a look is compared this small, in gray
WATCH_SAME = 1.0                 # mean difference (0..255) under which two looks are the same picture
FROZEN_AFTER_S = 30.0            # warn when the output has not changed for this long ...
BLACK_AFTER_S = 20.0             # ... or has been black for this long


class OutputWatch:
    """A light look at the output of a live show, for a show nobody is watching on the panel. Every `every` seconds
    (off the render thread) it takes the newest small picture the panel monitor made (`grab() -> (JPEG, age) | None`,
    the same path the session log's thumbnails use; the asking keeps the monitor making a few pictures for a moment,
    read back without waiting, so the render thread pays for a few small copies and nothing else), decodes it on its
    own thread, shrinks it to WATCH_SIZE gray and keeps the last WATCH_WINDOW. When the picture has not changed for
    `frozen_after` seconds, or has been black for `black_after`, it says so once: in `status()` (the panel's badge), in
    the console (`log`) and in the session log (`emit("output_check", ...)`), and again when the output moves. It never
    sends a command, so it never stops or changes the show. While the operator's FREEZE or BLACKOUT is on (`paused()`)
    a still or black output is what was asked for: no warning. Lean Mode does not start it (stage.app)."""

    def __init__(self, grab, every=WATCH_EVERY, window=WATCH_WINDOW, frozen_after=FROZEN_AFTER_S, black_after=BLACK_AFTER_S,
                 paused=None, emit=None, log=None, clock=time.monotonic, thread=True):
        self.grab, self.every, self.frozen_after, self.black_after = grab, float(every), float(frozen_after), float(black_after)
        self.paused, self.emit, self.log, self.clock = paused, emit, log, clock
        self.looks = collections.deque(maxlen=int(window))      # (t, mean, changed)
        self._next = None
        self._prev = None
        self._still_since = self._black_since = None
        self.state, self.warning, self.since, self.looked = "waiting", None, None, 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        if thread:
            self._thread = threading.Thread(target=self._run, name="stage-output-watch", daemon=True)
            self._thread.start()

    # ------------------------------------------------------------------ any thread
    def status(self):
        with self._lock:
            return dict(on=True, state=self.state, warning=self.warning, every=self.every, samples=len(self.looks),
                        looked=self.looked, since_s=None if self.since is None else round(self.clock() - self.since, 1))

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2.0)

    # ------------------------------------------------------------------ the watch's own thread
    def _run(self):
        while not self._stop.wait(min(1.0, self.every)):
            self.step()

    def step(self):
        """One turn: a look when one is due. Never raises."""
        now = self.clock()
        if self._next is not None and now < self._next:
            return
        self._next = now + self.every
        try:
            self._look(now)
        except Exception as ex:                          # a watch that fails never touches the show
            with self._lock:
                self.state, self.warning = "waiting", None
            self._say_once("error", f"the output watch could not look: {type(ex).__name__}: {ex}"[:200])

    def _look(self, now):
        try:
            paused = bool(self.paused()) if self.paused is not None else False
        except Exception:
            paused = False
        got = self.grab()
        if not isinstance(got, (tuple, list)) or len(got) != 2 or not isinstance(got[0], (bytes, bytearray)) or not got[0]:
            return
        import numpy as np
        from PIL import Image
        with Image.open(io.BytesIO(bytes(got[0]))) as im:
            small = np.asarray(im.convert("L").resize(WATCH_SIZE), np.float32)
        mean = float(small.mean())
        changed = self._prev is None or float(np.abs(small - self._prev).mean()) >= WATCH_SAME
        self._prev = small
        is_black = mean < BLACK
        with self._lock:
            self.looked += 1
            self.looks.append((now, round(mean, 1), changed))
            if paused:
                self._still_since = self._black_since = None
                self._set("paused", None, None)
                return
            if changed or self._still_since is None:
                self._still_since = now
            self._black_since = (self._black_since or now) if is_black else None
            if self._black_since is not None and now - self._black_since >= self.black_after:
                self._set("black", f"the output has been black for {now - self._black_since:.0f} s", self._black_since)
            elif not is_black and now - self._still_since >= self.frozen_after:
                self._set("frozen", f"the output looks frozen: no change for {now - self._still_since:.0f} s",
                          self._still_since)
            else:
                self._set("ok", None, None)

    def _set(self, state, warning, since):
        """Under the lock. Says it (console and session log) when the state turns into a problem or back to ok."""
        old = self.state
        self.state, self.warning, self.since = state, warning, since
        if state == old or state == "paused" or (state == "ok" and old in ("waiting", "paused")):
            return
        text = warning if warning else "the output moves again"
        if self.log is not None:
            try:
                self.log("[stage] " + text + ("" if state == "ok" else " (the show goes on; this is only a warning)"))
            except Exception:
                pass
        if self.emit is not None:
            try:
                self.emit("output_check", dict(kind="system"), problem=state, text=text)
            except Exception:
                pass

    def _say_once(self, key, text):
        if getattr(self, "_said", None) != key and self.log is not None:
            self._said = key
            try:
                self.log("[stage] " + text)
            except Exception:
                pass
