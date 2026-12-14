"""The session log: who changed what, what they could see when they did, and where that is in a recording.

One append-only JSON Lines file per run of Stage, in `<state>/sessions/`. It is for two things: looking at a session
afterwards (what did the agent do, what did the human take over, how fast was it) and making training examples
`(state, actor, action)` for small models that learn to play (see `tools/showlog.py`).

Every line is one JSON object:

    {"v": 1, "seq": 41, "t": 12.345678, "wall": 1797056241.123, "bpm": 126.0, "bar": 6, "beat": 2.25, "abeat": 26.25,
     "kind": "cmd", "actor": {"kind": "human", "via": "panel"}, "id": 17, "ok": true, "cmd": {"cmd": "go"}}

`v` the schema version, `seq` the line number in the session, `t` seconds since the session started on a monotonic
clock, `wall` the computer's clock (Unix seconds), `bpm` / `bar` / `beat` / `abeat` the musical position (bars and
beats count from 0; `beat` is the place inside the bar, `abeat` the clock's absolute beat), and `vt` the time in the
video file while a recording runs. `kind` says what the rest is:

    session, session_end   the file's first line (and each part's), and the last
    cmd                    a command the engine applied or refused: `cmd`, `ok`, `error`, the engine's `id`, the `actor`
    state                  a compact picture of the show (what plays on each layer, key values, sound, frame rate)
    grid                   which clip sits in which cell (written when the structure changes)
    assistant              the built-in Assistant: a request, its reply, what was applied or refused
    refused                something an MCP server refused by itself, reported by that server
    copilot                an idea offered, taken, skipped, let go
    showpilot              a decision of the Full show, with the reason and the energy it read
    autopilot              a launch the clip autopilot scheduled, with its rule
    rec                    a recording started or stopped (file name, and the session time of the video's first frame)
    thumb                  a small picture of the output was saved (off unless asked for)
    logging                the log was switched on or off, and by whom
    error                  an engine error that belongs to no command

`actor.kind` is one of human (`via` panel, keyboard, midi, osc), assistant, mcp, copilot, showpilot, autopilot, system
or unknown. Nothing here guesses: a command that arrived without saying where it came from is `unknown`. The labels
are what the sender said about itself; a program that holds the panel token can say it is the panel.

Cost: `emit` (any thread, the render thread included) reads two clocks and appends one tuple to a bounded queue. It
never blocks, never raises and never touches the disk; a full queue drops the event and counts it. A writer thread
turns events into text, takes the state snapshots (from the engine's published live packet, which costs the render
thread nothing), merges a fader drag into about ten lines a second, rotates the file at FILE_MAX and keeps the folder
under TOTAL_MAX by deleting the oldest sessions. A disk that is full or gone costs log lines, never the show.

Privacy: the file stays on this computer and nothing in Stage sends it anywhere. It holds no sound (only the level
and band numbers the panel's meters show), no lyric text, no camera picture, no token or key, and file names without
their folders. Thumbnails of the output are off unless switched on, and none is taken while a camera is open.

Only the standard library is used, so `tools/showlog.py` can import this module without the rest of Stage.
"""
import collections
import itertools
import json
import math
import os
import re
import sys
import threading
import time
from pathlib import Path

SCHEMA = 1
QUEUE_MAX = 4096                       # events waiting for the writer; more are dropped and counted
FILE_MAX = 16 * 1024 * 1024            # bytes: a part of a session; the next part starts here
TOTAL_MAX = 512 * 1024 * 1024          # bytes: the whole folder; the oldest sessions go first
POLL_S = 0.05                          # how often the writer looks at the queue
STATE_EVERY = 1.0                      # seconds between two snapshots while the show changes
STATE_IDLE_EVERY = 10.0                # ... and while nothing changes
STATE_AFTER_CMD = 0.15                 # a command brings a snapshot this soon after it (it has landed by then)
STATE_MIN_GAP = 0.25
SET_MERGE_S = 0.1                      # `set` on one control by one actor: one line per this many seconds
THUMB_EVERY = 10.0                     # seconds between two thumbnails, when they are on
RETRY_S = 10.0                         # after a failed write the file is tried again this much later
TEXT_MAX = 400
LIST_MAX = 64
DEPTH_MAX = 6
STRUCT_MAX = 4 * 1024 * 1024
HUMAN_VIA = ("panel", "keyboard", "midi", "osc")
ACTOR_KINDS = ("human", "assistant", "mcp", "copilot", "showpilot", "autopilot", "system", "unknown")
_SECRET = re.compile(r"token|secret|passw|api[_-]?key|authori[sz]ation|cookie|bearer|\Ak\Z", re.I)
_FILE_PATH = re.compile(r"\A(?:[A-Za-z]:[\\/]|\\\\|/(?:Users|home|mnt|var|tmp|private|Volumes)/)")
_AUDIO_KEYS = ("level", "low", "mid", "high", "kick", "snare", "hat", "silence")


# ------------------------------------------------------------------ who

def actor(source, who=None):
    """The `actor` of a log line from the engine's `submit(source=...)` word and what the sender said about itself.
    Never a guess: a source this function does not know is `unknown` (with the word it gave as `via`)."""
    who = dict(who) if isinstance(who, dict) else {}
    if source in HUMAN_VIA:
        return dict(who, kind="human", via=source)
    if source == "assistant":
        return dict(who, kind="assistant")
    if source in ("agent", "mcp"):
        who.setdefault("client", None)
        return dict(who, kind="mcp")
    if source in ("copilot", "showpilot", "autopilot", "system"):
        return dict(who, kind=source)
    if isinstance(source, str) and source:
        who.setdefault("via", source)
    return dict(who, kind="unknown")


def clean(v, depth=0):
    """A value made safe to write: secrets removed by key name, long text cut, folders cut off file paths, numbers
    that are not finite turned into null, anything that is not JSON turned into a short word."""
    if v is None or isinstance(v, bool) or isinstance(v, int):
        return v
    if isinstance(v, float):
        return round(v, 6) if math.isfinite(v) else None
    if isinstance(v, str):
        if _FILE_PATH.match(v):
            v = re.split(r"[\\/]", v.rstrip("\\/"))[-1]
        return v if len(v) <= TEXT_MAX else v[:TEXT_MAX] + "..."
    if depth >= DEPTH_MAX:
        return "[...]"
    if isinstance(v, dict):
        out = {}
        for k, x in itertools.islice(v.items(), 200):
            k = str(k)[:80]
            out[k] = "[removed]" if _SECRET.search(k) else clean(x, depth + 1)
        return out
    if isinstance(v, (list, tuple, set, frozenset, collections.deque)):
        return [clean(x, depth + 1) for x in itertools.islice(v, LIST_MAX)]
    if isinstance(v, (bytes, bytearray)):
        return f"[{len(v)} bytes]"
    return str(v)[:80]


# ------------------------------------------------------------------ what could be seen

def _d(x):
    return x if isinstance(x, dict) else {}


def _n(v, nd=3):
    return round(float(v), nd) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else 0.0


def compact_state(live):
    """The engine's live packet -> the small picture a decision maker had: per layer what plays, what is cued and its
    opacity; the composition's own values; the sound's level, bands and hits; the pilots; the frame rate. Picked field
    by field, so nothing else (lyric lines, the room, device names, the spectrum) can come along. Never raises."""
    try:
        live = _d(live)
        if not live:
            return {}
        tr, vals, au = _d(live.get("transport")), _d(live.get("values")), _d(live.get("audio"))
        playing, cued = _d(tr.get("playing")), _d(tr.get("cued"))
        idx = set()
        for k in itertools.chain(playing, cued):
            if str(k).isdigit():
                idx.add(int(k))
        comp = {}
        for k, v in vals.items():
            part = str(k).split("/")
            if len(part) == 3 and part[0] == "layer" and part[2] == "opacity" and part[1].isdigit():
                idx.add(int(part[1]))
            elif len(part) == 2 and part[0] == "comp":
                comp[part[1]] = _n(v)
        layers = []
        for i in sorted(idx)[:64]:
            row = dict(l=i)
            p = playing.get(str(i))
            if isinstance(p, dict):
                row["clip"] = str(p.get("name") or "")[:60]
                if isinstance(p.get("cell"), (list, tuple)):
                    row["cell"] = list(p["cell"])[:2]
            c = cued.get(str(i))
            if isinstance(c, (list, tuple)):
                row["cued"] = list(c)[:2]
            if f"layer/{i}/opacity" in vals:
                row["op"] = _n(vals[f"layer/{i}/opacity"])
            layers.append(row)
        audio = {k: _n(au.get(k), 2) for k in _AUDIO_KEYS}
        bands = au.get("bands")
        audio["bands"] = [_n(x, 2) for x in bands[:8]] if isinstance(bands, (list, tuple)) else []
        audio["voice"] = bool(au.get("voice_on"))
        sp, cp, sf = _d(live.get("showpilot")), _d(live.get("copilot")), _d(live.get("safety"))
        idea = _d(cp.get("proposal")).get("id")
        out = dict(rev=live.get("revision") if isinstance(live.get("revision"), int) else None,
                   show=clean(_d(live.get("show")).get("name")), layers=layers, vals=comp, audio=audio,
                   pilot=dict(full=dict(on=bool(sp.get("on")), style=clean(sp.get("style")), energy=_n(sp.get("energy")),
                                        phase=clean(sp.get("phase")), paused=bool(sp.get("paused_by_operator"))),
                              co=dict(on=bool(cp.get("on")), idea=idea if isinstance(idea, int) else None),
                              auto=bool(_d(live.get("autopilot")).get("on"))),
                   safety=dict(blackout=bool(sf.get("blackout")), frozen=bool(sf.get("frozen"))),
                   rec=bool(_d(live.get("rec")).get("active")), next=_d(live.get("adjust")).get("pending") or 0,
                   sel=clean(_d(live.get("selected"))), fps=_n(live.get("fps"), 1))
        pend = tr.get("pending")
        if isinstance(pend, dict):
            out["pending"] = clean({k: pend[k] for k in ("layers", "in_beats", "unit", "target") if k in pend})
        return out
    except Exception:
        return {}


def compact_grid(struct):
    """The structure (`/api/structure`, parsed) -> which clip sits in which cell: {layers: [{name, fx?}], decks:
    [{columns, cells: {"layer:column": {id, name}}}]}. Never raises."""
    try:
        comp = _d(_d(struct).get("comp")) or _d(struct)
        layers = []
        for l in (comp.get("layers") or [])[:64]:
            l = _d(l)
            row = dict(name=clean(l.get("name")))
            if l.get("fx_layer"):
                row["fx"] = True
            layers.append(row)
        decks = []
        for d in (comp.get("decks") or [])[:32]:
            d = _d(d)
            cells = {}
            for key, slot in itertools.islice(_d(d.get("slots")).items(), 2048):
                slot = _d(slot)
                clip = _d(slot.get("clip"))
                cells[str(key)[:16]] = dict(id=clean(clip.get("id") or slot.get("clip_id")),
                                            name=clean(slot.get("name") or clip.get("name")))
            decks.append(dict(columns=d.get("columns") if isinstance(d.get("columns"), int) else None, cells=cells))
        return dict(layers=layers, decks=decks)
    except Exception:
        return dict(layers=[], decks=[])


def _open_in_file_manager(path):
    if os.name == "nt":
        os.startfile(path)                                # noqa: S606 (the file manager, on this computer)
        return
    import subprocess
    subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", path],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ------------------------------------------------------------------ the log

class SessionLog:
    """See the module docstring. `emit` is the only call the show's threads make. With `thread=False` nothing runs by
    itself: `tick()` is one turn of the writer and `flush()` writes what waits (tests)."""

    def __init__(self, folder, enabled=True, thumbs=False, clock=time.perf_counter, wall=time.time, queue_max=QUEUE_MAX,
                 file_max=FILE_MAX, total_max=TOTAL_MAX, state_fn=None, grid_fn=None, thumb_fn=None, camera_fn=None,
                 thread=True, opener=None, info=None):
        self.folder = Path(folder)
        self._clock, self._wall = clock, wall
        self._t0 = clock()
        self.queue_max, self.file_max, self.total_max = int(queue_max), int(file_max), int(total_max)
        self.state_fn, self.grid_fn, self.thumb_fn, self.camera_fn = state_fn, grid_fn, thumb_fn, camera_fn
        self.opener = opener or _open_in_file_manager
        self.info = clean(info) if isinstance(info, dict) else {}
        self.pos = (0.0, 0.0, 4.0)                        # (bpm, absolute beat, beats per bar): the engine sets it each frame
        self.session = time.strftime("%Y%m%d_%H%M%S", time.localtime(wall())) + f"_{os.getpid()}"
        self._on, self._thumbs = bool(enabled), bool(thumbs)
        self._q = collections.deque()
        self._drops = itertools.count()                   # next() is atomic: counted from any thread without a lock
        self._dropped, self._dropped_said = 0, 0
        self._io = threading.Lock()                       # the writer's state: one turn at a time
        self._f, self._name, self._part, self._bytes = None, None, 0, 0
        self._seq, self._written = 0, 0
        self.error, self._retry_at = None, 0.0
        self._sets = collections.OrderedDict()            # merged `set` lines waiting: key -> [t first, row, n]
        self._state_key, self._state_t, self._state_due, self._state_seen = None, -math.inf, None, -math.inf
        self._grid_rev = object()
        self._thumb_t, self._thumb_n, self._cam_said = None, 0, False
        self._rec = None                                  # (file, session time of the video's first frame) while recording
        self._closed = False
        self._stop, self._wake = threading.Event(), threading.Event()
        self._turns = threading.Condition()
        self._asked, self._done = 0, 0                    # flush requests made, and the last one a whole turn began after
        self._thread = None
        if thread:
            self._thread = threading.Thread(target=self._run, name="stage-session-log", daemon=True)
            self._thread.start()

    # ------------------------------------------------------------------ any thread
    def now(self):
        """Seconds since the session started, on the log's clock (the `t` of a line written now)."""
        return self._clock() - self._t0

    def emit(self, kind, who=None, **fields):
        """Queue one event. Never blocks, never raises, never touches the disk. False when it was not taken (the log
        is off, or the queue is full: then it is counted in `dropped`)."""
        if not self._on:
            return False
        try:
            if len(self._q) >= self.queue_max:
                next(self._drops)
                return False
            self._q.append((self._clock() - self._t0, self._wall(), self.pos, kind, who, fields))
            return True
        except Exception:
            return False

    def rec_started(self, file, ago=0.0, fps=None, **more):
        """A recording's video began `ago` seconds ago (its first frame's time): from here every line carries `vt`."""
        self.emit("rec", dict(kind="system"), what="start", file=file, t0=self.now() - float(ago or 0.0), fps=fps, **more)

    def rec_stopped(self, file, seconds=None):
        self.emit("rec", dict(kind="system"), what="stop", file=file, seconds=seconds)

    def set_enabled(self, on, who=None):
        on = bool(on)
        if on == self._on:
            return
        if on:
            self._on = True
            self.emit("logging", who, on=True)
        else:
            self.emit("logging", who, on=False)
            self._on = False

    def set_thumbs(self, on, who=None):
        on = bool(on)
        if on != self._thumbs:
            self._thumbs = on
            self.emit("logging", who, thumbs=on)

    def status(self):
        """For the panel: is it on, where is it, how much was written and lost."""
        return dict(on=self._on, thumbs=self._thumbs, session=self.session, file=self._name, folder=str(self.folder),
                    events=self._written, dropped=self._dropped_now(), bytes=self._bytes, waiting=len(self._q),
                    error=self.error, schema=SCHEMA)

    def brief(self):
        """For the live packet (every frame): is it on, and how many events were lost."""
        return dict(on=self._on, dropped=self._dropped_now())

    def open_folder(self):
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            self.opener(str(self.folder))
            return True
        except Exception:
            return False

    def flush(self, timeout=3.0):
        """Write what waits. With a writer thread: wait for it (bounded). Never raises."""
        if self._thread is None or not self._thread.is_alive():
            self._turn(final=True)
            return True
        with self._turns:
            self._asked += 1
            mine = self._asked
            self._wake.set()
            return self._turns.wait_for(lambda: self._done >= mine or not self._thread.is_alive(), timeout)

    def tick(self):
        """One turn of the writer (tests, and a program with no writer thread)."""
        self._turn()

    def close(self):
        if self._closed:
            return
        self.emit("session_end", dict(kind="system"), events=self._written, dropped=self._dropped_now())
        self._closed = True
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(3.0)
        self._turn(final=True)
        self._on = False
        with self._io:
            self._close_file()

    # ------------------------------------------------------------------ the writer
    def _dropped_now(self):
        try:
            return self._dropped + int(repr(self._drops)[6:-1])      # itertools.count's repr is "count(n)": read, not taken
        except ValueError:
            return self._dropped

    def _run(self):
        while not self._stop.is_set():
            self._wake.wait(POLL_S)
            self._wake.clear()
            with self._turns:
                asked = self._asked
            self._turn(final=asked > self._done)             # a flush writes the merged sets too
            with self._turns:
                self._done = asked
                self._turns.notify_all()

    def _turn(self, final=False):
        try:
            with self._io:
                now = self.now()
                self._drain(now, final)
                if not self._closed and self._on and (not final or self._thread is not None):
                    self._look(now)
                    self._thumb(now)
                    if self._q:                              # what the snapshots just queued
                        self._drain(now, False)
                if self._f is not None:
                    try:
                        self._f.flush()
                    except OSError as ex:
                        self._fail(ex)
        except Exception as ex:                              # the log never takes anything down with it
            self.error = f"{type(ex).__name__}: {ex}"[:200]

    def _drain(self, now, final):
        q = self._q
        n = len(q)
        for _ in range(n):
            try:
                t, wall, pos, kind, who, fields = q.popleft()
            except IndexError:
                break
            try:
                self._take(t, wall, pos, kind, who, fields)
            except Exception as ex:
                self._lost(1, f"{type(ex).__name__}: {ex}")
        for key in [k for k, v in self._sets.items() if final or now - v[0] >= SET_MERGE_S]:
            self._put(self._sets.pop(key)[1])

    def _take(self, t, wall, pos, kind, who, fields):
        bpm, beat, bpb = pos
        bpb = bpb if bpb and bpb > 0 else 4.0
        row = dict(v=SCHEMA, seq=0, t=round(t, 6), wall=round(wall, 3), bpm=_n(bpm, 3), bar=int(beat // bpb) if beat >= 0 else 0,
                   beat=_n(beat % bpb if beat >= 0 else 0.0), abeat=_n(beat), kind=str(kind)[:24])
        rec = self._rec
        if kind == "rec":
            if fields.get("what") == "start":
                self._rec = rec = (fields.get("file"), float(fields.get("t0") or 0.0))
            elif rec is not None:
                self._rec = None
        if rec is not None and t >= rec[1]:
            row["vt"] = round(t - rec[1], 3)
        if who is not None:
            row["actor"] = clean(who)
        for k, v in fields.items():
            if k not in row:
                row[k] = "[removed]" if _SECRET.search(k) else clean(v)
        cmd = row.get("cmd")
        if kind == "cmd":
            self._state_due = t + STATE_AFTER_CMD
            if row.get("ok") is True and isinstance(cmd, dict) and cmd.get("cmd") == "set" and isinstance(cmd.get("path"), str):
                key = (json.dumps(row.get("actor"), sort_keys=True), cmd["path"], cmd.get("adjust"))
                have = self._sets.get(key)
                if have is None:
                    self._sets[key] = [t, row, 1]
                else:
                    have[2] += 1
                    row["t0"], row["n"] = have[1].get("t0", have[1]["t"]), have[2]
                    have[1] = row
                return
        while self._sets:                                    # anything else: the waiting sets go first, so order holds
            self._put(self._sets.popitem(last=False)[1][1])
        self._put(row)

    def _put(self, row):
        if self._f is None and not self._open():
            self._lost(1)
            return
        self._seq += 1
        row["seq"] = self._seq
        lost = self._dropped_now()
        if lost != self._dropped_said:
            row["dropped"] = self._dropped_said = lost
        try:
            text = json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
        except (ValueError, TypeError) as ex:
            text = json.dumps(dict(v=SCHEMA, seq=self._seq, t=row.get("t"), kind="error", actor=dict(kind="system"),
                                   error=f"a line could not be written: {ex}"[:200])) + "\n"
        try:
            self._write_text(text)
        except OSError as ex:
            self._fail(ex)
            self._lost(1)
            return
        self._written += 1
        self._bytes += len(text)
        self.error = None
        if self._bytes >= self.file_max:
            self._close_file()

    def _write_text(self, text):
        self._f.write(text)

    def _lost(self, n, why=None):
        self._dropped += n
        if why:
            self.error = why[:200]

    def _fail(self, ex):
        self.error = f"the session log could not be written: {ex}"[:200]
        self._retry_at = self._clock() + RETRY_S
        f, self._f = self._f, None
        try:
            if f is not None:
                f.close()
        except Exception:
            pass

    def _close_file(self):
        f, self._f = self._f, None
        try:
            if f is not None:
                f.close()
        except Exception:
            pass

    def _open(self):
        """Start the next part. False when the disk says no (tried again RETRY_S later, never in a busy loop)."""
        if self._clock() < self._retry_at:
            return False
        if self._name is not None and self._bytes < self.file_max:   # after a failed write: the same part, carried on
            try:
                self._f = open(self.folder / self._name, "a", encoding="utf-8", newline="\n")
                return True
            except OSError as ex:
                self._fail(ex)
                return False
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            gi = self.folder / ".gitignore"                  # a session log never goes into version control
            if not gi.exists():
                gi.write_text("*\n", encoding="utf-8")
            self._part += 1
            name = f"session_{self.session}" + (f"_p{self._part:03d}" if self._part > 1 else "") + ".jsonl"
            self._prune(keep=name)
            self._f = open(self.folder / name, "a", encoding="utf-8", newline="\n")
            self._name, self._bytes = name, 0
        except OSError as ex:
            self._part = max(0, self._part - 1)
            self._fail(ex)
            return False
        self._seq += 1
        head = dict(v=SCHEMA, seq=self._seq, t=round(self.now(), 6), wall=round(self._wall(), 3), kind="session",
                    session=self.session, part=self._part, program="entheoloom-stage", clock="monotonic, seconds since the session started",
                    started=time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(self._wall())), thumbs=self._thumbs, **self.info)
        try:
            text = json.dumps(head, separators=(",", ":")) + "\n"
            self._write_text(text)
            self._written += 1
            self._bytes += len(text)
        except OSError as ex:
            self._fail(ex)
            return False
        return True

    def _prune(self, keep):
        """Keep the folder under total_max: the oldest files of other sessions go first, then this session's own oldest
        parts (never the part being written). A thumbnail folder goes with its session's last file."""
        try:
            files = [p for p in self.folder.glob("session_*.jsonl") if p.name != keep]
            sizes = {p: p.stat().st_size for p in files}
            for d in self.folder.glob("session_*.thumbs"):
                sizes[d] = sum(f.stat().st_size for f in d.glob("*") if f.is_file())
            total = sum(sizes.values())
            if total <= self.total_max:
                return
            mine = f"session_{self.session}"
            order = sorted(sizes, key=lambda p: (p.name.startswith(mine), p.stat().st_mtime))
            for p in order:
                if total <= self.total_max:
                    break
                try:
                    if p.is_dir():
                        if p.name.startswith(mine):
                            continue
                        for f in p.glob("*"):
                            f.unlink()
                        p.rmdir()
                    else:
                        p.unlink()
                    total -= sizes[p]
                except OSError:
                    continue
        except OSError:
            pass

    # ------------------------------------------------------------------ snapshots (writer thread)
    def _look(self, now):
        fn = self.state_fn
        if fn is None:
            return
        due = self._state_due is not None and now >= self._state_due
        if not due and now - self._state_seen < STATE_EVERY:
            return
        if now - self._state_t < STATE_MIN_GAP:
            return
        self._state_seen = now
        if due:
            self._state_due = None
        try:
            live = fn()
        except Exception:
            return
        snap = compact_state(live)
        if not snap:
            return
        key = json.dumps({k: v for k, v in snap.items() if k != "fps"}, sort_keys=True, default=str)
        if key == self._state_key and now - self._state_t < STATE_IDLE_EVERY:
            return
        rev = snap.get("rev")
        if self.grid_fn is not None and rev != self._grid_rev:
            self._grid(rev)
        self._state_key, self._state_t = key, now
        self.emit("state", None, state=snap)

    def _grid(self, rev):
        try:
            got = self.grid_fn()
            text = got[1] if isinstance(got, (tuple, list)) else got
            if not isinstance(text, str) or len(text) > STRUCT_MAX:
                return
            g = compact_grid(json.loads(text))
        except Exception:
            return
        self._grid_rev = rev
        self.emit("grid", None, rev=rev, **g)

    def _thumb(self, now):
        fn = self.thumb_fn
        if not self._thumbs or fn is None:
            self._thumb_t = None
            return
        if self._thumb_t is None:
            self._thumb_t = now                              # the first one comes a whole interval after switching on
            return
        if now - self._thumb_t < THUMB_EVERY:
            return
        self._thumb_t = now
        try:
            cam = bool(self.camera_fn()) if self.camera_fn is not None else False
        except Exception:
            cam = True                                       # it could not be asked: no picture
        if cam:
            if not self._cam_said:
                self._cam_said = True
                self.emit("thumb", None, skipped="a camera is open: no picture of the output is kept")
            return
        self._cam_said = False
        try:
            data = fn()
            if not isinstance(data, (bytes, bytearray)) or not data or len(data) > 2 * 1024 * 1024:
                return
            d = self.folder / f"session_{self.session}.thumbs"
            d.mkdir(parents=True, exist_ok=True)
            self._thumb_n += 1
            name = f"{self._thumb_n:06d}.jpg"
            (d / name).write_bytes(bytes(data))
            self.emit("thumb", None, file=f"{d.name}/{name}", bytes=len(data))
        except Exception as ex:
            self.error = f"a thumbnail could not be saved: {ex}"[:200]
