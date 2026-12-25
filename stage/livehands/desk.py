"""Live hands, all together: the camera, the tracker, what the drawn hands shall do in this frame, and who may ask for what.

    LiveHands(state_dir)      made by the app; not made in Lean Mode
        command(c, who)       one `livehands` command (render thread). ValueError with the reason when it is refused
        frame(dt)             once a frame: what the hands do now; returns the gestures that begin in it
        live(n)               for stage.mapping.hands.Hands.live
        signals()             hand.* for the drivers
        packet()              words and numbers for the panel, the assistant and MCP agents: never a picture
        view(), picture()     the found points and a small picture, for a browser on this computer only (stage.server sees to that)

WHO MAY DO WHAT. Only a person, in the panel or with the keyboard, switches the camera on. An AI helper may ask for it (`ask`). While a person's hands move the drawn ones, an AI cannot
change that: not the mode, not a mudra, not a movement. It cannot switch the camera off while a hand is in the picture, nor touch what a person records, recorded or set for a gesture.
Whoever does not say who they are (a script with the token) may do what an AI may. The camera is off after every start.

THREADS. The camera's thread puts the newest picture into a box; the hands' own thread takes it out, finds the points and works out the pose, and puts a finished `Seen` in place of the
last one; the render thread only picks that up and eases it. Nobody waits for anybody: a slow computer gives fewer readings, never a slower show. Files are written and read by the engine's
file worker."""
import collections
import math
import threading
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ..drivers import HAND_SOURCES as SOURCES
from . import apart as _apart, camera as _camera, drive, gesture as G, model as _model, moves as _moves, retarget as R, track as _track
from .check import Check
from .forms import form
from .signs import Judge, References
from .smooth import Course, OneEuro, turn_of, turned_by, upright

SIDES = ("left", "right")
MODES = ("free", "follow", "mudra")
FOLLOW = ("both", "left", "right")
DO = ("column", "next", "look", "cast", "none")
TRANSITIONS = G.TRANSITIONS
AI = ("agent", "assistant", "mcp")
PERSON = ("panel", "keyboard")
KEYS = ("on", "camera", "mode", "mirror", "follow", "smoothing", "reach", "push_casts", "forecast", "mudra", "trigger", "record", "play", "delete", "ask", "check", "reference")
AI_KEYS = ("on", "mode", "mudra", "trigger", "record", "play", "ask")
KEPT = ("camera", "mode", "mirror", "follow", "smoothing", "reach", "push_casts", "forecast", "triggers", "references")      # remembered in settings.json; that it was on never is
DEFAULTS = dict(camera=None, mode="follow", mirror=True, follow="both", smoothing=0.35, reach=0.8, push_casts=True, forecast=True, triggers=[], references={})
ZERO = dict.fromkeys(SOURCES, 0.0)
LOST, LOST_MOST = 0.28, 0.9    # seconds without a reading that a hand rides out before it lets go: at least; and at most, where a slow computer gives few readings
GONE = 1.0                     # seconds: after that it comes back as a new hand, and what it shows counts as shown anew
TAKE, GIVE = 0.45, 1.1         # seconds: how long a hand takes to come under control, and to find back into its own movement
AHEAD = 0.10                   # seconds: no further than that is a hand's way foretold
READINGS = 0                   # the most readings a second; 0: as many as it can
TRIGGERS_MAX, ASK_S, NO_S = 12, 60.0, 600.0      # a question stands for a minute; after a No an AI does not ask again for ten
HOME = np.r_[np.repeat([.3, .16, .2, .27, .36], 3), 0.4, 0.2]
ENGINES = dict(mediapipe="Google's MediaPipe reads your hands: the quicker of the two ways.",
               opencv="OpenCV reads your hands: the slower of the two ways, so the drawn hands trail behind more. Google's MediaPipe is not installed here.")
MEANT = {"cast": "casts", "none": "nothing"}


def _bool(k, v):
    if not isinstance(v, bool):
        raise ValueError(f"livehands: {k} must be true or false")
    return v


def _choice(k, v, among):
    if not isinstance(v, str) or v not in among:
        raise ValueError(f"livehands: {k} must be one of {', '.join(among)}")
    return v


def _share(k, v):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1:
        raise ValueError(f"livehands: {k} must be a number from 0 to 1")
    return float(v)


def clean_trigger(t):
    """{gesture, hand?: any|left|right, do: column|next|look|cast|none, column?, transition?, look?, to?}: what happens when a hand shows a gesture. do none takes it away."""
    if not isinstance(t, dict) or set(t) - {"gesture", "hand", "do", "column", "transition", "look", "to"}:
        raise ValueError("livehands: trigger is {gesture, hand, do, column, transition, look, to}")
    out = dict(gesture=_choice("gesture", t.get("gesture"), G.GESTURES), hand=_choice("hand", t.get("hand", "any"), ("any",) + SIDES), do=_choice("do", t.get("do"), DO))
    if out["do"] == "column":
        c = t.get("column")
        if isinstance(c, bool) or not isinstance(c, int) or not 0 <= c < 256:
            raise ValueError("livehands: do column needs column, a whole number from 0")
        out["column"] = c
    if out["do"] in ("column", "next") and t.get("transition") is not None:
        out["transition"] = _choice("transition", t["transition"], TRANSITIONS)
    if out["do"] == "look":
        from ..looks import LookError, parse_owner
        for k in ("look", "to"):
            if not isinstance(t.get(k), str) or not 0 < len(t[k]) <= 120:
                raise ValueError("livehands: do look needs look (a saved look's id) and to (layer/<n> or clip/<deck>/<layer>/<column>)")
            out[k] = t[k]
        try:
            parse_owner(out["to"])
        except LookError as ex:
            raise ValueError(f"livehands: {ex}") from None
    return out


def clean(c):
    """The fields of a command, checked, before anything changes."""
    if not isinstance(c, dict):
        raise ValueError("livehands: not a command")
    c = {k: v for k, v in c.items() if k not in ("cmd", "g", "adjust", "target")}
    if not c:
        raise ValueError("livehands: nothing to do")
    for k in c:
        if k not in KEYS:
            raise ValueError(f"livehands: unknown field {str(k)[:32]!r}")
    out = {}
    for k, v in c.items():
        if k in ("on", "mirror", "push_casts", "forecast", "ask"):
            out[k] = _bool(k, v)
        elif k == "camera":
            if v is not None and (isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < 64):
                raise ValueError("livehands: camera must be a camera's number")
            out[k] = v
        elif k == "mode":
            out[k] = _choice(k, v, MODES)
        elif k == "follow":
            out[k] = _choice(k, v, FOLLOW)
        elif k in ("smoothing", "reach"):
            out[k] = _share(k, v)
        elif k == "mudra":
            out[k] = "" if v in ("", None) else _choice(k, v, tuple(G.MUDRAS))
        elif k == "trigger":
            out[k] = clean_trigger(v)
        elif k == "record":
            out[k] = v if v is False else _moves.clean_name(v)
        elif k == "check":
            out[k] = _choice(k, v, ("start", "short", "stop"))
        elif k == "reference":
            out[k] = _choice(k, v, ("use", "forget"))
        else:
            out[k] = "" if k == "play" and v in ("", None) else _moves.clean_name(v)
    return out


def clean_kept(v):
    """The settings entry; what is broken falls back to its default."""
    out = dict(DEFAULTS, triggers=[], references={})
    if not isinstance(v, dict):
        return out
    r = v.get("references")
    out["references"] = {s: References.read(r[s]).numbers() for s in SIDES if isinstance(r, dict) and isinstance(r.get(s), dict)}
    for k in KEPT[:-2]:
        try:
            if k in v:
                out.update(clean({k: v[k]}))
        except ValueError:
            pass
    for t in v.get("triggers") if isinstance(v.get("triggers"), list) else []:
        t = dict(t) if isinstance(t, dict) else t
        try:
            ai = isinstance(t, dict) and t.pop("ai", False) is True
            t = clean_trigger(t)
            if ai:
                t["ai"] = True
            if t["do"] != "none" and len(out["triggers"]) < TRIGGERS_MAX:
                out["triggers"].append(t)
        except ValueError:
            pass
    return out


class Seen(NamedTuple):
    """All that is known of one of the person's hands. Made by the hands' thread, never changed afterwards."""
    t: float = -math.inf
    row: np.ndarray = None     # 28 numbers for stage.livehands.drive
    near: float = 0.0          # 0..1: nearer to the camera than usual
    gesture: str = ""          # held long enough to count; "" while nothing is clear
    name: str = G.UNSURE       # what this very reading looks like
    sure: float = 0.0
    curl: np.ndarray = None    # (5,) how closed each digit is, thumb first
    touch: np.ndarray = None   # (4,) how surely each fingertip touches the thumb
    turn: np.ndarray = None
    at: tuple = (0.5, 0.5)     # the palm in the picture, 0..1, y down
    speed: float = 0.0         # pictures a second
    points: np.ndarray = None  # (21, 2) in the picture
    lost: float = LOST         # how long it may be away
    goes: tuple = None         # (its place a second, its turn a second), as far as that can be foretold


class _Person:
    """One hand of the person: `seen`, and what the hands' thread needs to make the next one."""

    def __init__(self, side):
        self.side = side
        self.f = {k: OneEuro() for k in ("pose", "turn", "at", "size")}
        self.steady, self.push, self.judge = G.Steady(), G.Push(), Judge()
        self.course = (Course(), Course())
        self.seen, self.home, self.last_pose, self.gap = Seen(), None, None, 0.0

    def tune(self, smoothing):
        """0 as quick as it comes .. 1 very calm."""
        still, quick = 6.0 * (1 - smoothing) ** 2 + 0.5, 3.0 * (1 - smoothing) + 0.25
        for k, much in (("pose", 1.0), ("turn", 0.8), ("at", 0.8), ("size", 0.3)):
            self.f[k].still, self.f[k].quick = still * much, quick * (1.0 if k != "at" else 4.0)

    def take(self, hand, t, reach):
        """A new reading (the hands' thread). Returns True when it is a push of the palm."""
        was, dt = self.seen, t - self.seen.t
        if dt > GONE:                                                 # it comes back as a new hand: what it showed before is over
            for f in self.f.values():
                f.reset()
            self.judge.reset()
            self.course = (Course(), Course())
            self.last_pose, self.push, self.steady, self.gap, was = None, G.Push(), G.Steady(), 0.0, Seen(at=was.at)
        else:
            self.gap += (dt - self.gap) * (0.3 if self.gap else 1.0)
        closed, touch = self.judge(hand.points, hand.flat, t)
        fit = R.fit(hand.points, self.side, self.last_pose, closed=closed, touching=touch)
        self.last_pose = fit.pose
        pose = self.f["pose"](fit.pose, t)
        turn = upright(self.f["turn"](fit.turn.reshape(-1), t).reshape(3, 3))
        at = self.f["at"](np.clip(0.4 * hand.picture[0] + 0.6 * hand.picture[9], -0.3, 1.3), t)
        size = max(float(self.f["size"](np.array([hand.size]), t)[0]), 1e-6)
        if self.home is None:
            self.home = size
        elif math.isfinite(dt):
            self.home *= (size / self.home) ** min(max(dt, 0.0) / 12.0, 0.2)      # where the person stands, slowly
        speed = float(np.linalg.norm(at - was.at)) / dt if 0 < dt < GONE else 0.0
        thumb = R._unit(hand.points[4] - hand.points[2])              # a thumb up is straight, points up, and stands clear of the fist
        thumb_up = R._soft((float(fit.gaps.min()) - 3.5) / 2.0) * R._soft((float(thumb[1]) - 0.4) / 0.3) * R._soft((0.55 - float(fit.curl[0])) / 0.25)
        name, sure = G.shape(closed, touch, thumb_up)                 # by itself: what the check counts
        held = self.steady(G.shape(closed, touch, thumb_up, self.steady.now)[0], t)
        at = (float(at[0]), float(at[1]))
        place, goes = self.place(at, reach), None
        if was.row is not None and 0.005 < dt < 0.5:
            goes = self.course[0](place - was.row[26:28], dt, 0.15), self.course[1](turned_by(was.row[17:26].reshape(3, 3), turn), dt, 0.5)
        self.seen = Seen(t, np.r_[pose, turn.reshape(-1), place], was.near + (min(max((size / self.home - 1.0) / 0.45, 0.0), 1.0) - was.near) * 0.5,
                         held, name, sure, np.r_[fit.curl[0], closed], np.array(touch), fit.turn, at, was.speed + (speed - was.speed) * 0.4, hand.picture,
                         min(max(LOST, 2.5 * self.gap), LOST_MOST), goes)
        return self.push(hand.size, fit.turn, closed, t)

    def place(self, at, reach):
        """(outwards, up) in half widths of the wall's picture. A person's right hand is at the left of a camera's picture; in a mirror it is at the right, so `outwards` is the same
        either way. The hands keep to their own side of the middle and may cross it a little."""
        out = (0.5 - at[0]) * 2 * (1 if self.side == "right" else -1)
        up = (0.58 - at[1]) * 2
        k = 0.35 + 0.65 * reach
        return np.array([min(max(0.32 + (out - 0.35) * k, -0.10), 0.85), min(max(up * 0.5 * k, -0.48), 0.42)])


def tune(people, smoothing, references):
    """How calm the hands are, and by whose hands they are judged: by the person's own open hand, fist and touches where they have shown them. One hand stands in for the other."""
    for s, p in people.items():
        p.tune(smoothing)
        p.judge.ref = References.read(references.get(s) or references.get(SIDES[1 - SIDES.index(s)]) or {})


def look(tracker, people, reach, bgr, t):
    """All the work on one picture: ({side: Seen}, [sides that pushed], {side: (signs, points, flat)} for the check, how bright it was, the side that only waited its turn). Done by
    stage.livehands.apart in a process of its own; here only in tests."""
    begin = time.perf_counter()
    hands = tracker.see(bgr, t)
    tracker.took = (time.perf_counter() - begin) * 1000
    pushed = [h.side for h in hands if people[h.side].take(h, t, reach)]
    return ({h.side: people[h.side].seen for h in hands}, pushed, {h.side: (people[h.side].judge.signs, h.points, h.flat) for h in hands}, getattr(tracker, "bright", 255.0),
            getattr(tracker, "waiting", None))


class _Drawn:
    """One of the two drawn hands: how much it is held, eased; and what it does."""

    def __init__(self):
        self.hold, self.row, self.near, self.lead = 0.0, None, 0.0, np.zeros(5)

    def ease(self, dt, goal, near=0.0):
        """goal: 28 numbers (stage.livehands.drive), or None when nobody holds it."""
        new = self.row is None or self.hold < 1e-6
        self.hold = min(max(self.hold + dt * (1 / TAKE if goal is not None else -1 / GIVE), 0.0), 1.0)
        if goal is None:
            return
        if new:
            self.row, self.near = np.array(goal), near
        k = 1 - math.exp(-dt / 0.022)                                 # between two readings
        self.row = self.row + (goal - self.row) * k
        self.row[17:26] = upright(self.row[17:26].reshape(3, 3)).reshape(-1)
        self.near += (near - self.near) * k


def _soft(x):
    return x * x * (3 - 2 * x)


class LiveHands:
    def __init__(self, state_dir, kept=None, tracker=None, camera=None, now=time.monotonic, job=None, busy=lambda: "", log=lambda m: None, keep=lambda d: None):
        """tracker: () -> something with see(bgr, t) (tests; else the model file is loaded on the first switching on). job: runs a function on the file worker. busy: () -> why the camera
        cannot be had just now, or "". keep: takes what settings.json shall remember."""
        self._now, self._job, self.busy, self.log, self._keep = now, job or (lambda f: f()), busy, log, keep
        self.state_dir, self.c = state_dir, clean_kept(kept)
        self._make = tracker or self._load
        self.camera = camera if camera is not None else _camera.Camera(self._picture, now=now)
        self.shelf = _moves.Shelf(Path(state_dir) / "hand_moves")
        self.names = self.shelf.names()
        self.on, self.error, self.asked, self._no = False, "", None, -math.inf
        self.note = ("", -math.inf)                                    # what went wrong with a file, and when
        self.people = {s: _Person(s) for s in SIDES}
        self._tune()
        self.check, self.checked = None, None                          # the guided check that runs; what the last one found
        self.drawn, self._else = (_Drawn(), _Drawn()), [None, None]
        self.playing, self._move, self._play_t, self._play_hold = "", None, 0.0, 0.0
        self.mudra, self._mudra_hold, self._mudra_row = "", 0.0, None
        self._mine = [HOME.copy(), HOME.copy()]
        self.recorder, self.record_name, self.record_ai = None, "", False
        self.recent, self.pushes = collections.deque(maxlen=6), collections.deque(maxlen=32)
        self._showing, self._fired = {}, {}
        self._box, self._wake, self._thread, self._over = None, threading.Event(), None, False
        self._tracker, self._died, self._due = None, -math.inf, -math.inf
        self.rate, self.readings, self._drawn_n, self._read_t, self.work_ms = 0.0, 0, 0, None, 0.0
        self._delays = collections.deque(maxlen=300)
        self.light, self._wanted, self._small = "", -math.inf, None
        self.turned = 0.0

    # ---------------------------------------------------------------- the hands' own thread
    def _load(self):
        path = _model.find(self.state_dir)
        if path is None:
            raise FileNotFoundError(_model.HINT)
        _model.read(path)                                             # that it is the right file is said here, in this process
        return _apart.Apart(path)

    def _picture(self, bgr, t):
        self._box = (bgr, t)                                           # the newest one wins; an older one is never worked on
        self._wake.set()

    def _run(self):
        tracker = None
        while not self._over:
            self._wake.wait(0.5)
            self._wake.clear()
            box, self._box = self._box, None
            if not self.on:
                self._small = None
                if tracker is not None:                               # nothing of it stays while the camera is off
                    self._tracker = tracker = _ended(tracker)
                continue
            if tracker is None:
                try:
                    self._tracker = tracker = self._make()
                except Exception as ex:   # noqa: BLE001
                    self.error = "Live hands needs the package opencv-python" if isinstance(ex, ImportError) else str(ex)[:300] or type(ex).__name__
                    self.on = False
                    self.camera.stop()
                    continue
                box = None                                             # that took a while: the next picture is fresher
            if box is None:
                continue
            early = self._due - time.monotonic()
            if early > 0:                                              # not more readings than wanted; then the newest picture
                time.sleep(min(early, 0.2))
                box, self._box = self._box or box, None
            self._due = time.monotonic() + (1.0 / READINGS if READINGS else 0.0)
            try:
                self.read(tracker, *box)
            except (EOFError, OSError):   # its process has gone: a new one, unless that happens again at once
                self._tracker = tracker = _ended(tracker)
                if not self.on:                                       # switched off: it was meant to go
                    continue
                if time.monotonic() - self._died < 10:
                    self.error, self.on = "The hands' recognition stopped twice in a row. Switch the camera on again to try once more", False
                    self.camera.stop()
                self._died = time.monotonic()
            except Exception as ex:       # noqa: BLE001  one bad picture
                self.log(f"live hands: {type(ex).__name__}: {ex}")
        _ended(tracker)

    def read(self, tracker, bgr, t):
        """One picture to one reading. (The hands' thread; tests call it themselves.)"""
        begin = time.perf_counter()
        seen, pushed, raw, bright, waiting = tracker.look(bgr, t, self.c) if hasattr(tracker, "look") else look(tracker, self.people, self.c["reach"], bgr, t)
        if not self.on:
            return
        self.light = "too dark" if bright < _track.DARK else "dim" if bright < _track.DIM else "good"
        for side, one in seen.items():
            self.people[side].seen = one
        self.pushes.extend(pushed)
        check = self.check
        if check is not None:
            check.add(t, {side: dict(name=p.name, sure=round(p.sure, 3), closed=p.curl[1:], touch=p.touch, signs=raw[side][0], points=raw[side][1], flat=raw[side][2], bright=bright)
                          for side, p in seen.items()}, waiting)
        if self._now() - self._wanted < 2.0:
            f = max(1, bgr.shape[1] // 320)
            self._small = np.ascontiguousarray(bgr[::f, ::f])
        else:
            self._small = None
        if self._read_t is not None and 0 < t - self._read_t < 1.0:
            self.rate += (1.0 / (t - self._read_t) - self.rate) * 0.1
        self._read_t, self.readings = t, self.readings + 1
        self.work_ms += ((time.perf_counter() - begin) * 1000 - self.work_ms) * 0.1
        if not self.on:                                                # switched off meanwhile
            self._small = None

    # ---------------------------------------------------------------- commands (the render thread)
    def in_picture(self):
        """A person's hand was seen within the last second."""
        now = self._now()
        return self.on and any(now - p.seen.t < 1.0 for p in self.people.values())

    def held_by_person(self):
        """A person's hand moves a drawn one just now."""
        now = self._now()
        return self.on and self.c["mode"] != "free" and any(now - self.people[s].seen.t < 1.0 for s in SIDES if self.c["follow"] in ("both", s))

    def command(self, c, who=None):
        v = clean(c)
        on = v.get("on", self.on)                                     # as it will be after this command
        person = who in PERSON
        if not person:
            self._may(v)
        if v.get("on") is True or (v.get("camera") is not None and on):
            why = self.busy()
            if why:
                raise ValueError(f"the camera is not free: {why}")
        if "trigger" in v:
            old = next((x for x in self.c["triggers"] if (x["gesture"], x["hand"]) == (v["trigger"]["gesture"], v["trigger"]["hand"])), None)
            if old is not None and not person and not old.get("ai"):
                raise ValueError(f"a person has set what {old['gesture']} does ({self.says(old)}): only they change it, in the Hands tab. Take another gesture, or ask them")
            if v["trigger"]["do"] != "none" and old is None and len(self.c["triggers"]) >= TRIGGERS_MAX:
                raise ValueError(f"livehands: at most {TRIGGERS_MAX} gestures can do something: take one away first")
            if not person:
                v["trigger"]["ai"] = True
        if v.get("record") and not on:
            raise ValueError("switch the hands' camera on first: a movement is recorded from your hands")
        if v.get("record") and v["record"] in self.names and not person:
            raise ValueError(f"there is a movement called {v['record']} already: take another name")
        if v.get("record") is False and self.recorder is None:
            raise ValueError("nothing is being recorded")
        if v.get("check") in ("start", "short") and not on:
            raise ValueError("switch the hands' camera on first: the check looks at your hands")
        if v.get("reference") == "use" and (self.checked is None or "references" not in self.checked):
            raise ValueError("there is no finished check to take the reference from")
        for k in ("play", "delete"):
            if v.get(k) and v[k] not in self.names:
                raise ValueError(f"there is no movement called {v[k]}")
        taken = self._learned() if v.get("reference") == "use" else {}
        if v.get("record") is False:                                  # before the camera goes off with the same command
            self._record(False)
        for k in KEPT[:-2]:
            if k in v:
                self.c[k] = v[k]
        if "smoothing" in v:
            self._tune()
        if "trigger" in v:
            self.c["triggers"] = self._without(v["trigger"]) + ([] if v["trigger"]["do"] == "none" else [v["trigger"]])
        if set(v) & set(KEPT) or "trigger" in v:
            self._keep({k: self.c[k] for k in KEPT})
        if "ask" in v:
            if not v["ask"] and person and self.asked is not None:
                self._no = self._now()
            self.asked = (str(who or "somebody"), self._now()) if v["ask"] and not self.on else None
        if "on" in v or ("camera" in v and self.on):
            self._switch(v.get("on", True))
        if "mudra" in v:
            self.mudra = v["mudra"]
            if self.mudra:
                self.playing = ""
        if v.get("record"):
            self._record(v["record"], ai=not person)
        if "play" in v:
            self._play(v["play"])
        if "delete" in v:
            self._forget_move(v["delete"])
        if "check" in v:
            self.check = None
            if v["check"] != "stop":
                self.checked, self.check = None, Check("reference" if v["check"] == "short" else None)
                self.check.begin(self._now())
        if "reference" in v:
            self.c["references"] = taken
            self._tune()
            self._keep({k: self.c[k] for k in KEPT})

    def _may(self, v):
        """What an AI helper, or anybody who does not say who they are, may not do. ValueError says why."""
        if v.get("on") is True or "camera" in v:
            raise ValueError('only a person switches the hands\' camera on, in the Hands tab. You can ask for it: {"cmd": "livehands", "ask": true}')
        bad = sorted(set(v) - set(AI_KEYS))
        if bad:
            raise ValueError(f"livehands: {bad[0]} is set by a person, in the Hands tab")
        if v.get("ask") and self._now() - self._no < NO_S:
            raise ValueError("the person said no to the hands' camera: do not ask again now, they can switch it on themselves")
        if self.held_by_person() and set(v) & {"mode", "mudra", "play"}:
            raise ValueError("a person's hands move the drawn ones right now, and they go first: wait until they are out of the picture")
        if v.get("on") is False and (self.in_picture() or self.recorder is not None or self.check is not None):
            raise ValueError("a person's hands are in front of the camera, and they go first: they switch it off themselves")
        if "record" in v and self.recorder is not None and not self.record_ai:
            raise ValueError("a person is recording: that recording is theirs")

    def _without(self, t):
        return [x for x in self.c["triggers"] if (x["gesture"], x["hand"]) != (t["gesture"], t["hand"])]

    def _tune(self):
        tune(self.people, self.c["smoothing"], self.c["references"])

    def _learned(self):
        """The person's own references from the last check, for settings.json. ValueError when it did not see enough."""
        r = {}
        for side in SIDES:
            ref = References()
            if ref.learn(self.checked["references"].get(side, {})):
                r[side] = ref.numbers()
        if not r:
            raise ValueError("the check did not see an open hand, a fist or a touch clearly enough: do it once more with more light")
        return r

    def _check_over(self):
        """The series is through: the file worker adds it up and keeps its numbers in the state folder. Its pictures were never kept."""
        c, self.check = self.check, None
        folder, name = Path(self.state_dir) / "hand_checks", time.strftime("%Y%m%d-%H%M%S") + ".npz"

        def add_up():
            result = c.result()
            self.checked = dict(result=result, references={side: c.references(side) for side in SIDES}, file=name)
            folder.mkdir(parents=True, exist_ok=True)
            c.save(folder / name, result)
        self._file_job("the numbers of the check could not be kept", add_up)

    def _file_job(self, what, fn):
        """Runs fn on the file worker. A failure is said for a while, in words without the path."""
        def run():
            try:
                fn()
            except ValueError as ex:
                self.note = (f"{what}: {ex}"[:200], self._now())
            except Exception as ex:   # noqa: BLE001  a full disk, a file that is locked or broken
                self.note = (f"{what} ({getattr(ex, 'strerror', None) or type(ex).__name__})"[:200], self._now())
        self._job(run)

    def _switch(self, on):
        self.asked = None
        if not on:
            if self.recorder is not None:
                self._record(False)
            self.on, self._box, self._small, self.light, self.rate, self.check = False, None, None, "", 0.0, None
            self.camera.stop()
            _ended(self._tracker)                                     # at once, also if it hangs
            return
        self.error, self.on = "", True
        self._delays.clear()
        self.readings = self._drawn_n = 0
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._run, name="stage-hands", daemon=True)
            self._thread.start()
        self.camera.start(self.c["camera"] or 0)

    def _record(self, name, ai=False):
        """Begins a recording, or (False) ends it and keeps it."""
        if name:
            self.recorder, self.record_name, self.record_ai = _moves.Recorder(), name, ai
            return
        rec, name, self.recorder = self.recorder, self.record_name, None

        def save():
            self.shelf.save(rec.done(name))
            self.names = self.shelf.names()
        self._file_job("the movement was not kept", save)

    def _play(self, name):
        self.playing = name
        if not name:
            return
        self.mudra = ""

        def load():
            try:
                self._move = self.shelf.load(name)
                self._play_t = 0.0
            except Exception:
                self.playing = ""
                raise
        self._file_job("the movement cannot be played", load)

    def _forget_move(self, name):
        if self.playing == name:
            self.playing = ""

        def gone():
            try:
                self.shelf.delete(name)
            finally:
                self.names = self.shelf.names()
        self._file_job("the movement was not deleted", gone)

    # ---------------------------------------------------------------- once a frame (the render thread)
    def frame(self, dt, turned=0.0, frozen=False):
        """Returns [(hand, gesture, trigger or None), ...] of the gestures that begin in this frame. turned: the control room_hand_turn."""
        now, self.turned = self._now(), turned
        dt = min(max(float(dt), 0.0), 0.1)
        people = {side: p.seen for side, p in self.people.items()}
        pushed = [self.pushes.popleft() for _ in range(len(self.pushes))]
        if self.asked is not None and now - self.asked[1] > ASK_S:
            self.asked = None
        seen = {side: self.on and now - p.t < p.lost for side, p in people.items()}
        if self.on and self.readings != self._drawn_n:
            self._drawn_n = self.readings
            self._delays.append((now - self._read_t) * 1000)
        if self.check is not None:                                     # while it runs a gesture does nothing
            self.check.step(now)
            if self.check.over:
                self._check_over()
            pushed, people = [], {side: p._replace(gesture="") for side, p in people.items()}
        busy = getattr(self._tracker, "busy", None)
        if busy is not None and time.monotonic() - busy > _apart.HANGS_S:     # it does not answer: ended; the hands' thread wakes up from that and starts a new one
            _ended(self._tracker)
        begun = self._begun(people, seen, pushed, now)
        if frozen:
            return begun
        if self.recorder is not None:
            self.recorder.add(now, [people[s].row if people[s].row is not None else np.zeros(_moves.WIDTH) for s in SIDES], [float(seen[s]) for s in SIDES])
            if self.recorder.full:
                self._record(False)
        move = self._move
        ready = bool(self.playing) and move is not None and move.name == self.playing
        self._play_t += dt
        self._play_hold = min(max(self._play_hold + dt / 0.6 * (1 if ready else -1), 0.0), 1.0)
        self._mudra_hold = min(max(self._mudra_hold + dt / 0.6 * (1 if self.mudra else -1), 0.0), 1.0)
        for n, d in enumerate(self.drawn):
            s = self._whose(n)
            row, near, shown = people[s].row, people[s].near, people[s].gesture
            goal = None
            if self.c["mode"] != "free" and self.c["follow"] in ("both", s) and seen[s] and row is not None:
                goal = row.copy()
                goes, ahead = people[s].goes, min(max(now - people[s].t, 0.0), AHEAD)
                lead = np.concatenate(goes) * ahead if goes is not None and self.c["forecast"] else np.zeros(5)
                d.lead = d.lead + (lead - d.lead) * (1 - math.exp(-dt / 0.05))      # where it will be by now, not where it was in the picture; it sets in and lets go softly
                goal[26:28] += d.lead[:2]
                goal[17:26] = (turn_of(d.lead[2:]) @ goal[17:26].reshape(3, 3)).reshape(-1)
                if self.c["mode"] == "mudra":                         # the clean form of the mudra that was shown last
                    if shown in G.MUDRAS:
                        self._mine[n] = form(shown)
                    goal[:17] = self._mine[n]
            else:
                d.lead = np.zeros(5)
            d.ease(dt, goal, near)
        self._others(move.at(self._play_t) if move is not None and self._play_hold > 0 else None, dt)
        return begun

    def _whose(self, n):
        """The person's hand that moves drawn hand n (0 left, 1 right)."""
        return SIDES[n] if self.c["mirror"] else SIDES[1 - n]

    def _others(self, played, dt):
        """What moves the hands while no person does: a recorded movement, or a mudra somebody asked for."""
        self._else = [None, None]
        if self.mudra:
            goal = np.r_[form(self.mudra), np.array([[-1.0, 0, 0], [0, 0.966, 0.259], [0, 0.259, -0.966]]).reshape(-1), 0.34, -0.12]
            self._mudra_row = goal if self._mudra_row is None or self._mudra_hold < 0.05 else self._mudra_row + (goal - self._mudra_row) * (1 - math.exp(-dt / 0.18))
        for n in range(2):
            if self._mudra_hold > 0 and self._mudra_row is not None:
                self._else[n] = (self._mudra_row, self._mudra_hold)
            if played is not None:
                row, sure = played[SIDES.index(self._whose(n))]
                if self._else[n] is None or self._play_hold * sure > self._else[n][1]:
                    self._else[n] = (row, self._play_hold * sure)

    def live(self, n):
        """What Hands.live(n) asks: (goal, hold, arm, whole), or None when nobody holds this hand."""
        d, other = self.drawn[n], self._else[n]
        a = _soft(d.hold) if d.row is not None else 0.0
        b = _soft(other[1]) if other is not None else 0.0
        hold = 1 - (1 - a) * (1 - b)
        if hold < 1e-4:
            return None
        k = a / hold                                                  # a person's hand comes into a movement that plays: theirs wins, smoothly
        row = np.array(d.row) if b < 1e-4 else np.array(other[0]) if a < 1e-4 else d.row * k + np.asarray(other[0]) * (1 - k)
        row[17:26] = upright(row[17:26].reshape(3, 3)).reshape(-1)
        return drive.told(row, hold, n, d.near * a, self.turned)

    def _begun(self, people, seen, pushed, now):
        """What begins to be shown in this frame. A hand that is away for a moment still shows what it showed: only a new showing counts. A hand that is not to be followed starts nothing."""
        out, counts = [], [s for s in SIDES if self.c["follow"] in ("both", s)]
        for s in SIDES:
            g = people[s].gesture if seen[s] and s in counts else "" if s not in counts or now - people[s].t > GONE or not self.on else self._showing.get(s, "")
            if g != self._showing.get(s, ""):
                self._showing[s] = g
                if g:
                    out.append((s, g))
        if self.on:
            out += [(s, "push") for s in pushed if s in counts]
        res = []
        for s, g in out:
            t = next((x for x in self.c["triggers"] if x["gesture"] == g and x["hand"] in (s, "any")), None)
            if t is not None:
                key = (t["gesture"], t["hand"])
                if now - self._fired.get(key, -math.inf) < 0.8:
                    t = None
                else:
                    self._fired[key] = now
            self.recent.append(dict(hand=s, gesture=g, did=self.says(t) if t else "casts" if g == "push" and self.c["push_casts"] else "", t=now))
            res.append((s, g, t))
        return res

    @staticmethod
    def says(t):
        how = f" with {t['transition']}" if t.get("transition") else ""
        if t["do"] == "column":
            return f"column {t['column'] + 1}{how}"
        if t["do"] == "next":
            return f"the next column{how}"
        return f"look {t['look']} on {t['to']}" if t["do"] == "look" else MEANT[t["do"]]

    # ---------------------------------------------------------------- what others read
    def signals(self):
        out = dict(ZERO)
        if not self.on:
            return out
        now = self._now()
        for s, one in self.people.items():
            p = one.seen
            age = now - p.t
            k = 1.0 if age < p.lost else math.exp(-(age - p.lost) / 0.25) if age < 3 else 0.0
            if p.row is None or k == 0:
                continue
            if age < p.lost:
                out["hand.seen"] = 1.0
            x = 1 - p.at[0] if self.c["mirror"] else p.at[0]
            for name, v in (("x", x), ("y", 1 - p.at[1]), ("open", 1 - float(p.curl[1:].mean())), ("pinch", p.touch[0]), ("speed", p.speed / 1.5), ("near", p.near)):
                out[f"hand.{s}_{name}"] = k * min(max(float(v), 0.0), 1.0)
        return out

    def at(self, side):
        """(x, y) of a person's palm in the camera's picture, 0..1, x to the right as they see it, y up; None while it is not seen."""
        p = self.people[side].seen
        if not self.on or self._now() - p.t > p.lost:
            return None
        clip = lambda v: min(max(float(v), 0.0), 1.0)
        return clip(1 - p.at[0] if self.c["mirror"] else p.at[0]), clip(1 - p.at[1])

    def _words(self, s):
        p = self.people[s].seen
        if not self.on or self._now() - p.t > p.lost:
            return dict(seen=False)
        c, turn = p.curl, p.turn
        x = 1 - p.at[0] if self.c["mirror"] else p.at[0]
        share = lambda v: round(float(min(max(v, 0.0), 1.0)), 2)
        return dict(seen=True, gesture=p.gesture or G.UNSURE, mudra=p.gesture if p.gesture in G.MUDRAS else None, open=share(1 - c[1:].mean()),
                    fingers={k: "open" if v < G.STRAIGHT else "closed" if v > G.BENT else "half" for k, v in zip(("thumb", "index", "middle", "ring", "little"), c)},
                    height=share(1 - p.at[1]), across=share(x), speed=share(p.speed / 1.5), near=share(p.near), sure=share(p.sure),
                    palm="towards the camera" if turn[2, 2] < -0.5 else "away from the camera" if turn[2, 2] > 0.5 else "up" if turn[1, 2] < -0.5 else "down" if turn[1, 2] > 0.5 else "sideways")

    def status(self):
        cam, (note, when) = self.camera, self.note
        if note and self._now() - when < 15:
            return note[:1].upper() + note[1:] + "."
        if self.error:
            return self.error
        if not self.on:
            return "Off: the camera is closed." if cam.held is None else "Off: the camera is being closed."
        if cam.state == "failed":
            return f"The camera does not work: {cam.error}"
        if cam.silent:
            return "The clip that shows this camera sends no pictures."
        if self.readings == 0 or cam.state != "ready":
            return "Opening the camera..."
        n = sum(self._words(s)["seen"] for s in SIDES)
        if n == 0:
            return "It is too dark for the camera: put a light on your hands." if self.light == "too dark" else "Show your hands to the camera."
        return ("One hand" if n == 1 else "Both hands") + " seen." + (" The light is poor: a lamp on your hands makes it steadier." if self.light != "good" else "")

    def engine_says(self):
        """Which of the two programs reads the hands just now, in one plain sentence; "" while none does."""
        return ENGINES.get(getattr(self._tracker, "engine", ""), "") if self.on else ""

    def packet(self):
        now, cam, c, d = self._now(), self.camera, self.c, sorted(self._delays)
        return dict(available=True, on=self.on, status=self.status(), engine=getattr(self._tracker, "engine", "") if self.on else "", engine_says=self.engine_says(), camera=c["camera"], shared=bool(self.on and cam.shared), light=self.light,
                    readings_per_s=round(self.rate, 1) if self.on else 0.0, delay_ms=round(d[len(d) // 2]) if d and self.on else None,
                    mode=c["mode"], mirror=c["mirror"], follow=c["follow"], smoothing=c["smoothing"], reach=c["reach"], push_casts=c["push_casts"], forecast=c["forecast"],
                    hands={s: self._words(s) for s in SIDES}, person_has_hands=self.held_by_person(), mudra=self.mudra or None, playing=self.playing or None, moves=list(self.names),
                    check=self.check.packet(now) if self.check is not None else None, checked=self.checked["result"]["sums"] if self.checked else None, reference={s: list(r["own"]) for s, r in c["references"].items()},
                    recording=dict(name=self.record_name, seconds=round(self.recorder.seconds, 1)) if self.recorder is not None else None,
                    triggers=[dict(t, says=self.says(t)) for t in c["triggers"]],
                    recent=[dict(hand=r["hand"], gesture=r["gesture"], did=r["did"], ago=round(now - r["t"], 1)) for r in list(self.recent) if now - r["t"] < 60],
                    asked=dict(by=self.asked[0], ago=round(now - self.asked[1], 1)) if self.asked is not None else None)

    def view(self):
        """For the live view in a browser on this computer: the points in the picture, 0..1."""
        now = self._now()
        self._wanted = now
        return dict(on=self.on, mirror=self.c["mirror"], hands=[dict(side=s, gesture=p.gesture, points=np.round(p.points, 4).tolist()) for s, p in ((k, x.seen) for k, x in self.people.items())
                                                              if self.on and p.points is not None and now - p.t < p.lost])

    def picture(self):
        """The newest small picture as a JPEG, or None. It is only kept while somebody looks."""
        self._wanted = self._now()
        img = self._small
        if not self.on or img is None:
            return None
        import cv2
        ok, data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return data.tobytes() if ok else None

    def close(self):
        self._over, self.on, self._box, self._small = True, False, None, None
        self._wake.set()
        self.camera.close()
        _ended(self._tracker)                                         # whoever waits for its answer goes on


def _ended(tracker):
    if tracker is not None and hasattr(tracker, "close"):
        tracker.close()


def without(reason):
    """The packet of a Stage that has no Live hands (Lean Mode, or an engine by itself)."""
    return dict(available=False, on=False, status=reason, hands={s: dict(seen=False) for s in SIDES}, triggers=[], moves=[], recent=[], asked=None, person_has_hands=False, recording=None, check=None, checked=None, reference={})


LEAN = "Live hands needs the full program: Lean Mode leaves it out."
