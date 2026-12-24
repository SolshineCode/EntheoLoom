"""Mudras for the hands of stage.mapping.hands: held calmly and whole, one after the other if wanted, gently alive.

These are gestures of living religions and of yoga, not ornaments. What each one is (fingers, palm, which hand, level), where that is written and where the sources disagree stands in
docs/MUDRAS.md; only gestures with two written sources or more are here.

    MUDRAS     name -> Mudra. The joints come from mudras.json, where tools/solve_mudras.py has worked them out so that fingertips which should touch do touch
    Player     what the hands are told, frame by frame: hold one, go smoothly to the next, breathe a little. The room's state asks it, stage.mapping.hands obeys
               (`Hands.show`: like `Hands.live`, which wins while somebody's own hands are there).

How a mudra stands in the room: `rel` gives each hand's matrix in cm, x to the viewer's right, y up, z towards the viewer, from the middle of the gesture. So hands that touch do so
from every viewer's place."""
import functools
import json
import math
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .facing import _number

EVERY = (0, 1, 2, 4, 8, 16)    # bars
SECONDS = 1.6                  # from one gesture to the next
MOST = 24                      # poses of one's own


DRAFT = "draft"                # the pose somebody is trying out in the panel: shown, but not one of theirs yet


def good_name(n):
    """May a pose of one's own be called that?"""
    return isinstance(n, str) and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,31}", n) is not None and n not in MUDRAS


class Mudra(NamedTuple):
    label: str
    shape: tuple               # names in mudras.json, for the right hand and the left (None: that hand is not there)
    rel: object                # (right, left): 4 x 4 each, or None
    at: tuple                  # x, y in half widths of the picture from the middle; how far out of the wall, in hand lengths
    wrist: object              # the wrist's lift in radians, which says where the arm comes from (out of the wall, wherever a wrist can do that); two numbers: right, left
    tradition: str
    what: str                  # one line for a person
    lean: float = 0.0          # and its bend to the side

    def bend(self, n):
        """(lift, lean) of a hand's wrist: 0 the right one, 1 the left one."""
        return self.wrist[n] if isinstance(self.wrist, tuple) else self.wrist, self.lean


def _frame(ahead, back, left, at):
    """The matrix of a hand whose fingers point `ahead` and whose back faces `back`."""
    y = np.asarray(ahead, float) / np.linalg.norm(ahead)
    z = np.asarray(back, float) - (np.asarray(back, float) @ y) * y
    z /= np.linalg.norm(z)
    m = np.eye(4)
    m[:3, :3] = np.stack([np.cross(y, z) * (-1 if left else 1), y, z], 1)
    m[:3, 3] = at
    return m


def _turned(m, pitch=0.0, yaw=0.0, roll=0.0):
    """The whole gesture turned as the viewer sees it: pitch leans its top towards them, yaw turns its front to their right, roll tips it to their right."""
    cp, sp, cy, sy, cr, sr = math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw), math.cos(roll), math.sin(roll)
    q = np.eye(4)
    q[:3, :3] = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[cr, sr, 0], [-sr, cr, 0], [0, 0, 1]])
    return q @ m


def _pair(ahead, back, apart, **turn):
    """The same gesture with both hands, side by side: given for the right one (at the viewer's left), mirrored for the other."""
    out = []
    for left in (False, True):
        s = -1.0 if left else 1.0
        flip = lambda v: (s * v[0], v[1], v[2])
        m = _turned(_frame(flip(ahead), flip(back), left, (0, 0, 0)), turn.get("pitch", 0.0), s * turn.get("yaw", 0.0), s * turn.get("roll", 0.0))
        m[:3, 3] = np.array([-s * apart, 0.0, 0.0]) - m[:3, :3] @ np.array([0.0, 8.0, 0.0])
        out.append(m)
    return tuple(out)


def _one(ahead, back, **turn):
    return (_pair(ahead, back, 0.0, **turn)[0], None)


@functools.lru_cache(maxsize=1)
def shapes():
    """{name: 19 numbers as hands.bones takes them}."""
    return {k: np.array(v, float) for k, v in json.loads(Path(__file__).with_name("mudras.json").read_text(encoding="utf-8")).items() if not k.startswith("_")}


@functools.lru_cache(maxsize=1)
def _solved():
    """What the solver found for hands that touch each other: {name: (right, left)}."""
    d = json.loads(Path(__file__).with_name("mudras.json").read_text(encoding="utf-8")).get("_pairs", {})
    return {k: tuple(np.array(m, float).reshape(4, 4) for m in v) for k, v in d.items()}


UP, DOWN = (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)
AWAY, NEAR = (0.0, 0.0, -1.0), (0.0, 0.0, 1.0)      # the back of the hand away from the viewer: the palm looks at them


@functools.lru_cache(maxsize=1)
def all_():
    s, down = _solved(), (0.0, -0.55, 0.84)          # hands on the knees point at the viewer and down
    both = lambda name: s.get(name, (None, None))
    yoga, buddha = "yoga (hasta mudra)", "Buddhist and Hindu images"
    return dict(
        gyan=Mudra("Gyan (Jnana)", ("gyan", "gyan"), _pair(down, (0.0, 0.84, 0.55), 17.0, yaw=-0.60), (0.0, -0.05, 0.75), 0.0, yoga, "index fingertip and thumb touch, the others straight, palms down"),
        chin=Mudra("Chin", ("gyan", "gyan"), _pair(down, (0.0, -0.84, -0.55), 14.0, yaw=-0.30), (0.0, -0.05, 0.75), 0.0, yoga, "index fingertip and thumb touch, the others straight, palms up"),
        prana=Mudra("Prana", ("prana", "prana"), _pair(UP, AWAY, 13.0, yaw=-0.45), (0.0, 0.0, 0.75), 0.75, yoga, "ring and little fingertips touch the thumb, index and middle finger straight"),
        apana=Mudra("Apana", ("apana", "apana"), _pair(UP, AWAY, 13.0, yaw=-0.45), (0.0, 0.0, 0.75), 0.75, yoga, "middle and ring fingertips touch the thumb, index and little finger straight"),
        surya=Mudra("Surya", ("surya", "surya"), _pair(UP, AWAY, 13.0, yaw=-0.40), (0.0, 0.0, 0.75), 0.75, yoga, "the ring finger lies at the ball of the thumb, the thumb on it, the others straight"),
        karana=Mudra("Karana", ("karana", None), _one(UP, AWAY, yaw=-0.20), (0.0, 0.0, 0.75), 0.70, "Buddhist images", "index and little finger up, the thumb holds the folded middle two, palm forward"),
        abhaya=Mudra("Abhaya", ("open", None), _one(UP, AWAY), (-0.16, 0.10, 0.75), 0.70, buddha, "the open right hand raised at the shoulder, palm forward: fear not"),
        varada=Mudra("Varada", ("open", None), _one(DOWN, AWAY), (-0.16, -0.10, 0.75), 0.70, buddha, "the open right hand held down, palm forward: giving"),
        dhyana=Mudra("Dhyana", ("dhyana", "dhyana_left"), both("dhyana"), (0.0, -0.12, 0.75), 0.55, buddha, "the right hand on the left, palms up, the tips of the thumbs touch", -0.45),
        anjali=Mudra("Anjali", ("anjali", "anjali"), both("anjali"), (0.0, 0.0, 0.75), -0.15, buddha, "palm to palm before the heart, fingers up", 0.45),
        dharmachakra=Mudra("Dharmachakra", ("gyan", "gyan"), both("dharmachakra"), (0.0, 0.0, 0.75), (0.70, -0.60), buddha, "two rings of thumb and index finger touch before the chest, right palm forward, left palm inward"))


class _Lazy(dict):
    """MUDRAS, read when it is first looked at."""

    def __missing__(self, k):
        self._fill()
        if k in self.keys():
            return dict.__getitem__(self, k)
        raise KeyError(k)

    def _fill(self):
        if not dict.__len__(self):
            self.update({k: m for k, m in all_().items() if all(s is None or s in shapes() for s in m.shape) and m.rel[0] is not None})

    def __iter__(self):
        self._fill()
        return dict.__iter__(self)

    def __len__(self):
        self._fill()
        return dict.__len__(self)

    def __contains__(self, k):
        self._fill()
        return dict.__contains__(self, k)

    def items(self):
        self._fill()
        return dict.items(self)


MUDRAS = _Lazy()


def clean_pose(p):
    """A pose of one's own: 19 numbers (hands.bones). ValueError says what is wrong."""
    if not isinstance(p, (list, tuple)) or len(p) != 19 or not all(_number(x) and abs(x) < 1e9 for x in p):
        raise ValueError("a hand's pose is 19 numbers: 15 joints, spread, the wrist's lift and lean, the thumb's opposition")
    p = np.array(p, float)
    p[:15], p[15], p[16:18], p[18] = np.clip(p[:15], 0, 1.25), min(max(p[15], 0), 1.3), np.clip(p[16:18], -1.3, 1.3), min(max(p[18], 0), 1)
    return [round(float(x), 4) for x in p]


def _mix(a, b, k):
    """Between two placements: straight in place, the shortest way round in direction."""
    m = np.eye(4)
    if np.linalg.det(a[:3, :3]) * np.linalg.det(b[:3, :3]) < 0:
        return b if k > 0.5 else a
    r = b[:3, :3] @ a[:3, :3].T
    angle = math.acos(min(max((np.trace(r) - 1) / 2, -1.0), 1.0))
    if angle < 1e-5:
        m[:3, :3] = b[:3, :3]
    else:
        ax = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
        n = np.linalg.norm(ax)
        ax = ax / n if n > 1e-6 else np.linalg.svd(r - np.eye(3))[2][2]      # half a turn: any axis it leaves alone
        K, t = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]]), angle * k
        m[:3, :3] = (np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * (K @ K)) @ a[:3, :3]
    m[:3, 3] = a[:3, 3] * (1 - k) + b[:3, 3] * k
    return m


class Told(NamedTuple):
    """What a hand is told by a mudra: a goal (25 numbers, stage.mapping.hands), how strongly, and where it stands: rel in cm in the gesture's frame, at as in Mudra."""
    goal: object
    hold: float
    rel: object
    at: tuple


class Player:
    """names: the gestures, one after the other; every: bars until the next (0: the first one stays). own: {name: pose of one's own}, shown as a pair like Prana."""

    def __init__(self):
        self.names, self.every, self.own = (), 0, {}
        self._last = {}                                                   # where each hand stood last
        self.k, self._bar, self.t = 0, None, 0.0
        self.now, self._from, self._go, self.hold = None, None, 1.0, 0.0
        self.said = ""

    def play(self, names, every=0):
        """ValueError for a name that is not known."""
        for n in names:
            if n not in MUDRAS and n not in self.own:
                raise ValueError(f"unknown mudra {n!r}; there are {', '.join([*MUDRAS, *self.own])}")
        if every not in EVERY:
            raise ValueError(f"every is a number of bars: {', '.join(map(str, EVERY))} (0 stays)")
        self.names, self.every, self.k = tuple(names), every, 0

    def mudra(self, name):
        if name in self.own:
            p = MUDRAS["prana"]
            return p._replace(label=name, shape=(name, name), wrist=self.own[name][16], lean=self.own[name][17])
        return MUDRAS[name]

    def _target(self, name):
        m, out = self.mudra(name), []
        for n in (0, 1):
            if m.shape[n] is None:
                out.append(None)
                continue
            q = np.array(self.own[name], float) if name in self.own else shapes()[m.shape[n]]
            goal = np.zeros(25)
            goal[:18], goal[24], goal[16:18], goal[18] = q[:18], q[18], m.bend(n), 1.0
            out.append((goal, np.asarray(m.rel[n], float), np.array(m.at, float)))
        return out

    def frame(self, dt, bar=0.0, calm=False):
        """bar: the music's place in bars. Called once a frame, before the hands ask."""
        self.t += dt
        if self.names and self.every:
            now = math.floor(bar / self.every)
            if self._bar is not None and now != self._bar:
                self.k = (self.k + 1) % len(self.names)
            self._bar = now
        name = self.names[self.k % len(self.names)] if self.names else None
        if name != self.said:
            self._from = self._stand() if self.now is not None and self.hold > 0.05 else None
            self.said, self._go = name, 0.0
            if name is not None:
                self.now = self._target(name)
        self._go = min(self._go + dt / (SECONDS * (1.5 if calm else 1.0)), 1.0)
        want = 1.0 if name is not None else 0.0
        self.hold = min(max(self.hold + (dt if want else -dt) / 1.2, 0.0), 1.0)

    def _stand(self):
        """Where both hands are told to be now, on their way from one gesture to the next."""
        k = self._go * self._go * (3 - 2 * self._go)
        if self._from is None or k >= 1.0:
            return self.now
        out = []
        for a, b in zip(self._from, self.now):
            if a is None and b is None:
                out.append(None)
            elif a is None or b is None:
                there = b if b is not None else a
                goal = there[0].copy()
                goal[18] = k if b is not None else 1 - k                   # a hand that is not needed goes back into the wall, one that is comes out
                out.append((goal, there[1], there[2]) if goal[18] > 0.01 else None)
            else:
                out.append((a[0] + (b[0] - a[0]) * k, _mix(a[1], b[1], k), a[2] + (b[2] - a[2]) * k))
        return out

    def tell(self, n):
        """Told for one hand, or None while no gesture is held."""
        if self.hold <= 0.0 or self.now is None:
            return None
        k = self.hold * self.hold * (3 - 2 * self.hold)
        s = self._stand()[n]
        if s is None:                                                    # a gesture of the right hand alone
            goal = np.zeros(25)
            goal[:15] = 0.2
            return Told(goal, k, *self._last.get(n, (None, (0.0, 0.0, 0.0))))    # it goes into the wall where it stood
        goal, rel, at = s
        self._last[n] = rel, at
        breath = math.sin(self.t * 1.25)                                  # alive, and never enough to open a touch: the whole gesture rises and sinks, no finger moves by itself
        return Told(goal, k, rel, (at[0] + 0.004 * math.sin(self.t * 0.41), at[1] + 0.007 * breath, at[2] + 0.012 * math.sin(self.t * 0.83)))
