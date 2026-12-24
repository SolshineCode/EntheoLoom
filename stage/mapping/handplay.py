"""The drawn hands play with the real room: they turn to a real thing, touch it, and the light on it answers. The thing cannot move; its light can seem to.

    Acts       what a hand can do, each a function of the seconds since its first contact: `ACTS[name](s, beat, target) -> Reach`. `act(name, u, target)` is the same for progress 0..1.
    Player     who does what, where and when: contacts fall on the beat, the hands take turns, phrases end in rests. It chooses targets from stage.mapping.things by itself, or
               takes what a person or an agent asks for (`ask`). It moves the hands by Hands.play (stage.mapping.hands) and tells stage.mapping.touches what was touched.
    placed()   lays the hand down so that the drawn fingertip is at the target exactly, seen from the viewer's place, however the fingers are bent just then.
    _feel()    a person's own hands (Hands.live) touch things too: a fingertip that comes onto a thing, or taps the wall.

Everything here runs on the render thread but for `placed`, which only reads `shots`."""
import math
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np

from .facing import cross, pixels
from .hands import LONG, _back, _KB, _KP, _KR, _TB, _TP, _posed, _soft, bones
from .touches import Touch

ACTIONS = ("knock", "stroke", "drum", "press", "pinch", "draw", "hold", "throw")
WHEN = ("now", "beat", "bar", "phrase")
CONTROLS = (
    ("room_play",        0.0, 1.0, 0.0, "Hands play with the room", "1 the hands (Neon or Blocks) turn to the real things, touch them on the beat, and the light there answers; it brings a pair of hands along"),
    ("room_play_life",   0.0, 1.0, 0.5, "How lively", "0 now and then with long rests, 1 often"),
    ("room_play_knock",  0.0, 1.0, 1.0, "Knock", "how often they knock or tap: rings run through the lines, blocks sink in and spring back"),
    ("room_play_stroke", 0.0, 1.0, 1.0, "Stroke leaves", "how often a finger strokes a leaf and lets it tremble"),
    ("room_play_drum",   0.0, 1.0, 0.7, "Drum", "how often the fingers drum on the table or another upper edge"),
    ("room_play_press",  0.0, 1.0, 0.6, "Press the palm", "how often a palm is pressed into the wall and leaves its shape"),
    ("room_play_pinch",  0.0, 1.0, 0.6, "Pluck lines", "how often a line is pinched, pulled out and let go"),
    ("room_play_draw",   0.0, 1.0, 0.5, "Draw", "how often a fingertip draws a line of light along the wall"),
    ("room_play_hold",   0.0, 1.0, 0.5, "Hold", "how often they hold a pot or another small thing, which fills with light"),
    ("room_play_throw",  0.0, 1.0, 0.4, "Throw", "how often they throw a ball of light to each other, by way of a real thing"),
)
COME, GO = 1.45, 1.55          # seconds a hand takes to a thing, and back
QUICK = 0.20                   # seconds: contacts of one finger are never closer
PALM = np.array([-0.2, 6.0, -1.5, 1.0])
PITCH = 0.62                   # radians: how steeply the forearm comes out of the wall, before the wrist bends the hand back to it


class Target(NamedTuple):
    thing: object              # things.Thing, or None
    x: float                   # px of the output, y down
    y: float
    path: tuple = ()           # for stroke and draw: places the finger goes through; for pinch: where the line is pulled to
    beats: tuple = (0.0,)      # for knock: when, in beats


class Reach(NamedTuple):
    goal: np.ndarray           # 25 numbers, as Hands.live gives them
    tip: int                   # what is laid on the place: 0 thumb .. 4 little finger, 5 the palm, 6 the middle of the four fingertips
    x: float                   # where, px
    y: float
    out: float                 # how far before it, in hand lengths


# ------------------------------------------------------------------ the acts

def _pose(thumb, index, middle, ring, little, spread=0.3, lift=-0.80, lean=0.0, opp=0.2):
    g = np.zeros(25)
    for i, c in enumerate((thumb, index, middle, ring, little)):
        g[3 * i:3 * i + 3] = c if isinstance(c, tuple) else (0.7 * c, c, 0.9 * c)
    g[15:19], g[24] = (spread, lift, lean, 1.0), opp
    return g


POINT = _pose(0.45, (0.10, 0.14, 0.12), 0.72, 0.85, 0.85, 0.1, -0.78, 0.0, 0.5)
SOFT = _pose(0.25, (0.08, 0.16, 0.14), 0.36, 0.46, 0.50, 0.45, -0.62)
FLAT = _pose(0.0, 0.0, 0.0, 0.0, 0.0, 0.85, -0.62, 0.0, 0.0)
FOUR = _pose(0.35, (0.34, 0.34, 0.22), (0.36, 0.44, 0.30), (0.34, 0.36, 0.24), (0.30, 0.10, 0.06), 0.30, -0.50)
READY = _pose((0.10, 0.10, 0.1), (0.25, 0.20, 0.15), 0.40, 0.50, 0.55, 0.4, -0.70, 0.0, 0.5)
PINCHED = _pose((0.1744, 0.2841, 0.0127), (0.5578, 0.5284, 0.5012), 0.30, 0.38, 0.42, 0.22, -0.55, 0.0, 0.5549)
ROUND = _pose(0.20, (0.22, 0.30, 0.2), (0.24, 0.32, 0.2), (0.24, 0.32, 0.2), (0.22, 0.30, 0.2), 0.55, -0.45, 0.0, 0.7)
RESTING = _pose(0.30, 0.34, 0.42, 0.48, 0.52, 0.30, -0.50, 0.0, 0.1)
OPENED = _pose(0.0, 0.0, 0.02, 0.02, 0.04, 0.9, -0.1)


def _strike(s, hits, high=0.30, low=0.17):
    """How far the finger is from the thing: it hovers, winds up, falls onto each contact, and swings out after the last."""
    if s <= hits[0]:
        d = hits[0] - s
        return high * (1 + 0.75 * _soft((0.75 - d) / 0.48)) if d > 0.24 else 1.75 * high * (d / 0.24) ** 1.6
    if s >= hits[-1]:
        u = s - hits[-1] - 0.06
        return high * (_soft(u / 0.34) + 0.55 * _soft(u / 0.30) * (1 - _soft((u - 0.30) / 0.55)))
    k = next(i for i in range(1, len(hits)) if s < hits[i])
    a, b = hits[k - 1] + 0.05, hits[k]
    return 0.0 if s < a else min(low, 0.65 * (b - a)) * math.sin(math.pi * (s - a) / (b - a)) ** 0.8


def _along(path, u):
    if len(path) < 2:
        return path[0]
    p = np.asarray(path, float)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    at = min(max(u, 0.0), 1.0) * s[-1]
    return float(np.interp(at, s, p[:, 0])), float(np.interp(at, s, p[:, 1]))


def beats_of(name, beat, target):
    """(seconds of the contacts, seconds the last one lasts)."""
    if name == "knock":
        hits = [0.0]
        for b in target.beats[1:]:
            if b * beat - hits[-1] >= QUICK:
                hits.append(b * beat)
        return hits, 0.0
    if name == "throw":                                                # each time the ball leaves this hand or comes to it
        return [b * beat for b in target.beats], 0.3
    if name == "drum":
        step = 0.5 * beat if 0.5 * beat >= 0.17 else beat
        return [k * step for k in range(9)], 0.0
    n, least, most = dict(stroke=(2, 1.0, 1.9), press=(4, 1.4, 2.6), pinch=(2, 0.8, 1.5), draw=(4, 1.6, 3.2), hold=(6, 2.0, 4.0))[name]
    while n > 1 and n * beat > most:                                   # it ends on a beat too
        n -= 1
    return [0.0], max(n * beat, least)


def knock(s, beat, t):
    hits, _ = beats_of("knock", beat, t)
    out = _strike(s, hits)
    g = POINT.copy()
    g[16] += 1.1 * min(out, 0.5) - 0.10                                # the wrist does it: back before the stroke, down with it, and back again
    return Reach(g, 1, t.x, t.y, out)


def stroke(s, beat, t):
    _, long_ = beats_of("stroke", beat, t)
    u = min(max(s / long_, 0.0), 1.0)
    path = t.path or ((t.x, t.y),)
    x, y = _along(path, _soft(u))
    if s > long_ and len(path) > 1:                                    # it leaves the leaf the way it went, in a bow
        dx, dy = path[-1][0] - path[-2][0], path[-1][1] - path[-2][1]
        far = 0.45 * math.dist(path[0], path[-1]) * _soft((s - long_) / 0.8) / max(math.hypot(dx, dy), 1e-6)
        x, y = x + dx * far, y + dy * far
    g = SOFT.copy()
    g[16] += 0.35 * _soft((s - long_) / 0.35)
    g[3:6] += 0.16 * math.sin(math.pi * u)                             # the finger bends as it goes along
    g[17] = 0.16 * (u - 0.5)
    return Reach(g, 1, x, y, _strike(s, [0.0], 0.24) if s < 0 else 0.42 * _soft((s - long_) / 0.5))


def drum(s, beat, t):
    hits, _ = beats_of("drum", beat, t)
    g = FOUR.copy()
    for f in range(1, 5):
        d = min((max(h - s - 0.05, 0.0) if s < h else 0.7 * (s - h) for k, h in enumerate(hits) if finger_of("drum", k) == f), default=9.0)
        up = _soft(d / 0.16)
        g[3 * f] -= 0.22 * up
        g[3 * f + 1] -= 0.10 * up
    return Reach(g, 6, t.x, t.y, 0.24 * _soft((-s - 0.05) / 0.6) if s < 0 else 0.24 * _soft((s - hits[-1] - 0.1) / 0.5))


def press(s, beat, t):
    _, long_ = beats_of("press", beat, t)
    return Reach(FLAT.copy(), 5, t.x, t.y, 0.34 * _soft(-s / 0.55) if s < 0 else 0.30 * _soft((s - long_) / 0.6))


def pinch(s, beat, t):
    _, long_ = beats_of("pinch", beat, t)
    shut = _soft((s + 0.22) / 0.20) * (1 - _soft((s - long_) / 0.09))
    u = _soft(s / (0.8 * long_))
    x, y = _along(((t.x, t.y), *(t.path or ((t.x, t.y),))), u)
    return Reach(READY + (PINCHED - READY) * shut, 1, x, y, 0.22 * _soft(-(s + 0.05) / 0.5) if s < 0 else 0.10 * u + 0.2 * _soft((s - long_ - 0.15) / 0.5))


def draw(s, beat, t):
    _, long_ = beats_of("draw", beat, t)
    x, y = _along(t.path or ((t.x, t.y),), _soft(s / long_))
    return Reach(POINT.copy(), 1, x, y, _strike(s, [0.0]) if s < 0 else 0.3 * _soft((s - long_) / 0.5))


def hold(s, beat, t):
    _, long_ = beats_of("hold", beat, t)
    g = ROUND.copy()
    g[3:15] += 0.05 * math.sin(2 * math.pi * min(max(s, 0.0), long_) / max(2 * beat, 0.8))      # it breathes
    return Reach(g, 6, t.x, t.y, 0.3 * _soft(-s / 0.7) if s < 0 else 0.3 * _soft((s - long_) / 0.7))


def throw(s, beat, t):
    """One side of it: the hand opens for what comes, gives way with it, and swings it out again."""
    hits, _ = beats_of("throw", beat, t)
    s -= min(hits, key=lambda h: abs(s - h))
    open_ = _soft((s + 0.30) / 0.18) * (1 - _soft((s - 0.30) / 0.4))
    g = ROUND + (OPENED - ROUND) * open_
    g[16] += 0.35 * math.exp(-((s - 0.10) / 0.14) ** 2) - 0.25 * math.exp(-((s + 0.22) / 0.16) ** 2)
    give = math.exp(-((s + 0.14) / 0.15) ** 2)
    return Reach(g, 5, t.x, t.y, 0.36 - 0.16 * give + 0.16 * math.exp(-((s - 0.08) / 0.15) ** 2))


ACTS = dict(knock=knock, stroke=stroke, drum=drum, press=press, pinch=pinch, draw=draw, hold=hold, throw=throw)
HOW = dict(knock="knock", stroke="pluck", drum="drum", press="press", pinch="pinch", draw="draw", hold="hold")


def finger_of(name, k):
    """Which finger makes contact number k: a drum roll goes from the little finger to the index."""
    return (4 - k % 4 if k < 8 else 1) if name == "drum" else 5 if name == "press" else 1


def act(name, u, target, beat=0.5):
    """(Reach, how surely 0..1) for progress u 0..1 of a whole act, coming and going included; its first contact is at progress `contact(...)`."""
    hits, more = beats_of(name, beat, target)
    end = hits[-1] + more + GO
    s = -COME + min(max(u, 0.0), 1.0) * (end + COME)
    return ACTS[name](s, beat, target), _sure(s, end)


def contact(name, target, beat=0.5):
    hits, more = beats_of(name, beat, target)
    return COME / (COME + hits[-1] + more + GO)


def _sure(s, end):
    return _soft((s + COME) / (0.70 * COME)) * _soft((end - s) / (0.68 * GO))


# ------------------------------------------------------------------ laying the hand down

def spot(space, x, y, wall=None):
    """(place in the room, wall) of an output pixel, by the projector's own ray."""
    dx, dy, best, who = (x - space.g.centre[0]) / space.g.focal, (y - space.g.centre[1]) / space.g.focal, math.inf, wall
    for i, ((a, b, c), off) in enumerate(zip(space.normals.tolist(), space.off.tolist())):      # plain numbers: this runs in every frame
        down = a * dx + b * dy + c
        if down < -1e-6 and wall in (None, i) and 0 < off / down < best:
            best, who = off / down, i
    return (np.array([dx * best, dy * best, best]), who) if best < math.inf else (np.asarray(space.g.middle, float), who or 0)


def _unit(v):
    return v / max(math.sqrt(float(v @ v)), 1e-12)


class Shot(NamedTuple):
    """How a hand shall lie now. Never changed once made: the helper's thread reads it."""
    sure: float
    at: np.ndarray             # where the tip belongs, in the room
    ahead: np.ndarray          # the way of the fingers along the wall, and out of it
    front: np.ndarray
    tip: int
    size: float


def _axes(ahead, front, hand):
    """Columns x, y, z of a hand whose forearm rises out of the wall at PITCH; its back is towards the viewer. Hand 1 is the mirror image."""
    y, z = math.cos(PITCH) * ahead + math.sin(PITCH) * front, math.cos(PITCH) * front - math.sin(PITCH) * ahead
    return np.stack([cross(y, z) * (1.0 if hand == 0 else -1.0), y, z], 1)


_b = bones(_posed(FOUR))[0]
_MID = np.linalg.inv(_b[0]) @ (_b[_TB[1:5]] @ _TP[1:5, :, None])[:, :, 0].mean(0)


def _all_axes(ahead, front, hand):
    """`_axes` for many directions at once: (n, 3, 3)."""
    ahead = ahead / np.linalg.norm(ahead, axis=1, keepdims=True)
    y, z = math.cos(PITCH) * ahead + math.sin(PITCH) * front, math.cos(PITCH) * front - math.sin(PITCH) * ahead
    return np.stack([np.cross(y, z) * (1.0 if hand == 0 else -1.0), y, z], 2)


def _tip_of(b, tip):
    """A place on the hand, in its own cm."""
    if tip == 5:
        return (b[0] @ PALM)[:3]
    if tip == 6:                                                       # where the middle of the tips is when all are down: the hand rests while they move
        return (b[0] @ _MID)[:3]
    t = (b[_TB[:5]] @ _TP[:5, :, None])[:, :3, 0]
    return t[tip]


def laid(b, k, shot, hand, eye):
    """4 x 4: the hand with bones b, k room lengths to a cm, so that its tip is at shot.at."""
    m = np.eye(4)
    m[:3, :3] = _axes(shot.ahead, shot.front, hand) * k
    skin = 0.0 if shot.tip == 5 else 0.45 * k                          # the bone ends inside the finger
    m[:3, 3] = shot.at + _unit(eye - shot.at) * skin - m[:3, :3] @ _tip_of(b, shot.tip)
    return m


class Plan:
    def __init__(self, name, hand, target, hit, beat, ahead, size):
        self.name, self.hand, self.target, self.hit, self.ahead, self.size = name, hand, target, hit, ahead, size
        self.beat = beat                                               # seconds; an act keeps the tempo it began with
        self.hits, self.more = beats_of(name, beat, target)
        self.end = self.hits[-1] + self.more + GO
        self.plane = None                                              # the wall there: out of it, and the hand's way along it
        self.done, self.key = 0, None                                  # contacts that happened; the answer that still lasts


KNOCKS = ((0.0,), (0.0, 1.0), (0.0, 0.5, 1.0), (0.0, 1.0, 2.0), (0.0, 1.0, 1.5, 2.0))
JOKE = (0.0, 1.0, 1.5, 2.0, 3.0)                                       # and the other hand answers with the last two knocks that everybody waits for


class Player:
    def __init__(self, room=None, seed=5):
        self.room, self.rng = room, np.random.default_rng(seed)
        self.plans, self.shots, self.goals = {}, [None, None], [None, None]
        self.idle, self.call, self._pair = [0.0, 0.0], None, True      # seconds without an act; the hands that are wanted now, None: somebody else decides
        self.threaded = True                                           # False: it is waited for (tests, films made faster or slower than time)
        self._draft, self._thinker = None, None                        # the next act, thought out in a thread
        self.rest = [0.0, 0.0]                                         # 0..1: how far a hand rests because the other one plays
        self._spin = [None, None]                                      # belongs to `placed`
        self._after, self._idle, self._dt, self._calm, self._told = 0.0, 0.0, 0.0, False, None
        self.only = ()                                                 # surface ids; none: it chooses by itself
        self.asked, self.error = [], ""
        self.much, self.beat, self.spb, self.turn = 0.0, None, 0.5, 1
        self.next, self.left, self._last = None, 3, None
        self._felt, self._ball, self.log = {}, None, ()                # log: the newest contacts, (beat, action, surface id, x px, y px)
        self._bar, self._phrase = 4, 16

    # ---- what the rest of Stage asks

    @property
    def on(self):
        v = self.room.values
        return v["room_play"] > 0.5 and int(round(v["room_kind"])) in (2, 6) and v["room_on"] > 0.002 and not self.room.lean

    def values(self, v):
        """The controls for the hands: play brings a pair along."""
        return dict(v, room_hands=2.0) if self.on else v

    def veils(self, many):
        """For each drawn hand: how far real things stand before it. A hand at the wall reaches behind the plant; one that touches the plant, and one that only gestures, is in front."""
        out = []
        for n in (0, 1)[-many:] if many else ():
            p, shot = self.plans.get(n), self.shots[n]
            out.append(0.07 * shot.sure if p is not None and shot is not None and p.name != "throw" and p.target.thing is not None and not p.target.thing.hides else 0.0)
        return tuple(out)

    def bright(self, many):
        """How bright each drawn hand is: one looks at the one that plays."""
        return tuple(1.0 + 0.55 * (self.shots[n].sure if self.shots[n] is not None else 0.0) - 0.70 * self.rest[n] for n in (0, 1)[-many:]) if many else ()

    def dress(self, s):
        """What a frame's numbers (neon.settings) need so that one can read what the hands do: their outline and a colour of their own, as in a held gesture; and an arm that lies flat on the wall
        has no longer a sleeve than one that comes straight out."""
        k, n = self.much, len(s["bodies"])
        small = 1 - 0.48 * k                                           # these arms lie low: under a full sleeve one would not see the hand
        holes = [(c, u * small * (1 - k + k * min(1.0, 1.15 * math.sqrt(float(v @ v) / max(float(u @ u), 1e-12)))), v * small, w) for c, u, v, w in s["holes"]]
        roots, hands = [], self.room.sweeps.hands
        for _, m in s["bodies"]:                                       # how far down its arm (cm) each one meets the wall: there it is dark, and what lies behind that is not drawn
            size = float(np.linalg.norm(m[:3, 1]))
            far, wall, _ = _back(s["space"], m[:3, 3], m[:3, 1] / size)
            roots.append(-far / size if wall >= 0 and k > 0.5 else -1e6)
        if n == 2 and len(s["palms"]) == 4:                             # a hand that is inside the wall has no light in its palm
            inside = [o.x[18] < 0.5 for o in hands.each]
            if inside[0] != inside[1]:
                p = s["palms"][2:] if inside[0] else s["palms"][:2]
                s["palms"] = (*p, *p)
        busy = max((shot.sure for shot in self.shots if shot is not None), default=0.0)
        if s["touches"]:
            s["touches"]["duck"] = max(s["touches"]["duck"], busy)
        s.update(roots=tuple(roots), lying=k, held=max(s["held"], k), holes=holes, veils=self.veils(n), bright=self.bright(n))

    def words(self):
        """One line for whoever steers the show."""
        if not self.on:
            return ""
        t = self.room.things.now
        now = ", ".join(f"{p.name} on {p.target.thing.name or p.target.thing.kind}" if p.target.thing is not None else p.name for p in self.plans.values())
        return "hands play with the room" + (f": {now}" if now else "") + (f"; things: {self._names(t)}" if t is not None else "")

    @staticmethod
    def _names(t):
        return ", ".join(dict.fromkeys(x.name or x.kind for x in t.all))[:240]

    @staticmethod
    def _one(x, t, surfaces):
        """The surface id that somebody means, or None. surfaces: the mapping's, for when the things are not worked out yet."""
        if isinstance(x, bool) or not isinstance(x, (int, str)):
            return None
        if isinstance(x, int) or t is None:
            return next((s["id"] for s in surfaces if s["id"] == x or isinstance(x, str) and (s.get("name") or "").strip().lower() == x.strip().lower()), None)
        got = t.named(x)
        return got.id if got is not None else None

    def _known(self, t, surfaces):
        return self._names(t) if t is not None else ", ".join(dict.fromkeys(s.get("name") or f"surface {s['id']}" for s in surfaces))[:240] or "nothing yet"

    def meant(self, things, surfaces=()):
        """Surface ids of things given by id or in words. ValueError for one that is not there."""
        if not isinstance(things, (list, tuple)) or len(things) > 64:
            raise ValueError("things is a list of names or ids; an empty one means all")
        t, out = self.room.things.now, []
        for x in things:
            got = self._one(x, t, surfaces)
            if got is None:
                raise ValueError(f"no such thing: {str(x)[:40]!r}; there is {self._known(t, surfaces)}")
            out.append(got)
        return out

    def ask(self, do, at=None, when="bar", hand=None, early=False, surfaces=()):
        """One act, soon. at: a thing by id, name or words; None: it chooses. early: it is only just being switched on. ValueError says what is wrong."""
        if do not in ACTIONS:
            raise ValueError("an action is one of " + ", ".join(ACTIONS))
        if when not in WHEN:
            raise ValueError("when is one of " + ", ".join(WHEN))
        if hand not in (None, "left", "right"):
            raise ValueError("hand is left or right")
        if not self.on and not early:
            raise ValueError("the hands do not play: switch on comp/room_play (with room_on 1 and room_kind 6 neon or 2 blocks)")
        t, thing = self.room.things.now, None
        if at not in (None, ""):
            thing = self._one(at, t, surfaces or [dict(id=x.id) for x in (t.all if t is not None else ())])
            if thing is None:
                raise ValueError(f"no such thing: {str(at)[:40]!r}; there is {self._known(t, surfaces)}")
        if len(self.asked) >= 4:
            raise ValueError("four actions wait already")
        self.asked.append((do, thing, when, dict(left=0, right=1).get(hand)))

    def pick(self, ids):
        """Only these things (surface ids); empty: all."""
        self.only = tuple(dict.fromkeys(int(i) for i in ids))[:64]

    # ---- once a frame

    def frame(self, dt, sig=None, calm=False):
        room, sig, self._dt, self._calm = self.room, sig or {}, dt, calm
        hands, on = room.sweeps.hands, self.on
        self.much += ((1.0 if on else 0.0) - self.much) * (1 - math.exp(-dt / 0.35))
        if not on and self.much < 0.02:
            if self.plans or hands.play is self:
                self._stop()
            self.much, hands.play, self._idle = 0.0, None, self._idle + dt
            if self._idle > 2.0:
                self.asked = []                                        # it was never switched on
            return
        self._idle = 0.0
        self.much = 1.0 if self.much > 0.995 else self.much
        hands.play = self
        self._clock(dt, sig)
        t = room.things.now
        if t is None:                                                  # not known yet, or no longer: nothing may stay as it was
            if self.plans or self._ball or self._felt:
                self._stop()
            return
        space = room.space(tuple(t.output))
        if on:
            self._schedule(t, space, hands)
        for p in list(self.plans.values()):
            self._go(p, space, hands, t)
        for n in (0, 1):
            self.idle[n] = 0.0 if n in self.plans else self.idle[n] + dt
            goal = 1.0 if n not in self.plans and 1 - n in self.plans else 0.0
            self.rest[n] += (goal - self.rest[n]) * (1 - math.exp(-dt / 0.55))
        self._throwing(t)
        self._feel(dt, hands, t)

    def off(self):
        """The room look is off: nothing is held, nothing goes on where it was."""
        if self.much > 0 or self.plans or self.room.sweeps.hands.play is self:
            self._stop()
            self.much, self.rest, self.room.sweeps.hands.play = 0.0, [0.0, 0.0], None

    def _stop(self):
        for p in self.plans.values():
            self.room.touches.release(p.key)
        for f in self._felt.values():
            self.room.touches.release(f["key"])
        self.plans, self.shots, self.goals, self.next, self._felt = {}, [None, None], [None, None], None, {}
        self.asked = []
        self._ball = self.room.touches.ball = None

    def _clock(self, dt, sig):
        b, bpm, was = sig.get("beat"), sig.get("bpm"), self.beat
        ok = all(isinstance(q, (int, float)) and math.isfinite(q) for q in (b, bpm)) and 20 < bpm < 400
        step = 1
        self.spb = 60.0 / bpm if ok else 1.0
        while self.spb < 0.33:                                         # very fast music: every other beat
            self.spb, step = 2 * self.spb, 2 * step
        self.beat = float(b) / step if ok else (was or 0.0) + dt
        self._bar = max(int(sig.get("beats_per_bar") or 4) // step, 1)
        self._phrase = max(int(sig.get("phrase_beats") or 16) // step, 1)
        if was is not None and not -0.01 <= self.beat - was <= 1.5 + 4 * dt / self.spb:      # a jump: what is under way goes on from here
            for p in self.plans.values():
                p.hit += self.beat - was
            if self.next is not None:
                self.next += self.beat - was
            self._after += self.beat - was
            if self._ball:
                self._ball["flights"] = [(b + self.beat - was, *x) for b, *x in self._ball["flights"]]

    # ---- who does what next

    def _schedule(self, t, space, hands):
        if self._mudra(hands):                                         # they hold a gesture, or shall
            self.next, self.call = None, {0, 1}
            return
        out = [o.x[18] >= 0.93 for o in hands.each]                      # one that is still inside is called first, and is waited for
        life = self.room.values["room_play_life"]
        soon = self.beat + COME / self.spb
        if self.next is None:
            self.next = math.ceil(soon + 0.5)
        if self.asked and self.asked[0][1] is not None and all(x.id != self.asked[0][1] for x in t.all):
            self.asked.pop(0)                                          # that thing is gone meanwhile
        if self.asked:
            do, sid, when, hand = self.asked[0]
            grid = dict(now=0.5, beat=1, bar=self._bar, phrase=self._phrase)[when]
            hit = math.ceil(max(soon, self._after if self._after < self.beat + 4 * self._phrase else 0.0) / grid - 1e-6) * grid      # one after the other
            it = next((x for x in t.all if x.id == sid), None)
            near = self.turn if it is None or not it.hides else int(it.centre[0] > 0.5 * t.output[0])      # the hand that is on that side
            free = [h for h in ((hand,) if hand is not None else (near, 1 - near)) if h not in self.plans]
            if self._draft is not None:                                # what was thought of for this moment is dropped, once its thread is done with it
                if not self._draft[1].done():
                    return
                self._draft = None
            self.call = {0, 1} if do == "throw" else set(free[:1])
            if not all(out[h] for h in self.call):
                return
            if when != "now" and hit - soon > 0.6 / self.spb or not free or do == "throw" and self.plans:
                return                                                 # its time comes later; nothing else is begun before it
            self.asked.pop(0)
            thing = next((x for x in t.all if x.id == sid), None)
            self.error = "" if self._begin(do, thing, hit, free[0], t, space, hands) else f"{do}: no place for it" + (f" on {thing.name or thing.kind}" if thing is not None else "")
            self.next, self._after = max(self.next, hit + 4), hit + 1
            return
        if self.next < soon - 0.02:                                    # too late for it (a hitch, a jump): the next good moment
            self.next = math.ceil(soon / 2) * 2
        ahead = (self.next - soon) * self.spb                            # seconds until its reach begins
        if life <= 0.001 or ahead > 4.2:
            self.call = set()
            return
        if self._draft is None:                                        # what comes next is thought out beside the show: it takes some milliseconds
            if self._thinker is None:
                self._thinker = ThreadPoolExecutor(1, thread_name_prefix="handplay")
            self._draft = t, self._thinker.submit(self._think, self.turn, self._pair, dict(self.room.values), self._last, t, space, hands)
        if not self._draft[1].done() and self.threaded:
            return
        wrong = self._draft[1].exception()
        if wrong is not None:
            self.error = f"{type(wrong).__name__}: {wrong}"[:200]
        got = self._draft[1].result() if wrong is None and self._draft[0] is t else None
        if got is None:
            self._draft, self.next = None, self.next + self._bar
            return
        do, hand, target, laid_ = got
        self.call = {0, 1} if do == "throw" or target.beats == JOKE else {hand}
        if not all(out[h] for h in self.call) or ahead > 0.15 or len(self.plans) > 1 or hand in self.plans or do == "throw" and self.plans:
            return
        self._draft = None
        done = self._begin(do, None, self.next, hand, t, space, hands, (target, laid_))
        p = self.plans.get(hand) if done else None
        long_ = max((q.hit - self.next + (q.hits[-1] + q.more) / self.spb for q in self.plans.values()), default=0.0) if p is not None else 0.0
        self._pair = self.rng.random() < 0.35                          # for some acts both come
        self.left -= 1
        gap = 1.0 + 7.0 * (1 - life) ** 1.4
        if self.left <= 0:                                             # the phrase is over: a rest
            self.left = int(self.rng.integers(3, 6))
            gap += 4.0 + 8.0 * (1 - life)
        grid = 2 if life > 0.6 else self._bar
        self.next = math.ceil((self.next + long_ + gap) / grid - 1e-6) * grid

    def _think(self, hand, pair, values, last, t, space, hands):
        """(act, hand, target, how the hand lies) for the next moment, or None. Runs beside the show: it changes nothing but the random numbers, which nobody else uses meanwhile."""
        names = [a for a in ACTIONS if values["room_play_" + a] > 0.01 and (pair or a != "throw")]
        while names:
            weight = np.array([values["room_play_" + a] * (0.25 if last and last[0] == a else 1.0) * (1.6 if a in ("knock", "stroke") else 1.0) for a in names])
            do = names[int(self.rng.choice(len(names), p=weight / weight.sum()))]
            got = self._choose(do, None, t, hand, space, hands)
            if got is not None:
                target, laid_ = got
                side = target.thing.centre[0] / t.output[0] - 0.5 if target.thing.hides else 0.0
                if do != "throw" and abs(side) > 0.12 and int(side > 0) != hand:      # the hand on that side, or the resting one would cover what is touched
                    hand = 1 - hand
                    laid_ = self._whole(do, target, self._from(do, target, hand, t), hand, space, hands, t)
                return do, hand, target, laid_
            names.remove(do)
        return None

    def _choose(self, do, thing, t, hand, space, hands):
        """(Target, (direction, size)) or None. At the wall: a place where one sees the whole hand, if there is one."""
        best = None
        for _ in range(6 if do in ("knock", "press", "pinch", "draw") else 1):
            target = self._target(do, thing, t, hand)
            if target is None:
                break
            laid_ = self._whole(do, target, self._from(do, target, hand, t), hand, space, hands, t)
            if best is None or laid_[2] < best[1][2] - 0.01:
                best = target, laid_
            if best[1][2] < 0.01:
                break
        return best

    def _begin(self, do, thing, hit, hand, t, space, hands, ready=None):
        """Begins an act now. ready: what `_choose` gave, when it is known already."""
        ready = ready or self._choose(do, thing, t, hand, space, hands)
        if ready is None:
            return False
        target, first = ready

        def begin(hand, target, hit):
            nonlocal first
            ahead, size, _ = first if first is not None and do != "throw" else self._whole(do, target, self._from(do, target, hand, t), hand, space, hands, t)
            first = None
            if do == "drum":
                target = self._over_edge(target, ahead, size, hand, t, space, hands)
            self.plans[hand] = Plan(do, hand, target, hit, self.spb, ahead, size)
        begin(hand, target, hit)
        other = 1 - hand
        if do == "throw":
            step = 1 if self.spb > 0.45 else 2                          # beats to the thing, and from there to the other hand
            back = 2 if thing is not None else int(self.rng.integers(0, 3)) * 2      # how often it goes to and fro afterwards: first by way of the thing, then from hand to hand
            places = (target[1:3], self._home(other, t))
            flights = [(hit, 0, *places[0]), (hit + step, -1, *target.path[0])] + [(hit + (2 + 2 * k) * step, 1 - k % 2, *places[1 - k % 2]) for k in range(back + 1)]
            self.plans.pop(hand)
            for side, (h, place) in enumerate(zip((hand, other), places)):
                mine = [b for b, who, *_ in flights if who == side]
                begin(h, target._replace(x=place[0], y=place[1], beats=tuple(float(b - mine[0]) for b in mine)), mine[0])
            self._ball = dict(hit=hit, flights=flights, thing=target.thing, told=False)
        elif target.beats == JOKE and other not in self.plans and hands.each[other].x[18] >= 0.93:
            begin(other, target._replace(beats=(0.0, 1.0)), hit + 5)
        self.turn, self._last = other, (do, target.thing.id if target.thing is not None else None)
        return True

    def _over_edge(self, target, ahead, size, hand, t, space, hands):
        """Fingers are not equally long: the hand goes so far that the shortest falls on the thing too, not before its edge."""
        b = bones(_posed(FOUR))[0]
        X, wall = spot(space, target.x, target.y)
        front, u, v = self._plane(space, X, wall, target.x, target.y)
        m = laid(b, self._scale(space, X, hands) * size, Shot(1.0, X, _unit(ahead[0] * u + ahead[1] * v), front, 6, size), hand, space.eye)
        p = pixels(space, ((b[_TB[1:5]] @ _TP[1:5, :, None])[:, :, 0] @ m.T)[:, :3]) * t.output
        top = np.array(target.thing.top)
        short = max(float((np.interp(p[:, 0], top[:, 0], top[:, 1]) - p[:, 1]).max()) + 0.008 * t.output[0], 0.0)
        return target._replace(y=min(target.y + short, float(target.thing.box[3])))

    def _home(self, hand, t):
        """Where a hand comes from, px: beside the middle."""
        v, (w, h) = self.room.values, t.output
        side = 1 if hand else -1
        return w * (0.5 + 0.5 * side * min(v["room_hand_apart"] + 0.05, 0.62)), min(max(h * 0.5 - 0.5 * w * v["room_hand_y"], 0.25 * h), 0.75 * h)

    def _from(self, name, target, hand, t):
        """Which way the fingers would best point, on the picture."""
        x, y = self._home(hand, t)
        d = np.array([target.x - x, target.y - y])
        if math.hypot(*d) < 0.07 * t.output[0]:
            d = np.array([1.0 if hand else -1.0, -0.4])
        d = d / math.hypot(*d)
        if name == "press":
            d = d * 0.35 + (0, -1.0)
        elif name == "throw":
            d = np.array([-0.3 if hand else 0.3, -1.0])
        elif name == "drum":                                           # from above
            d = d * 0.6 + (0, 0.8)
        elif name == "hold":                                           # from the side
            d = np.array([-1.0 if hand else 1.0, 0.25])
        return d / max(math.hypot(*d), 1e-6)

    def _whole(self, name, target, prefer, hand, space, hands, t):
        """(direction on the picture, size, how much of the hand things hide) so that the hand is whole in the picture while it touches."""
        reach = ACTS[name](0.0, self.spb, target)
        b = bones(_posed(reach.goal))[0]
        at = np.concatenate([(b[_KB] @ _KP[:, :, None])[:, :3, 0], [[0.0, -9.0, 0.0]]]) - _tip_of(b, reach.tip)
        thick = np.append(_KR, 2.5)
        turns = np.arange(16) * math.pi / 8 + math.atan2(prefer[1], prefer[0])
        places = [(target.x, target.y)] + ([_along(((target.x, target.y), *target.path), k) for k in (0.33, 0.66, 1.0)] if target.path and name in ("stroke", "draw", "pinch") else [])
        wall, best = target.thing is not None and not target.thing.hides, None      # at the wall it rather goes round the things than behind them
        for size in (1.0, 0.8, 0.64, 0.5, 0.4):
            cost, hidden = np.zeros(16), np.zeros(16)
            for x, y in places:
                X, at_ = spot(space, x, y)
                k = self._scale(space, X, hands) * size
                front, u, v = self._plane(space, X, at_, x, y)
                P = X + k * (at @ _all_axes(np.cos(turns)[:, None] * u + np.sin(turns)[:, None] * v, front, hand).transpose(0, 2, 1))
                p = pixels(space, P.reshape(-1, 3)).reshape(16, -1, 2)
                r = (thick * k * space.g.focal / np.maximum(P[..., 2], 0.05))[..., None] / np.array(space.g.size, float)
                if wall:
                    q = np.clip((p * t.output).astype(int), 0, np.array(t.output) - 1)
                    hidden = np.maximum(hidden, (t.dist[q[..., 1], q[..., 0]] < 0) @ np.append(np.full(len(at) - 1, 1.0 / (len(at) - 1)), 0.5))
                gone = np.maximum(0.012 - (p - r), 0) + np.maximum(p + r - 0.988, 0)
                cost = np.maximum(cost, gone[:, :-1].max(1).sum(1) + 0.3 * gone[:, -1].sum(1))      # the forearm may leave a little
            full = 8.0 * cost + 0.6 * hidden + 0.10 * (1 - np.cos(turns - turns[0])) + (cost >= 0.004)
            i = int(np.argmin(full))
            if best is None or cost[i] < best[2] - 0.004:
                best = ((math.cos(turns[i]), math.sin(turns[i])), size, float(cost[i]))
                dark = float(hidden[i])
            if best[2] < 0.004:
                break
        return best[0], best[1], dark

    @staticmethod
    def _plane(space, X, wall, x, y):
        """(out of the wall towards the viewer, the picture's right and down along the wall), unit length."""
        front = _unit(space.normals[wall] + _unit(space.eye - X))
        u, v = spot(space, x + 4, y, wall)[0] - X, spot(space, x, y + 4, wall)[0] - X
        return front, _unit(u - (u @ front) * front), _unit(v - (v @ front) * front)

    def _scale(self, space, X, hands):
        """Room lengths to a cm of the hand, there."""
        return self.room.values["room_hand_big"] * space.half(X) / LONG * (hands._fit[3] if hands._fit is not None else 1.0)

    # ---- where

    def _target(self, do, thing, t, hand):
        """A Target, or None when there is no place for it."""
        w, h = t.output
        pool = [thing] if thing is not None else [x for x in t.all if x.id in self.only] or list(t.all)
        fits = dict(knock=lambda x: dict(wall=1.0, pot=0.35, ledge=0.35, thing=0.35, cloth=0.4, ceiling=0.1).get(x.kind, 0.0),
                    stroke=lambda x: x.kind in ("leaf", "plant") or x.kind == "thing" and x.long > 2.2, drum=lambda x: bool(x.top) and x.top[-1][0] - x.top[0][0] > 0.18 * w,      # room for four fingers
                   
                    press=lambda x: x.kind in ("wall", "cloth"), pinch=lambda x: x.kind in ("wall", "cloth", "thing", "ledge"), draw=lambda x: x.kind in ("wall", "ceiling", "cloth"),
                    hold=lambda x: x.kind == "pot" or x.kind == "thing" and x.area < 0.06, throw=lambda x: x.hides or x.kind == "wall")[do]
        side, rows = self._home(hand, t)[0], []
        for x in pool:
            k = 1.0 if thing is not None else float(fits(x))
            if k > 0 and x.spots and (do != "drum" or x.top):
                rows.append((x, k * (1.0 / (1.0 + 2.5 * abs(x.centre[0] - side) / w) * (0.2 if self._last and self._last[1] == x.id else 1.0) if x.hides else 1.0)))
        if not rows:
            return None
        p = np.array([r[1] for r in rows])
        x = rows[int(self.rng.choice(len(rows), p=p / p.sum()))][0]
        spots = np.array(x.spots, float)
        good = np.exp(-np.abs(spots[:, 0] - side) / (0.30 * w)) * np.minimum(spots[:, 2], 0.12 * w)
        inner = (spots[:, 0] > 0.10 * w) & (spots[:, 0] < 0.90 * w) & (spots[:, 1] > 0.14 * h) & (spots[:, 1] < 0.86 * h)
        good = good * np.where(inner, 1.0, 0.02) + 1e-9
        ax, ay = map(float, spots[int(self.rng.choice(len(spots), p=good / good.sum())), :2])
        inside = lambda x, y: (float(np.clip(x, 0.05 * w, 0.95 * w)), float(np.clip(y, 0.06 * h, 0.94 * h)))
        if do == "knock":
            joke = x.kind == "wall" and thing is None and not self.plans and self.rng.random() < 0.12
            return Target(x, ax, ay, beats=JOKE if joke else KNOCKS[int(self.rng.integers(len(KNOCKS)))])
        if do == "stroke":
            foot, tip = x.foot, x.tip
            if x.leaves:
                foot, tip, _ = x.leaves[int(self.rng.integers(min(len(x.leaves), 8)))]
            path = self._path(t, x, foot, tip)
            return Target(x, *path[0], path=path)
        if do == "drum":
            top = np.array(x.top)
            i = int(np.argmin(np.abs(top[:, 0] - (0.6 * float(np.clip(side, top[0, 0], top[-1, 0])) + 0.4 * top[:, 0].mean())) + 3.0 * np.abs(top[:, 1] - np.median(top[:, 1]))))
            return Target(x, float(top[i, 0]), float(top[i, 1] + 0.004 * w))
        to = 1.0 if ax < w / 2 else -1.0
        if do == "pinch":
            e = t.edge(ax, ay, x.n) if self.rng.random() < 0.5 else None
            if e is not None and inside(e[0], e[1]) == (e[0], e[1]):   # an outline is a line to take
                ax, ay = e[0] - 2 * e[2], e[1] - 2 * e[3]
            turn = self.rng.uniform(-0.9, 0.9)
            return Target(x, ax, ay, path=(inside(ax + to * 0.085 * w * math.cos(turn), ay + 0.085 * w * math.sin(turn)),))
        if do == "draw":
            bow, long_ = self.rng.uniform(-0.1, 0.1) * w, self.rng.uniform(0.18, 0.30) * w
            path = tuple(inside(ax + to * long_ * u, ay + bow * math.sin(math.pi * u) + 0.02 * w * math.sin(6.3 * u)) for u in np.linspace(0, 1, 9))
            return Target(x, *path[0], path=path)
        if do == "hold":                                               # by the side that the hand comes from
            x0, y0, x1, y1 = x.box
            return Target(x, float(x1 - 0.12 * (x1 - x0) if hand else x0 + 0.12 * (x1 - x0)), 0.5 * float(y0 + y1))
        if do == "throw":
            return Target(x, *self._home(hand, t), path=((ax, ay),))
        return Target(x, ax, ay)

    @staticmethod
    def _path(t, x, foot, tip):
        """From the foot to the tip through the middle of a leaf, however it is bent."""
        foot, tip = np.array(foot), np.array(tip)
        d = tip - foot
        long_ = max(math.hypot(*d), 1.0)
        side, out = np.array([-d[1], d[0]]) / long_, []
        for u in np.linspace(0.18, 0.90, 7):
            c = foot + d * u
            on = [k for k in np.linspace(-0.35, 0.35, 29) * long_ if t.at(*(c + side * k)) == x.n]
            if on:                                                     # the stretch nearest to the straight way, not another leaf beside it
                near = min(on, key=abs)
                run = [near]
                for way in (1, -1):
                    k = near
                    while any(abs(q - k - way * 0.025 * long_) < 1e-6 * long_ for q in on) and abs(k - near) < 0.2 * long_:
                        k += way * 0.025 * long_
                        run.append(k)
                out.append(tuple(float(q) for q in c + side * 0.5 * (min(run) + max(run))))
        return tuple(out) if len(out) > 1 else (tuple(map(float, foot + 0.3 * d)), tuple(map(float, foot + 0.85 * d)))

    # ---- one act, now

    def _go(self, p, space, hands, t):
        calm = self._calm
        s, touches = (self.beat - p.hit) * p.beat, self.room.touches
        w, h = t.output
        if s >= p.end or not hands.on and s > 0:
            touches.release(p.key)
            del self.plans[p.hand]
            self.shots[p.hand] = self.goals[p.hand] = None
            return
        now = r = ACTS[p.name](s, p.beat, p.target)
        if hands._helper:                                  # in the show a helper lays the hands: what it makes now is seen a frame or two later
            r = ACTS[p.name](s + 1.5 * self._dt, p.beat, p.target)
        sure = _sure(s, p.end) * self.much
        X, wall = spot(space, r.x, r.y)
        if p.plane is None or p.plane[0] != (space.number, wall):
            front, u, v = self._plane(space, X, wall, r.x, r.y)
            p.plane = (space.number, wall), front, _unit(p.ahead[0] * u + p.ahead[1] * v)
        _, front, ahead = p.plane
        k = self._scale(space, X, hands) * p.size
        at = X + (_unit(space.eye - X) - (0.0 if p.name == "throw" else 0.22) * ahead) * r.out * k * LONG      # it comes from a little behind, not straight down
        shot = self.shots[p.hand] = Shot(sure, at, ahead, front, r.tip, p.size)
        self.goals[p.hand] = (r.goal, min(sure * 1.4, 1.0), (0.0,) * 4)
        own = not hands.each[p.hand].played                            # a person moves this hand: hand play leaves it alone
        while p.done < len(p.hits) and s >= p.hits[p.done]:
            soon = calm and self._told is not None and 0 <= (self.beat - self._told) * self.spb < 0.5      # the flash limiter: fingers may drum, the light answers twice a second
            if not soon and s - p.hits[p.done] < 0.25 and p.name != "throw" and not own and self.much > 0.5:
                self._contact(p, now, shot, k, p.done, space, hands, w, h)
            p.done += 1
        if p.key is not None:
            if s < p.more and not own:
                touches.move(p.key, now.x / w, now.y / h)
            else:
                touches.release(p.key)
                p.key = None

    def _contact(self, p, r, shot, k, i, space, hands, w, h):
        self._told = self.beat
        x, y, finger, marks = r.x, r.y, finger_of(p.name, i), ()
        if p.name in ("drum", "press"):                                # where that fingertip truly is; the palm's whole shape
            b = bones(_posed(hands.each[p.hand].x))[0]
            m = laid(b, k, shot, p.hand, space.eye)
            if p.name == "press":
                marks = self._print(b, m, space, w)
            else:
                q = pixels(space, (m @ (b[_TB[finger]] @ _TP[finger]))[None, :3])[0]
                x, y = float(q[0] * w), float(q[1] * h)
        much = (0.7 + 0.3 * self.room.values["room_play_life"]) * (0.8 if p.name == "drum" and i else 1.0)
        sid = p.target.thing.id if p.target.thing is not None else None
        key = self.room.touches.touched(Touch(sid, x / w, y / h, HOW[p.name], much, f"hand {p.hand}", 0.0, finger, marks), held=p.more > 0)
        p.key = key if p.more > 0 else None
        self.log = (*self.log, (p.hit + p.hits[i] / p.beat, p.name, sid, x, y))[-16:]

    @staticmethod
    def _print(b, m, space, w):
        """The palm and the five fingers as six thick lines, 0..1 of the picture."""
        ends = [b[0] @ np.array([-0.3, 3.0, -1.0, 1.0]), b[0] @ np.array([0.2, 6.2, -1.0, 1.0])]
        for f in range(5):                                             # _KP: the thumb's knuckle is its third place; of the other digits every fourth is the root
            ends += [b[2] @ _KP[2] if f == 0 else b[0] @ _KP[4 + 4 * f], b[_TB[f]] @ _TP[f]]
        P = np.array(ends) @ m.T
        px = pixels(space, P[:, :3])
        cm = float(np.linalg.norm(m[:3, 1])) * space.g.focal / max(float(P[0, 2]), 0.05) / w
        return tuple((tuple(map(float, px[2 * i])), tuple(map(float, px[2 * i + 1])), (3.0 if i == 0 else 0.85) * cm) for i in range(6))

    # ---- a ball of light

    def _throwing(self, t):
        b, touches = self._ball, self.room.touches
        touches.ball = None
        if b is None:
            return
        f, now = b["flights"], self.beat
        if (now - f[-1][0]) * self.spb > 1.0 or not self.plans:
            self._ball = None
            return
        w, h = t.output
        level, (_, _, x, y) = 1.0, f[0]
        if now < f[0][0]:
            level = _soft(((now - f[0][0]) * self.spb + 0.9) / 0.7)
        elif now >= f[-1][0]:
            level, (_, _, x, y) = 1 - _soft((now - f[-1][0]) * self.spb / 0.8), f[-1]
        else:
            k = next(i for i in range(1, len(f)) if now < f[i][0])
            (b0, _, x0, y0), (b1, _, x1, y1) = f[k - 1], f[k]
            u = (now - b0) / (b1 - b0)
            x, y = x0 + (x1 - x0) * u, y0 + (y1 - y0) * u - min(0.40, 0.55 * (b1 - b0) * self.spb) * h * u * (1 - u) * (1.0 if k < 3 else 1.6)
        if now >= f[1][0] and not b["told"]:
            b["told"] = True
            if (now - f[1][0]) * self.spb < 0.25:
                touches.touched(Touch(b["thing"].id, f[1][2] / w, f[1][3] / h, "land", 1.0, "ball"))
                self.log = (*self.log, (f[1][0], "throw", b["thing"].id, f[1][2], f[1][3]))[-16:]
        touches.ball = (x / w, y / h, 0.015 + 0.005 * level, level * self.much)

    # ---- a person's own hands

    def _feel(self, dt, hands, t):
        """Fingertips of hands that somebody else moves: they touch what they come onto, and a quick tap towards the wall counts as a knock."""
        rows, space = hands.tips() if hands.live is not None else ([], None)
        seen, touches = set(), self.room.touches
        w, h = t.output
        for n, at, p, _, closed in rows:
            if hands.each[n].played or hands.each[n].hold < 0.3:
                continue
            for f in (1, 2):
                x, y = float(p[f, 0] * w), float(p[f, 1] * h)
                if closed[f] > 0.6 or not (0 <= x < w and 0 <= y < h):
                    continue
                seen.add((n, f))
                thing, off = t.at(x, y), float((space.normals @ at[f] - space.off).min())
                a = self._felt.get((n, f))
                if a is None:                                          # it was there already: nothing is touched
                    self._felt[n, f] = dict(thing=thing, off=off, x=x, y=y, fast=0.0, key=None, since=0.0)
                    continue
                a["since"] += dt
                move = math.hypot(x - a["x"], y - a["y"]) / w / max(dt, 1e-3)
                fall = (a["off"] - off) / max(self._scale(space, at[f], hands) * LONG, 1e-6) / max(dt, 1e-3)
                if thing != a["thing"] and a["since"] > 0.10:
                    touches.release(a["key"])
                    a.update(thing=thing, key=None, since=0.0)
                    if thing:
                        what = t.all[thing - 1]
                        a["key"] = touches.touched(Touch(what.id, x / w, y / h, "pluck" if what.kind in ("leaf", "plant") else "brush", min(0.45 + 1.2 * move, 1.0), f"own hand {n}", 0.0, f), held=True)
                elif a["key"] is not None:
                    touches.move(a["key"], x / w, y / h)
                if f == 1 and a["fast"] > 1.6 and fall < 0.3 * a["fast"] and a["since"] > 0.25:
                    a["since"], a["fast"] = 0.0, 0.0
                    what = t.top(x, y)
                    touches.touched(Touch(what.id if what is not None else None, x / w, y / h, "knock", 1.0, f"own hand {n}", 0.0, f))
                a["fast"] = max(fall, a["fast"] * math.exp(-dt / 0.06))
                a.update(x=x, y=y, off=off)
        for k in [k for k in self._felt if k not in seen]:
            touches.release(self._felt.pop(k)["key"])

    # ---- what Hands asks

    def there(self, n):
        """1, or 0 for a hand that has had nothing to do for more than a bar: it goes back into the wall until it is called."""
        return 1.0 if self.call is None or n in self.plans or n in self.call or self.idle[n] < self._bar * self.spb + 0.5 else 0.0

    @staticmethod
    def _mudra(hands):
        return hands.show is not None and (hands.show(0) is not None or hands.show(1) is not None)

    def said(self, n):
        """What a hand does: its act; while the other one plays, a quiet pose lower down."""
        act, q = self.goals[n], 0.7 * self.rest[n] * self.much
        if q < 0.004 or act is None and self._mudra(self.room.sweeps.hands):
            return act
        goal, w = (act[0], act[1]) if act is not None else (RESTING, 0.0)
        hold = w + (1 - w) * q
        return (goal * w + RESTING * (1 - w) * q) / hold, hold, (-0.10 * q / hold, 0.0, 0.0, -0.26 * q / hold)

    def placed(self, n, b, m, space):
        shot = self.shots[n]
        if shot is None or shot.sure <= 0.0:
            self._spin[n] = None
            return m, 0.0
        k, w = math.sqrt(float(m[:3, 1] @ m[:3, 1])), shot.sure
        size = self._scale(space, shot.at, self.room.sweeps.hands) * shot.size      # the hand keeps its size on the picture wherever it goes
        to = laid(b, size, shot, n, space.eye)
        a = m[:3, :3] / k
        q = _quaternion(to[:3, :3] / size @ a.T)
        if self._spin[n] is not None and q @ self._spin[n] < 0:         # the turn goes on the way round it began, or the hand would flip
            q = -q
        self._spin[n] = q
        if w >= 0.999:
            return to, 1.0
        out = np.eye(4)
        out[:3, :3] = _turned(q, w) @ a * (k + (size - k) * w)
        out[:3, 3] = m[:3, 3] * (1 - w) + to[:3, 3] * w
        return out, w


def _quaternion(r):
    """(w, x, y, z) of a rotation."""
    (a, b, c), (d, e, f), (g, h, i) = r.tolist()
    four = (1 + a + e + i, 1 + a - e - i, 1 - a + e - i, 1 - a - e + i)
    k = four.index(max(four))                                          # the largest part first: exact for every turn
    q = np.array(((four[0], h - f, c - g, d - b), (h - f, four[1], b + d, c + g), (c - g, b + d, four[2], f + h), (d - b, c + g, f + h, four[3]))[k]) / (2 * math.sqrt(four[k]))
    return q if q[0] >= 0 else -q


def _turned(q, share):
    """3 x 3: that share of the turn."""
    s = math.sqrt(float(q[1:] @ q[1:]))
    if s < 1e-9:
        return np.eye(3)
    x, y, z = q[1:] / s
    a = 2 * math.atan2(s, float(q[0])) * share
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K
