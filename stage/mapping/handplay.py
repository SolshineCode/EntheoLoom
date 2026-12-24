"""The drawn hands play with the real room: they turn to a real thing, touch it, and the light on it answers. The thing cannot move; its light can seem to.

    Acts       what a hand can do, each a function of the seconds since its first contact: `ACTS[name](s, beat, target) -> Reach`. `act(name, u, target)` is the same for progress 0..1.
    Player     who does what, where and when: contacts fall on the beat, the hands take turns, phrases end in rests. It chooses targets from stage.mapping.things by itself, or
               takes what a person or an agent asks for (`ask`). It moves the hands by Hands.play (stage.mapping.hands) and tells stage.mapping.touches what was touched.
    body()     where the hand is: an arm that comes out of the wall at one place, reaches the target with its fingertip in one curve, and goes back in (stage.mapping.arm).
               Every act is tried out before it begins (`_rehearsed`): what no person could do, what leaves the picture or hides behind a thing, is not played. The touch gives way, never the arm.
    _feel()    a person's own hands (Hands.live) touch things too: a fingertip that comes onto a thing, or taps the wall.

Everything here runs on the render thread but for `body`, which only reads `shots`, and the thinking of what comes next."""
import math
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np

from .facing import pixels
from . import arm as A
from .hands import DIGITS, LONG, _KB, _KP, _KR, _TB, _TP, _posed, _soft, bones, unhooked
from .touches import Touch
from . import stories as _stories

ACTIONS = ("knock", "stroke", "drum", "press", "pinch", "draw", "hold", "throw")
WHEN = ("now", "beat", "bar", "phrase")
CONTROLS = (
    ("room_play",        0.0, 1.0, 0.0, "Hands play with the room", "1 the hands (Neon or Blocks) turn to the real things, touch them on the beat, and the light there answers; it brings a pair of hands along"),
    ("room_play_life",   0.0, 1.0, 0.5, "How lively", "0 now and then with long rests, 1 often"),
    ("room_play_dark",   0.0, 1.0, 0.5, "Hand in the dark", "how much light the hands have of their own while they touch: 0 hardly any, for a black room; more where some light is in the room"),
    ("room_play_knock",  0.0, 1.0, 1.0, "Knock", "how often they knock or tap: rings run through the lines, blocks sink in and spring back"),
    ("room_play_stroke", 0.0, 1.0, 1.0, "Stroke leaves", "how often a finger strokes a leaf and lets it tremble"),
    ("room_play_drum",   0.0, 1.0, 0.7, "Drum", "how often the fingers drum on the table or another upper edge"),
    ("room_play_press",  0.0, 1.0, 0.6, "Press the palm", "how often a palm is pressed into the wall and leaves its shape"),
    ("room_play_pinch",  0.0, 1.0, 0.6, "Pluck lines", "how often a line is pinched, pulled out and let go"),
    ("room_play_draw",   0.0, 1.0, 0.5, "Draw", "how often a fingertip draws a line of light along the wall"),
    ("room_play_hold",   0.0, 1.0, 0.5, "Hold", "how often they hold a pot or another small thing, which fills with light"),
    ("room_play_throw",  0.0, 1.0, 0.4, "Throw", "how often they throw a ball of light to each other, by way of a real thing"),
)
COME, GO = 2.7, 2.6           # seconds from the wall to a thing, and back
LINGER = 0.35                  # seconds a finger stays after its touch
QUICK = 0.20                   # seconds: contacts of one finger are never closer
PALM = np.array([-0.2, 6.0, -1.5, 1.0])
SLACK = 1.4                    # cm a fingertip that is not looked at may sink into the wall


class Target(NamedTuple):
    thing: object              # things.Thing, or None
    x: float                   # px of the output, y down
    y: float
    path: tuple = ()           # for stroke and draw: places the finger goes through; for pinch: where the line is pulled to
    beats: tuple = (0.0,)      # for knock: when, in beats
    long: float = 0.0          # seconds the touch lasts, 0: as long as this act does by itself
    clear: tuple = ()          # places (px) the hand should rather not hide
    pace: float = 1.0          # how many times slower than usual the hand comes and leaves
    answer: str = "own"        # what the light does there, one of touches.ANSWERS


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


# Soft hands: most of a finger's bend is at the knuckle, less at the middle joint, least at the end; from finger to finger it changes a little. What touches lies lowest.
POINT = _pose((0.10, 0.18, 0.12), (0.52, 0.12, 0.08), (0.30, 0.30, 0.20), (0.24, 0.38, 0.25), (0.18, 0.46, 0.30), 0.12, -0.34, 0.0, 0.10)
SOFT = _pose((0.06, 0.14, 0.09), (0.42, 0.14, 0.09), (0.20, 0.40, 0.26), (0.15, 0.52, 0.34), (0.10, 0.62, 0.41), 0.16, -0.36, 0.0, 0.14)      # the index lies on it with its pad; from finger to finger they curl a little more
FLAT = _pose(0.0, 0.0, 0.0, 0.0, 0.0, 0.26, -0.30, 0.0, 0.0)
FOUR = _pose((0.02, 0.10, 0.10), (0.38, 0.26, 0.17), (0.36, 0.33, 0.22), (0.35, 0.32, 0.21), (0.36, 0.20, 0.13), 0.15, -0.28, 0.0, 0.0)
READY = _pose((0.05, 0.10, 0.10), (0.42, 0.22, 0.14), (0.26, 0.28, 0.18), (0.20, 0.36, 0.24), (0.15, 0.44, 0.29), 0.20, -0.35, 0.0, 0.2)
PINCHED = _pose((0.1744, 0.2841, 0.0127), (0.5578, 0.5284, 0.5012), (0.30, 0.30, 0.20), (0.26, 0.38, 0.25), (0.22, 0.46, 0.30), 0.15, -0.35, 0.0, 0.5549)
ROUND = _pose((0.05, 0.10, 0.10), (0.34, 0.30, 0.20), (0.34, 0.34, 0.22), (0.33, 0.36, 0.24), (0.32, 0.34, 0.22), 0.25, -0.30, 0.0, 0.2)
OPENED = _pose(0.02, (0.06, 0.05, 0.03), (0.08, 0.07, 0.04), (0.10, 0.10, 0.06), (0.12, 0.13, 0.08), 0.45, -0.1)
SLIM = _pose((0.45, 0.45, 0.30), 0.12, 0.10, 0.12, 0.16, 0.0, 0.0, 0.0, 0.45)      # on its way through the wall: in line with the arm


def _smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)                    # neither its speed nor its change of speed jumps


def _strike(s, hits, high=0.24, low=0.22):
    """How far the finger is from the thing: it sinks to it, lands softly, comes a little off between two touches, lingers after the last, and rises."""
    if s <= hits[0]:
        return high * _smooth((hits[0] - s) / 0.85)
    if s >= hits[-1]:
        return _lifted(s - hits[-1], high)
    k = next(i for i in range(1, len(hits)) if s < hits[i])
    a, b = hits[k - 1] + 0.05, hits[k]
    return 0.0 if s < a else min(low, 0.60 * (b - a)) * math.sin(math.pi * (s - a) / (b - a)) ** 2


def _lifted(u, high=0.24):
    """How far it has come off, u seconds after the last touch ended."""
    return high * _smooth((u - LINGER) / 1.1)


def _offered(g, s, last):
    """A touch is offered, not poked: the hand comes with its wrist hanging loose and its fingers gathered, the finger stretches last; and it leaves wrist first, tips last. At the touch itself: g."""
    g = g.copy()
    before, u = _smooth((-s - 0.05) / 1.1), s - last
    g[16] -= 0.20 * before + 0.24 * _soft(u / 0.6) * (1.0 - _soft((u - 0.9) / 1.0))
    for f in range(1, 5):
        late = 0.05 * (4 - f)                                         # from the little finger to the index
        for j, (much, wait) in enumerate(((0.05, 0.35), (0.14, 0.55), (0.10, 0.75))):
            g[3 * f + j] += much * (_smooth((-s - 0.05 + late) / (0.7 + 0.2 * j)) + 0.8 * _soft((u - LINGER * 0.5 - wait * 0.6 - late) / 0.8))
    return g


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
    if target.long > 0:
        return [0.0], target.long
    n, least, most = dict(stroke=(2, 1.0, 1.9), press=(4, 1.4, 2.6), pinch=(2, 0.8, 1.5), draw=(4, 1.6, 3.2), hold=(6, 2.0, 4.0))[name]
    while n > 1 and n * beat > most:                                   # it ends on a beat too
        n -= 1
    return [0.0], max(n * beat, least)


def knock(s, beat, t):
    hits, _ = beats_of("knock", beat, t)
    out = _strike(s, hits)
    g = POINT.copy()
    g[16] += 0.5 * min(out, 0.12) * (0.0 < s < hits[-1])                # between two touches the wrist does it
    return Reach(_offered(g, s, hits[-1]), 1, t.x, t.y, out)


def stroke(s, beat, t):
    _, long_ = beats_of("stroke", beat, t)
    u = min(max(s / long_, 0.0), 1.0)
    path = t.path or ((t.x, t.y),)
    x, y = _along(path, _soft(u))
    if s > long_ and len(path) > 1:                                    # it leaves the leaf the way it went, in a bow
        dx, dy = path[-1][0] - path[-2][0], path[-1][1] - path[-2][1]
        far = 0.35 * math.dist(path[0], path[-1]) * _smooth((s - long_) / 1.6) / max(math.hypot(dx, dy), 1e-6)
        x, y = x + dx * far, y + dy * far
    g = SOFT.copy()
    g[3:6] += np.array([0.05, 0.10, 0.06]) * math.sin(math.pi * u)       # the finger bends as it goes along
    g[17] = 0.16 * (u - 0.5)
    return Reach(_offered(g, s, long_), 1, x, y, _strike(s, [0.0]) if s < 0 else _lifted(s - long_, 0.30))


def drum(s, beat, t):
    hits, _ = beats_of("drum", beat, t)
    g = FOUR.copy()
    for f in range(1, 5):
        d = min((max(h - s - 0.05, 0.0) if s < h else 0.7 * (s - h) for k, h in enumerate(hits) if finger_of("drum", k) == f), default=9.0)
        up = _soft(d / 0.16)
        g[3 * f] -= 0.22 * up
        g[3 * f + 1] -= 0.10 * up
    return Reach(g, 6, t.x, t.y, 0.22 * _smooth((-s - 0.05) / 0.85) if s < 0 else _lifted(s - hits[-1], 0.22))


def press(s, beat, t):
    _, long_ = beats_of("press", beat, t)
    return Reach(_offered(FLAT, s, long_), 5, t.x, t.y, 0.07 + (0.28 * _smooth(-s / 1.0) if s < 0 else _lifted(s - long_, 0.26)))


def pinch(s, beat, t):
    _, long_ = beats_of("pinch", beat, t)
    shut = _soft((s + 0.42) / 0.40) * (1 - _soft((s - long_) / 0.38))      # the line snaps back, the hand only lets go
    u = _soft(s / (0.8 * long_))
    x, y = _along(((t.x, t.y), *(t.path or ((t.x, t.y),))), u)
    return Reach(READY + (PINCHED - READY) * shut, 1, x, y, 0.20 * _smooth(-(s + 0.05) / 0.85) if s < 0 else 0.10 * u + _lifted(s - long_, 0.18))


def draw(s, beat, t):
    _, long_ = beats_of("draw", beat, t)
    x, y = _along(t.path or ((t.x, t.y),), _soft(s / long_))
    return Reach(_offered(POINT, s, long_), 1, x, y, _strike(s, [0.0]) if s < 0 else _lifted(s - long_))


def hold(s, beat, t):
    _, long_ = beats_of("hold", beat, t)
    g = ROUND.copy()
    g[3:15] += np.tile([0.05, 0.05, 0.03], 4) * math.sin(2 * math.pi * min(max(s, 0.0), long_) / max(2 * beat, 0.8))      # it breathes
    return Reach(_offered(g, s, long_), 6, t.x, t.y, 0.26 * _smooth(-s / 1.0) if s < 0 else _lifted(s - long_, 0.26))


def throw(s, beat, t):
    """One side of it: the hand opens for what comes, gives way with it, and swings it out again."""
    hits, _ = beats_of("throw", beat, t)
    s -= min(hits, key=lambda h: abs(s - h))
    open_ = _soft((s + 0.42) / 0.36) * (1 - _soft((s - 0.35) / 0.6))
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
    return ACTS[name](s, beat, target), min(_ways(s, hits[-1] + more))


def contact(name, target, beat=0.5):
    hits, more = beats_of(name, beat, target)
    return COME / (COME + hits[-1] + more + GO)


def _ways(s, last):
    """(how far the arm has swung from the way out of the wall to what it does, how far it has come out), 0..1 each, s seconds from the first contact. last: when its last contact ends."""
    u, v = (s + COME) / (COME - 0.60), (s - last - LINGER - 0.25) / (GO - LINGER - 0.25)
    return _smooth((u - 0.25) / 0.75) * (1.0 - _smooth(1.15 * v)), _smooth(u) * (1.0 - _smooth(v))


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
    """How a hand shall be now. Never changed once made: the helper's thread reads it."""
    root: object               # arm.Root
    at: np.ndarray             # where the tip belongs, in the room
    tip: int
    turn: float                # as `_ways` gives them
    slide: float


def _tip_of(b, tip):
    """A place on the hand, in its own cm."""
    if tip == 5:
        return (b[0] @ PALM)[:3]
    if tip == 6:                                                       # where the middle of the tips is when all are down: the hand rests while they move
        return (b[0] @ _MID)[:3]
    return (b[_TB[tip]] @ _TP[tip])[:3]


_b = bones(_posed(FOUR))[0]
_MID = np.linalg.inv(_b[0]) @ (_b[_TB[1:5]] @ _TP[1:5, :, None])[:, :, 0].mean(0)


def stand(shot, b):
    """The arm.State of a hand with bones b. The arm's own limits hold whatever is asked: what lies beyond them is not reached."""
    s = A.solve(shot.root, _tip_of(b, shot.tip), shot.at)
    if s is None:
        return None
    s = A.State(s.az, min(max(s.el, A.RISE[0]), A.RISE[1]), min(max(s.out, A.OUT[0]), A.OUT[1]))
    return A.mix(A.home(s), s, shot.turn, shot.slide)


def _keys_at(b, m):
    return ((b[_KB] @ _KP[:, :, None])[:, :, 0] @ m.T)[:, :3]


class Plan:
    def __init__(self, name, hand, target, hit, beat, root):
        self.name, self.hand, self.target, self.hit, self.root = name, hand, target, hit, root
        self.come, self.go = COME * target.pace, GO * target.pace
        self.beat = beat                                               # seconds; an act keeps the tempo it began with
        self.hits, self.more = beats_of(name, beat, target)
        self.last = self.hits[-1] + self.more
        self.quit = None                                               # it was broken off then: the hand goes back from where it is
        self.done, self.key = 0, None                                  # contacts that happened; the answer that still lasts

    @property
    def end(self):
        return min(self.last, self.quit if self.quit is not None else 1e9) + self.go

    def at(self, s, space):
        """(goal, Shot) at s seconds from the first contact."""
        pace, real = self.target.pace, s
        s = s / pace if s < 0 else s if s < self.last else self.last + (s - self.last) / pace      # before the touch and after it time goes slower for it; at both ends it lies still
        r = ACTS[self.name](s, self.beat, self.target)
        turn, slide = _ways(s, self.last)
        if self.quit is not None and self.quit < self.last:
            a, b = _ways(s, 1e9)                                        # what it was about to do ebbs away: no stop, no jerk
            v = (real - self.quit) / (self.go - 0.1)
            turn, slide = a * (1.0 - _smooth(1.15 * v)), b * (1.0 - _smooth(v))
        X, _ = spot(space, r.x, r.y, self.root.wall)
        skin = 0.0 if r.tip == 5 else 0.45                             # the bone ends inside the finger
        g = SLIM + (r.goal - SLIM) * turn
        g[:15] = unhooked(g[:15], max(_smooth((-s - 0.05) / 0.7), _smooth((s - self.last - LINGER) / 0.7)))      # no finger is hooked on the way; at the touch itself the pose is the act's own
        g[16], g[17] = min(max(g[16], -0.98 * A.BEND), 0.98 * A.BEND), min(max(g[17], -0.95 * A.SIDE), 0.95 * A.SIDE)
        return g, Shot(self.root, X + self.root.n * ((r.out * LONG + skin) * self.root.k), r.tip, turn, slide)


KNOCKS = ((0.0,), (0.0, 1.0), (0.0, 0.5, 1.0), (0.0, 1.0, 2.0), (0.0, 1.0, 1.5, 2.0))
JOKE = (0.0, 1.0, 1.5, 2.0, 3.0, 5.0, 6.0)                              # with the last two knocks that everybody waits for


class Player:
    def __init__(self, room=None, seed=5):
        self.room, self.rng = room, np.random.default_rng(seed)
        self.plans, self.shots, self.goals = {}, [None, None], [None, None]
        self._hue = None                                               # of the hands while they play
        self._things = None                                            # as last known
        self._pair = True
        self.own = False                                               # it decides itself what comes next: then the hands do nothing else between the acts
        self.threaded = True                                           # False: it is waited for (tests, films made faster or slower than time)
        self._draft, self._thinker = None, None                        # the next act, thought out in a thread
        self.clear = set()                                             # hands that shall go into the wall now, for an act that waits
        self._after, self._idle, self._dt, self._calm, self._told = 0.0, 0.0, 0.0, False, None
        self.only = ()                                                 # surface ids; none: it chooses by itself
        self.asked, self.error = [], ""
        self.much, self.beat, self.spb, self.turn = 0.0, None, 0.5, 1
        self.next, self.left, self._last = None, 3, None
        self._felt, self._ball, self.log = {}, None, ()                # log: the newest contacts, (beat, action, surface id, x px, y px)
        self._bar, self._phrase = 4, 16
        self.size = 1.0                                                # of the hands, while a story looks for its arm
        self.story = None                                              # stage.mapping.stories.Story while one is told

    # ---- what the rest of Stage asks

    @property
    def on(self):
        v = self.room.values
        return v["room_play"] > 0.5 and int(round(v["room_kind"])) in (2, 6) and v["room_on"] > 0.002 and not self.room.lean

    def values(self, v):
        """The controls for the hands: play brings a pair along."""
        return dict(v, room_hands=2.0) if self.on else v

    @property
    def out(self):
        """A hand is out of the wall, or on its way."""
        return any(shot is not None for shot in self.shots)

    def busy(self):
        """0..1: how much one shall look at the hand that plays."""
        return max((shot.slide for shot in self.shots if shot is not None), default=0.0)

    def dress(self, s):
        """What a frame's numbers (neon.settings) need so that one can read what the hands do: a colour of their own, dark within and lit at their rims, and the wall steps back behind them."""
        k, n, busy = self.much, len(s["bodies"]), self.busy()
        if s["touches"]:
            s["touches"]["duck"] = max(s["touches"]["duck"], busy)
        fade, roots = [], []                                                      # it lights up while its fingers come through the wall: loose fingertips are no hand yet
        for i, (_, m) in zip((0, 1)[-n:] if n else (), s["bodies"]):
            shot = self.shots[i]
            out = float((m[:3, 3] - shot.root.at) @ m[:3, 1]) / shot.root.k ** 2 if shot is not None else 0.0      # cm of the forearm
            fade.append(_soft((out + LONG - 5.0) / 8.0))
            roots.append(min(-out, -2.0) if shot is not None else -1e6)      # the arm begins in the dark where it leaves the wall; what lies behind that is not drawn
        s.update(self._warmth(s["bodies"], n))
        s.update(self._lamp(s["bodies"], n, s.get("space")))
        s.update(own_light=1.0 + self.room.values.get("room_play_dark", 0.5), kin=self._kin(s), roots=tuple(roots) or None, bare=k, cast=(0.0, 0.0), palms=(-1e5,) * 4,      # no light leaves the palm by itself: it would look like a touch before the touch
                 bright=tuple((1.0 + 0.55 * (self.shots[i].turn if self.shots[i] is not None else 0.0)) * f for i, f in zip((0, 1)[-n:], fade)) if n else ())

    def _warmth(self, bodies, n):
        """The finger that strokes or holds grows warm from its tip back to its second joint, while it touches and a little longer."""
        for i, (b, m) in zip((0, 1)[-n:] if n else (), bodies):
            p = self.plans.get(i)
            if p is None or p.name not in ("stroke", "draw", "hold") or self.shots[i] is None or p.quit is not None:
                continue
            u = (self.beat - p.hit) * p.beat
            much = _smooth((u + 0.05) / 0.7) * (1.0 - _smooth((u - p.last) / 1.6))
            if much > 0.002:
                tip, joint = (m @ (b[_TB[1]] @ _TP[1]))[:3], (m @ (b[_KB[7]] @ _KP[7]))[:3]
                return dict(warm_a=(*map(float, tip), much), warm_b=(*map(float, joint), 0.75 * float(np.linalg.norm(m[:3, 1]))))
        return dict(warm_a=(0.0,) * 4, warm_b=(0.0, 0.0, 0.0, 1.0))

    def _lamp(self, bodies, n, space):
        """What was touched shines on the hand, and before that a small light runs from the wrist to the fingertip: the hand gives, and the thing takes."""
        out = dict(glow_a=(0.0,) * 4, glow_b=(0.0, 0.0, 0.0, 1.0), gift_a=(0.0,) * 4, gift_b=(0.0,) * 4, gift_c=(0.0,) * 4)
        if space is None:
            return out
        for i, (b, m) in zip((0, 1)[-n:] if n else (), bodies):
            p = self.plans.get(i)
            if p is None or p.name not in ("stroke", "hold") or self.shots[i] is None or p.quit is not None:
                continue
            cm, u = float(np.linalg.norm(m[:3, 1])), (self.beat - p.hit) * p.beat
            told = self.story.lamp() if self.story is not None else None
            if told is None:                                           # without a story: the place that is touched
                now = ACTS[p.name](min(max(u, 0.0), p.last), p.beat, p.target)
                told = (now.x, now.y), (now.x, now.y), _smooth((u + 0.02) / 0.8) * (1.0 - _smooth((u - p.last) / 1.4))
            ends = [spot(space, *q, p.root.wall)[0] + p.root.n * 0.9 * cm for q in told[:2]]
            gift = _smooth((u + 1.7) / 0.5) * (1.0 - _smooth(u / 0.5))
            place = lambda k, q: tuple(map(float, (m @ (b[k] @ np.append(q, 1.0)))[:3]))
            finger = DIGITS[0]
            tip, knuckle, wrist = (m @ (b[_TB[1]] @ _TP[1]))[:3], place(0, finger["root"]), place(0, (-0.6, 0.0, 0.8))
            whole = 19.0 * (1.0 - _smooth((u + 1.55) / 1.6))            # it arrives with the touch
            out.update(glow_a=(*map(float, ends[0]), told[2]), glow_b=(*map(float, ends[1]), cm), gift_a=(*map(float, tip), gift), gift_b=(*knuckle, whole), gift_c=(*wrist, 0.0))
        return out

    def _kin(self, s):
        """The hue of the hands while they play: beside the wall's own, and it follows only slowly when that one changes."""
        base, wide = s["tone"][0], s["tone"][1]
        step = s["steps"] + sum(f > 0.2 for f in s["fronts"])            # a colour still on its way over the picture counts as soon as it has passed the middle
        x, y = ((step % 4096) * 0.1031) % 1.0, (3.0 * 0.1031) % 1.0      # the same number the shader draws for the wall's colour
        d = x * (y + 33.33) + y * (x + 33.33) + x * (x + 33.33)
        x, y, z = x + d, y + d, x + d
        goal = (base + wide * (((x + y) * z) % 1.0) + 0.07) % 1.0
        if self._hue is None:
            self._hue = goal
        self._hue = (self._hue + (math.remainder(goal - self._hue, 1.0)) * (1.0 - math.exp(-self._dt / 1.5))) % 1.0
        return self._hue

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
        if isinstance(do, str) and do.startswith("story "):
            return self.tell(do[6:], at, when, early, surfaces)
        if do not in ACTIONS:
            raise ValueError("an action is one of " + ", ".join((*ACTIONS, *("story " + s for s in _stories.STORIES))))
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

    def tell(self, name, at=None, when="bar", early=False, surfaces=()):
        """Begins a story (stage.mapping.stories). at: its plant or its pot, by id, name or words; None: it finds them. ValueError says what is wrong."""
        if when not in WHEN:
            raise ValueError("when is one of " + ", ".join(WHEN))
        if name not in _stories.STORIES:
            raise ValueError("a story is one of " + ", ".join(_stories.STORIES))
        if not self.on and not early:
            raise ValueError("the hands do not play: switch on comp/room_play (with room_on 1 and room_kind 6 neon)")
        t = self.room.things.now
        if t is None:
            raise ValueError("the room is not known yet: once more in a moment")
        if self.story is not None and self.story.start is not None:
            raise ValueError("a story is being told already")
        thing = None
        if at not in (None, ""):
            thing = self._one(at, t, surfaces or [dict(id=x.id) for x in t.all])
            if thing is None:
                raise ValueError(f"no such thing: {str(at)[:40]!r}; there is {self._known(t, surfaces)}")
        story = _stories.Story(name, self, t, thing)
        self.asked, self.story = [("stroke" if name == "leaf" else "hold", story, when, None)], story

    def pick(self, ids):
        """Only these things (surface ids); empty: all."""
        self.only = tuple(dict.fromkeys(int(i) for i in ids))[:64]

    # ---- once a frame

    def frame(self, dt, sig=None, calm=False):
        room, sig, self._dt, self._calm = self.room, sig or {}, dt, calm
        hands, on = room.sweeps.hands, self.on
        self.much += ((1.0 if on else 0.0) - self.much) * (1 - math.exp(-dt / 0.35))
        if not on:
            for p in self.plans.values():
                self._break_off(p)
        if not on and self.much < 0.02 and not self.plans:
            if hands.play is self:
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
        if t is None:                                                  # not known yet, or no longer: a hand that is out goes back
            if self._things is None:
                return
            for p in self.plans.values():
                self._break_off(p)
            on, t = False, self._things
        self._things = t
        space = room.space(tuple(t.output))
        room.touches.lens = (float(space.g.focal), *map(float, space.g.centre))
        if on:
            self._schedule(t, space, hands)
        for p in list(self.plans.values()):
            self._go(p, space, hands, t)
        if self.story is not None:
            room.touches.story = self.story.frame(dt, t)
            if self.story.done:
                self.story = room.touches.story = None
        self._throwing(t)
        self._feel(dt, hands, t)

    def off(self):
        """The room look is off: nothing is held, nothing goes on where it was."""
        if self.much > 0 or self.plans or self.room.sweeps.hands.play is self:
            self._stop()
            self.much, self.room.sweeps.hands.play = 0.0, None

    def _stop(self):
        for p in self.plans.values():
            self.room.touches.release(p.key)
        for f in self._felt.values():
            self.room.touches.release(f["key"])
        self.plans, self.shots, self.goals, self.next, self._felt = {}, [None, None], [None, None], None, {}
        self.asked, self.clear, self.own = [], set(), False
        self.story = self.room.touches.story = None
        self._ball = self.room.touches.ball = None

    def _break_off(self, p):
        """It goes back into the wall now, calmly, from where it is."""
        s = (self.beat - p.hit) * p.beat
        if p.quit is None and s < p.last:
            p.quit = max(s, 0.60 - p.come) if self.shots[p.hand] is not None else -99.0      # (it had not begun)
            self.room.touches.release(p.key)
            p.key, self._ball = None, None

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
        self.own = True
        if self._mudra(hands):                                         # they hold a gesture, or shall
            self.next = None
            return
        inside = all(o.x[18] < 0.03 for o in hands.each)                  # hands that moved freely go into the wall first
        life = self.room.values["room_play_life"]
        soon = self.beat + (COME * _stories.PACE + _stories.HUSH if self.asked and isinstance(self.asked[0][1], _stories.Story) else COME) / self.spb      # (a story waits until the room is dark)
        if self.next is None:
            self.next = math.ceil(soon + 0.5)
        told = bool(self.asked) and isinstance(self.asked[0][1], _stories.Story)
        if self.asked and not told and self.asked[0][1] is not None and all(x.id != self.asked[0][1] for x in t.all):
            self.asked.pop(0)                                          # that thing is gone meanwhile
        if self.asked:
            do, sid, when, hand = self.asked[0]
            if self._draft is None or self._draft[3] is not self.asked[0]:      # what was thought of for this moment is dropped, once its thread is done with it
                if self._draft is not None and not self._draft[2].done():
                    return
                thing = next((x for x in t.all if x.id == sid), None)
                near = self.turn if thing is None or not thing.hides else int(thing.centre[0] > 0.5 * t.output[0])      # the hand that is on that side
                self._draft = t, space, self._think_of(sid.think, t, space, hands) if told else self._think_of(self._first_of, do, thing, t, (near, 1 - near) if hand is None else (hand,), space, hands), self.asked[0]
            if not self._draft[2].done() and self.threaded:
                return
            grid = dict(now=0.5, beat=1, bar=self._bar, phrase=self._phrase)[when]
            hit = math.ceil(soon / grid - 1e-6) * grid
            if self._draft[2].exception() is None and self._draft[2].result() is None:
                thing = next((x for x in t.all if x.id == sid), None)
                self.error = f"{do}: no arm could do that" + (f" on {thing.name or thing.kind}" if thing is not None else "")
                self._draft = None
                self.asked.pop(0)
                return
            if self.plans or not inside or when != "now" and hit - soon > 0.6 / self.spb:
                return                                                 # its time comes later; nothing else is begun before it
            got, fresh = self._result(t, space)
            self._draft = None
            self.asked.pop(0)
            if got is not None:
                self._begin(do, None, hit, got[0], t, space, hands, got[1])
            elif not fresh:
                self.asked.insert(0, (do, sid, when, hand))            # the room changed meanwhile: thought of anew
            self.next = max(self.next, hit + 4)
            return
        if self.story is not None:                                     # while one is told nothing else begins
            return
        if self._draft is not None and self._draft[3] is not None:
            self._draft = None if self._draft[2].done() else self._draft
            return
        if self.next < soon - 0.02:                                    # too late for it (a hitch, a jump): the next good moment
            self.next = math.ceil(soon / 2) * 2
        ahead = (self.next - soon) * self.spb                            # seconds until it comes out of the wall
        if life <= 0.001 or ahead > 4.2:
            return
        if self._draft is None:                                        # what comes next is thought out beside the show: it takes some milliseconds
            self._draft = t, space, self._think_of(self._think, self.turn, self._pair, dict(self.room.values), self._last, t, space, hands), None
        if not self._draft[2].done() and self.threaded:
            return
        got, _ = self._result(t, space)
        if got is None:
            self._draft, self.next = None, self.next + self._bar
            return
        if ahead > 0.15 or self.plans or not inside:
            return
        self._draft = None
        do, hand, ready = got
        self._begin(do, None, self.next, hand, t, space, hands, ready)
        long_ = max((q.hit - self.next + (q.last + q.go + COME) / self.spb for q in self.plans.values()), default=0.0)      # the next one comes when this one is back
        self._pair = self.rng.random() < 0.35
        self.left -= 1
        gap = 5.0 * (1 - life) ** 1.4
        if self.left <= 0:                                             # the phrase is over: a rest
            self.left = int(self.rng.integers(3, 6))
            gap += 4.0 + 8.0 * (1 - life)
        grid = 2 if life > 0.6 else self._bar
        self.next = math.ceil((self.next + long_ + gap) / grid - 1e-6) * grid

    def _think_of(self, fn, *args):
        """fn in the thread that thinks beside the show."""
        if self._thinker is None:
            self._thinker = ThreadPoolExecutor(1, thread_name_prefix="handplay")
        return self._thinker.submit(fn, *args)

    def _result(self, t, space):
        """(what was thought out, or None; whether it was for the room as it is)."""
        wrong, fresh = self._draft[2].exception(), self._draft[0] is t and self._draft[1] is space
        if wrong is not None:
            self.error = f"{type(wrong).__name__}: {wrong}"[:200]
        return self._draft[2].result() if wrong is None and fresh else None, fresh or wrong is not None

    def _first_of(self, do, thing, t, some, space, hands):
        for h in some:
            got = self._choose(do, thing, t, h, space, hands)
            if got is not None:
                return h, got
        return None

    def _think(self, hand, pair, values, last, t, space, hands):
        """(act, hand, what `_choose` gives) for the next moment, or None. Runs beside the show: it changes nothing but the random numbers, which nobody else uses meanwhile."""
        names = [a for a in ACTIONS if values["room_play_" + a] > 0.01 and (pair or a != "throw")]
        while names:
            weight = np.array([values["room_play_" + a] * (0.25 if last and last[0] == a else 1.0) * (1.6 if a in ("knock", "stroke") else 1.0) for a in names])
            do = names[int(self.rng.choice(len(names), p=weight / weight.sum()))]
            for h in (hand, 1 - hand):
                got = self._choose(do, None, t, h, space, hands)
                if got is not None:
                    return do, h, got
            names.remove(do)
        return None

    def _choose(self, do, thing, t, hand, space, hands):
        """[(hand, Target, arm.Root, how many beats after the first contact this hand has its own), ...] and the flight of a ball, for an act that a person could do; None when there is none."""
        for _ in range(3 if do == "throw" else 14):
            target = self._target(do, thing, t, hand)
            if target is None:
                return None
            if do == "throw":
                got = self._pass(target, thing, t, hand, space, hands)
                if got is not None:
                    return got
                continue
            for some in (target, target._replace(path=target.path[1:-1])) if len(target.path) > 5 else (target,):      # a shorter way is better than none
                some = some._replace(x=some.path[0][0], y=some.path[0][1]) if do in ("stroke", "draw") and some.path else some
                got = self._root_for(do, some, hand, t, space, hands)
                if got is not None:
                    return [(hand, some, got, 0.0)], None
        return None

    def _pass(self, target, thing, t, hand, space, hands):
        """A ball of light goes to and fro: both arms, clear of each other."""
        step, other = 1 if self.spb > 0.45 else 2, 1 - hand               # beats to the thing, and from there to the other hand
        back = 2 if thing is not None else int(self.rng.integers(0, 3)) * 2      # how often it goes to and fro afterwards: first by way of the thing, then from hand to hand
        places = (target[1:3], self._home(other, t))
        flights = [(0.0, 0, *places[0]), (float(step), -1, *target.path[0])] + [((2.0 + 2 * k) * step, 1 - k % 2, *places[1 - k % 2]) for k in range(back + 1)]
        out, lines = [], []
        for side, (h, place) in enumerate(zip((hand, other), places)):
            mine = [b for b, who, *_ in flights if who == side]
            one = target._replace(x=place[0], y=place[1], beats=tuple(b - mine[0] for b in mine))
            got = self._root_for("throw", one, h, t, space, hands)
            if got is None:
                return None
            out.append((h, one, got, mine[0]))
            lines.append(self._line(Plan("throw", h, one, 0.0, self.spb, got), 0.0, space))
        return (out, (flights, target.thing)) if A.apart(*lines) > 0.05 else None

    @staticmethod
    def _line(p, s, space):
        """An arm as it is seen, from where it comes out to the tip of the middle finger: (4, 2), 0..1 of the picture's width."""
        g, shot = p.at(s, space)
        b = bones(_posed(g))[0]
        m = A.matrix(p.root, stand(shot, b))
        X = np.array([p.root.at, m[:3, 3], (m @ (b[0] @ np.array([0.0, 9.0, 0.0, 1.0])))[:3], (m @ (b[_TB[2]] @ _TP[2]))[:3]])
        return pixels(space, X) * (1.0, space.g.size[1] / space.g.size[0])

    def _begin(self, do, thing, hit, hand, t, space, hands, ready=None, only=False):
        """Begins an act now, or says False when no arm could do it. ready: what `_choose` gave, when it is known already. only: this hand and no other."""
        for h in () if ready is not None else (hand,) if only else (hand, 1 - hand):
            ready = self._choose(do, thing, t, h, space, hands)
            if ready is not None:
                break
        if ready is None:
            return False
        parts, ball = ready
        for h, target, root, later in parts:
            self.plans[h] = Plan(do, h, target, hit + later, self.spb, root)
        self.clear -= set(self.plans)
        if ball is not None:
            self._ball = dict(flights=[(hit + b, *x) for b, *x in ball[0]], thing=ball[1], told=False)
        first, thing = parts[0][0], parts[0][1].thing
        self.turn, self._last = 1 - first, (do, thing.id if thing is not None else None)
        return True

    # ---- whether an arm can do it

    def _root_for(self, do, target, hand, t, space, hands):
        """The place in the wall from which this hand can do this act as a person would, seen whole and in front of everything; None when there is none."""
        w, h = t.output
        X, wall = spot(space, target.x, target.y)
        plan = Plan(do, hand, target, 0.0, self.spb, A.root(space, X, wall, self._scale(space, X, hands), hand))
        g, shot = plan.at(0.0, space)
        b = bones(_posed(g))[0]
        tip, at = _tip_of(b, shot.tip), (b[_KB] @ _KP[:, :, None])[:, :3, 0]
        up, side_ = A.bent(b)
        if abs(up) > A.BEND or abs(side_) > A.SIDE:
            return None
        if float(plan.root.n @ _unit(space.eye - X)) < 0.70:            # a wall one sees edge on: a hand on it would be all edge, too
            return None
        reach, az = (v.ravel() for v in np.meshgrid((24.0, 27.0, 30.0, 34.0) if do != "press" else (12.0, 14.0, 16.0, 18.0), np.radians((10.0, 28.0, 45.0, 62.0, 80.0, 98.0, -8.0, -22.0))))
        turn = az if hand == 0 else -az
        way = np.cos(turn)[:, None] * plan.root.up + np.sin(turn)[:, None] * plan.root.right
        for size in (1.0, 0.85, 0.72, 0.6):
            base = plan.root._replace(k=plan.root.k * size)
            roots = X - way * (reach * base.k)[:, None]
            to = np.broadcast_to(X + (shot.at - X) * size, roots.shape)
            a, el, out = A.solve_all(base, roots, np.broadcast_to(tip, roots.shape), to)
            inner = np.arctan2(np.sin(a), np.cos(a)) * (1.0 if hand == 0 else -1.0)
            good = np.isfinite(out) & (out >= A.OUT[0]) & (out <= A.OUT[1]) & (el >= A.RISE[0]) & (el <= A.RISE[1]) & (inner >= A.REACH[0]) & (inner <= A.REACH[1])
            if not good.any():
                continue
            M = A.matrices(base, roots, *(np.where(good, v, 0.3) for v in (a, el, out)))
            P = (np.append(at, np.ones((len(at), 1)), 1) @ M.transpose(0, 2, 1))[:, :, :3]
            good &= (P @ space.normals.T - space.off).min((1, 2)) > -(3.2 if do == "press" else SLACK) * base.k      # a finger, or the wrist, would be in a wall
            clear = roots @ space.normals.T - space.off
            least = np.where(space.normals @ space.normals[wall] > 0.8, -0.05, 2.5) * base.k      # not out of a wall behind another one (a cloth lies nearly flat on its wall); nor out of a corner: as thick as an arm is it would be in both
            good &= (clear > least).all(1)
            good &= self._seen(P, roots, M[:, :3, 3], base.k, space, t, target)
            cost = np.abs(az - math.radians(45)) * 0.5 + np.abs(reach - 27.0) * 0.02
            if target.clear:                                           # from below or from the side, wherever it hides the least
                c = np.asarray(target.clear, float)
                q = pixels(space, P.reshape(-1, 3)).reshape(len(P), -1, 1, 2) * (w, h) - c
                hid = (np.hypot(q[..., 0], q[..., 1]) < (1.7 * _KR * base.k * space.g.focal / np.maximum(P[..., 2], 0.05))[..., None]).any(1).mean(1)
                cost = cost * 0.3 + 3.0 * hid
            for i in np.argsort(np.where(good, cost, 1e9))[:4]:
                if good[i] and self._rehearsed(Plan(do, hand, target, 0.0, self.spb, base._replace(at=roots[i])), space, t):
                    return base._replace(at=roots[i])
        return None

    @staticmethod
    def _seen(P, roots, wrists, k, space, t, target):
        """(n,): whether all of an arm is in the picture, comes out of a bare wall, and lies behind nothing. P: (n, places, 3)."""
        w, h = t.output
        n, many = P.shape[:2]
        r = np.append(_KR * k * space.g.focal / np.maximum(P[..., 2], 0.05), np.zeros((n, 2)), 1)[..., None]
        px = pixels(space, np.concatenate([P, roots[:, None], 0.5 * (roots + wrists)[:, None]], 1).reshape(-1, 3)).reshape(n, many + 2, 2) * (w, h)
        size, rim = np.array([w, h], float), 0.008 * w
        good = ((px - r > rim) & (px + r < size - rim)).all((1, 2))
        q = np.clip(px.astype(int), 0, (w - 1, h - 1))
        good &= t.lit[q[..., 1], q[..., 0]].all(1)                       # light beside the mapped surfaces is not shown: the hand would be cut off there
        on = t.dist[q[..., 1], q[..., 0]]
        if t.items:
            good &= on[:, -2] > 0.045 * w                             # no arm grows out of a plant
        return good if target.thing is None or target.thing.hides else good & (on >= 0).all(1)

    def _rehearsed(self, p, space, t):
        """The whole act once, in thought: no posture that no person could take, nothing cut off by the picture, no other wall in the way, no haste."""
        w, h = t.output
        step, r, k = 0.05, p.root, p.root.k
        shots = [p.at(float(s), space) for s in np.arange(-p.come, p.last + p.go, step)]
        B = bones(np.stack([_posed(g) for g, _ in shots]))
        turn, slide = np.array([[shot.turn, shot.slide] for _, shot in shots]).T
        tips = np.stack([_tip_of(b, shot.tip) for b, (_, shot) in zip(B, shots)])
        to = np.stack([shot.at for _, shot in shots])
        az, el, out = A.solve_all(r, np.broadcast_to(r.at, to.shape), tips, to)
        if not np.isfinite(out).all():
            return False
        there, inner = turn > 0.999, np.arctan2(np.sin(az), np.cos(az)) * (1.0 if p.hand == 0 else -1.0)
        for v, (lo, hi) in ((el, A.RISE), (out, A.OUT), (inner, A.REACH)):
            if ((v < lo) | (v > hi))[there].any():                      # the touch itself, all along its way: exact, or not at all
                return False
        el, out = np.clip(el, *A.RISE), np.clip(out, *A.OUT)
        steep = np.maximum(A.STEEP, el)
        M = A.matrices(r, np.broadcast_to(r.at, to.shape), az, steep + (el - steep) * turn, A.HOME + (out - A.HOME) * slide)
        P = ((B[:, _KB] @ _KP[None, :, :, None])[..., 0] @ M.transpose(0, 2, 1))[..., :3]
        seen = P @ r.n - float(r.n @ r.at) > 0.3 * k
        hand = B[:, 0, :3, 1]
        bend, side = np.arctan2(hand[:, 2], np.hypot(hand[:, 0], hand[:, 1])), np.arctan2(hand[:, 0], hand[:, 1])
        if np.abs(bend).max() > A.BEND or np.abs(side).max() > A.SIDE:
            return False
        px = pixels(space, P.reshape(-1, 3)).reshape(*P.shape[:2], 2) * (w, h)
        thick, rim = (_KR * k * space.g.focal / np.maximum(P[..., 2], 0.05))[..., None], 0.006 * w
        if (((px - thick < rim) | (px + thick > np.array([w, h]) - rim)).any(2) & seen).any():
            return False
        for way in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):         # with a little room to spare: between two of these moments it moves on
            q = np.clip((px + np.array(way) * 0.007 * w).astype(int), 0, (w - 1, h - 1))
            if (~t.lit[q[..., 1], q[..., 0]] & seen).any():
                return False
        N, off = np.delete(space.normals, r.wall, 0), np.delete(space.off, r.wall)
        if len(N) and ((P @ N.T - off).min(2) < 0.0)[seen].any():
            return False
        fast = lambda v: float(np.linalg.norm(np.diff(v, axis=0), axis=-1).max()) / (step * k * LONG)
        return fast(P[:, [0, 5, 9, 13, 17]]) < A.QUICK and fast(M[:, :3, 3]) < A.FAST

    def _home(self, hand, t):
        """Where a hand stands when it plays with the other one, px: beside the middle."""
        v, (w, h) = self.room.values, t.output
        side = 1 if hand else -1
        return w * (0.5 + 0.5 * side * min(v["room_hand_apart"] + 0.05, 0.62)), min(max(h * 0.5 - 0.5 * w * v["room_hand_y"], 0.25 * h), 0.75 * h)

    def _scale(self, space, X, hands):
        """Room lengths to a cm of the hand, there."""
        return self.size * self.room.values["room_hand_big"] * space.half(X) / LONG * (hands._fit[3] if hands._fit is not None else 1.0)

    # ---- where

    def _target(self, do, thing, t, hand):
        """A Target, or None when there is no place for it."""
        w, h = t.output
        pool = [thing] if thing is not None else [x for x in t.all if x.id in self.only] or list(t.all)
        fits = dict(knock=lambda x: dict(wall=1.0, pot=0.35, ledge=0.35, thing=0.35, cloth=0.4, ceiling=0.1).get(x.kind, 0.0),
                    stroke=lambda x: x.kind in ("leaf", "plant") or x.kind == "thing" and x.long > 2.2, drum=lambda x: x.kind in ("ledge", "thing", "wall") and x.box[2] - x.box[0] > 0.18 * w and x.area > 0.03,      # room for four fingers
                    press=lambda x: x.kind in ("wall", "cloth"), pinch=lambda x: x.kind in ("wall", "cloth", "thing", "ledge"), draw=lambda x: x.kind in ("wall", "ceiling", "cloth"),
                    hold=lambda x: x.kind == "pot" or x.kind == "thing" and x.area < 0.06, throw=lambda x: x.hides or x.kind == "wall")[do]
        side, rows = self._home(hand, t)[0], []
        for x in pool:
            k = 1.0 if thing is not None else float(fits(x))
            k *= 0.15 if do == "drum" and not x.hides else 1.0
            if k > 0 and x.spots:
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
            return Target(x, ax, ay)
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
        s, touches = (self.beat - p.hit) * p.beat, self.room.touches
        w, h = t.output
        n, o = p.hand, hands.each[p.hand]
        if s >= p.end or self._person(hands, n):                        # a person moves this hand now: hand play leaves it alone
            touches.release(p.key)
            del self.plans[n]
            self.shots[n] = self.goals[n] = None
            return
        if p.root.wall >= len(space.normals) or not self._same_room(p, space):      # another room, or the viewer went elsewhere: not on this wall any more
            self._break_off(p)
        lead = 1.5 * self._dt if hands._helper else 0.0                  # in the show a helper lays the hands: what it makes now is seen a frame or two later
        inside = o.x[18] < 0.03                                         # what moved freely is in the wall, and the arm can come out
        if s >= -p.come and (inside or self.shots[n] is not None) and p.root.wall < len(space.normals):
            self.goals[n], self.shots[n] = p.at(min(s + lead, p.end), space)
        if self.shots[n] is None and s > 0.60 - p.come:                   # it did not get out of the way in time: not this time
            p.quit, p.done = -9.0, len(p.hits)
        while p.done < len(p.hits) and s >= p.hits[p.done]:
            soon = self._calm and self._told is not None and 0 <= (self.beat - self._told) * self.spb < 0.5      # the flash limiter: fingers may drum, the light answers twice a second
            if not soon and s - p.hits[p.done] < 0.25 and p.name != "throw" and p.quit is None and self.shots[n] is not None:
                self._contact(p, p.done, space, o, w, h)
            p.done += 1
        if p.key is not None:
            if s < p.more:
                now = ACTS[p.name](s, p.beat, p.target)
                touches.move(p.key, now.x / w, now.y / h)
            else:
                touches.release(p.key)
                p.key = None

    @staticmethod
    def _person(hands, n):
        return hands.live is not None and (hands.live(n) or (None, 0.0))[1] > 0.02

    @staticmethod
    def _same_room(p, space):
        return abs(float(p.root.at @ space.normals[p.root.wall] - space.off[p.root.wall])) < 1e-3 * max(abs(float(space.off[p.root.wall])), 1e-3) + 1e-6

    def _contact(self, p, i, space, o, w, h):
        """The finger is there: the thing answers where it truly is. If the arm did not get there, nothing answers."""
        b = bones(_posed(o.x))[0]
        _, shot = p.at(p.hits[i], space)
        st = stand(shot, b)
        if st is None:
            return
        m, f = A.matrix(p.root, st), finger_of(p.name, i)
        want = ACTS[p.name](p.hits[i], p.beat, p.target)
        place = _tip_of(b, shot.tip if p.name != "drum" else f)
        x, y = (float(q * k) for q, k in zip(pixels(space, (m @ np.append(place, 1.0))[None, :3])[0], (w, h)))
        if p.name != "drum" and math.hypot(x - want.x, y - want.y) > 0.02 * w:
            return
        self._told = self.beat
        much = (0.7 + 0.3 * self.room.values["room_play_life"]) * (0.8 if p.name == "drum" and i else 1.0)
        sid = p.target.thing.id if p.target.thing is not None else None
        key = self.room.touches.touched(Touch(sid, x / w, y / h, HOW[p.name], much, f"hand {p.hand}", 0.0, f, (b, m) if p.name == "press" else None), p.target.answer, held=p.more > 0)
        p.key = key if p.more > 0 else None
        self.log = (*self.log, (p.hit + p.hits[i] / p.beat, p.name, sid, x, y))[-16:]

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
        """Whether a hand may move freely, 1, or stays in the wall, 0: while hand play decides what comes, and for an act that waits."""
        return 0.0 if self.own or n in self.plans or n in self.clear else 1.0

    @staticmethod
    def _mudra(hands):
        return hands.show is not None and (hands.show(0) is not None or hands.show(1) is not None)

    def said(self, n):
        """The pose of a hand that acts, or None."""
        goal = self.goals[n]
        return None if goal is None or self.shots[n] is None else (goal, 1.0, (0.0,) * 4)

    def body(self, n, b):
        """4 x 4 of a hand with bones b that acts: its arm comes out of the wall at one place and does what an arm can. None: it does not act."""
        shot = self.shots[n]
        st = stand(shot, b) if shot is not None else None
        return A.matrix(shot.root, st) if st is not None else None
