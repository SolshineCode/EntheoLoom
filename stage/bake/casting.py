"""Hands that cast to a beat, for a loop: they come up from below, palms to the viewer, fingers loose; they gather for half a phrase and throw light on its first beat.
Everything is a function of the beat, so eight beats later it is the same again. The hands are placed as a gesture is (stage.mapping.mudras); these are no mudras, and are not called so."""
import math

import numpy as np

from ..mapping.hands import _TB, _TP, GATHER, OPEN, REST, _soft
from ..mapping.mudras import AWAY, Told, _pair

LONG = 8                       # beats from cast to cast


def cast(beat):
    """(gathered, thrown) 0..1 at that beat."""
    p = beat % LONG
    near = min(p, LONG - p)
    thrown = math.exp(-(near / 0.22) ** 2) if p > LONG / 2 else math.exp(-(p / 1.5) ** 2)      # up within a quarter of a beat, down over two
    return _soft((p - 3.0) / 3.5) * (1.0 - thrown), thrown


def waves(beat, seconds_a_beat):
    """[(how far, how strong), ...]: rings of light that leave the palms with each cast, in heights of the picture; one goes on while the next one leaves."""
    out = []
    for k in range(4):
        t = (beat % LONG + k * LONG) * seconds_a_beat
        out.append((0.05 + 0.24 * t, math.exp(-t / 2.2) * _soft(t / 0.35)))
    return out


def swell(beat):
    """0..1: how much more the light round the hands is, most after a cast, a little on the bar between."""
    return math.exp(-((beat % LONG) / 2.4)) * _soft((beat % LONG) / 0.4) + 0.35 * math.exp(-(((beat + 4) % LONG) / 2.0)) * _soft(((beat + 4) % LONG) / 0.4)



RINGS = dict(gyan=(0, 1), chin=(0, 1), dharmachakra=(0, 1), prana=(0, 3, 4), apana=(0, 2, 3), surya=(0, 8))      # the digits whose tips meet, the thumb first; 8: the ring finger's last joint, for in Surya the thumb lies across that finger
BREATH = 8.0                   # seconds: so slowly a gesture's own light breathes


def breath(t):
    """0.70..1: how bright a gesture's own light is; darkest where a loop begins."""
    return 0.85 - 0.15 * math.cos(math.tau * t / BREATH)


def leaf(bodies):
    """The direction from palm to palm: light between two hands laid together comes out along the seam."""
    a, b = ((m @ b[0] @ np.array([-0.2, 5.6, -1.4, 1.0]))[:3] - (m @ b[0] @ np.array([-0.2, 5.6, 1.4, 1.0]))[:3] for b, m in (bodies[0], bodies[-1]))
    n = a - b
    return n / np.linalg.norm(n)


def embers(name, bodies):
    """[(where, cm, how wide), ...]: the one or two points a gesture is about, in the room's lengths, from there it is lit: where thumb and fingers meet, the thumbs' tips in Dhyana, between the
    palms in Anjali, the middle of the palm of an open hand. cm: a centimetre of the hand; how wide the light itself is, in cm."""
    if not bodies:
        return []
    cm = [float(np.linalg.norm(m[:3, 1])) for _, m in bodies]
    tips = [((b[_TB] @ _TP[:, :, None])[:, :, 0] @ m.T)[:, :3] for b, m in bodies]
    palm = lambda k, off: (bodies[k][1] @ (bodies[k][0][0] @ np.array([-0.2, 5.6, off, 1.0])))[:3]      # noqa: E731
    if name in RINGS:
        return [(t[list(RINGS[name])].mean(0), c, 0.55) for t, c in zip(tips, cm)]
    if name == "dhyana":
        return [(0.5 * (tips[0][0] + tips[-1][0]), cm[0], 0.55)]
    if name == "anjali":
        return [(0.5 * (palm(0, -1.4) + palm(-1, -1.4)), cm[0], 1.1)]
    return [(palm(0, -3.0), cm[0], 1.7)]


class Gentle:
    """The same for the soft hands of stage.mapping.hands: joints bend together as in a loose hand, every finger a little after the one before it, and nothing is quick. They hold light
    as one holds water, open over a breath, stay open, and sink back."""

    def __init__(self):
        self.beat = 0.0

    def tell(self, n):
        from ..mapping.hands import soft
        b, side = self.beat, -1.0 if n else 1.0
        turn = lambda every, more=0.0: math.sin(math.tau * b / every + more)      # noqa: E731
        bend, fan = np.zeros(5), 0.0
        for i in range(5):
            late = 0.10 * (4 - i if i else 2)                              # from the little finger to the index; the thumb goes with the middle one
            p = (b - late) % LONG
            near = min(p, LONG - p)
            open_ = math.exp(-(near / 0.75) ** 2) if p > LONG / 2 else math.exp(-(max(p - 0.8, 0.0) / 1.9) ** 2)
            hold = _soft((p - 3.2) / 2.6) * (1.0 - open_)
            c = REST[i] + 0.55 * (GATHER[i] - REST[i]) * hold + 0.045 * turn(8, -0.5 * i)
            bend[i], fan = c + (OPEN[i] - c) * open_, max(fan, open_)
        goal = np.zeros(25)
        goal[:15], goal[24] = soft(bend), 0.34 - 0.20 * fan
        goal[15] = 0.22 + 0.34 * fan * fan + 0.03 * turn(8, 0.4)
        goal[16], goal[17], goal[18] = 0.60 + 0.06 * turn(8, 0.4) + 0.12 * fan, 0.08 * turn(8, 0.9), 1.0
        rel = _pair((0.16, 1.0, 0.16 - 0.06 * fan), AWAY, 13.9 + 1.1 * fan, yaw=-0.30, roll=-0.10 - 0.05 * turn(8))[n].copy()
        rel[1, 3] += 0.7 * turn(8, 0.7 * side) + 1.2 * fan
        return Told(goal, 1.0, rel, (0.0, -0.02, 0.72 + 0.10 * fan))


class Hands:
    """gentle: they gather without making claws of the fingers."""

    def __init__(self, gentle=False):
        self.beat, self.much = 0.0, 0.08 if gentle else 0.7

    def tell(self, n):
        b, side = self.beat, -1.0 if n else 1.0
        gather, thrown = cast(b)
        turn = lambda every, more=0.0: math.sin(math.tau * b / every + more)      # noqa: E731
        goal = np.zeros(25)
        for i in range(5):
            c = REST[i] + self.much * (GATHER[i] - REST[i]) * gather + 0.10 * turn(4, -0.75 * i) + 0.05 * turn(8, 1.9 * i)
            c += (OPEN[i] - c) * thrown
            goal[3 * i:3 * i + 3] = 0.55 * c, c, 0.85 * c
        goal[15] = 0.55 + 0.45 * thrown - 0.25 * gather
        goal[16], goal[17], goal[18] = 0.62 + 0.10 * turn(4, 0.4) - 0.20 * gather + 0.12 * thrown, 0.10 * turn(8, 0.9), 1.0
        rel = _pair((0.18, 1.0, 0.10 + 0.16 * gather), AWAY, 13.8 + 1.4 * thrown - 1.4 * gather, yaw=-0.30, roll=-0.10 - 0.05 * turn(8))[n]
        rel = rel.copy()
        rel[1, 3] += 0.9 * turn(4, 0.6 * side) - 1.5 * gather + 1.5 * thrown
        return Told(goal, 1.0, rel, (0.0, -0.02, 0.72 + 0.14 * thrown))
