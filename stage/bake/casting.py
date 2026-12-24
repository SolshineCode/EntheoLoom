"""Hands that cast to a beat, for a loop: they come up from below, palms to the viewer, fingers loose; they gather for half a phrase and throw light on its first beat.
Everything is a function of the beat, so eight beats later it is the same again. The hands are placed as a gesture is (stage.mapping.mudras); these are no mudras, and are not called so."""
import math

import numpy as np

from ..mapping.hands import GATHER, OPEN, REST, _soft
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
