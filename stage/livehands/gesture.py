"""What a hand shows, in words, and only when it is clear.

    shape(closed, touch, thumb_up)   (name, how sure 0..1): one of SHAPES or MUDRAS; UNSURE when none fits well, or two fit nearly as well
    Steady                           a shape counts once it has been held a moment, and it does not flicker at the edge between two
    Push                             a push of the palm at the camera: it comes nearer fast, open, facing it

closed, touch: how closed each of the four fingers is, and how much its tip touches the thumb's (stage.livehands.signs)."""
import math

import numpy as np

SHAPES = ("open", "fist", "point", "two", "horns", "thumb up", "pinch")
# name: which fingertips the thumb touches, 1 index .. 4 little; the others are open
MUDRAS = dict(gyan=(1,), shuni=(2,), prithvi=(3,), buddhi=(4,), prana=(3, 4), apana=(2, 3))
WORDS = dict(gyan="thumb and index finger touch", shuni="thumb and middle finger touch", prithvi="thumb and ring finger touch", buddhi="thumb and little finger touch",
             prana="thumb, ring and little finger touch", apana="thumb, middle and ring finger touch")
TRANSITIONS = ("cut", "fade", "iris", "aperture", "dive", "morph", "soup")      # how a column that a gesture launches may come on
GESTURES = SHAPES + tuple(MUDRAS) + ("push",)
UNSURE = "unsure"
CLOSED = dict(open=(0, 0, 0, 0), fist=(1, 1, 1, 1), point=(0, 1, 1, 1), two=(0, 0, 1, 1), horns=(0, 1, 1, 0))      # what each finger is, index first
STRAIGHT, BENT = 0.34, 0.66                          # of the closed share, for the words
LEAST, AHEAD, KEEP = 0.64, 0.15, 0.10                # a shape must fit this well, this much better than the next, and a little less once it is shown


def fits(closed, touch, thumb_up=0.0):
    """{name: how well it fits, 0..1}: as well as its worst part. thumb_up: 0..1, the thumb stands away from the fist, upwards."""
    c, t = [float(v) for v in closed], [float(v) for v in touch]
    tucked = [min(max((v - 0.90) / 0.08, 0.0), 1.0) for v in c]        # a tip that reaches for the thumb is not tucked into the palm, as in a fist
    reach = [a * (1 - b) for a, b in zip(t, tucked)]
    out = {}
    for name, want in CLOSED.items():
        part = min(v if w else 1 - v for v, w in zip(c, want))
        if name == "fist":
            out[name], out["thumb up"] = min(part, 1 - thumb_up), min(part, thumb_up)
        else:                                                         # a finger that stretches out does not touch the thumb
            out[name] = min(part, *(1 - (r if w else a) for a, r, w in zip(t, reach, want)))
    for name, who in MUDRAS.items():
        out[name] = min(min(t[i], 1 - tucked[i]) if i + 1 in who else min(1 - t[i], 1 - c[i]) for i in range(4))
    out["pinch"] = min(reach[0], sum(c[1:]) / 3, 1 - min(max((c[0] - 0.55) / 0.3, 0.0), 1.0))      # a closed index finger near the thumb is a fist
    return out


def shape(closed, touch, thumb_up=0.0, was=""):
    """was: what it showed until now."""
    f = fits(closed, touch, thumb_up)
    if was in f:
        f[was] = min(f[was] + KEEP, 1.0)
    first, second = sorted(f, key=lambda k: -f[k])[:2]
    if f[first] < LEAST or f[first] - f[second] < AHEAD:
        return UNSURE, f[first]
    return first, f[first]


class Steady:
    HOLD, DROP = 0.14, 0.25                                            # seconds

    def __init__(self):
        self.now, self._next, self._since = "", "", 0.0

    def __call__(self, name, t):
        """The shape that counts. A new one after HOLD seconds, "" (unsure) after DROP."""
        name = "" if name == UNSURE else name
        if name != self._next:
            self._next, self._since = name, t
        if name != self.now and t - self._since >= (self.HOLD if name else self.DROP) - 1e-6:
            self.now = name
        return self.now


class Push:
    FAST = 0.9                     # how much larger it gets a second, as a share of its size
    FAR = 0.14                     # and by how much in all
    REST = 0.7                     # seconds between two

    def __init__(self):
        self.seen, self.last = [], -math.inf

    def __call__(self, size, turn, closed, t):
        """True once for each push. size: of the hand in the picture; turn: Fit.turn."""
        self.seen = [(a, b) for a, b in self.seen if 0 <= t - a < 0.35] + [(t, math.log(max(size, 1e-9)))]
        facing = -float(turn[2, 2]) > 0.55 and float(np.max(closed)) < 0.55
        if not facing or t - self.last < self.REST or len(self.seen) < 4:
            return False
        ts, ys = np.array(self.seen).T
        low = int(ys.argmin())
        grown, dt = ys[-1] - ys[low], ts[-1] - ts[low]
        if grown < self.FAR or dt <= 0 or grown / dt < self.FAST or (np.diff(ys[low:]) > -0.01).mean() < 0.7:
            return False
        self.last = t
        return True
