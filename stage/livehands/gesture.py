"""What a hand shows, in words. From the fitted hand (stage.livehands.retarget.Fit), so other proportions do not matter.

    shape(fit, side)      one of SHAPES or MUDRAS, or "" for something in between
    Steady                a shape counts once it has been held a moment, and it does not flicker at the edge between two
    Push                  a push of the palm at the camera: it comes nearer fast, open, facing it"""
import math

import numpy as np

SHAPES = ("open", "fist", "point", "two", "horns", "thumb up", "pinch")
# name: (which fingertips the thumb touches, 1 index .. 4 little; the others are open)
MUDRAS = dict(gyan=(1,), shuni=(2,), prithvi=(3,), buddhi=(4,), prana=(3, 4), apana=(2, 3))
WORDS = dict(gyan="thumb and index finger touch", shuni="thumb and middle finger touch", prithvi="thumb and ring finger touch", buddhi="thumb and little finger touch",
             prana="thumb, ring and little finger touch", apana="thumb, middle and ring finger touch")
TRANSITIONS = ("cut", "fade", "iris", "aperture", "dive", "morph", "soup")      # how a column that a gesture launches may come on
GESTURES = SHAPES + tuple(MUDRAS) + ("push",)
STRAIGHT, BENT = 0.34, 0.55
TOUCH, GONE = 2.1, 2.9                               # cm, in the drawn hand's size: a tip touches the thumb; and does no longer


def shape(fit, was=""):
    """was: what it showed until now; to keep a touch takes less than to make one."""
    c = fit.curl[1:]
    near = GONE if was in MUDRAS or was == "pinch" else TOUCH
    held = [i + 1 for i in range(4) if fit.gaps[i] < near]
    if held and c.min() > 0.80:                                       # a closed fist also brings the tips near the thumb
        held = []
    if held:
        free = [i for i in range(4) if i + 1 not in held]
        first = min(held, key=lambda i: fit.gaps[i - 1])
        for name, who in sorted(MUDRAS.items(), key=lambda x: -len(x[1])):
            if set(who) == set(held) and all(c[i] < BENT for i in free):
                return name
        if len(held) == 2 and all(c[i] < BENT for i in range(4) if i + 1 != first and i + 1 not in held):
            return next(n for n, who in MUDRAS.items() if who == (first,))
        return "pinch" if 1 in held else ""
    out = [bool(x < STRAIGHT) for x in c]
    shut = [bool(x > BENT) for x in c]
    if all(shut):
        return "thumb up" if fit.gaps.min() > 5.0 and fit.turn[:, 0] @ (0.0, -1.0, 0.0) > 0.6 and fit.curl[0] < 0.45 else "fist"
    if all(out):
        return "open"
    if out[0] and shut[1] and shut[2] and shut[3]:
        return "point"
    if out[0] and out[1] and shut[2] and shut[3]:
        return "two"
    if out[0] and out[3] and shut[1] and shut[2]:
        return "horns"
    return ""


class Steady:
    HOLD, DROP = 0.14, 0.25                                            # seconds

    def __init__(self):
        self.now, self._next, self._since = "", "", 0.0

    def __call__(self, name, t):
        """The shape that counts. A new one after HOLD seconds, "" (in between) after DROP."""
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

    def __call__(self, size, turn, curl, t):
        """True once for each push. size: of the hand in the picture; turn: Fit.turn."""
        self.seen = [(a, b) for a, b in self.seen if 0 <= t - a < 0.35] + [(t, math.log(max(size, 1e-9)))]
        facing = -float(turn[2, 2]) > 0.55 and float(np.max(curl[1:])) < BENT
        if not facing or t - self.last < self.REST or len(self.seen) < 4:
            return False
        ts, ys = np.array(self.seen).T
        low = int(ys.argmin())
        grown, dt = ys[-1] - ys[low], ts[-1] - ts[low]
        if grown < self.FAR or dt <= 0 or grown / dt < self.FAST or (np.diff(ys[low:]) > -0.01).mean() < 0.7:
            return False
        self.last = t
        return True
