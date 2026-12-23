"""Is a finger closed, does a fingertip touch the thumb? Judged from several signs together, because each one alone can be wrong: the networks guess the depth of a point, and guess it
worst exactly where fingers hide each other (a fist, a touch).

    measure(points, flat)      the signs of one reading, as shares of the palm's size, so that a small hand, or one far away, gives the same numbers:
                                   closed (4 fingers x 4): tip to wrist, tip to its own knuckle, how far the two outer joints are bent, how far the tip stands above the middle joint
                                   touch  (4 fingers x 2): thumb's tip to the finger's tip, in space and in the picture (where no depth has to be guessed)
    References                 what these numbers are for an open hand, a fist and a touch: the drawn hand's own to begin with; the person's, once shown (stage.livehands.check)
    Judge                      signs -> how closed and how touching each finger is, 0..1, with the last moments weighed in

What is not clear stays near 0.5, and stage.livehands.gesture then says "unsure"."""
import math

import numpy as np

from . import retarget as R

FINGERS = ("index", "middle", "ring", "little")
MEMORY = 0.09                                        # seconds: how long a reading counts on
WEIGHT = np.array([1.0, 1.2, 1.0, 0.8])              # of the four signs of a closed finger
SPAN = 0.22                                          # shares of the palm: a gap this much wider than a touch is none


def measure(points, flat=None):
    """points: (21, 3); flat: (21, 2) the points in the picture in the same lengths, or None: the first two of `points`. -> (closed 4 x 4, touch 4 x 2)."""
    p = np.asarray(points, float)
    f = p[:, :2] if flat is None else np.asarray(flat, float)
    far = lambda a, b: np.linalg.norm(a - b, axis=-1)
    size = max(float(far(p[0], p[9])), 1e-6)
    up = (p[9] - p[0]) / size
    root, mid, last, tip = (p[[k, k + 4, k + 8, k + 12]] for k in (5, 6, 7, 8))
    a, b, c = (R._unit(x) for x in (mid - root, last - mid, tip - last))
    bend = lambda u, v: np.arccos(np.clip((u * v).sum(-1), -1, 1))
    closed = np.stack([far(tip, p[0]) / size, far(tip, root) / size, (bend(a, b) + bend(b, c)) / math.pi, (tip - mid) @ up / size], 1)
    ends = [8, 12, 16, 20]
    return closed, np.stack([far(p[ends], p[4]) / size, far(f[ends], f[4]) / size], 1)


def _drawn(pose):
    return measure(np.r_[np.zeros((1, 3)), R.joints(pose)[0].reshape(20, 3)])


class References:
    """open, fist: (4, 4); touch: (4, 2); none: (4, 2), the gaps of an open hand."""

    def __init__(self):
        flat = np.r_[np.full(15, 0.05), 0.6, 0.1]
        shut = np.r_[np.full(3, 0.6), np.full(12, 0.92), 0.5, 0.6]
        self.open, self.none = _drawn(flat)
        self.fist = _drawn(shut)[0]
        self.touch = np.full((4, 2), 0.15)
        self.own = ()                                                 # which of them are the person's: "open", "fist", "touch 1" .. "touch 4"

    def learn(self, shown):
        """shown: {"open": (closed, touch), "fist": ..., "touch 1": ..., ...}, each the middle of many readings. What makes no sense is left as it was. Returns what was taken."""
        took = []
        o = shown.get("open", (None, None))[0]
        f = shown.get("fist", (None, None))[0]
        open_, fist = self.open if o is None else np.asarray(o), self.fist if f is None else np.asarray(f)
        way = np.sign(self.fist - self.open)
        if (((fist - open_) * way) > 0.25 * np.abs(self.fist - self.open)).sum(1).min() >= 3:      # open and fist differ clearly, in the way they must, in 3 of 4 signs of every finger
            if o is not None:
                self.open, self.none = open_.copy(), np.asarray(shown["open"][1]).copy()
                took.append("open")
            if f is not None:
                self.fist = fist.copy()
                took.append("fist")
        for i in range(4):
            t = shown.get(f"touch {i + 1}")
            if t is None:
                continue
            gap = np.asarray(t[1])[i]
            others = np.delete(np.asarray(t[1])[:, 1], i)
            if (gap < 0.75 * self.none[i]).all() and gap[1] < others.min():
                self.touch[i] = gap
                took.append(f"touch {i + 1}")
        self.own = tuple(took)
        return took

    def numbers(self):
        return dict(open=np.round(self.open, 3).tolist(), none=np.round(self.none, 3).tolist(), fist=np.round(self.fist, 3).tolist(), touch=np.round(self.touch, 3).tolist(), own=list(self.own))

    @classmethod
    def read(cls, d):
        """From settings.json; the drawn hand's own when it is missing or broken."""
        r = cls()
        try:
            new = {k: np.array(d[k], float) for k in ("open", "none", "fist", "touch")}
            if all(new[k].shape == getattr(r, k).shape and np.isfinite(new[k]).all() and np.abs(new[k]).max() < 20 for k in new):
                for k, v in new.items():
                    setattr(r, k, v)
                r.own = tuple(str(x)[:12] for x in d.get("own", ()))[:8]
        except (KeyError, TypeError, ValueError, OverflowError):
            pass
        return r


def _ramp(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def judge(closed, touch, ref):
    """One reading -> (closed (4,), touching (4,)), 0..1."""
    way = ref.fist - ref.open
    way = np.where(np.abs(way) < 0.05, np.where(way < 0, -0.05, 0.05), way)
    each = _ramp(((closed - ref.open) / way - 0.18) / 0.64)
    shut = (each * WEIGHT).sum(1) / WEIGHT.sum()
    wide = np.minimum(SPAN, 0.6 * np.maximum(ref.none - ref.touch, 0.1))
    near = 1 - _ramp((touch - 1.1 * ref.touch) / wide)
    # in the picture the tips must meet; in space they may be a good deal apart, because depth is a guess
    space = 1 - _ramp((touch[:, 0] - 1.1 * ref.touch[:, 0]) / (2.2 * wide[:, 0]))
    return shut, near[:, 1] * (0.35 + 0.65 * space)


class Judge:
    def __init__(self, ref=None):
        self.ref = ref or References()
        self.closed = self.touch = self.t = None

    def reset(self):
        self.t = None

    def __call__(self, points, flat, t):
        """(closed, touching) with the last moments weighed in; also kept as self.closed and self.touch."""
        self.signs = measure(points, flat)
        c, n = judge(*self.signs, self.ref)
        if self.t is None or not 0 < t - self.t < 0.5:
            self.closed, self.touch = c, n
        else:
            k = 1 - math.exp(-(t - self.t) / MEMORY)
            self.closed, self.touch = self.closed + k * (c - self.closed), self.touch + k * (n - self.touch)
        self.t = t
        return self.closed, self.touch
