"""Smoothing without lag: the one-euro filter (Casiez, Roussel, Vogel 2012). A still hand is held still; the faster it moves, the less is smoothed, so nothing trails behind."""
import math

import numpy as np


class OneEuro:
    def __init__(self, still=1.2, quick=0.5):
        """still: Hz, what remains of a trembling while nothing moves; quick: how much of the smoothing goes away with speed."""
        self.still, self.quick = still, quick
        self.x = self.v = self.t = None

    def reset(self):
        self.x = None

    def __call__(self, x, t):
        x = np.asarray(x, float)
        if self.x is None or not 0 < t - self.t < 0.5:
            self.x, self.v, self.t = x.copy(), np.zeros_like(x), t
            return x.copy()
        dt, self.t = t - self.t, t
        k = lambda hz: 1.0 / (1.0 + 1.0 / (2 * math.pi * hz * dt))
        self.v = self.v + k(1.5) * ((x - self.x) / dt - self.v)
        self.x = self.x + k(self.still + self.quick * np.abs(self.v)) * (x - self.x)
        return self.x.copy()


def upright(m):
    """The nearest true turn (3 x 3) to a matrix that nearly is one."""
    u, _, vt = np.linalg.svd(m)
    d = np.array([1.0, 1.0, np.sign(np.linalg.det(u @ vt)) or 1.0])
    return (u * d) @ vt
