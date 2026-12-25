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


def turned_by(a, b):
    """The turn from a to b (3 x 3 each) as an axis times radians."""
    m = b @ a.T
    v = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])
    s, c = 0.5 * float(np.linalg.norm(v)), 0.5 * (float(np.trace(m)) - 1.0)
    return v * (0.5 if s < 1e-6 else math.atan2(s, c) / (2 * s))


def turn_of(v):
    """3 x 3 for an axis times radians."""
    angle = float(np.linalg.norm(v))
    if angle < 1e-9:
        return np.eye(3)
    x, y, z = v / angle
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


class Course:
    """Which way something goes, and how far that can be trusted: a small forecast between two readings. It is only believed as far as this step goes the way the last one went, so
    where the hand stops or turns round there is none."""

    def __init__(self):
        self.v = None

    def __call__(self, step, dt, slowest):
        """step: how far it went in dt seconds. slowest: a second; below that it is trembling and not a way. -> what may be added a second."""
        v = np.asarray(step, float) / dt
        was, self.v = self.v, v
        fast = float(np.linalg.norm(v))
        if was is None or fast < 1e-9:
            return np.zeros_like(v)
        before = float(np.linalg.norm(was))
        same = max(float(v @ was) / max(fast * before, 1e-12), 0.0) if before > 1e-9 else 0.0
        most = min(fast, 1.2 * before) / fast                          # it speeds up: not faster than it was a moment ago, or little
        return v * same * same * most * min(max(fast / slowest - 1.0, 0.0), 1.0)


def upright(m):
    """The nearest true turn (3 x 3) to a matrix that nearly is one."""
    u, _, vt = np.linalg.svd(m)
    d = np.array([1.0, 1.0, np.sign(np.linalg.det(u @ vt)) or 1.0])
    return (u * d) @ vt
