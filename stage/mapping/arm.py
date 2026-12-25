"""An arm that can only do what an arm can do. For hands that reach for a real thing (stage.mapping.handplay).

It is built from the wall outwards, so nothing in it can be put where a body could not have it: a place in the wall where it comes out, which stays; a straight forearm that slides out of there and
swings about it; a wrist that bends a little; the hand. Where the fingertip shall be is solved for (`solve`), and what no arm can do is refused beforehand (`wrong`), never bent into place.

    Root       where an arm comes out: a place on a wall, out of the wall, the picture's up along the wall, room lengths to a cm, which hand
    State      how it stands: az, the way it points along the wall (radians from up, + to the right); el, how steeply it rises from the wall; out, how far the wrist is out, cm
    matrix     4 x 4: the forearm's frame, as stage.mapping.hands draws it
    solve      the State that brings a place on the hand to a place in the room. Exact, not a search
    wrong      what is not right about a posture, in words; () when a person could do it

LIMITS. The wrist bends 50 degrees at most, sideways 15. The back of the hand looks away from the wall, so the forearm is never wrung. An arm rises 9 to 66 degrees from the wall. The left hand
points up or to the right, the right hand up or to the left (REACH): with the thumb up, as one would do it."""
import math
from typing import NamedTuple

import numpy as np

from .hands import LONG

BEND, SIDE = math.radians(50.0), math.radians(15.0)       # the wrist: up and down, sideways
RISE = math.radians(9.0), math.radians(66.0)              # the forearm above the wall
REACH = math.radians(-28.0), math.radians(112.0)          # which way it may point: from up towards its inner side
OUT = 4.0, 30.0                                           # cm of forearm that are seen while it does something
HOME = -(LONG + 9.0)                                      # out: the whole hand is in the wall, so deep that it is under way when its fingertips come through
STEEP = math.radians(56.0)                                # it comes out of the wall like that, and lies down to what it reaches for
FAST, QUICK = 5.0, 9.0                                    # the wrist, the fingertips: hand lengths a second


class Root(NamedTuple):
    at: np.ndarray
    wall: int
    n: np.ndarray
    up: np.ndarray             # unit, along the wall
    right: np.ndarray
    k: float                   # room lengths to a cm
    hand: int                  # 0 the left of the picture, 1 the right


class State(NamedTuple):
    az: float
    el: float
    out: float


def _unit(v):
    return v / max(math.sqrt(float(v @ v)), 1e-12)


def root(space, at, wall, k, hand):
    n = np.asarray(space.normals[wall], float)
    up = space.over if abs(float(space.over @ n)) < 0.9 else -space.ahead      # on a ceiling, up is away from the viewer
    up = _unit(up - (up @ n) * n)
    right = space.right - (space.right @ n) * n
    right = _unit(right - (right @ up) * up)
    return Root(np.asarray(at, float), wall, n, up, right, float(k), hand)


def _way(r, az):
    return math.cos(az) * r.up + math.sin(az) * r.right


def axes(r, s):
    """Columns: to the little finger, along the forearm, out of its back."""
    u, ce, se = _way(r, s.az), math.cos(s.el), math.sin(s.el)
    a, b, c = u, r.n, np.array([u[1] * r.n[2] - u[2] * r.n[1], u[2] * r.n[0] - u[0] * r.n[2], u[0] * r.n[1] - u[1] * r.n[0]])
    return np.stack([c * (1.0 if r.hand == 0 else -1.0), ce * a + se * b, ce * b - se * a], 1)


def matrix(r, s):
    m, a = np.eye(4), axes(r, s)
    m[:3, :3] = a * r.k
    m[:3, 3] = r.at + a[:, 1] * (s.out * r.k)
    return m


def solve(r, tip, X):
    """The State in which the hand's place `tip` (cm, in the forearm's frame) is at X, or None when that is out of reach."""
    tx, ty, tz = (float(v) for v in tip)
    v = (np.asarray(X, float) - r.at) / r.k
    h = float(v @ r.n)
    p = v - h * r.n
    x, y = float(p @ r.right), float(p @ r.up)
    flat2 = x * x + y * y - tx * tx
    if flat2 <= 1e-6:
        return None
    a = math.sqrt(flat2)
    l2 = a * a + h * h - tz * tz
    if l2 <= 1e-6:
        return None
    l = math.sqrt(l2)
    side = tx * (1.0 if r.hand == 0 else -1.0)                        # the little finger's side lies to the right of the way for hand 0
    az = math.atan2(x, y) - math.atan2(side * _RIGHT, a)
    return State(az, math.atan2(h, a) - math.atan2(tz, l), l - ty)


_RIGHT = 1.0                   # which side `axes` puts +x on, seen with up up and right right: found once, below


def _find():
    global _RIGHT
    r = Root(np.zeros(3), 0, np.array([0.0, 0.0, -1.0]), np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0]), 1.0, 0)
    _RIGHT = 1.0 if axes(r, State(0.0, 0.3, 0.0))[:, 0] @ r.right > 0 else -1.0


_find()


def solve_all(r, at, tips, X):
    """`solve` for many at once: at (n, 3) where the arms come out, tips (n, 3), X (n, 3). Gives (az, el, out), nan where it is out of reach."""
    v = (X - at) / r.k
    h = v @ r.n
    x, y = v @ r.right, v @ r.up
    with np.errstate(invalid="ignore"):
        a = np.sqrt(np.where(x * x + y * y - tips[:, 0] ** 2 > 1e-6, x * x + y * y - tips[:, 0] ** 2, np.nan))
        l = np.sqrt(np.where(a * a + h * h - tips[:, 2] ** 2 > 1e-6, a * a + h * h - tips[:, 2] ** 2, np.nan))
        side = tips[:, 0] * (_RIGHT if r.hand == 0 else -_RIGHT)
        return np.arctan2(x, y) - np.arctan2(side, a), np.arctan2(h, a) - np.arctan2(tips[:, 2], l), l - tips[:, 1]


def matrices(r, at, az, el, out):
    """`matrix` for many at once: (n, 4, 4)."""
    u = np.cos(az)[:, None] * r.up + np.sin(az)[:, None] * r.right
    ce, se = np.cos(el)[:, None], np.sin(el)[:, None]
    m = np.zeros((len(az), 4, 4))
    y = ce * u + se * r.n
    m[:, :3, 0], m[:, :3, 1], m[:, :3, 2] = np.cross(u, r.n) * (1.0 if r.hand == 0 else -1.0) * r.k, y * r.k, (ce * r.n - se * u) * r.k
    m[:, :3, 3] = at + y * (out * r.k)[:, None]
    m[:, 3, 3] = 1.0
    return m


def mix(a, b, turn, slide):
    """On the way from one State to another: how far it has swung, and how far it has come out."""
    return State(a.az + (b.az - a.az) * turn, a.el + (b.el - a.el) * turn, a.out + (b.out - a.out) * slide)


def home(s):
    """Inside the wall, on the way to s."""
    return State(s.az, max(STEEP, s.el), HOME)


def inner(hand, az):
    """How far it points towards its inner side."""
    az = math.remainder(az, 2 * math.pi)
    return az if hand == 0 else -az


def bent(b):
    """(up and down, sideways) of a wrist in radians, from its bones: how the hand lies in the forearm's frame."""
    x, y, z = (float(v) for v in b[0][:3, 1])
    return math.atan2(z, math.hypot(x, y)), math.atan2(x, y)


def wrong(s, hand, b, slack=0.0):
    """What a person could not do about a posture while the hand is out. slack: radians."""
    out = []
    up, side = bent(b)
    if abs(up) > BEND + slack:
        out.append(f"wrist bent {math.degrees(up):.0f}")
    if abs(side) > SIDE + slack:
        out.append(f"wrist sideways {math.degrees(side):.0f}")
    if not RISE[0] - slack <= s.el <= RISE[1] + slack:
        out.append(f"arm rises {math.degrees(s.el):.0f}")
    if not REACH[0] - slack <= inner(hand, s.az) <= REACH[1] + slack:
        out.append(f"arm points {math.degrees(inner(hand, s.az)):.0f}")
    return tuple(out)


def apart(a, b):
    """The least distance between two arms as they are seen: a, b are (n, 2) places along each, from where it comes out to the fingertips."""
    best = 1e9
    for p, q in zip(a[:-1], a[1:]):
        for r_, s_ in zip(b[:-1], b[1:]):
            best = min(best, _between(p, q, r_, s_))
    return best


def _between(p, q, r, s):
    cross = lambda u, v: float(u[0] * v[1] - u[1] * v[0])
    d, e, f = q - p, s - r, r - p
    den = cross(d, e)
    if abs(den) > 1e-12 and 0 <= cross(f, e) / den <= 1 and 0 <= cross(f, d) / den <= 1:
        return 0.0

    def to(x, a, b):
        g = b - a
        t = min(max(float((x - a) @ g) / max(float(g @ g), 1e-12), 0.0), 1.0)
        return float(np.hypot(*(x - a - t * g)))
    return min(to(p, r, s), to(q, r, s), to(r, p, q), to(s, p, q))
