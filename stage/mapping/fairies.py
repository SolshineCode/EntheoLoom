"""Fairies that live in the mapped room: one looks out from behind a real leaf, slips out, flutters over the wall and is gone behind the next thing.

This file is their life. No graphics card here: how they look is stage.mapping.fairy_draw, how real things hide them stage.mapping.hiding, what the things are stage.mapping.things.

    CONTROLS       the comp/fairy_... controls: saved, undone, on MIDI, followed by sound sources like any other
    At             where a figure is and what it does, for one moment. x, y: half widths of the picture from its middle, y up
    ACTS           act(u, frm, to, seed) -> At: a single thing a figure can do, u 0..1 of the way through. They know no clock, so whoever wants can time them in beats
    Life           chooses acts by itself, times them, and lets the body follow softly: nothing jumps, and nobody comes or goes in the open
    State          what the engine sets once a frame and every window asks: the mapping's cover, the life, one act wished for (`ask`)

They are behind everything as long as nothing else is said. `before` names the one thing a figure stands in front of: it changes only while the figure does not touch that thing."""
import collections
import functools
import math
import random
from typing import NamedTuple

import numpy as np

from . import fairy_draw as D
from .hiding import Covers

CONTROLS = (
    ("fairy_on",      0.0, 1.0, 0.0, "Fairies", "small glowing fairies live behind the mapped things; switched off, each one hides first"),
    ("fairy_count",   1.0, 7.0, 3.0, "How many", "fairies in the room"),
    ("fairy_shy",     0.0, 1.0, 0.5, "How shy", "0 they are out most of the time, 1 they mostly peek and hide"),
    ("fairy_size",   28.0, 260.0, 130.0, "Size", "how tall, in projector pixels; smaller by themselves where the leaves are too small to hide them"),
    ("fairy_light",   0.0, 2.0, 1.0, "Light", "how bright they and their light on the wall are"),
    ("fairy_colour",  0.0, 1.0, 0.0, "Colour", "0 each has its own colours, else one place in the rainbow for their light"),
    ("fairy_look",    0.0, 2.0, 0.0, "Soft or neon", "0 neon lines while the neon look is on and soft light otherwise, 1 soft light, 2 neon lines"),
    ("fairy_music",   0.0, 1.0, 0.5, "Follow the music", "calm music brings them out, some beats make one dart, a loud drop sends them hiding or whirling"),
    ("fairy_edge",    0.0, 16.0, 2.0, "Dark edge", "projector pixels beside a real thing that stay dark; more where light falls on the rim of a leaf"),
    ("fairy_front",   0.0, 1.0, 0.25, "Pass in front", "how often one flies before a leaf instead of behind it, or sits down on its edge"),
)
NAMES = tuple(c[0] for c in CONTROLS)
DEFAULTS = {c[0]: c[3] for c in CONTROLS}
MOST = 10                      # the wanted ones, and some that were asked for
WHEN = ("now", "beat", "bar", "4bars", "phrase")
WISHES = ("peek", "caught", "cross", "wave", "land", "sleep", "chase", "hands", "whisper", "whirl", "hide")
GAMES = ("chase", "hands", "whisper")
PATIENCE = 40.0                # seconds a wish waits at most
HEAD = 0.37                    # from the hip to the middle of the head, in heights
COVERED = 0.27                 # how much room behind a thing a crouching figure needs to every side, in heights
CELL = 4


class At(NamedTuple):
    x: float
    y: float
    out: float = 0.0           # how far off the wall, in its own lengths
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0          # radians, + to the left
    size: float = 0.1          # its height, in half widths of the picture
    behind: object = None      # the thing it makes for, or hides behind
    shown: float = 1.0
    look: object = "viewer"    # or a place (x, y)
    pose: str = "hover"
    much: float = 1.0
    light: float = 1.0
    before: object = None      # the n of the one thing it stands in front of; None: all things hide it


class Spot(NamedTuple):
    """A place to hide, and the edge one looks out over. All in half widths, y up."""
    n: int                     # the thing; hiding.NOWHERE: beyond the border of the surfaces
    x: float
    y: float
    nx: float                  # the way out
    ny: float
    cx: float                  # where one crouches
    cy: float
    cover: float               # how far what hides reaches from there, to every side
    room: float                # how far one can fly straight out


class Touch(NamedTuple):
    thing: int
    x: float
    y: float
    how: str                   # land, brush
    much: float
    who: str
    age: float


# ------------------------------------------------------------------ places to hide

def air(cover):
    """bool, a cell of CELL px each: open wall with room to fly in, not the small gaps between the legs of a table."""
    import cv2
    _, part, stats, _ = cv2.connectedComponentsWithStats((cover.dist[CELL // 2::CELL, CELL // 2::CELL] >= 0).astype(np.uint8), connectivity=4)
    big = stats[:, 4] >= 0.04 * max(stats[1:, 4].max() if len(stats) > 1 else 0, 1)
    big[0] = False
    return big[part]


def spots(cover, most=240):
    """All along the edges of what hides: enough behind to crouch, enough before to fly out."""
    import cv2
    w, h = cover.output
    half, pad = w / 2.0, 44
    hidden = np.pad(cover.dist[CELL // 2::CELL, CELL // 2::CELL] < 0, pad, constant_values=True).astype(np.uint8)
    label = np.pad(cover.label[CELL // 2::CELL, CELL // 2::CELL], pad, constant_values=255)
    deep = cv2.distanceTransform(hidden, cv2.DIST_L2, 5)
    free = cv2.distanceTransform(1 - hidden, cv2.DIST_L2, 5)
    soft = cv2.GaussianBlur(free - deep, (0, 0), 2.5)
    gy, gx = np.gradient(soft)
    airy = np.pad(air(cover), pad)
    curves, _ = cv2.findContours(1 - hidden, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    pts = [c[::4, 0].astype(float) for c in curves if len(c) >= 12]
    if not pts:
        return ()
    e = np.concatenate(pts)
    at = lambda a, p: a[np.clip(np.rint(p[..., 1]).astype(int), 0, a.shape[0] - 1), np.clip(np.rint(p[..., 0]).astype(int), 0, a.shape[1] - 1)]
    n = np.stack([at(gx, e), at(gy, e)], 1)
    n /= np.maximum(np.hypot(*n.T), 1e-6)[:, None]
    steps = np.arange(1, 42)
    inn = e[:, None] - n[:, None] * steps[None, :, None]
    here = np.cumprod(at(hidden, inn[:, 0:]) | (steps < 2), axis=1) > 0
    much = np.where(here, at(deep, inn), 0)
    k = np.argmax(much >= 0.97 * much.max(1, keepdims=True), axis=1)                 # not deeper than it has to be
    rows = np.arange(len(e))
    c, r = inn[rows, k], much[rows, k]
    out = e[:, None] + n[:, None] * np.arange(2, 90)[None, :, None]
    run = np.cumprod(at(hidden, out) == 0, axis=1).sum(1)
    whose = at(label, inn[rows, np.minimum(k, 2)])
    ok = np.nonzero((r * CELL >= 9) & (run >= 9) & at(airy, out[:, 0]))[0]
    order = ok[np.argsort(-(np.minimum(r[ok] * CELL, 60) + 0.1 * run[ok] + 20 * (whose[ok] != 255)))]
    got, taken = [], np.zeros(hidden.shape, bool)
    px = lambda p: ((p - pad + 0.5) * CELL)
    for i in order:
        x, y = int(e[i, 0]), int(e[i, 1])
        if taken[y, x]:
            continue
        taken[max(y - 7, 0):y + 8, max(x - 7, 0):x + 8] = True
        (ex, ey), (cx, cy) = px(e[i]), px(c[i])
        i_, j_ = min(max(int(ex), 0), w - 1), min(max(int(ey), 0), h - 1)
        if whose[i] != 255 or 0 < ex < w and 0 < ey < h:                              # from cells to the true edge
            d = float(cover.dist[j_, i_])
            if abs(d) < 12:
                ex, ey = ex - n[i, 0] * d, ey - n[i, 1] * d
        got.append(Spot(int(whose[i]), float(ex - half) / half, float(h / 2 - ey) / half, float(n[i, 0]), -float(n[i, 1]), float(cx - half) / half, float(h / 2 - cy) / half, float(r[i]) * CELL / half, float(run[i]) * CELL / half))
        if len(got) >= most:
            break
    return tuple(got)


class Seat(NamedTuple):
    n: int
    x: float
    y: float
    room: float                # free height above it
    dark: bool = False         # it throws back little light: nothing is drawn on it


def seats(cover):
    """Where one can sit: edges that face up with air above them."""
    w, h = cover.output
    half, out = w / 2.0, []
    for p in cover.things.perches(26.0):
        if p.ny > -0.8 or p.room < 13:                                                # y runs down here: up is below 0
            continue
        up = 0
        for k in range(1, 40):
            y = int(p.y - 6 * k)
            if y < 0 or cover.dist[y, min(max(int(p.x), 0), w - 1)] < 0:
                break
            up = 6 * k
        if up >= 40:
            out.append(Seat(p.n, (p.x - half) / half, (h / 2 - p.y) / half, up / half, cover.things.all[p.n - 1].dark > 0.6))
    return tuple(out)


def places(cover):
    return dict(spots=spots(cover), seats=seats(cover), air=air(cover))


# ------------------------------------------------------------------ what one can do

def _s(u, a=0.0, b=1.0):
    u = min(max((u - a) / (b - a), 0.0), 1.0)
    return u * u * (3 - 2 * u)


def _mix(a, b, k):
    return a + (b - a) * k


def lean(to):
    """How far one leans to look round this edge, radians, + to the right."""
    return min(max(math.atan2(to.nx, to.ny), -1.0), 1.0) * 0.72


def gate(to, size, far=0.85):
    """The place in the open just before a hiding place."""
    return to.x + to.nx * far * size, to.y + to.ny * far * size


def rest(u, frm, to, seed=0):
    """It crouches behind the thing. Its light breathes a little round the edges."""
    k = _s(u, 0, 0.1)
    return frm._replace(x=_mix(frm.x, to.cx, k), y=_mix(frm.y, to.cy, k), roll=_mix(frm.roll, 0, k), pose="hide", much=1.0, light=0.10 + 0.05 * math.sin(u * 19), shown=0.0 if u > 0.12 else 1.0, behind=to.n, before=None, look="viewer")


def peek(u, frm, to, seed=0):
    """First the eyes come over the edge, then the whole head; it looks to both sides and at the audience, and is gone again."""
    s, a = frm.size, lean(to)
    k = 0.50 * _s(u, 0.06, 0.16) + 0.50 * _s(u, 0.26, 0.36) - _s(u, 0.88, 0.99)
    reach = -0.34 + k * (0.34 + 0.115)                                                # of the head's middle from the edge
    side = 0.03 * math.sin(u * 9 + seed) * s * k
    hx, hy = to.x + to.nx * reach * s - to.ny * side, to.y + to.ny * reach * s + to.nx * side
    turn = 1 if (seed & 1) else -1
    look = "viewer" if u < 0.40 or u > 0.66 else (hx + (turn if u < 0.53 else -turn) * 2 * s, hy + 0.3 * s)
    waves = seed % 3 == 0 and 0.66 < u < 0.88
    k0 = _s(u, 0, 0.02)
    return frm._replace(x=_mix(frm.x, hx - math.sin(a) * HEAD * s, k0), y=_mix(frm.y, hy - math.cos(a) * HEAD * s, k0), roll=-a, pose="peekwave" if waves else "peek", much=1.0, light=0.12 + 0.88 * _s(k, 0.0, 0.9), shown=1.0, look=look, behind=to.n, before=None)


def caught(u, frm, to, seed=0):
    """It looks out and away, sees that it is seen, stands stock-still, is gone at once; then only the eyes come back."""
    s, a = frm.size, lean(to)
    k = _s(u, 0.08, 0.28) - _s(u, 0.50, 0.535) + 0.42 * _s(u, 0.68, 0.78) - 0.42 * _s(u, 0.93, 0.99)
    reach = -0.34 + k * (0.34 + 0.115)
    hx, hy = to.x + to.nx * reach * s, to.y + to.ny * reach * s
    side = 1 if to.nx >= 0 else -1
    k0 = _s(u, 0, 0.02)
    return frm._replace(x=_mix(frm.x, hx - math.sin(a) * HEAD * s, k0), y=_mix(frm.y, hy - math.cos(a) * HEAD * s, k0), roll=-a, pose="peek" if u < 0.40 else "duck", much=1.0, light=0.12 + 0.88 * _s(k, 0.0, 0.6), shown=1.0,
                        look=(hx + side * 3 * s, hy + 0.6 * s) if u < 0.36 else "viewer", behind=to.n, before=None)


def follow(u, frm, to, seed=0):
    """After another one. to: where that one was a moment ago."""
    k = _s(u, 0, 0.12)
    return frm._replace(x=_mix(frm.x, to[0], k), y=_mix(frm.y, to[1], k), roll=0.0, pose="fly", much=1.0, light=1.0, shown=1.0, look=None, behind=None)


def hands(u, frm, to, seed=0):
    """Two take hands and dance up and down. to: (x, y, side) with x, y the middle between them and side -1 or 1."""
    s, k = frm.size, _s(u, 0, 0.15)
    sway = math.sin(math.pi * u) * math.sin(4 * math.pi * u)
    return frm._replace(x=_mix(frm.x, to[0] + to[2] * 0.31 * s + 0.35 * s * sway, k), y=_mix(frm.y, to[1] + 0.16 * s * math.sin(math.pi * u) * abs(math.sin(5 * math.pi * u)) + to[2] * 0.06 * s * sway, k), roll=-0.16 * sway, pose="handl" if to[2] > 0 else "handr",
                        much=1.0, light=1.0, shown=1.0, look="viewer" if u > 0.55 else (to[0], to[1] + HEAD * s), behind=None)


def whisper(u, frm, to, seed=0):
    """One tells the other a secret; the one that listens laughs at the end. to: as for hands; -1 tells it."""
    s, k, tells = frm.size, _s(u, 0, 0.15), to[2] < 0
    laughs = _s(u, 0.72, 0.78) * (1 - _s(u, 0.94, 1.0))
    return frm._replace(x=_mix(frm.x, to[0] + to[2] * (0.155 if u < 0.72 else 0.22) * s, k), y=_mix(frm.y, to[1] + (0.02 if tells else 0.0) * s + laughs * 0.05 * s * math.sin(u * 95), k), roll=(-0.10 if tells else 0.10) * k, yaw=(0.75 if tells else 0.15) * k * (1 - laughs),
                        pose="whisper" if tells and u < 0.72 else "listen", much=1.0, light=1.0, shown=1.0, look="viewer" if u > 0.72 or not tells else (to[0] + 0.2 * s, to[1] + HEAD * s), behind=None)


def slip_out(u, frm, to, seed=0):
    """Out over the edge into the open."""
    gx, gy = gate(to, frm.size)
    k = _s(u, 0.0, 1.0) ** 1.3
    return frm._replace(x=_mix(frm.x, gx, k), y=_mix(frm.y, gy + 0.15 * frm.size, k), roll=frm.roll * (1 - k), pose="peek" if u < 0.25 else "fly", light=_mix(frm.light, 1.0, _s(u, 0, 0.5)), shown=1.0, look="viewer" if u < 0.4 else None, behind=to.n, before=None)


def _goal(to, size):
    return gate(to, size) if isinstance(to, Spot) else (to.x, to.y + 1.15 * size) if isinstance(to, Seat) else (to[0], to[1])


@functools.lru_cache(256)
def _bows(seed):
    r = random.Random(seed)
    return r.uniform(0.16, 0.34) * r.choice((-1, 1)), r.uniform(-0.16, 0.16), r.uniform(0, 1)


def curve(u, a, b, seed):
    """A fluttering way from a to b: a bow, a smaller one against it, never quite even."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    bow, bow2, uneven = _bows(seed)
    k = _s(u)
    k = k + 0.035 * math.sin(4 * math.pi * k + uneven) * math.sin(math.pi * u)
    side = bow * math.sin(math.pi * k) + bow2 * math.sin(2 * math.pi * k)
    lift = 0.05 * math.sin(math.pi * k) * math.hypot(dx, dy)
    return a[0] + dx * k - dy * side, a[1] + dy * k + dx * side + lift


def fly(u, frm, to, seed=0):
    """Across the wall to the place before something, or to a point (x, y)."""
    x, y = curve(u, (frm.x, frm.y), _goal(to, frm.size), seed)
    return frm._replace(x=x, y=y, roll=frm.roll * (1 - _s(u, 0, 0.2)), pose="fly", much=1.0, light=1.0, shown=1.0, look=None)


def dart(u, frm, to, seed=0):
    """A quick hop to a point."""
    k = 1 - (1 - min(max(u, 0), 1)) ** 3
    return frm._replace(x=_mix(frm.x, to[0], k), y=_mix(frm.y, to[1], k), pose="dart" if u < 0.55 else "hover", much=1.0, light=1.0, shown=1.0, look=None if u < 0.5 else "viewer")


def hover(u, frm, to=None, seed=0):
    """It stays in the air, looks at the audience, and sometimes waves."""
    f, s = math.sin(math.pi * u), frm.size
    waves = seed % 5 < 2 and 0.25 < u < 0.80
    return frm._replace(x=frm.x + 0.22 * s * f * math.sin(u * 7 + seed), y=frm.y + 0.13 * s * f * math.sin(u * 11), roll=frm.roll * (1 - _s(u, 0, 0.3)), pose="wave" if waves else "hover", much=1.0, light=1.0, shown=1.0, look="viewer")


def _up(seat):
    """The height of the hip above the edge. On a leaf, which swallows light and turns it green, it sits with its knees drawn up, all of it above the edge; elsewhere the legs hang over."""
    return 0.115 if seat.dark else 0.045


def land(u, frm, to, seed=0):
    """Down onto an edge."""
    k, s = _s(u, 0, 0.85), frm.size
    return frm._replace(x=_mix(frm.x, to.x, _s(u, 0, 0.6)), y=_mix(frm.y, to.y + _up(to) * s, k), roll=0.0, pose="hover" if u < 0.55 else "perch" if to.dark else "sit", much=1.0, light=1.0, shown=1.0, look="viewer", before=None if to.dark else to.n)


def sit(u, frm, to, seed=0):
    """It swings its legs and looks about."""
    look = "viewer" if math.sin(u * 8 + seed) > -0.2 else (frm.x + (1 if seed & 1 else -1) * 3 * frm.size, frm.y + 0.4 * frm.size)
    return frm._replace(pose="perch" if to.dark else "sit", much=1.0, look=look, before=None if to.dark else to.n)


def sleep(u, frm, to, seed=0):
    """Curled up on the edge; its light goes down and breathes."""
    k = _s(u, 0, 0.10) - _s(u, 0.93, 1.0)
    return frm._replace(y=to.y + _mix(_up(to), 0.115 if to.dark else 0.062, k) * frm.size, pose="sleep" if 0.03 < u < 0.95 else "perch" if to.dark else "sit", light=1.0 - 0.62 * k + 0.08 * k * math.sin(u * 40), look="viewer", before=None if to.dark else to.n)


def hide(u, frm, to, seed=0):
    """A look back at the audience, then quickly behind the thing."""
    s = frm.size
    gx, gy = gate(to, s, 0.8)
    if u < 0.42:
        k = _s(u, 0, 0.42)
        return frm._replace(x=_mix(frm.x, gx, k), y=_mix(frm.y, gy, k), pose="hover", light=1.0, shown=1.0, look="viewer", behind=to.n)
    k = _s(u, 0.42, 0.90)
    return frm._replace(x=_mix(gx, to.cx, k), y=_mix(gy, to.cy, k), roll=lean(to) * 0.8 * math.sin(math.pi * k), pose="fly" if u < 0.62 else "hide", light=1.0 - 0.88 * _s(u, 0.55, 0.95), shown=1.0, look=None, behind=to.n, before=None)


def whirl(u, frm, to, seed=0):
    """Round and round a point, all of them together."""
    dx, dy = frm.x - to[0], (frm.y - to[1]) / 0.7
    r0, a0 = max(math.hypot(dx, dy), 1e-6), math.atan2(dy, dx)
    r = _mix(r0, 1.5 * frm.size, _s(u, 0, 0.35)) + 1.1 * frm.size * _s(u, 0.75, 1.0)
    a = a0 + 2 * math.pi * 2.0 * (u + 0.25 * u * u) / 1.25
    return frm._replace(x=to[0] + r * math.cos(a), y=to[1] + 0.7 * r * math.sin(a), pose="fly", light=1.0, shown=1.0, look=None)


def tip(u, frm, to, seed=0):
    """It stands on a fingertip that is held out, and goes with it. to: where that fingertip is now."""
    k = _s(u, 0, 0.22)
    return frm._replace(x=_mix(frm.x, to[0], k), y=_mix(frm.y, to[1] + 0.53 * frm.size, k), roll=0.0, pose="hover" if u < 0.2 else "wave" if seed % 2 and 0.5 < u < 0.75 else "stand", much=1.0, light=1.0, shown=1.0, look="viewer", behind=None)


def wait(u, frm, to, seed=0):
    """It stays where it is, in the air, until another one has come."""
    return frm._replace(roll=frm.roll * (1 - _s(u, 0, 0.3)), pose="hover", much=1.0, light=1.0, shown=1.0, look="viewer")


ACTS = dict(wait=wait, caught=caught, follow=follow, hands=hands, whisper=whisper, tip=tip, rest=rest, peek=peek, slip_out=slip_out, fly=fly, dart=dart, hover=hover, land=land, sit=sit, sleep=sleep, hide=hide, whirl=whirl)
AIR = ("fly", "dart", "hover", "wave", "handl", "handr", "whisper", "listen")
D.POSES.setdefault("peekwave", dict(D.POSES["peek"], rup=1.9, rfwd=0.2, rup2=2.7, rfwd2=0.2))
_REST = (0.0,) * (4 * (D.ROW - 2) - len(D.JOINTS))       # fills the last number of the joints
_ROWS = {k: [float(v) for v in D.pose(k)] for k in D.POSES}      # lists: for so few numbers they are quicker than arrays


# ------------------------------------------------------------------ upright for whoever watches

class Upright:
    """How a figure must be drawn at each place so that the viewer sees it upright and in its true form: 2 x 2 from its own lengths (y up) to the output's pixels (y down)."""
    COLS, ROWS = 33, 19

    def __init__(self, space, output):
        from .blocks import on_walls
        from .facing import pixels
        w, h = output
        gx, gy = np.meshgrid((np.arange(self.COLS)) / (self.COLS - 1) * w, np.arange(self.ROWS) / (self.ROWS - 1) * h)
        px = np.stack([gx.ravel(), gy.ravel()], 1)
        plain = np.tile(np.float64([[1, 0], [0, -1]]), (len(px), 1, 1))
        try:
            X, _ = on_walls(space.g, px)
            d = 0.02 * float(np.linalg.norm(space.g.middle - space.eye))
            across = np.cross(X - space.eye, space.up)                 # it stands as a real one would: along the true vertical, facing the viewer
            across /= np.maximum(np.linalg.norm(across, axis=1), 1e-9)[:, None]
            col = [(pixels(space, X + d * v) - pixels(space, X - d * v)) * (w, h) / (2 * d) for v in (across, space.up)]
            J = np.stack(col, -1)
            det = np.abs(np.linalg.det(J))
            mid = np.nanmedian(det)
            size = np.sqrt(det / mid)[:, None, None]
            J = J / math.sqrt(mid) * np.clip(size, 0.75, 1.3) / size            # as large as on the middle wall, within what a leaf can hide
            bad = ~np.isfinite(J).all((1, 2)) | (np.nan_to_num(det / mid) < 0.2) | (np.nan_to_num(det / mid) > 5) | (np.nan_to_num(J[:, 1, 1]) > -0.2)
            J[bad] = plain[bad]
        except (ValueError, ZeroDivisionError, np.linalg.LinAlgError):
            J = plain
        self.J, self.flat = J.reshape(self.ROWS, self.COLS, 2, 2), J.reshape(-1, 4).tolist()
        self.k = ((self.COLS - 1) / w, (self.ROWS - 1) / h)

    def at(self, x, y):
        """The four numbers, row by row, at the nearest place that was worked out."""
        return self.flat[min(max(int(y * self.k[1] + 0.5), 0), self.ROWS - 1) * self.COLS + min(max(int(x * self.k[0] + 0.5), 0), self.COLS - 1)]


# ------------------------------------------------------------------ their life

_GLOW = ((1.0, 0.70, 0.36), (0.70, 1.0, 0.62), (0.66, 0.80, 1.0), (1.0, 0.62, 0.28))
_NEON = ((1.0, 0.25, 0.72), (0.10, 1.0, 0.80), (0.35, 0.62, 1.0), (1.0, 0.62, 0.10))


def hue(h):
    c = [0.5 + 0.5 * math.cos(6.28318531 * (h + k)) for k in (0.0, 0.33, 0.67)]
    lo, hi = min(c), max(c)
    return tuple((x - lo) / max(hi - lo, 1e-3) for x in c)


class Fairy:
    def __init__(self, num, rng, guest=False):
        self.num, self.guest, self.look = num, guest, num % len(D.LOOKS)
        self.size = 0.0                                                # half widths
        self.at, self.frm, self.spot = None, None, None                # the goal of this moment, the same when the act began, where it hides
        self.legs, self.leg, self.t = [], None, 0.0
        self.X = self.Y = self.vx = self.vy = 0.0                      # where it is drawn, px, and px a second
        self.row = list(_ROWS["hide"])
        self.sway, self.J, self.front, self.clear = [0.0, 0.0], None, 0, 0.0
        self.shown, self.light, self.wings, self.phase, self.blink = 0.0, 0.0, 0.0, rng.uniform(0, 9), rng.uniform(1, 4)
        self.trace = collections.deque(maxlen=70)                      # (when, x, y) of late: for one that follows it
        self.finger = -1                                               # the fingertip of the neon hands it stands on
        self.wished = False                                            # somebody asked for what it does now
        self.leaving, self.tint = False, (1.0, 1.0, 1.0)

    @property
    def pos(self):
        return np.array((self.X, self.Y))

    @property
    def hidden(self):
        return self.shown < 0.05 if self.leg is None else self.leg[0] == "rest"

    @property
    def doing(self):
        return self.leg[0] if self.leg else "rest" if self.shown < 0.05 else "turns"      # between two acts


class Life:

    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.all, self.t, self.made = [], 0.0, 0
        self.cover, self.spots, self.seats, self.air, self.output = None, (), (), None, (1920, 1080)
        self.loud, self.quick, self._kick, self._since, self._drop, self._play = 0.0, 0.0, 0.0, 9.0, 9.0, 0.0
        self.sparks, self.made, self._last = np.zeros((D.SPARKS, 12), np.float32), 0, -9.0      # a ring of them, see fairy_draw.Sparks; how many there ever were; when the last one goes out
        self.touches, self._outs = [], {}
        self.tips = None                                               # a callable: [(x px, y px, nx, ny, steady, hand), ...], the fingertips of the neon hands
        self.away = (0.0, 0.0)                                         # where the viewer stands, seen from the projector: on that side of a thing its shadow shows
        self._calm = self.neon = False

    # ---------------- places
    def places(self, cover, more):
        """A new mapping. Whoever is hidden looks for a new place unseen; whoever is out goes on and makes for one that is there."""
        if self.cover is not None and cover.output != self.output:      # another size of picture: where they are goes along
            kx, ky = cover.output[0] / self.output[0], cover.output[1] / self.output[1]
            for f in self.all:
                f.X, f.Y, f.vx, f.vy = f.X * kx, f.Y * ky, f.vx * kx, f.vy * ky
            self._last = -9.0
            self.sparks[:, 10] = -99.0
        self._outs.clear()
        self.cover, self.output = cover, cover.output
        self.spots, self.seats, self.air = more["spots"], more["seats"], more["air"]
        for f in self.all:
            if f.hidden:
                f.legs, f.leg, f.spot = [], None, None
            else:
                f.legs = []
                if f.doing not in ("fly", "hover", "dart", "whirl"):
                    f.leg = None if f.doing in ("peek", "caught") else ("hover", 0.8, None, f.num)
                    f.frm, f.t = f.at, 0.0
                    if f.leg is None:
                        f.spot = None

    def px(self, x, y):
        w, h = self.output
        return x * w / 2 + w / 2, h / 2 - y * w / 2

    def dist(self, x, y):
        """px to the nearest edge at a place in half widths, and whose it is."""
        X, Y = self.px(x, y)
        w, h = self.output
        if not (0 <= X < w and 0 <= Y < h):
            return -9.0, 255
        return float(self.cover.dist[int(Y), int(X)]), int(self.cover.label[int(Y), int(X)])

    def fit(self, wish):
        """The height, in half widths, that at least three places behind things can hide; a wish of 110 px is not pressed below half."""
        got = sorted((s.cover for s in self.spots if s.n != 255), reverse=True)
        s = wish / (self.output[0] / 2)
        return s if len(got) < 3 else min(s, max(got[2] / COVERED, 0.45 * s))

    def lookouts(self, size):
        """For every spot, 0..5: does the thing still hide hip and legs while the head looks out into the open? Worked out once for a size."""
        key = round(size, 3)
        if key not in self._outs:
            if len(self._outs) > 24:
                self._outs.clear()
            got = []
            for s in self.spots:
                a = lean(s)
                hx, hy = s.x + s.nx * 0.115 * size, s.y + s.ny * 0.115 * size
                hid = sum(self.dist(hx - math.sin(a) * k * size + dx * size, hy - math.cos(a) * k * size)[0] < 0 for k, dx in ((HEAD, -0.09), (HEAD, 0.09), (0.60, -0.05), (0.60, 0.05), (0.78, 0.0)))
                seen = sum(self.dist(hx + dx * size, hy + dy * size)[0] > 0 for dx, dy in ((0, 0), (0.07, 0.03), (-0.07, 0.03), (0, 0.13), (0.2, 0.2), (-0.2, 0.2)))
                got.append(min(hid, seen))                             # and is the head in the open, not in a narrow gap
            self._outs[key] = got
        return self._outs[key]

    def choose(self, f, near=None, n=None, peeks=False, far=False, last=None):
        """A place to hide that is big enough: near a place, or away from it, on thing n if one is named."""
        best, much = None, -1e9
        things = sum(s.n != 255 for s in self.spots) >= 3
        used = [g.spot for g in self.all if g is not f and g.spot is not None]
        outs = self.lookouts(f.size) if peeks else None
        for i, s in enumerate(self.spots):
            if n is not None and s.n != n:
                continue
            v = self.rng.uniform(0, 1.0)
            if s.cover < COVERED * f.size:
                v -= 3.0 + 4 * (1 - s.cover / (COVERED * f.size))
            if s.n != 255 and not (self._lit(gate(s, f.size)[0], f.size) and self._lit(s.x, f.size)):
                v -= 3.0
            if s.room < 1.1 * f.size:
                v -= 2.0
            if s.n == 255 and things:                                  # the borders are for when there is nothing better
                v -= 12.0                                              # the border of the light is no edge that anybody else can see
            if peeks and s.ny < -0.35:                                 # nobody looks out head down
                v -= 4.0
            if peeks:                                                  # legs that show beside a leaf give the game away
                v -= 0.9 * max(5 - outs[i], 0)
            if s.n != 255:                                             # on the side where the thing's shadow shows, one would leave the light before reaching the leaf
                v -= 0.8 * (s.nx * self.away[0] + s.ny * self.away[1])
            if any(abs(s.cx - g.cx) + abs(s.cy - g.cy) < 0.7 * f.size for g in used):
                v -= 1.5
            if last is not None and abs(s.x - last.x) + abs(s.y - last.y) < 1.2 * f.size:
                v -= 0.8
            if near is not None:
                d = math.hypot(s.x - near[0], s.y - near[1])
                v += (min(d, 0.9) * 1.5 if far else -d * 3.0)
            if v > much:
                best, much = s, v
        return best

    def open_place(self, f, at, wide=3.0, clear=0):
        """A point in the open round here where the whole figure is free, above a wall. clear: free of this thing above all."""
        best, much = at, -1e9
        for k in range(14):
            a, r = self.rng.uniform(0, 2 * math.pi), self.rng.uniform(0.0 if k else 0.0, wide) * f.size
            p = (at[0] + r * math.cos(a), at[1] + 0.7 * r * math.sin(a))
            q = (min(max(p[0], -1 + f.size), 1 - f.size), min(max(p[1], -self.aspect + 0.7 * f.size), self.aspect - 0.6 * f.size))
            d = self.dist(*q)[0] / (self.output[0] / 2)
            v = min(d / f.size, 0.9) * 3 - 0.25 * math.hypot(q[0] - at[0], q[1] - at[1]) / f.size - sum(1.2 for g in self.all if g is not f and g.at and math.hypot(g.at.x - q[0], g.at.y - q[1]) < f.size)
            X, Y = self.px(*q)
            if not self.air[min(max(int(Y / CELL), 0), self.air.shape[0] - 1), min(max(int(X / CELL), 0), self.air.shape[1] - 1)]:
                v -= 5
            if clear:
                v += 4 * min(self._from(clear, *self.px(*q)) / (self.output[0] / 2) / f.size, 0.7)
            if v > much:
                best, much = q, v
        return best

    @property
    def aspect(self):
        return self.output[1] / self.output[0]

    # ---------------- plans
    def _speed(self, f, a, b):
        """Seconds a flight takes: quicker when the music is loud."""
        return max(math.hypot(b[0] - a[0], b[1] - a[1]) / f.size / (2.6 + 1.6 * self.excited), 0.7)

    def _seed(self):
        return self.rng.randrange(1 << 16)

    def _way(self, f, a, to):
        """The number of a flight that keeps to the walls: of a few, the one that leaves them least."""
        b, best, least = _goal(to, f.size), 0, 1e9
        for _ in range(5):
            seed, out = self._seed(), 0.0
            for k in range(1, 8):
                d, n = self.dist(*curve(k / 8, a, b, seed))
                out += 1.0 if n == 255 and d < 0.35 * f.size * self.output[0] / 2 else 0.15 if d < 0 else 0.0
            if out < least:
                best, least = seed, out
            if out == 0:
                break
        return best

    def visit(self, f, shy, stay=None):
        """From one hiding place to the next, with what happens between."""
        r, legs = self.rng, []
        s = f.spot
        if s.ny >= -0.35 and self.lookouts(f.size)[self.spots.index(s)] >= 4:
            if stay is None and r.random() < 0.22:
                return [("caught", 4.6, s, 0), ("rest", self._rest(shy) * 0.6, s, 0)]
            legs.append(("peek", r.uniform(2.6, 4.2), s, self._seed()))
            if stay is None and r.random() < 0.12 + 0.62 * shy:       # not yet: it goes back, and tries again elsewhere
                return legs + [("rest", self._rest(shy) * 0.5, s, 0)]
        legs.append(("slip_out", 0.6, s, 0))
        x, y = gate(s, f.size)
        seat = None
        if self.seats and stay is None and r.random() < 0.25 + 0.5 * self.values["fairy_front"]:
            seat = self._seat(f, (x, y))
        for _ in range(r.choice((1, 1, 2, 3)) if shy < 0.75 else 1):
            q = self.open_place(f, (x + r.uniform(-7, 7) * f.size, y + r.uniform(-2.5, 3) * f.size))
            legs += [("fly", self._speed(f, (x, y), q), q, self._way(f, (x, y), q)), ("hover", r.uniform(1.0, 2.8), None, self._seed())]
            x, y = q
        if seat is not None:
            legs += self._sitting(f, seat, (x, y), r.uniform(3.5, 8.0), r.random() < 0.3 and self.excited < 0.4)
            x, y = _goal(seat, f.size)
        return legs + self._home(f, (x, y), last=s)

    def _lit(self, x, size):
        """Not so near the side of the projector's picture that a figure would be cut off there, where others see no edge."""
        return abs(x) < 1.0 - 0.55 * size

    def _seat(self, f, at, n=None):
        need = 0.5 * f.size * self.output[0] / 2                       # it comes down from above: there must be air for the whole of it
        taken = [l[2] for g in self.all if g is not f for l in ([g.leg] if g.leg else []) + g.legs if isinstance(l[2], Seat)]
        ok = [p for p in self.seats if self._lit(p.x, f.size) and all(math.hypot(p.x - t.x, p.y - t.y) > 0.8 * f.size for t in taken) and (n is None or p.n == n) and p.room >= 1.0 * f.size and self.dist(*_goal(p, f.size))[0] > need and self.dist(p.x, p.y + 0.55 * f.size)[0] > 0.7 * need]
        return min(ok, key=lambda p: math.hypot(p.x - at[0], p.y - at[1]) * self.rng.uniform(0.6, 1.6)) if ok else None

    def _sitting(self, f, seat, at, long_, sleeps=False):
        up = _goal(seat, f.size)
        return [("fly", self._speed(f, at, up), seat, self._way(f, at, seat)), ("land", 1.0, seat, 0), ("sit", long_, seat, self._seed())] + ([("sleep", 2.2 * long_, seat, 0), ("sit", 1.4, seat, 2)] if sleeps else []) + [("fly", 0.9, up, 3)]

    def _home(self, f, at, n=None, last=None):
        s = self.choose(f, at, n=n, far=True, last=last) or f.spot
        if s is None:
            return []
        return [("fly", self._speed(f, at, gate(s, f.size)), s, self._way(f, at, s)), ("hide", 1.35, s, 0), ("rest", self._rest(self.values["fairy_shy"]), s, 0)]

    def _rest(self, shy):
        return self.rng.uniform(0.6, 1.4) * _mix(1.2, 9.0, shy) * (1.0 + 1.6 * self.excited)

    # ---------------- what is asked for
    def perform(self, wish, n=None, to=None):
        """One act now. n: the thing it begins at, to: the thing it ends at (numbers of stage.mapping.things). Gives the fairy, or None when there is no place for it."""
        if not self.spots:
            return None
        if wish == "hide":
            for f in self.all:
                self._flee(f)
            return self.all[0] if self.all else None
        if wish in GAMES:
            while sum(f.at is not None and not f.front and not f.leaving and not f.wished and f.doing in ("hover", "fly", "rest") for f in self.all) < 2 and len(self.all) < MOST:
                g = self._new(guest=True)
                self._put(g, self.choose(g, n=n, peeks=True) or self.choose(g, peeks=True))
                g.leg, g.frm, g.t = ("rest", 1.0, g.spot, 0), g.at, 0.0
            f = self._two(wish)
            for g in self.all:
                g.wished = g.wished or f is not None and any(l[0] in (*GAMES, "follow") for l in g.legs)
            return f
        if wish == "whirl":
            return self._whirl() or self.perform("cross")              # one alone cannot
        out = [f for f in self.all if not f.hidden and f.doing in ("hover", "fly") and not f.leaving and not f.wished]
        if wish in ("wave", "land", "sleep") and out and n is None and wish == "wave":
            f = out[0]
            f.wished = True
            self._go(f, [("hover", 2.6, None, 5)] + self._home(f, (f.at.x, f.at.y)))
            return f
        f = next((f for f in self.all if f.hidden and f.at is not None and not f.leaving and not f.wished), None)
        if f is None:
            if len(self.all) >= MOST:
                return None
            f = self._new(guest=True)
        f.wished = True
        s = self.choose(f, n=n, peeks=True) or self.choose(f, peeks=True)
        if n is not None and s is not None and self.lookouts(f.size)[self.spots.index(s)] < 4:         # nobody could be seen there: the next edge that is good for it
            s = self.choose(f, (s.x, s.y), peeks=True)
        self._put(f, s)
        legs = [("caught", 4.6, s, 0) if wish == "caught" else ("peek", 3.0, s, 0 if wish in ("wave", "peek") else 1)]
        if wish in ("cross", "land", "sleep"):
            at = gate(s, f.size)
            legs.append(("slip_out", 0.6, s, 0))
            if wish == "cross":
                legs += self._home(f, at, n=to, last=s) if to is not None and any(p.n == to for p in self.spots) else self._home(f, at, last=s)
            else:
                seat = self._seat(f, at, n) or self._seat(f, at)
                if seat is not None:
                    legs += self._sitting(f, seat, at, 4.0, wish == "sleep")
                    at = _goal(seat, f.size)
                legs += self._home(f, at, last=s)
        else:
            legs.append(("rest", self._rest(0.5), s, 0))
        self._go(f, legs)
        return f

    def _go(self, f, legs):
        f.legs, f.leg = list(legs), None

    def _put(self, f, s):
        """An unseen one is somewhere else at once."""
        if s is None:
            return
        f.spot = s
        f.at = At(s.cx, s.cy, size=f.size, pose="hide", light=0.0, shown=0.0, behind=s.n)
        (f.X, f.Y), f.vx, f.vy, f.front, f.shown = self.px(s.cx, s.cy), 0.0, 0.0, 0, 0.0

    def _flee(self, f):
        """To the nearest place that hides it, quickly."""
        if f.hidden or f.at is None:
            return
        if f.doing in ("peek", "caught"):
            s = f.spot
            self._go(f, [("rest", self._rest(0.6), s, 0)])
            return
        s = self.choose(f, (f.at.x, f.at.y)) or f.spot
        at = (f.at.x, f.at.y)
        self._go(f, self._free(f) + [("fly", max(0.45 * self._speed(f, at, gate(s, f.size)), 0.45), s, self._seed()), ("hide", 0.8, s, 0), ("rest", self._rest(1.0), s, 0)])

    def _free(self, f):
        """What stands before a thing comes clear of it first, or it could not go behind it."""
        if not f.front:
            return []
        q = self.open_place(f, (f.at.x, f.at.y + 0.9 * f.size), 2.0)
        return [("fly", 0.55, q, 1)]

    def _two(self, game, a=None):
        """Two play with each other: those that are out, or two that come out for it."""
        ok = lambda f: f.at is not None and not f.front and not f.leaving and not f.wished and f.doing in ("hover", "fly", "rest")
        some = sorted((f for f in self.all if ok(f) and f is not a), key=lambda f: (f.hidden, self.rng.random()))
        pair = ([a] if a is not None else []) + some
        if len(pair) < 2:
            return None
        pair = pair[:2]
        free = [f for f in pair if not f.hidden]
        c = (sum(f.at.x for f in free) / len(free), sum(f.at.y for f in free) / len(free)) if free else gate(pair[0].spot or self.spots[0], pair[0].size, 1.6)
        c = self.open_place(pair[0], c, 2.0)
        apart = dict(hands=0.31, whisper=0.16).get(game, 0.5)
        pair.sort(key=lambda f: f.at.x)
        ways = []
        for f, side in zip(pair, (-1, 1)):
            q, legs, at = (c[0] + side * apart * f.size, c[1]), [], (f.at.x, f.at.y)
            if f.hidden:
                if f.spot is None:
                    return None
                legs, at = [("slip_out", 0.6, f.spot, 0)], gate(f.spot, f.size)
            legs.append(("fly", self._speed(f, at, q), q, self._way(f, at, q)))
            ways.append((f, side, q, legs))
        late = max(sum(l[1] for l in w[3]) for w in ways) + 0.35
        for f, side, q, legs in ways:
            legs.append(("wait", late - sum(l[1] for l in legs), q, 1))
        if game == "chase":
            (a, _, qa, la), (b, _, qb, lb) = ways if self.rng.random() < 0.5 else ways[::-1]
            at, way = qa, []
            for _ in range(3):
                q = self.open_place(a, (at[0] + self.rng.uniform(-6, 6) * a.size, at[1] + self.rng.uniform(-2.5, 2.5) * a.size), 1.0)
                way.append(("fly", max(0.62 * self._speed(a, at, q), 0.6), q, self._way(a, at, q)))
                at = q
            long_ = sum(l[1] for l in way)
            la += way + [("hover", 1.4, None, 5)]
            last = (at[0] - 0.6 * a.size, at[1])
            lb += [("follow", long_ + 0.5, a, 0), ("fly", 0.6, last, 1), ("hover", 2.0, None, 5)]
            ends = {id(a): at, id(b): last}
        else:
            for f, side, q, legs in ways:
                legs.append((game, 4.2 if game == "hands" else 3.8, (*c, side), 0))
            ends = {id(f): q for f, _, q, _ in ways}
        for f, side, q, legs in ways:
            self._go(f, legs + self._home(f, ends[id(f)]))
        self._play = 0.0
        return pair[0]

    def _whirl(self):
        out = [f for f in self.all if not f.hidden and f.doing not in ("peek", "caught") and not f.front]
        if len(out) < 2:
            return None
        c = self.open_place(out[0], (sum(f.at.x for f in out) / len(out), sum(f.at.y for f in out) / len(out)), 1.5)
        for f in out:
            self._go(f, [("whirl", 3.4, c, 0)] + self._home(f, c))
        return out[0]

    def _new(self, guest=False):
        f = Fairy(self.made, self.rng, guest)
        self.made += 1
        f.size = self.fit(self.values["fairy_size"]) * (0.92 + 0.16 * ((f.num * 0.618) % 1.0))
        self.all.append(f)
        return f

    # ---------------- one frame
    values = dict(DEFAULTS)

    @property
    def excited(self):
        return min(self.loud * 2 * self.values["fairy_music"], 1.0)

    def frame(self, dt, values, sig=None, calm=False):
        self.values, self._calm = values, calm
        self.t += dt
        self.touches = [t._replace(age=t.age + dt) for t in self.touches if t.age < 1.5]
        if self.cover is None or not self.spots:
            self.all = []
            return
        self._music(dt, sig or {})
        want = int(round(values["fairy_count"])) if values["fairy_on"] > 0.02 else 0
        mine = [f for f in self.all if not f.guest]
        for f in mine[want:]:
            f.leaving = True
        for f in mine[:want]:
            f.leaving = False
        for _ in range(want - len(mine)):
            self._new()
        for f in list(self.all):
            f.tint = hue(values["fairy_colour"]) if values["fairy_colour"] > 0.004 else (_NEON if self.neon else _GLOW)[f.look]
            if f.leaving and not f.hidden and f.doing not in ("hide",) and not any(l[0] == "hide" and l[1] < 1.0 for l in f.legs):
                self._flee(f)
            self._step(f, dt)
            if f.hidden and f.shown < 0.02 and (f.leaving or f.guest and not f.legs):
                self.all.remove(f)

    def _music(self, dt, sig):
        get = lambda k: min(max(float(sig.get(k) or 0.0), 0.0), 1.0)
        level, kick = get("level"), get("kick")
        self.loud += (level - self.loud) * (1 - math.exp(-dt / 4.0))
        self.quick += (level - self.quick) * (1 - math.exp(-dt / 0.25))
        self._since, self._drop, self._play = self._since + dt, self._drop + dt, self._play + dt
        hit, self._kick = kick > 0.5 >= self._kick, kick
        if self._play > 9.0 + 14.0 * self.values["fairy_shy"] and sum(f.doing == "hover" and not f.front and not f.leaving for f in self.all) >= 2:
            self._two(self.rng.choice(GAMES))
        much = self.values["fairy_music"]
        if much <= 0.02 or not hit:
            return
        if self.quick - self.loud > 0.30 and self._drop > 8.0:         # suddenly loud
            self._drop = 0.0
            if self.rng.random() < 0.5 and self._whirl() is not None and sum(f.doing == "rest" for f in self.all) < len(self.all) - 1:
                return
            for f in self.all:
                self._flee(f)
        elif self._since > (2.4 if self._calm else 1.1):
            out = [f for f in self.all if f.doing == "hover" and not f.leaving]
            if out and self.rng.random() < 0.7 * much:
                f, self._since = self.rng.choice(out), 0.0
                q = self.open_place(f, (f.at.x + self.rng.choice((-1.6, 1.6)) * f.size, f.at.y + self.rng.uniform(-0.5, 1.0) * f.size), 0.8)
                rest_ = f.legs
                self._go(f, [("dart", 0.55, q, 0), ("hover", 1.2, None, self._seed())] + rest_)

    def _tip(self, f, start=False):
        """Where the fingertip is that this one stands on, or could stand on: held still, pointing up, in the open."""
        half, got = self.output[0] / 2, []
        for i, (x, y, nx, ny, steady, hand) in enumerate(self.tips() if self.tips else ()):
            p = ((x - half) / half, (self.output[1] / 2 - y) / half)
            if start and steady > 0.6 and ny < -0.5 and self.dist(p[0], p[1] + 0.5 * f.size)[0] > 0:
                got.append((math.hypot(p[0] - f.at.x, p[1] - f.at.y), i, p))
            elif not start and i == f.finger and steady > 0.25:
                return p
        if not got:
            return None
        _, f.finger, p = min(got)
        return p

    def _begin(self, f):
        """The next act of its plan; when that has run out, a new plan."""
        if not f.legs:
            f.wished = False
            if f.spot is None or f.at is None or f.hidden:
                s = self.choose(f, peeks=True, last=f.spot)
                if f.at is None or f.hidden and f.shown < 0.05:
                    if not f.guest:
                        f.size = self.fit(self.values["fairy_size"]) * (0.92 + 0.16 * ((f.num * 0.618) % 1.0))
                    first = f.at is None
                    self._put(f, s)
                    f.legs = [("rest", self.rng.uniform(0.2, 1.0) + 0.9 * (f.num % 7) * (0.5 + self.values["fairy_shy"]), s, 0)] if first and not f.guest else [] if f.guest else self.visit(f, self.values["fairy_shy"])
                else:
                    f.legs = self._home(f, (f.at.x, f.at.y))
            else:
                f.legs = self._home(f, (f.at.x, f.at.y))
        if not f.legs:
            f.legs = [("rest", 1.0, f.spot, 0)]
        if self.tips and f.doing == "hover" and not f.front and not f.leaving and f.at is not None and self.rng.random() < 0.5 and self._tip(f, True) is not None:
            f.legs[:0] = [("tip", self.rng.uniform(4.0, 7.0), None, self._seed()), ("hover", 0.8, None, 1)]
        name, long_, to, seed = f.legs.pop(0)
        x, y = f.at.x, f.at.y
        if name in ("hide", "rest", "peek", "caught", "slip_out") and f.front:   # never dives behind what it is drawn before: clear of it first
            f.legs[:0] = [(name, long_, to, seed)]
            f.leg = ("fly", 0.7, self.open_place(f, (x, y + 0.5 * f.size), 2.5 + 2 * self.rng.random(), f.front), 1)
        elif name == "land" and self._from(to.n, *self.px(x, y)) < 0.45 * f.size * self.output[0] / 2:
            f.leg = ("hover", 0.6, None, 1)                            # not free above that edge: it does not sit down
            f.legs = [l for l in f.legs if l[0] not in ("sit", "sleep")]
        else:
            f.leg = (name, long_, to, seed)
            if name == "fly":
                self._before(f, to, seed)
        if f.leg[0] in ("hide", "rest", "peek", "caught") and isinstance(f.leg[2], Spot):
            f.spot = f.leg[2]
        f.frm, f.t = f.at._replace(size=f.size), 0.0

    def _from(self, n, X, Y):
        """px from thing n to a place, 0 on it."""
        e = self.cover.things.edge(X, Y, n) if 0 < n <= len(self.cover.things.all) else None
        return 1e9 if e is None else max(e[4], 0.0)

    def _before(self, f, to, seed):
        """Now and then the way leads before a thing instead of behind it: only when it is free of it at both ends."""
        if f.front or self.rng.random() > self.values["fairy_front"]:
            return
        a, b, half = (f.at.x, f.at.y), _goal(to, f.size), self.output[0] / 2
        need = 0.62 * f.size * half
        here = ((f.X - half) / half, (self.output[1] / 2 - f.Y) / half)      # where it is drawn is a little behind where it wants to be
        if min(self.dist(*q)[0] for q in (a, b, here)) < need:
            return
        for k in range(1, 20):
            d, n = self.dist(*curve(k / 20, a, b, seed))
            if d < 0 and n not in (0, 255):
                f.front = n
                return

    def _step(self, f, dt):
        if f.leg is None:
            self._begin(f)
        f.t += dt
        while f.t >= f.leg[1]:
            left = f.t - f.leg[1]
            if f.leg[0] not in ("tip", "follow"):                      # those go with somebody: they end where they are
                f.at = ACTS[f.leg[0]](1.0, f.frm, f.leg[2], f.leg[3])
            if f.leg[0] == "rest" and not f.legs and (f.leaving or f.guest):
                f.t = f.leg[1] - 1e-3
                break
            if f.leg[0] == "land":
                x, y = self.px(f.leg[2].x, f.leg[2].y)
                self.touches.append(Touch(f.leg[2].n, x, y, "land", 0.6, "fairy", 0.0))
            self._begin(f)
            f.t = min(left, 0.05)
        name, long_, to, seed = f.leg
        if name == "tip":
            to = self._tip(f)
            if to is None:                                             # the hand is gone, or it moves too fast to stand on
                self._go(f, [("hover", 1.0, None, self._seed())] + self._home(f, (f.at.x, f.at.y)))
                self._begin(f)
                name, long_, to, seed = f.leg
        elif name == "follow":
            g, to = to, None
            old = [p for p in g.trace if p[0] <= self.t - 0.42]
            to = old[-1][1:] if old and not g.hidden else (f.at.x, f.at.y)
        a = f.at = ACTS[name](f.t / long_, f.frm, to, seed)
        f.trace.append((self.t, a.x, a.y))
        half = self.output[0] / 2
        S = f.size * half
        gx, gy = self.px(a.x, a.y)
        air = a.pose in AIR
        if a.before:
            f.front = a.before
        if air:                                                        # it is never quite still in the air
            gx, gy = gx + S * 0.045 * math.sin(self.t * 3.1 + f.phase), gy + S * 0.045 * math.sin(self.t * 4.7 + 2 * f.phase)
        w = 40.0 if name == "caught" else 17.0 if name in ("dart", "hide", "sit", "peek", "hands", "whisper", "follow") else 10.0
        e = math.exp(-w * dt)                                          # a spring that does not swing over
        ox, oy = f.X - gx, f.Y - gy
        kx, ky = f.vx + w * ox, f.vy + w * oy
        f.X, f.Y = gx + (ox + kx * dt) * e, gy + (oy + ky * dt) * e
        f.vx, f.vy = (f.vx - w * dt * kx) * e, (f.vy - w * dt * ky) * e
        d, whose = self.dist((f.X - half) / half, (self.output[1] / 2 - f.Y) / half)
        if f.front and name not in ("land", "sit", "sleep") and self._from(f.front, f.X, f.Y) > 0.52 * S:
            f.front = 0                                                # free of it again
        ease = lambda v, g, s: v + (g - v) * (1 - math.exp(-dt / s))
        f.shown = ease(f.shown, a.shown, 0.035 if a.shown > f.shown else 0.10)      # it is all there before anything of it is seen
        f.light = ease(f.light, a.light * (0.85 + 0.35 * self.quick * self.values["fairy_music"]), 0.8 if self._calm else 0.22)
        f.clear = ease(f.clear, 1.0 if f.front or name in ("land", "sit", "sleep") or d > 0.45 * S and name not in ("hide", "slip_out", "peek", "caught", "rest") else 0.0, 0.25)
        f.sway = [ease(f.sway[0], min(max(-f.vx / S * 0.030, -0.09), 0.09), 0.16), ease(f.sway[1], min(max(f.vy / S * 0.022, -0.06), 0.08), 0.16)]
        f.wings = ease(f.wings, (1.0 if air else 0.25 if a.pose in ("sit", "perch") else 0.06) * (0.55 if self._calm else 1.0), 0.2)
        self._joints(f, a, S, dt)
        if f.shown > 0.5 and (d > 0 or f.front) and name != "rest":
            self._shed(f, S, dt, name)

    def _joints(self, f, a, S, dt):
        """The body goes over to the pose; what moves within a pose is laid on it."""
        J, t = D.AT, self.t + f.phase
        q = list(_ROWS[a.pose]) if a.much >= 1 else [float(v) for v in D.pose(a.pose, a.much)]
        vx, half = f.vx / S, self.output[0] / 2
        way = math.tanh(vx / 1.8) * (1.15 if a.pose in ("fly", "dart") else 0.4) if a.pose in AIR else 0.0
        head = 0.0
        if a.look == "viewer":
            way *= 0.4
            head = -0.8 * way
        elif a.look is None:
            head = -0.45 * way                                         # even in flight the face stays readable
        else:
            to = math.atan2(a.look[0] - (f.X - half) / half, 1.2 * f.size)
            head, way = min(max(to, -0.85), 0.85), way + 0.25 * to
        fast = min(math.hypot(f.vx, f.vy) / S / 3.0, 1.0)
        if a.pose in ("fly", "dart"):
            q[J["pitch"]] *= 0.35 + 0.65 * fast
        q[J["yaw"]] += way + a.yaw
        q[J["hyaw"]] += head
        q[J["roll"]] += a.roll - math.tanh(vx / 5.0) * (0.75 if a.pose in ("fly", "dart") else 0.25)
        q[J["pitch"]] += a.pitch
        if a.pose in ("wave", "peekwave"):
            q[J["rup2"]] += 0.42 * math.sin(t * 8.5)
        elif a.pose == "sit":
            for i, k in enumerate(("lknee", "rknee")):
                q[J[k]] += 0.42 * math.sin(t * 3.3 + 2.4 * i) - 0.15
            q[J["hroll"]] += 0.12 * math.sin(t * 1.1)
        elif a.pose in ("hover", "fly"):
            q[J["lknee"]] += 0.16 * math.sin(t * 3.9)
            q[J["rknee"]] += 0.16 * math.sin(t * 3.9 + 1.7)
            q[J["lup2"]] += 0.12 * math.sin(t * 2.7)
            q[J["rup2"]] += 0.12 * math.sin(t * 2.7 + 1.0)
        k = 1 - math.exp(-dt / (0.075 if a.pose in ("wave", "peekwave", "sit", "dart") else 0.13))
        f.row = [v + (g - v) * k for v, g in zip(f.row, q)]
        f.blink -= dt
        if f.blink < -0.13:
            f.blink = self.rng.uniform(1.8, 5.0)
        if f.blink < 0:
            f.row[J["blink"]] = 1.0

    # ---------------- sparks
    def _shed(self, f, S, dt, name):
        fast = math.hypot(f.vx, f.vy) / S
        much = dt * (6.0 + 34.0 * min(fast, 4.0)) * (0.4 if name in ("sit", "sleep", "peek") else 1.0)
        many = int(much) + (self.rng.random() < much % 1.0)
        for k in range(min(many, 9)):
            u = [self.rng.uniform(-1, 1) for _ in range(6)]
            life, size, light, vx, vy = 1.1 + 1.9 * abs(u[2] * u[5]) + 0.8 * abs(u[0]), (1.0 + 0.9 * abs(u[2])) * min(max(S / 105.0, 0.7), 1.6), 0.55 + 0.45 * abs(u[3]), f.vx * 0.10 + u[4] * 0.10 * S, f.vy * 0.10 + u[5] * 0.10 * S
            if k % 3 == 0 and fast > 0.4:                              # between the sparks a veil of soft light, which draws the way it came
                life, size, light, vx, vy = 1.5, 0.045 * S * (1 + 0.5 * abs(u[2])), 0.13, f.vx * 0.04, f.vy * 0.04
            self.sparks[self.made % D.SPARKS] = (f.X + u[0] * 0.13 * S, f.Y + (u[1] * 0.16 - 0.05) * S, size, f.front, *f.tint, light, vx, vy, self.t, life)
            self.made, self._last = self.made + 1, max(self._last, self.t + life)

    @property
    def glitter(self):
        """Is any spark still alight?"""
        return self.t < self._last

    # ---------------- for the painter
    def picture(self, up, neon=False):
        """(figures, sparks) for fairy_draw.Painter.draw, or (None, None) when nothing is to be seen. up: Upright."""
        v = self.values
        seen = [f for f in self.all if f.at is not None and (f.shown > 0.01 or f.light > 0.01)]
        dots = D.Sparks(self.sparks, self.made, self.t, v["fairy_light"]) if self.glitter else None
        if not seen:
            return None, dots
        half, style, t, k, rows = self.output[0] / 2, 1.0 if neon else 0.0, self.t % 4096.0, min(v["fairy_light"], 1.0), []
        for i, f in enumerate(seen[:D.Painter.MOST]):
            S = f.size * half
            j = [x * S for x in up.at(f.X, f.Y)]
            f.J = J = j if f.J is None else [a + (b - a) * 0.2 for a, b in zip(f.J, j)]             # round a corner between two walls it goes over softly
            r = 1.7 * S
            rows.append((f.X + J[1] * D.BREAST, f.Y + J[3] * D.BREAST, r, 0.0, 0.0, -r, f.light * v["fairy_light"], 0.0, 0.0, 0.55 * f.shown, *f.tint, f.clear,        # its light: see fairy_draw.pack
                         f.X, f.Y, *J, f.shown * k, f.front, i, style, *f.tint, 0.0, *f.row, *_REST, t, f.wings, *f.sway, f.look, f.num % 64, 0.0, 0.0))
        return np.array(rows, np.float32), dots


# ------------------------------------------------------------------ what the engine and the windows ask

class State:
    """One for the whole Stage: stage.mapping.outputs.MappingStore.fairies."""

    def __init__(self, seed=None, threaded=True):
        self.values = dict(DEFAULTS)
        self.life = Life(seed)
        self.covers = Covers(threaded, also=places)
        self.level, self.neon, self.lean, self.hot = 1.0, False, "", False
        self.wishes, self._beat, self._up, self._bar, self._phrase = [], None, None, 4, 16
        self._held, self._finder = 1.0, None

    @property
    def on(self):
        """Is there anything to work out?"""
        return self.showing or not self.lean and bool(self.wishes)

    @property
    def showing(self):
        """Is there anything to draw?"""
        return not self.lean and (self.values["fairy_on"] > 0.02 or bool(self.life.all) or self.hot)

    def things(self, room, sset):
        """The mapping's things: from the finder everybody shares; without any surface from one of our own, because others then look at another set."""
        if sset.surfaces:
            return room.things.want(sset)
        if self._finder is None:
            from .things import Finder
            self._finder = Finder()
        return self._finder.want(sset)

    def frame(self, values, dt, things=None, choices=None, sig=None, space=None, output=None, neon=False, level=1.0, dark=False, frozen=False, limiter=False, beat=None, bar=4, phrase=None, away=(0.0, 0.0), tips=None):
        """Once a frame, by the engine. things: what the shared finder has, a function that gives it; it is asked only while there are fairies."""
        if frozen:                                                     # a freeze holds all of the picture, its brightness too; a blackout is still black
            self.level, self._beat = 0.0 if dark else self._held, beat
            return
        for k in NAMES:
            x = values.get(k)
            if isinstance(x, (int, float)) and math.isfinite(x):
                self.values[k] = float(x)
        self._held = min(max(float(level), 0.0), 1.0)
        self.level = 0.0 if dark else self._held
        self.neon = self.values["fairy_look"] > 1.5 or self.values["fairy_look"] < 0.5 and neon
        self._bar = max(int(bar or 4), 1)
        self._phrase = max(int(phrase or 4 * self._bar), 1)
        if not self.on:
            self._beat = beat
            return
        got = things() if callable(things) else things
        cover, more = self.covers.want(got, choices or {})
        if cover is not None and cover is not self.life.cover:
            self.life.places(cover, more)
        elif cover is None and self.covers.error:                       # nobody knows the edges any more: nothing may be drawn over them
            self.life.cover = None
        space = space() if callable(space) else space
        if space is not None and output is not None and (self._up is None or self._up[0] is not space or self._up[1] != tuple(output)):
            self._up = (space, tuple(output), Upright(space, output))
        self.life.away, self.life.tips, self.life.neon = away, tips, self.neon
        self._due(beat, dt)
        self._beat = beat
        self.life.frame(min(max(float(dt), 0.0), 0.1), self.values, sig, limiter)
        self.hot = self.life.glitter

    # ---------------- one act that somebody asks for
    def ask(self, act, at=None, to=None, when="now"):
        """act: one of WISHES. at, to: things by name, number or words ("the big leaf"). when: one of WHEN. ValueError says what is wrong."""
        if act not in WISHES:
            raise ValueError(f"a fairy can {', '.join(WISHES)}")
        if when not in WHEN:
            raise ValueError(f"when is one of {', '.join(WHEN)}")
        if self.lean:
            raise ValueError("no fairies in Lean Mode")
        for what in (at, to):
            if what is not None and (isinstance(what, bool) or not isinstance(what, (int, str)) or len(str(what)) > 60):
                raise ValueError("a thing is named by its name, its number or a few words")
        things = self.life.cover.things if self.life.cover is not None else None
        if things is not None:
            for what in (at, to):
                if what is not None and self._n(things, what) is None:
                    raise ValueError(f"no thing here is called {str(what)[:40]!r}: " + (", ".join(t.name or str(t.id) for t in things.items[:20]) or "nothing is mapped that could hide a fairy"))
        if len(self.wishes) >= 8:
            raise ValueError("eight wishes wait already")
        self.wishes.append(dict(act=act, at=at, to=to, when=when, since=None, age=0.0))

    @staticmethod
    def _n(things, what):
        t = things.named(what)
        return t.n if t is not None and t.hides else None

    def _due(self, beat, dt):
        """Wishes whose moment has come. Without a beat clock, or with one that stands still, they come anyway; a wish made before the mapping is worked out waits for it, but not for ever."""
        for w in self.wishes:
            w["age"] += dt
        if not self.wishes:
            return
        if self.life.cover is None:
            self.wishes = [w for w in self.wishes if w["age"] < PATIENCE]
            return
        self.life.values = self.values
        rest_ = []
        for w in self.wishes:
            long_ = dict(now=0, beat=1, bar=self._bar, phrase=self._phrase).get(w["when"], 4 * self._bar)
            if w["since"] is None:
                w["since"] = beat
            if long_ and beat is not None and math.floor(beat / long_) == math.floor(w["since"] / long_) and w["age"] < PATIENCE:
                rest_.append(w)
                continue
            things = self.life.cover.things
            n, to = (self._n(things, w[k]) if w[k] is not None else None for k in ("at", "to"))
            self.life.perform(w["act"], n, to)
        self.wishes = rest_

    def picture(self, output):
        """What the painter needs now. The same for every window that asks within a frame."""
        if self.life.cover is None or self.life.cover.output != tuple(output):
            return None
        if self._up is None or self._up[1] != tuple(output):
            from . import blocks as B, facing
            self._up = (None, tuple(output), Upright(facing.Space(B.flat(tuple(output))), output))
        return self.life.picture(self._up[2], self.neon)

    def words(self):
        """One line for whoever steers the show."""
        if not self.on:
            return ""
        if self.covers.error:
            return "fairies: cannot work out the mapping: " + self.covers.error
        names = {t.n: t.name or f"thing {t.id}" for t in self.life.cover.things.all} if self.life.cover is not None else {}
        what = dict(caught="is caught peeking behind", rest="hidden behind", peek="looks out from behind", hide="hides behind", land="sits down on", sit="sits on", sleep="sleeps on")
        out = []
        for f in self.life.all:
            n = f.leg[2].n if f.leg and isinstance(f.leg[2], (Spot, Seat)) else None
            out.append(f"one {what[f.doing]} {names.get(n, 'the border')}" if f.doing in what else f"one {dict(chase='flies', follow='chases another', hands='takes hands with another', whisper='whispers with another', whirl='whirls', tip='stands on a fingertip').get(f.doing, 'flies')}")
        return "fairies: " + ("; ".join(out) or "none out yet")
