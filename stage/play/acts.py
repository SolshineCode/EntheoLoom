"""What figures do. An act is a pure function of its progress: no clock, no chance, no drawing.

    fn(u, a, s, big) -> At          u: 0..1; a: the At it began from; s: the Spot (None when the act needs no thing); big: the figure's size in half widths

One more act is one more function here, or in a file of its own that uses `act(...)`; the panel, the sentences and the AI's manual know it at once.
A figure's file (stage/play/figures) may bring acts that only it can do (`only`): a hand plucks, a wisp does not."""
import math
from typing import NamedTuple

from .at import At, ease, hump, ramp


class Act(NamedTuple):
    fn: object
    label: str                 # on a button: "Peek out from behind"
    words: str                 # in a sentence: "peeks out from behind"
    target: bool               # needs a thing
    likes: tuple               # kinds of things it suits, the best first
    beats: float
    touches: tuple             # ((u, how, much), ...): when it touches its thing
    only: tuple                # figures that can do it; () all
    group: str = ""            # under this heading in lists, after the others
    then: str = ""             # what the show does with it, on the wall only: "next" launches the next column behind a wall of blocks (engine._figures_out)


ALL = {}


def act(name, label, words, likes=("any",), beats=4.0, touches=(), only=(), target=True, then="", group=""):
    def put(fn):
        ALL[name] = Act(fn, label, words, target, tuple(likes), float(beats), tuple(touches), tuple(only), group, then)
        return fn
    return put


def of(kind):
    """The acts a kind of figure can do."""
    from . import figures
    return {k: a for k, a in ALL.items() if (not a.only or kind in a.only) and k not in figures.ALL[kind].cannot and (not figures.ALL[kind].can or k in figures.ALL[kind].can)}


def _way(a, x, y, u, bow=0.25):
    """On a bow from where it was to a place; it looks where it goes. (x, y, yaw, roll)"""
    k = ease(u)
    dx, dy = x - a.x, y - a.y
    b = math.sin(math.pi * k) * bow * math.hypot(dx, dy)
    speed = math.sin(math.pi * min(max(u, 0.0), 1.0)) * max(-1.0, min(1.0, 4 * dx))
    return a.x + dx * k, a.y + dy * k + b, 0.9 * speed, 0.35 * speed


@act("peek", "Peek out from behind", "peeks out from behind", ("leaf", "plant", "pot", "cloth", "thing"), 6, ((0.30, "brush", 0.5),))
def peek(u, a, s, big):
    if not s.hides:                                                    # nothing can be behind a wall: it comes out of it a little
        return push(u, a, s, big)._replace(pose="peek")
    out = hump(u, 0.24, 0.42, 0.80, 0.96) * (0.78 + 0.22 * ramp(u, 0.50, 0.58))
    k = -0.6 * big + out * 1.35 * big                                  # from inside its outline to well out of it
    x, y, yaw, roll = _way(a, s.ex + s.nx * k, s.ey + s.ny * k, u / 0.22)
    side = 0.6 * math.sin(14.0 * max(u - 0.44, 0.0)) * hump(u, 0.44, 0.5, 0.7, 0.78)      # it looks to the left and to the right
    return At(x, y, 0.0, yaw + side, 0.0, roll + 0.45 * s.nx * out, pose="peek", much=out, light=0.45 + 0.35 * out)


@act("hide", "Hide behind", "hides behind", ("plant", "leaf", "pot", "cloth", "thing"), 4)
def hide(u, a, s, big):
    x, y, yaw, roll = _way(a, s.x, s.y, u)
    if not s.hides:                                                    # into the wall
        return At(x, y, -1.4 * ramp(u, 0.6, 1.0), yaw, 0.0, roll, pose="hide", much=ease(u), light=0.4, shown=1 - ramp(u, 0.7, 1.0))
    small = min(s.w, s.h) / max(1.1 * big, 1e-6)                       # behind something narrow it makes itself small
    return At(x, y, 0.0, yaw, 0.0, roll, size=1.0 + (min(max(small, 0.25), 1.0) - 1.0) * ramp(u, 0.6, 1.0), pose="hide", much=ease(u), light=0.5 - 0.3 * ramp(u, 0.7, 1.0))


@act("fly", "Fly to", "flies to", ("any",), 4)
def fly(u, a, s, big):
    tx, ty = (s.ex + s.nx * big, s.ey + s.ny * big) if s.hides else (s.tx, s.ty)
    x, y, yaw, roll = _way(a, tx, ty, u, 0.35)
    return At(x, y, 0.25 + 0.5 * math.sin(math.pi * ease(u)), yaw, 0.0, roll, pose="fly", much=math.sin(math.pi * u), light=0.7, front=True)


@act("land", "Sit down on", "sits down on", ("ledge", "pot", "leaf", "plant", "thing"), 8, ((0.42, "land", 0.8),))
def land(u, a, s, big):
    x, y, yaw, roll = _way(a, s.tx, s.ty + 0.6 * big, u / 0.42, 0.45)
    after = max(u - 0.42, 0.0)
    dip = 0.12 * big * math.exp(-9 * after) * math.sin(40 * after)
    look = 0.5 * math.sin(9 * max(u - 0.55, 0.0)) * ramp(u, 0.55, 0.62)
    return At(x, y - dip, 0.2, yaw + look, 0.0, roll, before=s.n, front=not s.hides, pose="sit" if u > 0.38 else "fly", much=ramp(u, 0.36, 0.5), light=0.65)


@act("circle", "Fly round", "flies round", ("plant", "pot", "ledge", "thing", "leaf"), 8)
def circle(u, a, s, big):
    turn = 2 * math.tau * u + 0.5 * math.pi
    c, d = math.cos(turn), math.sin(turn)                              # above: it is behind the thing; below: before it
    k = ramp(u, 0.0, 0.14)
    x, y = s.x + (max(s.w, big) + 1.1 * big) * c, s.y + 0.28 * max(s.h, big) * d
    return At(a.x + (x - a.x) * k, a.y + (y - a.y) * k, 0.25 - 0.25 * d, -0.9 * d, 0.0, 0.25 * d, 1.0 - 0.18 * d, front=d < 0, pose="fly", much=1.0, light=0.8)


@act("knock", "Knock on", "knocks on", ("wall", "pot", "ledge", "thing", "cloth"), 4, ((0.42, "knock", 0.8), (0.55, "knock", 0.8), (0.68, "knock", 1.0)))
def knock(u, a, s, big):
    x, y, yaw, roll = _way(a, s.tx, s.ty, u / 0.32)
    hit = sum(math.exp(-((u - t) / 0.03) ** 2) for t in (0.42, 0.55, 0.68))
    return At(x, y, 0.75 * hump(u, 0.2, 0.36, 0.76, 0.95) * (1 - 0.9 * hit), yaw, -0.35 * hit, roll, before=s.n, front=not s.hides, pose="knock", much=hit, light=0.6 + 0.4 * min(hit, 1.0))


@act("push", "Push out of", "pushes out of", ("wall", "cloth", "ceiling"), 8, ((0.12, "press", 1.0),))
def push(u, a, s, big):
    come = ramp(u, 0.12, 0.45) * (1 - ramp(u, 0.86, 1.0))
    strain = 0.05 * math.sin(50 * u) * hump(u, 0.10, 0.16, 0.25, 0.4)
    return At(s.tx + strain * big, s.ty, -1.3 + 2.3 * come, 0.25 * math.sin(6 * u) * come, 0.0, 0.0, 0.75 + 0.45 * come, pose="push", much=come, light=0.4 + 0.6 * come, front=True,
              shown=ramp(u, 0.10, 0.18) * (1 - ramp(u, 0.92, 1.0)))


@act("through", "Break through onto the next scene", "breaks through onto the next scene from", ("wall", "cloth"), 8, ((0.10, "press", 1.0), (0.40, "knock", 1.0)), then="next")
def through(u, a, s, big):
    at = push(min(u, 0.80), a, s, big)
    k = ramp(u, 0.42, 0.80)                                            # it comes on until it is all there is, and is gone with the old scene
    return at._replace(out=at.out + 1.6 * k, size=at.size * (1 + 1.6 * k), roll=0.10 * math.sin(9 * u) * k, light=1.0, shown=at.shown * (1 - ramp(u, 0.86, 1.0)) if u > 0.5 else at.shown)


@act("look", "Look at the audience", "looks at the audience", beats=4, target=False)
def look(u, a, s, big):
    k = hump(u, 0.0, 0.3, 0.75, 1.0)
    return a._replace(yaw=a.yaw * (1 - k), pitch=0.15 * math.sin(12 * u) * k, roll=a.roll * (1 - k) + 0.22 * math.sin(6.0 * u) * k, out=a.out + 0.9 * k, size=a.size + (1.35 - a.size) * k, pose="look", much=k,
                      light=a.light + (1.0 - a.light) * k, shown=a.shown + (1 - a.shown) * k)


@act("gone", "Vanish", "vanishes", beats=2, target=False)
def gone(u, a, s, big):
    k = ease(u)
    return a._replace(shown=a.shown * (1 - k), size=a.size * (1 - 0.5 * k), yaw=a.yaw + 5 * k, pose="fly", much=1.0, light=1.0)
