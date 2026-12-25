"""Liquid, smoke, ripples and "apart and together": everything about them that needs no graphics card. Pure Python.

The four scenes (generators `liquid` and `smoke`, effects `ripples` and `apart`) share a few controls, and any of them can be
driven by a sound, a MIDI note or a player's signal like every other control:

  hit       0..1  a RISE is a hit, as big as the rise. A drum's envelope, a note's velocity or a pad works as it is; it has to
                  fall again before the next hit (one frame is enough). Holding it does nothing more.
  strength  0..1  how hard a hit pushes and how much ink, smoke, wave or scatter it brings.
  where     0..1  the place: 0 low on the left, 0.5 the middle, 1 high on the right (give it the pitch); `x` and `y` shift it.
  stream    0..1  a steady flow from that place for as long as it is up (a held note).
  stir      0..1  how much everything is moved about (loudness, or the player's movement).
  settle    0..1  how soon it comes to rest again.

`Hits` turns the `hit` value into pushes that do not depend on the frame rate, `Governor` steps a scene down on a slow
computer, `TIERS` holds the sizes from rich to cheap. The drawing is in stage.render.flow."""
import math
from collections import namedtuple

CONTROLS = ("hit", "strength", "where", "x", "y", "stream", "stir", "thickness", "color", "settle", "symmetry")
MAX_EVENTS = 6
RISE_MIN = 0.06                  # a rise smaller than this is a tremble, not a hit
CREEP_S = 0.1                    # a control that rises slower than this carries its floor along: a slow swell is no hit
JOIN_S = 0.045                   # a value still rising this soon after a hit belongs to it (a soft attack)
PUSH_S = 0.055                   # a hit's push and ink come in over about this long, never in one frame ...
SWELL_S = 0.22                   # ... and it swells outwards over about this long
FATIGUE_S = 0.6                  # quick hits share: each is smaller while the ones before are still working
MAX_DT = 1.0 / 28.0              # the longest step of the flow; a slower picture takes two of them
MAX_STEPS = 2
GOLDEN = 2.399963229728653       # each hit is turned by the golden angle from the last: no two look alike in a row


def _num(v, default=0.0):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return default
    return float(v)


class Event:
    """One hit at work. `push` and `swell` are what it gives this frame (they add up to `size` over its life)."""
    __slots__ = ("pos", "size", "n", "age", "hue", "_push", "_swell", "push", "swell")

    def __init__(self, pos, size, n, hue=0.0):
        self.pos, self.size, self.n, self.hue, self.age = pos, size, n, hue, 0.0
        self._push = self._swell = size
        self.push = self.swell = 0.0

    @property
    def angle(self):
        return (self.n * GOLDEN) % math.tau

    @property
    def petals(self):
        return 3 + (self.n * 2) % 5                      # 3, 5, 7, 4, 6: the push is a flower with this many jets

    def add(self, more):
        self.size += more
        self._push += more
        self._swell += more

    def step(self, dt):
        self.age += dt
        for name, tau in (("push", PUSH_S), ("swell", SWELL_S)):
            left = getattr(self, "_" + name)
            out = left * (1.0 - math.exp(-dt / tau))
            if left - out < 0.004 * self.size:
                out = left
            setattr(self, name, out)
            setattr(self, "_" + name, left - out)
        return self

    @property
    def over(self):
        return self._push <= 0.0 and self._swell <= 0.0


class Hits:
    """Follows a control that is hit. step() once a frame gives the events at work, each with its share for this frame."""

    def __init__(self):
        self.level, self.tired, self.count, self.events, self.age = 0.0, 0.0, 0, [], 1e9

    def step(self, value, strength, pos, dt, hue=0.0):
        value, dt = min(max(_num(value), 0.0), 1.0), min(max(_num(dt), 0.0), 1.0)
        self.age += dt
        self.level = min(self.level, value)               # the floor the next rise is counted from
        self.tired *= math.exp(-dt / FATIGUE_S)
        rise = value - self.level
        last = self.events[-1] if self.events else None
        same = last is not None and self.age <= JOIN_S        # still on its way up: the same hit, however softly it rises
        if rise > (0.003 if same else RISE_MIN):
            size = rise * max(_num(strength), 0.0)
            self.age = 0.0
            if same:
                last.add(size / (1.0 + self.tired - min(last.size, self.tired)))
            elif size > 0.0:
                self.count += 1
                self.events.append(Event(pos, size / (1.0 + self.tired), self.count, hue))
            if size > 0.0:
                self.tired += size
            self.level = value
        else:
            self.level += rise * (1.0 - math.exp(-dt / CREEP_S))
        for e in self.events[:-MAX_EVENTS]:               # more at once than can be drawn: the oldest are done
            self.events.remove(e)
        now = [e.step(dt) for e in self.events]
        self.events = [e for e in self.events if not e.over]
        return now


def place(where, x, y, aspect):
    """The place of a hit or a stream in the picture's own units (one is half its height, y up)."""
    w = min(max(_num(where, 0.5), 0.0), 1.0) * 2.0 - 1.0
    px = 0.72 * aspect * w + _num(x) * aspect
    py = 0.55 * w + 0.22 * math.sin(math.tau * w) + _num(y)
    return min(max(px, -0.92 * aspect), 0.92 * aspect), min(max(py, -0.92), 0.92)


def fold(p, n):
    """`p` moved into the first mirrored slice of an n-fold mandala (the shaders fold the picture the same way)."""
    n = int(n)
    if n < 2:
        return p
    w = math.tau / n
    a = math.atan2(p[1], p[0])
    a = abs(a - w * math.floor(a / w + 0.5))
    r = math.hypot(*p)
    return r * math.cos(a), r * math.sin(a)


def wildness(tired, stream, stir):
    """0..1: how much is going on. A few hits a second are 0; ten a second, or everything at once, come near 1."""
    x = min(max((tired + 0.55 * stream + 0.55 * stir - 1.0) / 0.8, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


HOLD_S = 0.09                    # the longest exposure (stage.render.flow_glsl HOLD)


def steps(dt):
    """(how many steps, how long each) for a frame of `dt` seconds. A stall is not replayed: the flow just waits."""
    dt = min(max(_num(dt), 0.0), MAX_DT * MAX_STEPS)
    if dt <= 0.0:
        return 0, 0.0
    n = min(max(int(math.ceil(dt / MAX_DT - 1e-6)), 1), MAX_STEPS)
    return n, dt / n


class FixedClock:
    """Whole steps of a fixed length out of any frame rate, and how far it is into the next one (0..1)."""
    MAX = 12

    def __init__(self, step):
        self.step, self.rest = step, 0.0

    def add(self, dt):
        self.rest += min(max(_num(dt), 0.0), 1.0)
        n = int(self.rest / self.step + 1e-6)
        self.rest = max(self.rest - n * self.step, 0.0)
        return min(n, self.MAX), min(self.rest / self.step, 1.0)


# ---------------------------------------------------------------------------------------------------- sizes and cost
# rows of each field (the columns follow the picture's shape), pressure rounds, and how the ink is carried: 0 plain, 1 with the sharp
# (cubic) lookup, 2 also with a smooth lookup of the velocity. The order is the step-down order: one more down each time.
Tier = namedtuple("Tier", "name vel_rows dye_rows light_rows rounds sharp wave_rows pieces")
TIERS = (
    Tier("rich", 256 * 9 // 16, 1080, 216, 14, 2, 288, 1.0),
    Tier("full", 256 * 9 // 16, 720, 180, 12, 2, 216, 1.0),
    Tier("lean", 72, 360, 90, 8, 1, 135, 0.6),
    Tier("lean-light", 54, 270, 68, 6, 1, 108, 0.45),
    Tier("lean-least", 36, 180, 45, 5, 0, 90, 0.3),
)
MAX_LIVE = {True: 3, False: 6}   # how many of these may run at once (Lean, normal)


def first_tier(lean, height):
    """The tier a picture of this height starts on."""
    if lean:
        return 2
    return 0 if height >= 900 else 1 if height >= 480 else 3


def tier_for(lean, height, others):
    """The tier for one more scene beside `others` that already run, or None when there are enough."""
    if others >= MAX_LIVE[bool(lean)]:
        return None
    down = others if lean else others // 2
    return min(first_tier(lean, height) + down, len(TIERS) - 1)


def reads(kind, tier, size):
    """Texture reads a frame, in millions: what the budget is counted in (stage.render.bench_flow measures the time)."""
    t = TIERS[tier]
    a = size[0] / float(size[1])
    px = lambda rows: rows * rows * a / 1e6                                                       # noqa: E731
    dye_rows = min(t.dye_rows, size[1])
    out = size[0] * size[1] / 1e6
    solver = px(t.vel_rows) * (8 + 5 + 5 * t.rounds + 9)
    if kind in ("liquid", "smoke"):
        return solver + px(dye_rows) * {0: 4, 1: 8, 2: 11}[t.sharp] + px(t.light_rows) * 19 + out * (10 if tier >= 3 else 12)
    if kind == "ripples":                                 # about four steps of the water a frame
        return px(t.wave_rows) * (5 * 4 + 5) + out * (7 if tier < 2 else 5)
    return solver * 0.25 + out * 3


class Governor:
    """Steps a scene down when the pictures keep coming late, never up again by itself (that would see-saw)."""

    def __init__(self, target, tier, last=len(TIERS) - 1):
        self.target, self.tier, self.last = target, tier, last
        self.mean, self.late = target, 0.0

    def frame(self, wall):
        wall = min(max(_num(wall, self.target), 0.0), 4.0 * self.target)      # (one long stop is not a slow computer)
        self.mean += (wall - self.mean) * 0.06
        self.late = self.late + wall if self.mean > 1.3 * self.target else 0.0
        if self.late > 2.0 and self.tier < self.last:
            self.tier += 1
            self.mean, self.late = self.target, 0.0
        return self.tier


# ---------------------------------------------------------------------------------------------------- ripples, apart and together
WAVE_SPEED = 1.1                 # the rings run this far a second (half picture heights)
PIECES_MAX = 80                  # rows of pieces at most (a cheaper tier has fewer)


DROP_S = 1.0                     # a drop bobs in the water for so long: that makes a train of two or three wide rings, to be read from across a room


DROP_GAP_S = 0.16                # drops that follow sooner than this fall into the same ring


def drop_push(age):
    return -215.0 * math.sin(math.tau * 2.3 * age + 0.5) * math.exp(-age / 0.32)


def wave_step(rows):
    """The water's fixed step for a grid of so many rows: as long as the waves stay stable (0.6 of a cell a step)."""
    return 0.6 * (2.0 / rows) / WAVE_SPEED


def wave_loss(settle):
    return 0.35 + 5.0 * settle * settle


def ripples_rest(settle):
    """Seconds after the last push until no ring can be seen any more."""
    return min(1.5 + 14.0 / wave_loss(settle), 20.0)


def apart_pull(settle):
    """How fast the picture gathers again (1 / s)."""
    return 1.0 + 5.0 * settle * settle


def apart_drag(settle):
    return 0.9 + 3.0 * settle


def apart_rest(settle):
    """Seconds after the last push until everything is home to a small part of a pixel."""
    return 1.0 + 16.0 / apart_pull(settle) + 4.0 / apart_drag(settle)


# ---------------------------------------------------------------------------------------------------- playing it
def sound_drivers(base, name):
    """Commands that let the sound play a scene: `base` is where its controls are ("clip/0/1/2/gen", "layer/1/fx/0"). The kick
    hits, the brightness of the sound says where, the loudness stirs. Any of them can be swapped for a player's own signal."""
    def cmd(ctl, **spec):
        return dict(cmd="driver_add", path=f"{base}/{ctl}", spec=dict(kind="audio", attack_ms=0.0, release_ms=0.0, **spec))
    out = [cmd("hit", source="rx.kick", mode="range", lo=0.0, hi=1.0),
           cmd("where", source="rx.centroid", mode="range", lo=0.05, hi=0.95),
           cmd("stir", source="rx.energy", mode="add", amount=0.8)]
    if name in ("liquid", "smoke"):
        out.append(cmd("stream", source="rx.mid", mode="add", amount=0.6, floor=0.2))
    return out
