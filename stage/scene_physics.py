"""A 3D scene: up to MAX_MEMBERS models in one box, as spheres that drift and wander, bounce off the frame's walls, get
pushed by kicks, and pass through each other (the default) or bounce off each other: `scene_bounce` is the share of
meetings that bounce, chosen per meeting from the seed, so the same show does the same thing. Pure Python (a few
spheres: faster than numpy). `fades` is the phasing in and out (`scene_phase`): members dissolve in turn with the beat.

Units: frame half heights at the models' distance. The box is ASPECT wide either way, 1 high, DEPTH deep (the drawing
maps x = +-ASPECT to the frame's sides whatever the output's shape). Time is in beats on a fixed grid of
STEPS_PER_BEAT steps from the first `advance`, so the motion depends on the beat, not on how the frames slice it, and
the same beats and kicks give the same positions bit for bit. A stall or a jump forward simulates at most
MAX_CATCHUP steps (it skips the rest); the beat going back holds the members.

The motion is chaotic (a kick one frame later ends up somewhere else after a few seconds): it is one simulation per
playing clip, stepped once per tick by the transport, and the positions travel in the plan, so every output and the
recording show the same thing. See DESIGN.md "3D scenes".
"""
import math
import random

MAX_MEMBERS = 4                  # the model of the cell and up to three more
STEPS_PER_BEAT = 120
MAX_CATCHUP = STEPS_PER_BEAT // 4   # after a stall only a quarter beat is simulated: a long catch-up would lengthen it
ASPECT = 16.0 / 9.0
DEPTH = 0.6
RADIUS = 0.45                    # sphere radius at size 1 (each model's bounding sphere is fitted to it)
RADIUS_MAX = 0.95
DRIFT_MAX = 1.0                  # half heights per beat at scene_drift 1
KICK_MAX = 1.5                   # half heights per beat added by one kick at scene_kick 1
RELAX = 2.0                      # per beat: how fast a member's speed returns to the drift speed after a kick
MAX_KICKS = 4                    # kicks taken in one tick (a counter jump is not a burst of kicks)
WANDER = 0.5                     # radians per beat at most: each member's course turns slowly (rate from the seed), so
#                                  members that pass through each other come apart again instead of travelling merged
LINGER = 2.0                     # beats: two members passing through each other longer than this are steered apart
PART = 0.8                       # half heights per beat per beat: how firmly (they still pass through, then part)
PHASE_BEATS = 8.0                # scene_phase: each member dissolves once in this many beats, in turn
DEFAULTS = dict(size=0.85, scene_bounce=0.0, scene_kick=0.5, scene_drift=0.3, scene_phase=0.0)


def fades(beat, n, amount):
    """How far each of n members is dissolved (0 whole, 1 gone) at `beat` with `scene_phase` = amount: a smooth pulse
    once every PHASE_BEATS beats, staggered so at most one member is past half at a time. A function of the beat only,
    so it loops every PHASE_BEATS beats and the preview shows it too."""
    b, a = _num(beat, None), _num(amount, None)
    n = max(int(n), 1)
    if b is None or a is None or a <= 0.0:
        return [0.0] * n
    a = min(a, 1.0)
    out = []
    for i in range(n):
        c = max(math.cos(2.0 * math.pi * (b / PHASE_BEATS - i / n)), 0.0)
        out.append(a * c ** 4)
    return out


def _num(v, d):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return d
    return f if math.isfinite(f) else d


def radius(size):
    return min(max(_num(size, DEFAULTS["size"]), 0.05) * RADIUS, RADIUS_MAX)


def _lims(r):
    return (max(ASPECT - r, 0.0), max(1.0 - r, 0.0), max(DEPTH - r, 0.0))


def _start(n, seed, r):
    """Positions and headings (unit vectors) of n members: a row across the frame, jittered by the seed."""
    rng = random.Random(int(seed) * 7919 + n)
    lx, ly, lz = _lims(r)
    pos, head = [], []
    for i in range(n):
        x = -ASPECT + (2 * i + 1) * ASPECT / n
        x = min(max(x, -lx), lx)
        y = (rng.random() * 2 - 1) * 0.5 * ly
        z = (rng.random() * 2 - 1) * lz
        pos.append([x, y, z])
        a = rng.random() * 2 * math.pi
        e = (rng.random() * 2 - 1) * 0.3
        head.append([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
    return pos, head


def layout(n, seed, size):
    """Where the members start: [(x, y, z, radius)] (a cued scene in the preview shows this)."""
    r = radius(size)
    pos, _ = _start(max(min(int(n), MAX_MEMBERS), 1), seed, r)
    return [(p[0], p[1], p[2], r) for p in pos]


class SceneSim:
    def __init__(self, n, seed):
        self.n, self.seed = max(min(int(n), MAX_MEMBERS), 1), int(seed)
        self.p, self.head = _start(self.n, self.seed, radius(DEFAULTS["size"]))
        # (the wander rates, meetings and counts are set below)
        self.v = [[0.0, 0.0, 0.0] for _ in range(self.n)]
        self.beat0 = None
        self.steps_done = 0
        self.kick_seen = None
        self.last_beat = None
        self.kicks = 0
        self.r = radius(DEFAULTS["size"])
        rng = random.Random(self.seed * 31337 + self.n)
        rates = [WANDER * (-1.0 + 2.0 * (k + 0.5) / self.n) for k in range(self.n)]   # evenly apart, so no two members
        rng.shuffle(rates)                                                          # keep the same course for long
        self.wander = rates                                                         # radians per beat, each its own
        self.meeting = {}                # (i, j) -> True (this meeting bounces) / False (they pass through) while they overlap
        self.meetings = 0
        self.linger = {}                 # (i, j) -> steps a pass-through meeting has lasted
        self.met = dict(bounced=0, passed=0)

    def advance(self, beat, vals, kick_n=None):
        """Bring the members to `beat` (the clock's beat) with the controls `vals` (size, scene_bounce, scene_kick,
        scene_drift) and the kick counter `kick_n` (audio's kick_n: whole numbers that only grow). Returns the
        placements [(x, y, z, radius)]."""
        vals = vals if isinstance(vals, dict) else {}
        self.r = r = radius(vals.get("size"))
        bounce = min(max(_num(vals.get("scene_bounce"), DEFAULTS["scene_bounce"]), 0.0), 1.0)
        kick = min(max(_num(vals.get("scene_kick"), DEFAULTS["scene_kick"]), 0.0), 1.0)
        drift = min(max(_num(vals.get("scene_drift"), DEFAULTS["scene_drift"]), 0.0), 1.0)
        b = _num(beat, None)
        k = _num(kick_n, None)
        if b is not None and self.beat0 is None:
            self.beat0 = b
        still = b is not None and self.last_beat is not None and b <= self.last_beat    # paused, or the beat went back
        self.last_beat = b if b is not None else self.last_beat
        if k is not None:
            if self.kick_seen is None or k < self.kick_seen:
                self.kick_seen = k
            elif k - self.kick_seen >= 1.0:
                n = min(int(k - self.kick_seen), MAX_KICKS)
                self.kick_seen = k
                if kick > 0.0 and not still:       # no step would slow them: kicks would pile up into a burst
                    for _ in range(n):
                        self._kick(kick * KICK_MAX)
        if b is not None:
            target = math.floor((b - self.beat0) * STEPS_PER_BEAT)
            if target > self.steps_done:
                steps = min(target - self.steps_done, MAX_CATCHUP)
                h = 1.0 / STEPS_PER_BEAT
                for _ in range(steps):
                    self._step(h, r, bounce, drift * DRIFT_MAX)
                self.steps_done = target
            elif target < self.steps_done:
                self.steps_done = target                            # the beat went back: hold
        return self.placements()

    def placements(self):
        return [(p[0], p[1], p[2], self.r) for p in self.p]

    def _kick(self, amount):
        self.kicks += 1
        rng = random.Random(self.seed * 1000003 + self.kicks * 7919)
        for v in self.v:
            a = rng.random() * 2 * math.pi
            e = (rng.random() * 2 - 1) * 0.35
            v[0] += amount * math.cos(a) * math.cos(e)
            v[1] += amount * math.sin(a) * math.cos(e)
            v[2] += amount * math.sin(e)

    def _bounces(self, i, j, bounce):
        """Whether the meeting of i and j that starts now bounces: `bounce` is the share that do, drawn from the seed
        and the meeting's number, so the same beats and kicks give the same choices."""
        self.meetings += 1
        if bounce >= 1.0:
            hit = True
        elif bounce <= 0.0:
            hit = False
        else:
            hit = random.Random(self.seed * 1000003 + self.meetings * 92821 + i * 31 + j).random() < bounce
        self.met["bounced" if hit else "passed"] += 1
        return hit

    def _step(self, h, r, bounce, speed):
        lims = _lims(r)
        relax = min(h * RELAX, 1.0)
        for p, v, hd, w in zip(self.p, self.v, self.head, self.wander):
            if w != 0.0 and WANDER != 0.0:                          # the course turns slowly (about z: across the frame)
                a = w * h * (WANDER / 0.5)
                c, s_ = math.cos(a), math.sin(a)
                v[0], v[1] = c * v[0] - s_ * v[1], s_ * v[0] + c * v[1]
                hd[0], hd[1] = c * hd[0] - s_ * hd[1], s_ * hd[0] + c * hd[1]
            s = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
            if s > 1.0e-9:
                hd[0], hd[1], hd[2] = v[0] / s, v[1] / s, v[2] / s
            if s != speed:
                dv = (speed - s) * relax
                v[0] += hd[0] * dv
                v[1] += hd[1] * dv
                v[2] += hd[2] * dv
            for a in range(3):
                p[a] += v[a] * h
                lim = lims[a]
                if p[a] > lim:
                    p[a], v[a] = lim, -abs(v[a])
                elif p[a] < -lim:
                    p[a], v[a] = -lim, abs(v[a])
        n, rr = self.n, 2.0 * r
        for i in range(n):
            pi, vi = self.p[i], self.v[i]
            for j in range(i + 1, n):
                pj, vj = self.p[j], self.v[j]
                dx, dy, dz = pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2]
                d2 = dx * dx + dy * dy + dz * dz
                if d2 >= rr * rr:
                    self.meeting.pop((i, j), None)                  # apart: the next touch is a new meeting
                    self.linger.pop((i, j), None)
                    continue
                m = self.meeting.get((i, j))
                if m is None:
                    m = self.meeting[(i, j)] = self._bounces(i, j, bounce)
                if not m:                                           # this meeting passes through: after LINGER beats
                    k = self.linger[(i, j)] = self.linger.get((i, j), 0) + 1    # inside each other they part
                    if k > LINGER * STEPS_PER_BEAT and d2 > 1.0e-18:
                        d = math.sqrt(d2)
                        a = PART * h / d
                        for ax, c in enumerate((dx, dy, dz)):
                            vi[ax] -= c * a
                            vj[ax] += c * a
                    continue
                d = math.sqrt(d2)
                if d < 1.0e-9:
                    dx, dy, dz, d = 1.0, 0.0, 0.0, 1.0
                    d0 = 0.0
                else:
                    d0 = d
                nx, ny, nz = dx / d, dy / d, dz / d
                rel = (vj[0] - vi[0]) * nx + (vj[1] - vi[1]) * ny + (vj[2] - vi[2]) * nz
                if rel < 0.0:                                       # closing: equal masses, elastic
                    j_ = -rel
                    vi[0] -= j_ * nx
                    vi[1] -= j_ * ny
                    vi[2] -= j_ * nz
                    vj[0] += j_ * nx
                    vj[1] += j_ * ny
                    vj[2] += j_ * nz
                push = (rr - d0) / 2.0
                for a, c in enumerate((nx, ny, nz)):
                    pi[a] -= c * push
                    pj[a] += c * push
                for p in (pi, pj):                                  # a push never leaves the box
                    for a in range(3):
                        p[a] = min(max(p[a], -lims[a]), lims[a])
