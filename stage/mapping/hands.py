"""Hands that cast spells over the picture: one, or a pair, drawn by stage.mapping.neon as rings and outlines.

One smooth skin over a skeleton. The skin is a sculpture of our own (tools/sculpt_hand.py makes `hand.npz`): it is sent to the graphics card once, and a frame costs 17 small
matrices, which the card bends it with. In cm: a right hand, the wrist at the origin, y towards the fingers, z out of the back of the hand, the thumb at -x.

    skin()     what the graphics card gets: the points and the triangles
    bones      the 17 matrices of a pose
    Hands      what they do, set once a frame. Each hand has its own time, so a pair is alike but never the same. They come out of the wall towards the viewer, drift, let waves run through their
               fingers, gather, and cast on strong beats: the wrist lifts until the palm faces the viewer, the fingers fan open one after the other, and neon's front leaves from the palms.
               Every number follows its goal on a spring, the outer joints later than the inner ones, so nothing jumps and nothing moves in one piece.

THE ONE WAY IN (version 1; this layout is kept). Mudras, a person's own hands seen by a camera, and whatever comes later, say what a hand shall do in the same way:

    Hands.live = None, or a callable live(n), asked once per hand and frame (n: 0 the hand at the left of the picture, 1 the right one). It gives None (free movement) or
                 (goal, hold, arm) or (goal, hold, arm, whole)
    goal         24 numbers, or 25:
                   0-14   the joints, three to a digit from the root outwards, the thumb first, then index to little finger: 0 straight .. 1 closed (up to 1.25: a tight fist)
                   15     spread 0..1    16  the wrist's lift, radians, + the back of the hand towards the arm    17  its lean, radians, + towards the little finger's side
                   18     how far it has come in, 0 in the wall .. 1    19  pushed forwards, 0..1    20  to the right    21  up (small wishes: hundredths of the picture)
                   22     roll of the arm, times ROLL radians, not limited    23  turn, times TURN degrees outwards
                   24     the thumb set against the fingers, 0 beside the palm .. 1 before it (left out: 0)
    hold         0 free .. 1 exactly that; eased by the caller. The springs get stiffer with it, by 1 + 4 * hold
    arm          (pitch, yaw, x, y): radians added to the arm's rise and to its turn outwards; half widths of the picture added to where it leaves the wall, x to the right, y up
    whole        None, or (yaw, pitch, roll, x, y, out): the hand itself as the viewer sees it, whatever the wrist does. yaw outwards, pitch 0 the fingers at the viewer, back up ..
                 pi / 2 fingers up, palm at the viewer; roll about the fingers, + the back outwards. x, y: where the wrist is, half widths from the middle; out: how far it stands
                 out of the wall, in hand lengths
    Hands.cast() from outside goes through neon.Sweeps.cast(): the front leaves with it.
    Hands.play = None, or stage.mapping.handplay.Player: hands that touch real things. Asked when `live` has nothing to say for a hand: play.said(n) gives what live gives, and
                 play.placed(n, b, m, space) -> (m, how surely) lays the drawn fingertip on the thing. That runs in the helper's thread. Hands.fingertips(): where they are now.
    The picture's edge holds for all of them: a hand that would be cut off is moved, and shrunk if that is not enough."""
import functools
import math
from pathlib import Path

import numpy as np

from .facing import _unit, cross, pixels

CONTROLS = (
    ("room_hands",      0.0, 2.0, 0.0, "Hands", "0 none, 1 one hand, 2 a pair; they come out of the wall and reach at the viewer's place"),
    ("room_hand_big",   0.1, 1.2, 0.56, "Hand size", "a hand's length, in half widths of the picture"),
    ("room_hand_reach", 0.0, 1.0, 0.14, "Reach", "how far the wrist stands out from the wall"),
    ("room_hand_apart", 0.0, 1.0, 0.32, "Hands apart", "how far to either side of the middle, or of the 3D shape, they come out"),
    ("room_hand_y",    -1.0, 1.0, 0.0, "Hands low or high", "where they come out"),
    ("room_hand_turn",  0.0, 1.0, 0.0, "Hands turned", "0 they reach at the viewer, 1 along the wall"),
    ("room_hand_life",  0.0, 1.0, 0.6, "Liveliness", "how much they move by themselves, and how strongly they cast"),
)
ROLL, TURN = 0.16, 7.0         # what a step of a goal's roll and turn is: radians, degrees
ARM_END = -26.0                # cm: where the skin of the forearm ends; it is drawn out to ARM_FAR, past the edge of the picture
ARM_FAR = -75.0
LONG = 19.5                    # cm from the wrist to the longest fingertip


def _dir(deg, z=0.0):
    a = math.radians(deg)
    v = np.array([-math.sin(a), math.cos(a), z])
    return v / np.linalg.norm(v)


def _digit(root, lean, more, bones, thick):
    return dict(root=np.array(root, float), lean=lean, more=more, ahead=_dir(lean), bones=bones, thick=thick)


# the knuckle, how it leans at rest and what spreading adds (degrees, + towards the thumb), its three bones, its thickness at the knuckle, the two joints and the tip
DIGITS = (_digit((-2.55, 8.60, 0.10), 5, 12, (4.70, 2.95, 2.45), (0.90, 0.72, 0.58, 0.40)), _digit((-0.55, 8.95, 0.30), 1, 1.5, (5.20, 3.40, 2.60), (0.93, 0.74, 0.60, 0.41)),
          _digit((1.30, 8.40, 0.15), -4, -8, (4.85, 3.20, 2.60), (0.87, 0.69, 0.56, 0.39)), _digit((2.90, 7.50, -0.15), -10, -17, (3.75, 2.40, 2.20), (0.76, 0.60, 0.49, 0.34)))
_T = [np.array((-1.75, 1.7, -0.75))]
for _a, _z, _l in ((40, -0.30, 5.0), (30, -0.30, 3.75), (20, -0.26, 2.75)):
    _T.append(_T[-1] + _dir(_a, _z) * _l)
THUMB = dict(root=_T[0], knuckle=_T[1], joint=_T[2], tip=_T[3], thick=(1.15, 0.98, 0.82, 0.55))


@functools.lru_cache(maxsize=1)
def skin():
    """(points, triangles): float32 rows of place, direction, way along, a number, four bones, how much of each."""
    with np.load(Path(__file__).with_name("hand.npz"), allow_pickle=False) as d:
        p, n, way, b, w, tri = (d[k] for k in ("pos", "nrm", "way", "bones", "weights", "tri"))
    p, way = p.astype(np.float32), way.astype(np.float32)
    far = np.clip((p[:, 1] + 14.0) / (ARM_END + 14.0), 0, 1) ** 2 * (ARM_FAR - ARM_END)      # the arm's last part is drawn out: it leaves the picture
    p[:, 1] += far
    way += far
    n = n.astype(np.float32)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
    return np.concatenate([p, n, way[:, None], np.zeros((len(p), 1), np.float32), b.astype(np.float32), w.astype(np.float32) / 255], 1).astype(np.float32), tri.astype(np.uint32)


_X, _Y, _Z = np.eye(3)
_BACK = np.array([-0.70, 0.0, 0.72])                 # where the thumb's nail looks
_D = (THUMB["knuckle"] - THUMB["root"], THUMB["joint"] - THUMB["knuckle"], THUMB["tip"] - THUMB["joint"])
# every joint turns about an axis that never changes: the wrist's two; the lean of the five digits; the thumb's own turn; then the bends, joint by joint, the thumb first
_AXES = np.array([_X, _Z] + [_Z] * 5 + [_Y] + [np.cross(_D[k], _BACK) if d is None else np.cross(d["ahead"], _Z) for k in range(3) for d in (None, *DIGITS)])
_AXES /= np.linalg.norm(_AXES, axis=1, keepdims=True)
_K = np.array([[[0, -z, y], [z, 0, -x], [-y, x, 0]] for x, y, z in _AXES])
_KK = _K @ _K
_AT = np.array([[THUMB["root"], *(d["root"] for d in DIGITS)], [THUMB["knuckle"], *(d["root"] + d["ahead"] * d["bones"][0] for d in DIGITS)],
                [THUMB["joint"], *(d["root"] + d["ahead"] * (d["bones"][0] + d["bones"][1]) for d in DIGITS)]])      # where they turn: (joint, digit, 3)
_MORE = np.radians([d["more"] for d in DIGITS])


def bones(poses):
    """(hands, 17, 4, 4) for poses (hands, 19; the last may be left out): 15 joints (0 straight .. 1 closed; three to a digit, the thumb first), spread 0..1, the wrist's lift and its lean to the side in
    radians, the thumb's opposition 0..1. The forearm stays where it is. All hands at once: this runs in every frame."""
    q = np.atleast_2d(poses)
    n = len(q)
    j, spread = q[:, :15].reshape(n, 5, 3), q[:, 15:16]
    a = np.empty((n, len(_AXES)))
    a[:, 0:2] = q[:, 16:18]
    a[:, 2:3] = 0.30 * (spread - 0.35)
    a[:, 3:7] = _MORE * (spread - 0.25) * (1 - 0.6 * np.maximum(j[:, 1:, 0], 0))
    a[:, 7] = 0.55 * j[:, 0, 0] - (1.15 * q[:, 18] if q.shape[1] > 18 else 0.0)
    a[:, 8], a[:, 9:13] = -0.45 * j[:, 0, 0], 0.22 - 1.45 * j[:, 1:, 0]
    a[:, 13], a[:, 14:18] = 0.10 - 0.85 * j[:, 0, 1], -0.03 - 1.70 * j[:, 1:, 1]
    a[:, 18], a[:, 19:23] = 0.22 - 1.25 * j[:, 0, 2], 0.05 - 1.15 * j[:, 1:, 2]
    a = a[..., None, None]
    r = np.eye(3) + np.sin(a) * _K + (1 - np.cos(a)) * _KK
    out = np.zeros((n, 17, 4, 4))
    out[:, :, 3, 3] = 1
    out[:, 1, :3, :3] = np.eye(3)
    turn, move = r[:, 0:1] @ r[:, 1:2], np.zeros((n, 1, 3))                # so far: from the straight hand to the bent one
    out[:, 0, :3, :3] = turn[:, 0]
    first = r[:, 2:7].copy()
    first[:, 0] = first[:, 0] @ r[:, 7]
    for k in range(3):
        here = r[:, 8 + 5 * k:13 + 5 * k]
        here = first @ here if k == 0 else here
        move = move + (turn @ (_AT[k] - (here @ _AT[k][..., None])[..., 0])[..., None])[..., 0]
        turn = turn @ here
        out[:, 2 + k::3, :3, :3], out[:, 2 + k::3, :3, 3] = turn, move      # the skin counts them digit by digit
    return out


# the places on a hand that must stay in the picture: (bone, where, how thick it is there), in cm
_KEYS = [(4, THUMB["tip"], 0.6), (3, THUMB["joint"], 0.9), (2, THUMB["knuckle"], 1.1), (0, (-1.6, 1.0, 0.0), 1.2), (0, (2.4, 1.2, -0.3), 1.3)]
for _k, _d in enumerate(DIGITS):
    _l = np.cumsum(_d["bones"])
    _KEYS += [(7 + 3 * _k, _d["root"] + _d["ahead"] * _l[2], 0.5), (6 + 3 * _k, _d["root"] + _d["ahead"] * _l[1], 0.7), (5 + 3 * _k, _d["root"] + _d["ahead"] * _l[0], 0.8), (0, _d["root"], 1.0)]
_KB, _KP, _KR = np.array([k[0] for k in _KEYS]), np.array([[*k[1], 1.0] for k in _KEYS], float), np.array([k[2] for k in _KEYS])
_TB = np.array([4] + [7 + 3 * k for k in range(4)] + [3] + [6 + 3 * k for k in range(4)])      # the five fingertips, then the last joints
_TP = np.array([[*THUMB["tip"], 1.0]] + [[*(d["root"] + d["ahead"] * sum(d["bones"])), 1.0] for d in DIGITS] + [[*THUMB["joint"], 1.0]]
               + [[*(d["root"] + d["ahead"] * sum(d["bones"][:2])), 1.0] for d in DIGITS])
CALM = 0.14                                          # half widths of the picture: how far a hand may have to give way between its rest and a cast
EDGE = 0.012                                         # share of the picture that stays free at its rim


def _straight(m):
    """The nearest turn (or mirrored turn) to a 3 x 3 that is one only nearly."""
    u, _, w = np.linalg.svd(m)
    return u @ w


def _long(v):
    return math.sqrt(float(v @ v))


def _soft(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


REST = np.array([0.30, 0.16, 0.20, 0.27, 0.36])      # how far each digit is closed when nothing happens: they hang a little more towards the little finger
GATHER = np.array([0.62, 0.50, 0.57, 0.62, 0.66])
OPEN = np.array([0.02, 0.04, 0.02, 0.05, 0.10])


def _posed(x):
    """What `bones` needs of a goal's numbers."""
    return np.append(x[:18], x[24])


class _One:
    """One hand: its pose, and where it is. n: 0 the left of the picture, 1 the right."""
    STIFF = np.concatenate([np.tile([13.0, 10.0, 8.0], 5), [9.0, 8.0, 6.0], [2.4, 11.0, 3.0, 3.0, 3.5, 3.0, 9.0]])

    def __init__(self, n):
        self.played = False                                               # nobody else moves it: hand play may
        self.n, self.x, self.speed = n, np.zeros(25), np.zeros(25)        # a goal's numbers, where they are now
        self.hold, self.arm, self.whole, self.told = 0.0, (0.0,) * 4, None, None
        self.x[:15] = np.repeat(REST, 3)
        self.x[15:18] = 0.4, -0.35, 0.0

    @property
    def pose(self):
        return _posed(self.x)

    def goal(self, t, since, want, life, loud, bass):
        n = self.n
        t = t * (0.97 if n else 1.03) + 7.3 * n                            # its own time: a pair is never quite the same
        s = since - (0.05 if n else 0.0)
        gather = 0.85 * _soft((s - 1.0) / 2.2) * (0.35 + 0.65 * math.sin(0.23 * t + n) ** 2)
        base = REST + (GATHER - REST) * gather
        g = np.zeros(25)
        roll = (t * 0.16) % 1.0 * 2.6                                      # now and then the fingers close and open one after the other, from the little one
        amount = 0.09 + 0.15 * life
        fan = 0.0
        for i in range(5):
            wave = amount * math.sin(1.55 * t - 0.62 * i) + 0.4 * amount * math.sin(0.71 * t + 1.9 * i)
            pulse = 0.50 * life * math.exp(-((roll - 0.45 - 0.13 * (4 - i)) / 0.15) ** 2) * (i > 0)
            go = s - 0.035 * i                                            # a cast opens them like a fan
            open_ = (1.0 if go < 0.30 else math.exp(-(go - 0.30) / 0.60)) * (go > 0) * (0.5 + 0.5 * life)
            fan = max(fan, open_)
            c = base[i] + wave + pulse
            c = c + (OPEN[i] - c) * open_
            g[3 * i:3 * i + 3] = 0.62 * c, c + 0.10 * (1 - open_), 0.95 * c + 0.06
        g[15] = 0.80 + 0.22 * math.sin(0.53 * t) * life + 0.35 * fan - 0.45 * gather
        g[16] = -0.52 - 0.26 * gather + (0.08 + 0.26 * life) * math.sin(0.78 * t + 0.5) - 0.16 * bass
        g[16] += (1.35 - g[16]) * fan
        g[17] = 0.10 * math.sin(0.61 * t + 1.0) * (0.4 + life)
        push = math.exp(-max(s, 0.0) / 0.40) * (0.4 + 0.6 * life)
        g[18:24] = (1.0 if want else 0.0, push, life * (0.6 * math.sin(0.37 * t) + 0.3 * math.sin(0.83 * t)), life * (0.6 * math.sin(0.49 * t + 2.0) + 0.25 * math.sin(1.13 * t)) + 0.25 * bass,
                  life * math.sin(0.41 * t + 0.8), life * math.sin(0.29 * t))
        return g

    def frame(self, goal, dt, calm, said=None, told=None):
        """said: what `live` gave for this hand; told: a mudra (stage.mapping.mudras.Told)."""
        self.hold, self.told, firm = 0.0, None, 0.0
        if said is None and told is not None:
            come, firm = goal[18], told.hold
            goal = goal + firm * (told.goal - goal)
            goal[18] *= come
            self.told = (told.rel, told.at, firm) if told.rel is not None else None
        if said is not None:
            told, hold, arm, *whole = said
            told = np.asarray(told, float)
            if told.shape in ((24,), (25,)) and np.isfinite(told).all():
                self.hold = hold = min(max(float(hold), 0.0), 1.0)
                come = goal[18]
                goal = goal + hold * (np.append(told, np.zeros(25 - len(told))) - goal)
                goal[18] *= come                                          # Hands at 0 sends them away, whoever holds them
                self.arm = tuple(float(a) * hold for a in arm)
                self.whole = tuple(float(a) for a in whole[0]) if whole and whole[0] is not None else None
        if self.hold == 0.0:
            self.arm, self.whole = (0.0,) * 4, None
        stiff = self.STIFF * (0.4 if calm else 1.0) * (1 + 4 * self.hold + firm)
        n = max(1, math.ceil(dt * float(stiff.max()) / 0.16))
        for _ in range(n):                                                # small steps: a spring that can neither ring nor run away
            self.speed += (stiff * stiff * (goal - self.x) - 2 * stiff * self.speed) * (dt / n)
            self.x += self.speed * (dt / n)
        self.x[:15] = np.clip(self.x[:15], -0.05, 1.25)
        self.x[15] = min(max(self.x[15], 0.0), 1.3)


class _Still:
    """A hand held still for the helper."""

    def __init__(self, o):
        self.n, self.x, self.hold, self.arm, self.whole, self.told, self.pose, self.played = o.n, o.x.copy(), o.hold, o.arm, o.whole, o.told, o.pose, o.played


class Hands:
    def __init__(self):
        self.each, self.t, self.since, self.shown, self.v = (_One(0), _One(1)), 0.0, 9.0, 0, None
        self.live = self.play = None                                      # see the top of this file
        self.show = None                                                  # a mudra: what stage.mapping.mudras.Player.tell gives; `live` wins
        self._wall, self._helper, self._job, self._next = {}, None, None, None
        self._near = None                                                 # how far each hand had to be moved in the last frame, to stay in the picture
        self._tips = ()
        self._fit, self._asked, self._to, self._search = None, None, None, None               # how the pair is moved and shrunk to stay in the picture: now, what for, where that goes

    def cast(self):
        self.since = 0.0

    @property
    def on(self):
        return self.shown > 0 and max(o.x[18] for o in self.each) > 0.004

    def _drawn(self):
        return self.each if self.shown == 2 else self.each[1:]

    def frame(self, v, dt, loud=0.0, bass=0.0, calm=False):
        want, life = int(round(v["room_hands"])), v["room_hand_life"]
        self.v = {k: v[k] for k in ("room_hand_big", "room_hand_reach", "room_hand_apart", "room_hand_y", "room_hand_turn")}
        if want:
            self.shown = 2 if self.show is not None and self.show(0) is not None else want      # while they withdraw, as many as there were; a gesture may need both, or the right one
        if not want and not self.on:
            for o in self.each:
                o.x[18:], o.speed[:] = 0, 0
            return
        self.life = life
        self.t += dt * (0.55 + 0.75 * life) * (0.5 if calm else 1.0)
        self.since += dt
        for o in self.each:
            said, o.played = self.live(o.n) if self.live is not None else None, False
            if self.play is not None and (said is None or said[1] <= 0.02):
                said = self.play.said(o.n) or said
                o.played = True
            o.frame(o.goal(self.t, self.since, want, life, loud, bass), dt, calm, said, self.show(o.n) if self.show is not None else None)

    def charge(self):
        """0..1: light that gathers in the palms before a cast and leaves with it."""
        held = max((o.told[2] for o in self.each if o.told is not None), default=0.0)      # a held gesture is not a means to throw light
        return (1.0 - held) * min(1.0, 0.85 * _soft((self.since - 1.0) / 2.2) + math.exp(-self.since / 0.16))

    def _place(self, o, space, middle, scale=1.0, x=None):
        """4 x 4 from a hand's cm to the world. It comes out of the wall beside `middle` (half widths of the picture, y up) and reaches at the viewer, spread outwards; its shape is that of a
        right hand, thumb inwards, for the one at the left; the other is its mirror image."""
        v, (come, push, across, up, roll, turn) = self.v, (o.x if x is None else x)[18:24]
        lift_, turn_, dx, dy = o.arm if x is None else (0.0,) * 4
        x_free = x is None
        side = 1.0 if o.n else -1.0
        apart = v["room_hand_apart"] if self.shown == 2 else 0.6 * v["room_hand_apart"]
        key = (id(space), middle, side * apart, v["room_hand_y"])
        if self._wall.get(o.n, (None,))[0] != key:                        # it keeps its wall, however it drifts
            self._wall[o.n] = (key, space.wall_at(middle[0] + side * apart, middle[1] + v["room_hand_y"])[1])
        wall = self._wall[o.n][1]
        root, _ = space.wall_at(middle[0] + side * apart + 0.03 * across * side + dx, middle[1] + v["room_hand_y"] + 0.04 * up + dy, only=wall)
        long_ = scale * v["room_hand_big"] * space.half(root)
        far = _long(space.eye - root)
        out = min(long_ * (0.10 + 1.0 * v["room_hand_reach"]), max(0.72 * far - 1.05 * long_, 0.02 * far))      # never into the viewer's face
        right, high, front = space.looks(root, "viewer", wall)
        yaw = math.radians(30 + 48 * v["room_hand_turn"] + TURN * turn - 24 * min(max(push, 0.0), 1.0)) + turn_
        pitch = math.radians(8 + 6 * up) + lift_                                 # the arm rises out of the wall, the hand falls from the wrist
        along = lambda yaw: math.cos(pitch) * (math.cos(yaw) * front + side * math.sin(yaw) * right) + math.sin(pitch) * high
        N, off = space.normals, space.off
        free, more, own = N @ root - off, np.array([out, out + long_]), np.arange(len(off)) == wall

        def room(d):                                                      # how far wrist and fingertips are clear of the walls; the wrist comes out of its own
            at = free[:, None] + (N @ d)[:, None] * more
            at[own, 0] = 9.0
            return float(at.min()) - 0.42 * long_
        a = room(along(yaw))
        b = room(along(-0.35)) if a < 0 else a
        if a < 0 < b - a:                                                 # near a corner it would reach into the next wall: it turns inwards, as far as it must and as far as that helps
            yaw += (-0.35 - yaw) * min(-a / (b - a), 1.0) * _soft((b - a) / (0.25 * long_))
        ahead = along(yaw)
        back = high - (high @ ahead) * ahead
        back /= _long(back)
        out_ = cross(ahead, back)                                      # to the right of somebody who looks along the arm
        lean = 0.22 + ROLL * roll                                         # the little finger's side hangs lower
        outer = out_ if out_ @ (side * right) > 0 else -out_
        back = math.cos(lean) * back + math.sin(lean) * outer
        x = cross(ahead, back)
        x = x if x @ outer > 0 else -x                                    # the thumb (-x) is inside
        k = long_ / LONG
        m = np.eye(4)
        m[:3, :3] = np.stack([x, ahead, back], 1) * k
        m[:3, 3] = root + ahead * (out - (1 - come) * (out + 1.2 * long_)) + (front * 0.10 * long_ * push)
        for n, f, mine in zip(N, off, own) if come > 0.5 else ():          # and what is still missing it moves aside
            to = long_ * float(n @ ahead)
            clear = float(n @ m[:3, 3]) - f + (to if mine else min(0.0, to)) - 0.40 * long_
            m[:3, 3] -= n * min(clear, 0.0) * min(2 * come - 1, 1.0)
        if x_whole := (o.whole if x_free else None):                      # the hand itself is told where it is and which way it looks: the arm follows
            y_, p_, r_, wx, wy, off = x_whole
            root, _ = space.wall_at(middle[0] + wx, middle[1] + wy)
            right, high, front = space.looks(root, "viewer", wall)
            out_ = side * right
            f, s_ = math.cos(y_) * front + math.sin(y_) * out_, math.cos(y_) * out_ - math.sin(y_) * front
            d, b = math.cos(p_) * f + math.sin(p_) * high, math.cos(p_) * high - math.sin(p_) * f
            to = np.stack([math.cos(r_) * s_ - math.sin(r_) * b, d, math.cos(r_) * b + math.sin(r_) * s_], 1) @ bones(np.append(np.zeros(16), o.x[16:18]))[0, 0, :3, :3].T
            m[:3, :3] = _straight(m[:3, :3] / k * (1 - o.hold) + to * o.hold) * k
            at = root + front * long_ * off
            m[:3, 3] += (at - (1 - come) * (at - m[:3, 3] + d * long_) - m[:3, 3]) * o.hold
        if x_free and o.told is not None:                                 # a mudra: both hands stand in the frame of the gesture, so what touches there touches here
            rel, at, firm = o.told
            root, wall = space.wall_at(middle[0] + at[0], middle[1] + v["room_hand_y"] + at[1])
            long_ = scale * v["room_hand_big"] * space.half(root)
            F, k1 = space.looks(root, "viewer", wall).T, long_ / LONG
            to = F @ rel[:3, :3] @ bones(np.append(np.zeros(16), o.x[16:18]))[0, 0, :3, :3].T
            m[:3, :3] = _straight(m[:3, :3] / k * (1 - firm) + to * firm) * (k + (k1 - k) * firm)
            there = root + F[:, 2] * long_ * at[2] + F @ rel[:3, 3] * k1
            m[:3, 3] += (there + (1 - come) * (root - F[:, 2] * 1.3 * long_ - there) - m[:3, 3]) * firm
        return m

    def ahead(self, space, middle):
        """(bodies, palms) for the show: worked out by a helper while the render thread waits for the graphics card, from where the hands were one frame ago. The first time, and
        when the helper is late, it is waited for."""
        self._next = (space, middle)
        job, self._job = self._job, None
        got = job[1].result() if job is not None and job[0] == (id(space), middle, self.shown) else None
        if got is None or not got[0]:
            b = self.bodies(space, middle)
            got = (b, palms(b, space))
        return got

    def prepare(self):
        """The next frame's hands, by the helper. Called when this frame's picture is on its way: from there on the render thread only waits; earlier the two would hold each other up."""
        if self._next is None or not self.on:
            return
        (space, middle), self._next = self._next, None
        if self._helper is None:
            from concurrent.futures import ThreadPoolExecutor
            self._helper = ThreadPoolExecutor(1, thread_name_prefix="hands")
        still = [_Still(o) for o in self._drawn()]                      # as they are now: the show moves on meanwhile

        def work():
            b = self.bodies(space, middle, still)
            return b, palms(b, space) if b else []
        self._job = ((id(space), middle, self.shown), self._helper.submit(work))

    def bodies(self, space, middle=(0.0, 0.0), drawn=None):
        """[(17 bone matrices, the matrix to the world), ...]; none while they are inside the wall."""
        if not self.on:
            return []
        drawn = drawn or self._drawn()
        *base, scale = self._fitted(space, middle)
        B, firm = bones(np.stack([o.pose for o in drawn])), max((o.told[2] for o in drawn if o.told is not None), default=0.0)
        if firm > 0.0:
            scale += (min(1.0, 1.25 * scale) - scale) * firm              # a gesture stands still: it needs no room for casts
        out = []
        for turn in range(2):
            out, big = [], 1.0
            for o, b in zip(drawn, B):
                m = self._place(o, space, middle, scale=scale)
                half = space.half(m[:3, 3])
                m[:3, 3] += (1 - firm) * half * min(max(2 * o.x[18] - 1, 0.0), 1.0) * (base[2 * o.n] * space.right + base[2 * o.n + 1] * space.over)
                if firm > 0.0 and o.x[18] > 0.9:
                    big = max(big, self._outside(space, b, m)[1])
                sure = 0.0
                if self.play is not None and o.played and o.told is None and o.x[18] > 0.9:
                    m, sure = self.play.placed(o.n, b, m, space)          # its fingertip lies on a thing, and it has seen to it that the hand is whole
                out.append((b, m, half, sure))
            if big < 1.005:
                break
            scale /= big * 1.01                                          # (only a gesture that is larger than the picture)
        # whatever they do just now: no finger leaves the picture. From where the last frame had to put them, one look is enough to say where they have to be now
        for again in range(1 if self._near is not None and len(self._near) == len(out) else 6):
            had = self._near if self._near is not None and len(self._near) == len(out) else [np.zeros(2)] * len(out)
            now = []
            for o, (b, m, half, sure), was in zip(drawn, out, had):
                if o.x[18] <= 0.9:
                    now.append(np.zeros(2))
                    continue
                m[:3, 3] += half * (was[0] * space.right + was[1] * space.over)
                lo, hi, z = self._extent(space, b, m)
                m[:3, 3] -= half * (was[0] * space.right + was[1] * space.over)
                gain = 0.5 * float(m[2, 3]) / z                           # what a step of the hand is in the picture
                tall = space.g.size[0] / space.g.size[1]
                lo, hi = lo - (gain * was[0], -gain * tall * was[1]), hi - (gain * was[0], -gain * tall * was[1])
                go = self._go(lo, hi)
                now.append(np.array([go[0] / gain, -go[1] / (gain * tall)]) * (1 - sure))
            if firm > 0.0 and len(now) == 2:                              # hands that belong together move together
                both = np.array([max((g[i] for g in now), key=abs) for i in (0, 1)])
                now = [g + (both - g) * firm for g in now]
            self._near = now
        for g, (_, m, half, _) in zip(self._near, out):
            m[:3, 3] += half * (g[0] * space.right + g[1] * space.over)
        out = [(b, m) for b, m, *_ in out]
        self._tips = tuple((o.n, b, m, o.x[:15:3].copy()) for o, (b, m) in zip(drawn, out)), space
        return out

    def tips(self):
        """([(hand, (5, 3) fingertips in the room, their (5, 2) places 0..1 of the picture, y down, the same for the last joints, how far each digit is closed)], space) as last drawn."""
        if not self.on or not self._tips:
            return [], None
        rows, space = self._tips
        out = []
        for n, b, m, closed in rows:
            at = ((b[_TB] @ _TP[:, :, None])[:, :, 0] @ m.T)[:, :3]
            p = pixels(space, at)
            out.append((n, at[:5], p[:5], p[5:], closed))
        return out, space

    def fingertips(self):
        """[(x px, y px, nx, ny, steady 0..1, hand 0 | 1), ...] of the output, y down: where the drawn fingertips are and where they point. Empty without hands."""
        rows, space = self.tips()
        out = []
        for n, _, p, q, _ in rows:
            d = (p - q) * space.g.size
            d /= np.maximum(np.hypot(*d.T), 1e-6)[:, None]
            steady = 1.0 / (1.0 + 0.5 * float(np.abs(self.each[n].speed).max()))
            out += [(float(p[k, 0] * space.g.size[0]), float(p[k, 1] * space.g.size[1]), float(d[k, 0]), float(d[k, 1]), steady, n) for k in range(5)]
        return out

    @staticmethod
    def _extent(space, b, m):
        """(least, most) x and y in the picture, 0..1, y down, of all that must stay in it, and how far from the projector that is."""
        at = ((b[_KB] @ _KP[:, :, None])[:, :, 0] @ m.T)[:, :3]
        z = np.maximum(at[:, 2], 0.05)
        r = (_KR * (_long(m[:3, 1]) * space.g.focal * 1.1) / z)[:, None] / space.g.size      # how thick it is there, seen from the projector, nearly
        p = pixels(space, at)
        return (p - r).min(0), (p + r).max(0), float(z.min() + z.max()) * 0.5

    @staticmethod
    def _go(lo, hi):
        """What has to be added to be in the picture."""
        return np.where(hi - lo > 1.0 - 2 * EDGE, 0.5 - 0.5 * (lo + hi), np.maximum(EDGE - lo, 0) - np.maximum(hi - (1 - EDGE), 0))

    def _outside(self, space, b, m):
        """(how far a hand has to go to be in the picture again, in half widths, x to the right and y up; by how much it is too large)."""
        lo, hi, _ = self._extent(space, b, m)
        go = self._go(lo, hi)
        return np.array([2 * go[0], -2 * go[1] * space.g.size[1] / space.g.size[0]]), float(max((hi - lo).max() / (1.0 - 2 * EDGE), 1.0))

    def _fitted(self, space, middle):
        """(x, y of the left one, of the right one, size): where the hands stand and how much they are shrunk so that whole ones find room in the projected picture in all they do. It is worked out when a wish or the room changes,
        and followed gently; that no finger leaves the picture is seen to in every frame, by moving."""
        key = (id(space), self.shown, *np.round((*middle, *self.v.values(), self.life), 3))
        if key != self._asked and self._search is None:
            self._asked, self._search = key, self._searching(space, middle)
        early = max(o.x[18] for o in self._drawn()) < 0.35                # still in the wall: nobody sees them
        for _ in range(1 if self._to is not None or early else 99):       # one step a frame, so that no frame pays for all of it
            if self._search is None:
                break
            got = next(self._search, None)
            if got is None:
                self._search = None
            else:
                self._to = got
        if self._to is None:
            return np.append(np.zeros(4), 0.5)
        self._fit = self._to if self._fit is None or early else self._fit + (self._to - self._fit) * 0.06
        return self._fit

    def _searching(self, space, middle):
        """The answer for `_fitted`, a step at a time: halving between too large and small enough."""
        todo, drawn = [], self._drawn()
        for o in drawn:
            looks = [o.goal(t, s, 1, self.life, 0.6, b) for t, s, b in ((0.0, 0.25, 0.0), (3.1, 0.3, 0.8), (1.0, 3.6, 0.0))]
            todo += [(o, b, x) for b, x in zip(bones(np.stack([_posed(x) for x in looks])), looks)]

        def tried(k):
            """Whether hands of k times the size find room, and the place for each that suits its rest and its casts alike."""
            span = {o.n: [] for o in drawn}
            for o, b, x in todo:
                gone, big = self._outside(space, b, self._place(o, space, middle, scale=k, x=x))
                if big > 1.0:
                    return False, np.zeros(4)
                span[o.n].append(0.8 * gone)
            at, calm = np.zeros((2, 2)), True
            for n, v in span.items():
                lo, hi = np.min(v, axis=0), np.max(v, axis=0)
                at[n], calm = 0.5 * (lo + hi), calm and (hi - lo).max() <= CALM      # else it would have to be moved to and fro in every cast
            return bool(calm), at.ravel()
        ok, at = tried(1.0)
        if ok:
            yield np.append(at, 1.0)
            return
        lo, hi, best = 0.3, 1.0, np.append(np.zeros(4), 0.3)
        for _ in range(6):
            if self._to is None:
                yield best
            else:
                yield self._to                                             # until it is settled they stay as they are
            k = 0.5 * (lo + hi)
            ok, at = tried(k)
            if ok:
                lo, best = k, np.append(at, k)
            else:
                hi = k
        yield best


def palms(bodies, space):
    """Where the viewer sees the palms, 0..1 of the projector's picture, y down: a cast leaves from there."""
    return [space.pixel((m @ (b[0] @ np.array([-0.2, 6.5, -1.4, 1.0])))[:3]) for b, m in bodies]
