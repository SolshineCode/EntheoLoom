"""Hands that cast spells over the picture: one, or a pair, drawn by stage.mapping.neon as rings and outlines.

One smooth skin over a skeleton. The skin is a sculpture of our own (tools/sculpt_hand.py makes `hand.npz`): it is sent to the graphics card once, and a frame costs 17 small
matrices, which the card bends it with. In cm: a right hand, the wrist at the origin, y towards the fingers, z out of the back of the hand, the thumb at -x.

    skin()     what the graphics card gets: the points and the triangles
    bones      the 17 matrices of a pose
    Hands      what they do, set once a frame. Each hand has its own time, so a pair is alike but never the same. They come out of the wall towards the viewer, drift, let waves run through their
               fingers, gather, and cast on strong beats: the wrist lifts until the palm faces the viewer, the fingers fan open one after the other, and neon's front leaves from the palms.
               Every number follows its goal on a spring, the outer joints later than the inner ones, so nothing jumps and nothing moves in one piece."""
import functools
import math
from pathlib import Path

import numpy as np

CONTROLS = (
    ("room_hands",      0.0, 2.0, 0.0, "Hands", "0 none, 1 one hand, 2 a pair; they come out of the wall and reach at the viewer's place"),
    ("room_hand_big",   0.1, 1.2, 0.56, "Hand size", "a hand's length, in half widths of the picture"),
    ("room_hand_reach", 0.0, 1.0, 0.14, "Reach", "how far the wrist stands out from the wall"),
    ("room_hand_apart", 0.0, 1.0, 0.32, "Hands apart", "how far to either side of the middle, or of the 3D shape, they come out"),
    ("room_hand_y",    -1.0, 1.0, 0.0, "Hands low or high", "where they come out"),
    ("room_hand_turn",  0.0, 1.0, 0.0, "Hands turned", "0 they reach at the viewer, 1 along the wall"),
    ("room_hand_life",  0.0, 1.0, 0.6, "Liveliness", "how much they move by themselves, and how strongly they cast"),
)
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
    """(hands, 17, 4, 4) for poses (hands, 18): 15 joints (0 straight .. 1 closed; three to a digit, the thumb first), spread 0..1, the wrist's lift and its lean to the side in
    radians. The forearm stays where it is. All hands at once: this runs in every frame."""
    q = np.atleast_2d(poses)
    n = len(q)
    j, spread = q[:, :15].reshape(n, 5, 3), q[:, 15:16]
    a = np.empty((n, len(_AXES)))
    a[:, 0:2] = q[:, 16:18]
    a[:, 2:3] = 0.30 * (spread - 0.35)
    a[:, 3:7] = _MORE * (spread - 0.25) * (1 - 0.6 * np.maximum(j[:, 1:, 0], 0))
    a[:, 7] = 0.55 * j[:, 0, 0]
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


def _soft(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


REST = np.array([0.30, 0.16, 0.20, 0.27, 0.36])      # how far each digit is closed when nothing happens: they hang a little more towards the little finger
GATHER = np.array([0.62, 0.50, 0.57, 0.62, 0.66])
OPEN = np.array([0.02, 0.04, 0.02, 0.05, 0.10])


class _One:
    """One hand: its pose, and where it is. n: 0 the left of the picture, 1 the right."""
    STIFF = np.concatenate([np.tile([13.0, 10.0, 8.0], 5), [9.0, 8.0, 6.0], [2.4, 11.0, 3.0, 3.0, 3.5, 3.0]])

    def __init__(self, n):
        self.n, self.x, self.speed = n, np.zeros(24), np.zeros(24)        # 18 of the pose; come in, push, right, up, roll, turn
        self.x[:15] = np.repeat(REST, 3)
        self.x[15:18] = 0.4, -0.35, 0.0

    @property
    def pose(self):
        return self.x[:18]

    def goal(self, t, since, want, life, loud, bass):
        n = self.n
        t = t * (0.97 if n else 1.03) + 7.3 * n                            # its own time: a pair is never quite the same
        s = since - (0.05 if n else 0.0)
        gather = 0.85 * _soft((s - 1.0) / 2.2) * (0.35 + 0.65 * math.sin(0.23 * t + n) ** 2)
        base = REST + (GATHER - REST) * gather
        g = np.empty(24)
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
        g[18:] = (1.0 if want else 0.0, push, life * (0.6 * math.sin(0.37 * t) + 0.3 * math.sin(0.83 * t)), life * (0.6 * math.sin(0.49 * t + 2.0) + 0.25 * math.sin(1.13 * t)) + 0.25 * bass,
                  life * math.sin(0.41 * t + 0.8), life * math.sin(0.29 * t))
        return g

    def frame(self, goal, dt, calm):
        stiff = self.STIFF * (0.4 if calm else 1.0)
        n = max(1, math.ceil(dt / 0.012))
        for _ in range(n):                                                # small steps: a spring that can neither ring nor run away
            self.speed += (stiff * stiff * (goal - self.x) - 2 * stiff * self.speed) * (dt / n)
            self.x += self.speed * (dt / n)
        self.x[:15] = np.clip(self.x[:15], -0.05, 1.0)
        self.x[15] = min(max(self.x[15], 0.0), 1.3)


class Hands:
    def __init__(self):
        self.each, self.t, self.since, self.shown, self.v = (_One(0), _One(1)), 0.0, 9.0, 0, None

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
            self.shown = want                                             # while they withdraw, as many as there were
        if not want and not self.on:
            for o in self.each:
                o.x[18:], o.speed[:] = 0, 0
            return
        self.t += dt * (0.55 + 0.75 * life) * (0.5 if calm else 1.0)
        self.since += dt
        for o in self.each:
            o.frame(o.goal(self.t, self.since, want, life, loud, bass), dt, calm)

    def charge(self):
        """0..1: light that gathers in the palms before a cast and leaves with it."""
        return min(1.0, 0.85 * _soft((self.since - 1.0) / 2.2) + math.exp(-self.since / 0.16))

    def _place(self, o, space, middle):
        """4 x 4 from a hand's cm to the world. It comes out of the wall beside `middle` (half widths of the picture, y up) and reaches at the viewer, spread outwards; its shape is that of a
        right hand, thumb inwards, for the one at the left; the other is its mirror image."""
        v, (come, push, across, up, roll, turn) = self.v, o.x[18:]
        side = 1.0 if o.n else -1.0
        apart = v["room_hand_apart"] if self.shown == 2 else 0.6 * v["room_hand_apart"]
        root, wall = space.wall_at(middle[0] + side * apart + 0.03 * across * side, middle[1] + v["room_hand_y"] + 0.04 * up)
        long_ = v["room_hand_big"] * space.half(root)
        far = float(np.linalg.norm(space.eye - root))
        out = min(long_ * (0.10 + 1.0 * v["room_hand_reach"]), max(0.72 * far - 1.05 * long_, 0.02 * far))      # never into the viewer's face
        right, high, front = space.looks(root, "viewer", wall)
        yaw = math.radians(30 + 48 * v["room_hand_turn"] + 7 * turn - 24 * min(max(push, 0.0), 1.0))
        pitch = math.radians(8 + 6 * up)                                 # the arm rises out of the wall, the hand falls from the wrist
        along = lambda yaw: math.cos(pitch) * (math.cos(yaw) * front + side * math.sin(yaw) * right) + math.sin(pitch) * high
        others = [(w[0], w[1]) for i, w in enumerate(space.g.walls) if i != wall]
        room = lambda d: min([float((root + d * (out + long_ * k) - p) @ n) for n, p in others for k in (0.0, 1.0)], default=9.0) - 0.30 * long_
        a, b = room(along(yaw)), room(along(-0.35))
        if a < 0:                                                         # near a corner it would reach into the next wall: it turns inwards, as far as it must
            yaw += (-0.35 - yaw) * min(-a / max(b - a, 1e-6), 1.0)
        ahead = along(yaw)
        back = high - (high @ ahead) * ahead
        back /= np.linalg.norm(back)
        out_ = np.cross(ahead, back)                                      # to the right of somebody who looks along the arm
        lean = 0.22 + 0.16 * roll                                         # the little finger's side hangs lower
        outer = out_ if out_ @ (side * right) > 0 else -out_
        back = math.cos(lean) * back + math.sin(lean) * outer
        x = np.cross(ahead, back)
        x = x if x @ outer > 0 else -x                                    # the thumb (-x) is inside
        k = long_ / LONG
        m = np.eye(4)
        m[:3, :3] = np.stack([x, ahead, back], 1) * k
        m[:3, 3] = root + ahead * (out - (1 - come) * (out + 1.2 * long_)) + (front * 0.10 * long_ * push)
        for n, p in others if come > 0.5 else ():                         # and what is still missing it moves aside
            clear = min(float((m[:3, 3] + ahead * long_ * k - p) @ n) for k in (0.0, 1.0)) - 0.28 * long_
            m[:3, 3] -= np.asarray(n) * min(clear, 0.0) * min(2 * come - 1, 1.0)
        return m

    def bodies(self, space, middle=(0.0, 0.0)):
        """[(17 bone matrices, the matrix to the world), ...]; none while they are inside the wall."""
        if not self.on:
            return []
        drawn = self._drawn()
        return [(b, self._place(o, space, middle)) for o, b in zip(drawn, bones(np.stack([o.pose for o in drawn])))]


def palms(bodies, space):
    """Where the viewer sees the palms, 0..1 of the projector's picture, y down: a cast leaves from there."""
    return [space.pixel((m @ (b[0] @ np.array([-0.2, 6.5, -1.4, 1.0])))[:3]) for b, m in bodies]
