"""Hands that reach into the picture: one, or a mirrored pair, drawn by stage.mapping.neon as rings and outlines.

Not a scan and not a rig of parts: every finger is one tube along a line that bends softly at its three joints, the palm, wrist and arm are one more, so nothing can come apart
whatever the pose. All in numbers here: no model file.

    pose       five curls (0 straight .. 1 a fist, thumb first), how far the fingers are spread, how far the wrist bends
    mesh       (n, 8) float32 for neon's solid pass, and `triangles`: which points make them. The hand's own space: 1 is the length of the palm, the wrist at the origin,
               y towards the fingers, z out of the back of the hand, the thumb at -x (a right hand)
    Hands      what they do, set once a frame: come in, drift, wave their fingers, gather, cast on strong beats (they push forwards and open; neon's front leaves from
               between them) and withdraw. Every number follows its goal on a spring, so nothing jumps and nothing stops dead."""
import math

import numpy as np

CONTROLS = (
    ("room_hands",      0.0, 2.0, 0.0, "Hands", "0 none, 1 one hand from the right, 2 a mirrored pair; they stand before everything the neon look draws"),
    ("room_hand_big",   0.1, 1.0, 0.42, "Hand size", "a hand's length, in half widths of the picture"),
    ("room_hand_reach", 0.0, 1.0, 0.6, "Reach", "how far they reach in: 0 only the fingertips, 1 they nearly meet"),
    ("room_hand_y",    -1.0, 1.0, 0.0, "Hands low or high", "where they come in"),
    ("room_hand_life",  0.0, 1.0, 0.5, "Liveliness", "how much they move by themselves, and how strongly they cast"),
)
SIDES, STEPS, ARM = 18, 34, 46
# the finger's root, how it leans outwards when closed and what spreading adds (degrees, + towards the thumb), its three bones, its thickness at the root and at the tip
FINGERS = (((-0.285, 0.74), 3.0, 11.0, (0.47, 0.29, 0.22), 0.112, 0.072), ((-0.095, 0.80), 1.0, 3.0, (0.51, 0.33, 0.23), 0.116, 0.074),
           ((0.095, 0.77), -2.5, -5.5, (0.48, 0.31, 0.23), 0.109, 0.070), ((0.270, 0.67), -6.0, -14.0, (0.37, 0.23, 0.19), 0.094, 0.060))
BENDS = (1.25, 1.65, 0.95)     # radians at the three joints of a closed finger
THUMB = ((-0.20, 0.10, -0.05), (0.42, 0.34, 0.27), 0.165, 0.086, (0.35, 0.75, 0.85))
PALM = np.array([              # way along, half width, half thickness
    (-7.0, 0.42, 0.36), (-2.2, 0.41, 0.35), (-0.9, 0.33, 0.26), (-0.25, 0.265, 0.185), (0.0, 0.29, 0.185), (0.25, 0.37, 0.20), (0.55, 0.405, 0.19), (0.80, 0.385, 0.145), (0.95, 0.36, 0.105)])
POSES = dict(                  # thumb, index, middle, ring, little finger; spread; wrist
    open=(0.05, 0.04, 0.03, 0.05, 0.08, 1.0, 0.10), rest=(0.25, 0.20, 0.27, 0.33, 0.36, 0.50, -0.22), gather=(0.55, 0.50, 0.58, 0.62, 0.62, 0.15, -0.42))


def _soft(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _tube(root, ahead, back, bones, bends, thick, thin, n=STEPS):
    """A finger: (points (n, SIDES, 3), way along (n, SIDES)). ahead, back: unit vectors, where it points and where its back faces."""
    full = sum(bones)
    s = np.concatenate([np.linspace(0, full - thin, n - 9), full - thin * (1 - np.sin(np.linspace(0, math.pi / 2, 10)[1:]))])      # close together where the tip closes
    at = np.cumsum(bones)[:2]
    joints = (0.0, at[0], at[1])
    turn = sum(b * _soft((s - j) / 0.17 + 0.5) for b, j in zip(bends, joints))
    d = np.cos(turn)[:, None] * ahead - np.sin(turn)[:, None] * back
    up = np.cos(turn)[:, None] * back + np.sin(turn)[:, None] * ahead
    c = root + np.concatenate([np.zeros((1, 3)), np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(s)[:, None], 0)])
    r = thick + (thin - thick) * s / full
    for j in joints[1:]:
        r = r * (1 + 0.075 * np.exp(-((s - j) / 0.07) ** 2))              # knuckles
    r = r * np.sqrt(np.clip(1 - np.clip((s - full + thin) / thin, 0, 1) ** 2, 0, 1))
    side = np.cross(ahead, back)
    a = np.linspace(0, 2 * math.pi, SIDES, endpoint=False)
    p = c[:, None] + r[:, None, None] * (np.cos(a)[None, :, None] * side + 0.92 * np.sin(a)[None, :, None] * up[:, None])
    return p, s[:, None] + 0.55 * r[:, None] * np.sin(a)[None]            # rings cut slantwise bow round the finger from wherever they are seen


def _arm(wrist):
    """Palm, wrist and arm. The arm bends away at the wrist."""
    s = np.concatenate([np.linspace(-7.0, -1.2, 8), np.linspace(-1.0, 0.80, ARM - 18), 0.95 - 0.15 * (1 - np.sin(np.linspace(0, math.pi / 2, 11)[1:]))])
    a_, b_ = (np.interp(s, PALM[:, 0], PALM[:, k]) for k in (1, 2))
    k = np.array([0.25, 0.5, 0.25])
    for _ in range(3):
        a_[1:-1], b_[1:-1] = np.convolve(a_, k, "valid"), np.convolve(b_, k, "valid")
    end = np.sqrt(np.clip(1 - np.clip((s - 0.80) / 0.15, 0, 1) ** 2, 0, 1))
    a_, b_ = a_ * (0.35 + 0.65 * end) * (end > 0), b_ * end
    turn = wrist * _soft((-s - 0.02) / 0.36)                              # nothing on the hand's side, all of it at the arm's
    d = np.stack([0 * s, np.cos(turn), np.sin(turn)], 1)
    up = np.stack([0 * s, -np.sin(turn), np.cos(turn)], 1)
    c = np.concatenate([np.zeros((1, 3)), np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(s)[:, None], 0)])
    c -= np.array([np.interp(0.0, s, c[:, i]) for i in range(3)])
    n = 2 * SIDES
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ca, sa = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.85, np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.85
    p = c[:, None] + (a_[:, None] * ca)[..., None] * np.array([1.0, 0, 0]) + (b_[:, None] * sa)[..., None] * up[:, None]
    x = p[..., 0]                                                        # the knuckles do not stand in a row: the little finger's lies furthest back
    p[..., 1] -= (0.62 * np.maximum(x, 0) ** 1.3 + 0.25 * np.maximum(-x, 0) ** 1.6) * _soft((s[:, None] - 0.25) / 0.6)
    return p, s[:, None] + 0.75 * b_[:, None] * sa - 0.16 * ca ** 2 * _soft((s[:, None] + 1.6) / 1.4)


def _normals(p):
    along = np.gradient(p, axis=0)
    round_ = np.roll(p, -1, 1) - np.roll(p, 1, 1)
    n = np.cross(round_, along)
    l = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.where(l > 1e-9, n / np.maximum(l, 1e-9), 0)
    n[-1] = along[-1] / np.maximum(np.linalg.norm(along[-1], axis=-1, keepdims=True), 1e-9)      # the very tip
    n[-1] = np.where(np.linalg.norm(n[-1], axis=-1, keepdims=True) > 0.5, n[-1], n[-2])
    return n


def _grid(n, m, at):
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing="ij")
    a, b, c, d = i * m + j, (i + 1) * m + j, (i + 1) * m + (j + 1) % m, i * m + (j + 1) % m
    return np.stack([a, b, c, a, c, d], -1).reshape(-1) + at


def parts(pose):
    """[(points, way along)], the arm first, for a pose (seven numbers as in POSES)."""
    thumb, *curl, spread, wrist = [float(x) for x in pose]
    out = [_arm(wrist)]
    back = np.array([0.0, 0.0, 1.0])
    for c, ((x, y), lean, more, bones, thick, thin) in zip(curl, FINGERS):
        a = math.radians(lean + more * spread)
        ahead = np.array([-math.sin(a), math.cos(a), 0.0])
        c = min(max(c, -0.06), 1.0)
        out.append(_tube(np.array([x, y, -0.01]), ahead, back, (bones[0] + 0.17, *bones[1:]), [c * b for b in BENDS], thick, thin))
    root, bones, thick, thin, bends = THUMB
    a, t = math.radians(30 + 26 * spread - 16 * thumb), min(max(thumb, 0.0), 1.0)
    ahead = np.array([-math.sin(a) * math.cos(0.30), math.cos(a) * math.cos(0.30), -math.sin(0.30)])
    b = np.array([-0.62, 0.0, 0.62])                                      # its back faces outwards, so it closes across the palm
    b = b - (b @ ahead) * ahead
    out.append(_tube(np.array(root), ahead, b / np.linalg.norm(b), bones, [t * k for k in bends], thick, thin))
    return out


def mesh(pose):
    rows = []
    for p, way in parts(pose):
        rows.append(np.concatenate([p, _normals(p), way[..., None], np.zeros(way.shape + (1,))], -1).reshape(-1, 8))
    return np.concatenate(rows).astype(np.float32)


def triangles():
    """The same for every pose."""
    n = [len(p) for p, _ in parts(POSES["rest"])]
    out, at = [], 0
    for k in range(6):
        m = 2 * SIDES if k == 0 else SIDES
        out.append(_grid(n[k], m, at))
        at += n[k] * m
    return np.concatenate(out).astype(np.uint32)


def _turn(axis, a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[[1, 0, 0], [0, c, -s], [0, s, c]], [[c, 0, s], [0, 1, 0], [-s, 0, c]], [[c, -s, 0], [s, c, 0], [0, 0, 1]]][axis], float)


class Hands:
    """What the hands do. `frame` moves them on; `bodies` gives what is to be drawn: [(vertices, matrix), ...], none while they are out of the picture."""

    def __init__(self):
        self.pose, self.speed = np.array(POSES["rest"], float), np.zeros(7)
        self.at, self.at_speed = np.zeros(4), np.zeros(4)                 # how far in (0 gone .. 1), pushed forwards, lifted, turned
        self.t, self.since, self.shown, self.v = 0.0, 9.0, 0, None

    def cast(self):
        self.since = 0.0

    @property
    def on(self):
        return self.shown > 0 and self.at[0] > 0.004

    def frame(self, v, dt, loud=0.0, bass=0.0, calm=False):
        want, life = int(round(v["room_hands"])), v["room_hand_life"]
        self.v = dict(v)
        if want:
            self.shown = want                                             # while they withdraw, as many as there were
        if not want and not self.on:
            self.at[:], self.at_speed[:] = 0, 0
            return
        self.t += dt * (0.45 + 0.9 * life) * (0.5 if calm else 1.0)
        self.since += dt
        t, s = self.t, self.since
        # after a cast the hand is wide open, falls back to rest, and gathers slowly for the next one
        open_ = math.exp(-max(s - 0.28, 0.0) / 0.55)
        gather = 0.75 * float(_soft((s - 1.2) / 3.0)) * (0.55 + 0.45 * math.sin(t * 0.5) ** 2)
        P = {k: np.array(x) for k, x in POSES.items()}
        goal = P["rest"] + (P["gather"] - P["rest"]) * gather * (0.4 + 0.6 * life)
        goal = goal + (P["open"] - goal) * open_ * (0.55 + 0.45 * life)
        wave = np.array([0.6, 1.0, 1.0, 1.0, 1.0]) * np.sin(t * 1.9 - np.arange(5) * 0.75)       # it runs through the fingers one after the other
        goal[:5] += wave * (0.05 + 0.15 * life) * (1 - 0.7 * open_)
        goal[5] += 0.16 * life * math.sin(t * 0.7) + 0.12 * bass
        goal[6] += life * (0.20 * math.sin(t * 0.83 + 0.6) + 0.10 * loud)
        push = math.exp(-s / 0.35) * (0.4 + 0.6 * life)
        place = np.array([1.0 if want else 0.0, push, life * (0.5 * math.sin(t * 0.61) + 0.25 * math.sin(t * 0.37 + 2.0)) + 0.18 * bass, life * math.sin(t * 0.47 + 1.0)])
        self._spring(self.pose, self.speed, goal, np.where(np.arange(7) < 5, 13.0, 9.0) * (0.35 if calm else 1.0), dt)
        self._spring(self.at, self.at_speed, place, np.array([2.6, 11.0, 4.0, 3.0]) * (0.5 if calm else 1.0), dt)
        self.pose[:5] = np.clip(self.pose[:5], -0.04, 1.0)
        self.pose[5] = min(max(self.pose[5], 0.0), 1.15)

    @staticmethod
    def _spring(x, speed, goal, stiff, dt):
        for _ in range(max(1, int(math.ceil(dt / 0.012)))):               # small steps: it can neither ring nor run away
            h = dt / max(1, int(math.ceil(dt / 0.012)))
            speed += (stiff * stiff * (goal - x) - 2 * stiff * speed) * h
            x += speed * h

    def matrix(self, left, aspect, away=3.2, wide=0.95):
        """From the hand's own space to the camera's. The one from the left; the other is its mirror image."""
        v, (come, push, lift, sway) = self.v, self.at
        k = v["room_hand_big"] * away * wide / 1.85                       # 1.85: a hand from the wrist to the longest fingertip
        tip = -1.0 + (0.12 + 0.86 * v["room_hand_reach"]) * come + 0.05 * push - 0.35 * (1 - come)      # where the fingertips are, in half widths of the picture
        droop, near, roll = 0.26 + 0.10 * lift, 0.40 + 0.16 * push, 0.50 + 0.14 * sway
        R = _turn(1, -near) @ _turn(2, -math.pi / 2 - droop) @ _turn(1, roll)
        d = R @ np.array([0.0, 1.0, 0.0]) * 1.75 * k
        z = -away + 0.25 + 0.55 * push
        scale = -(z + d[2])                                               # half the picture is as wide as this times `wide`, there
        m = np.eye(4)
        m[:3, :3] = R * k
        m[:3, 3] = (tip * wide * scale - d[0], (v["room_hand_y"] / aspect + 0.10 + 0.07 * lift) * wide * scale - 0.35 * d[1], z)
        return m if left else np.diag([-1.0, 1.0, 1.0, 1.0]) @ m

    def between(self, aspect):
        """The spot between the hands (before the one, when there is one), 0..1 of the picture, y down: where a front leaves from."""
        v = self.v or {}
        x = 0.5 if self.shown == 2 else 0.98 - 0.43 * v.get("room_hand_reach", 0.6)
        return x, 0.5 - 0.5 * (v.get("room_hand_y", 0.0) + 0.10 * aspect)

    def bodies(self, aspect):
        if not self.on:
            return []
        m = mesh(self.pose)
        return [(m, self.matrix(left, aspect)) for left in ((True, False) if self.shown == 2 else (False,))]
