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
                 play.body(n, bones) -> the matrix of the hand, arm and all (stage.mapping.arm), or None: then it moves freely. That runs in the helper's thread. Hands.fingertips(): where they are now.
    The picture's edge holds for all of them: a hand that would be cut off is moved, and shrunk if that is not enough."""
import functools
import math
from pathlib import Path

import numpy as np

from .facing import _unit, cross, pixels
from .looptime import Clock, rate

CONTROLS = (
    ("room_hands",      0.0, 2.0, 0.0, "Hands", "0 none, 1 one hand, 2 a pair; they come out of the wall and reach at the viewer's place"),
    ("room_hand_big",   0.1, 1.2, 0.56, "Hand size", "a hand's length, in half widths of the picture"),
    ("room_hand_reach", 0.0, 1.0, 0.14, "Reach", "how far the wrist stands out from the wall"),
    ("room_hand_apart", 0.0, 1.0, 0.32, "Hands apart", "how far to either side of the middle, or of the 3D shape, they come out"),
    ("room_hand_y",    -1.0, 1.0, 0.0, "Hands low or high", "where they come out"),
    ("room_hand_turn",  0.0, 1.0, 0.0, "Hands turned", "0 they reach at the viewer, 1 along the wall"),
    ("room_hand_life",  0.0, 1.0, 0.6, "Liveliness", "how much they move by themselves, and how strongly they cast"),
    ("room_hand_skin",  0.0, 2.0, 0.0, "Hand skin", "what is drawn on the hands: 0 arcs over the back and the knuckles, lit from above, black below; 1 rings round each finger, with an outline; 2 level slices through the whole hand"),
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

THUMB_FLESH = 0.52             # cm: so far the thumb's end reaches beyond its bone (a finger's bone is counted to the end of its flesh); the mudras are solved for that


@functools.lru_cache(maxsize=1)
def skin():
    """(points, triangles): float32 rows of place, direction, way along, how far from a nail's rim (cm, - upon it), four bones, how much of each."""
    with np.load(Path(__file__).with_name("hand.npz"), allow_pickle=False) as d:
        p, n, way, b, w, tri, nail = (d[k] for k in ("pos", "nrm", "way", "bones", "weights", "tri", "nails"))
    p, way = p.astype(np.float32), way.astype(np.float32)
    far = np.clip((p[:, 1] + 14.0) / (ARM_END + 14.0), 0, 1) ** 2 * (ARM_FAR - ARM_END)      # the arm's last part is drawn out: it leaves the picture
    p[:, 1] += far
    way += far
    n = n.astype(np.float32)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
    return np.concatenate([p, n, way[:, None], nail[:, None].astype(np.float32), b.astype(np.float32), w.astype(np.float32) / 255], 1).astype(np.float32), tri.astype(np.uint32)


def _chains():
    """The five digits, the thumb first: (their joints from the root to the tip, where the nail looks, how thick they are there)."""
    out = [(np.array([THUMB[k] for k in ("root", "knuckle", "joint", "tip")]), _BACK_OF_THUMB, THUMB["thick"])]
    return out + [(np.array([d["root"] + d["ahead"] * l for l in (0.0, *np.cumsum(d["bones"]))]), np.array([0.0, 0.0, 1.0]), d["thick"]) for d in DIGITS]


CUTS = 10                      # lines to a region at most


def _round(p, i):
    """For points of the straight hand and digit i: (how far along from its knuckle, where round it lies: radians, 0 at the back, + towards the little finger's side, how far from its middle, cm)."""
    c, back, _ = _chains()[i]
    first = 0 if i else 1
    axis = (c[3] - c[first]) / np.linalg.norm(c[3] - c[first])
    q = p - c[first]
    u = q @ axis
    off = q - u[:, None] * axis
    b = back - (back @ axis) * axis
    b /= np.linalg.norm(b)
    side = np.cross(axis, b)
    return u, np.arctan2(off @ side, off @ b), np.linalg.norm(off, axis=1)


def lay_nails(p):
    """How far every point lies from the rim of a nail, cm, - upon it; 5 far from any."""
    out = np.full(len(p), 5.0)
    for i, (c, _, thick) in enumerate(_chains()):
        u, a, r = _round(p, i)
        tip = np.linalg.norm(c[3] - c[0 if i else 1]) + (0.0 if i else THUMB_FLESH)
        long_, wide = 0.95 * thick[3] + 0.17, 0.92 * thick[3]          # half of each
        x, y = (u - (tip - long_ - 0.16)) / long_, a * np.minimum(r, 1.4 * thick[3]) / wide
        k = (np.abs(x) ** 2.6 + np.abs(y) ** 2.6) ** (1 / 2.6)
        near = (r < 1.8 * thick[3]) & (np.abs(a) < 1.9) & (u > tip - 3.2 * long_)
        out = np.where(near, np.minimum(out, (k - 1) * wide), out)
    return out


@functools.lru_cache(maxsize=1)
def arcs():
    """The lines on the skin as `lay_lines` gives them: tools/sculpt_hand.py lays them out once and keeps them in hand.npz, for that takes a while."""
    with np.load(Path(__file__).with_name("hand.npz"), allow_pickle=False) as d:
        on = d["lines"].astype(np.float32)
    cuts = np.zeros((7, CUTS), np.float32)
    cuts[:] = np.arange(CUTS)
    return on, cuts


def lay_lines(p, n, tri):
    """The lines on the skin, float32 (points, 2). For every point: 32 times its region + 16 + where it lies in it, and how strongly lines are drawn there; in every region
    they lie at the whole numbers. The card finds the lines at every pixel, so they stay clean on a coarse mesh. They are laid out once on the straight hand and bend with the skin. Long threads run up the
    forearm, gather at the wrist, fan out over the tendons and go on along the fingers, one over each and one to either side, and fade before the nails: they show what the hand does, and no joint is
    ringed. The four over the tendons lead; between them lie finer ones of different lengths that lean to the one and to the other. The palm has a crease and a fine line towards each finger. Our own drawing."""
    p, tri = p.astype(float), tri.astype(int)
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
    x, y, z = p.T
    ease = lambda v: np.clip(v, 0, 1) ** 2 * (3 - 2 * np.clip(v, 0, 1))
    # region 0, the back and the four fingers in one piece: 1, 3, 5, 7 lie on the middle of a finger and on its tendon, the even numbers between two
    wide = np.interp(y, (-26.0, -14.0, -6.0, -1.0, 4.0, 8.5), (3.9, 3.7, 3.0, 2.8, 3.9, 4.3))
    high = np.interp(y, (-26.0, -14.0, -6.0, -1.0, 4.0, 8.5), (3.5, 3.4, 2.5, 2.0, 1.7, 1.2))
    a = np.arctan2(x / wide, z / high)
    flat = a * wide                                                    # round the arm, cm
    at = np.stack([np.interp(y, (-26.0, -9.0, -1.0, d["root"][1]), (1.5 * o, 1.0 * o, 0.62 * o, d["root"][0])) for d, o in zip(DIGITS, (-2.0, -0.65, 0.65, 2.0))], 1)
    gap = np.diff(at, axis=1)
    s = np.where(flat < at[:, 0], 1 + 2 * (flat - at[:, 0]) / gap[:, 0], 7 + 2 * (flat - at[:, 3]) / gap[:, 2])
    for k in range(3):
        s = np.where((flat >= at[:, k]) & (flat < at[:, k + 1]), 2 * k + 1 + 2 * (flat - at[:, k]) / gap[:, k], s)
    much = ease((n[:, 2] + np.interp(y, (-9.0, 1.0), (0.75, 0.30))) / 0.7) * np.interp(np.abs(s - 4), (4.2, 5.2), (1, 0))
    around = [_round(p, i) for i in range(5)]
    reach = np.stack([np.where(r[0] > -1.5, r[2], 99.0) for r in around[1:]], 1)
    mine = reach.argmin(1)
    lead = 0.5 - 0.5 * np.cos(np.pi * s)                               # 1 upon the tendons, 0 on the lines between them
    pair = np.clip(np.round(s / 2), 0, 4).astype(int)                  # which of the lines between
    s = s + (1 - lead) * 0.42 * np.sin(0.52 * y + np.array([0.4, 2.6, 4.9, 1.5, 3.6])[pair]) * np.interp(y, (-16.0, -9.0, 5.0, 8.0), (0, 1, 1, 0))      # they lean now to the one tendon, now to the other
    begin, end = np.array([(0.6, 7.5), (1.8, 9.5), (0.2, 6.5), (1.2, 9.5), (0.6, 5.5)]).T
    # (they begin beyond the wrist: there is room for the four that lead alone)
    fine = 0.45 * ease((y - begin[pair]) / 3.0) * ease((end[pair] - y) / 3.0)
    much = much * (lead * np.interp(y, (-24.0, -8.0, 3.0, 9.0), (0.45, 0.70, 1.0, 0.9)) + (1 - lead) * fine)
    for k in range(4):
        u, ang, r = around[k + 1]
        bones_ = DIGITS[k]["bones"]
        tip = sum(bones_)
        own = (mine == k) & (u > -1.2) & (r < 2.4)
        go = ease((u + 1.2) / 2.6)
        s = np.where(own, s + (2 * k + 1 + np.clip(ang / 1.25, -1.9, 1.9) - s) * go, s)
        full = ease((2.35 - np.abs(ang)) / 0.8) * np.interp(u, (0.0, tip - 2.6, tip - 1.6), (1.0, 0.75, 0.0)) * (1 - 0.62 * ease(np.abs(ang) / 1.1))
        much = np.where(own, much + (full - much) * go, much)
    region = np.zeros(len(p), int)
    # region 1, the thumb
    u, ang, r = around[0]
    own = (r < 1.75) & (u > -3.6) & (r < reach.min(1)) & (x < -1.2)
    region[own], s[own] = 1, (1 + np.clip(ang / 1.25, -1.9, 1.9))[own]
    tip = np.linalg.norm(THUMB["tip"] - THUMB["knuckle"])
    much = np.where(own, ease((2.1 - np.abs(ang)) / 0.8) * np.interp(u, (-3.6, -2.2, tip - 2.6, tip - 1.6), (0.0, 0.9, 0.7, 0.0)), much)
    # region 2, the palm: round the ball of the thumb, and one above
    palm = (y > -1.5) & (y < 8.6) & (n[:, 2] < -0.25) & ~own & ~((mine >= 0) & (reach.min(1) < 1.3) & (y > 9.0))
    region[palm], s[palm] = 2, np.interp(np.hypot(x + 2.6, y - 2.6), (0.0, 3.9, 6.1, 9.0), (0.1, 1.0, 2.0, 2.9))[palm]
    much = np.where(palm, 0.80 * ease((-n[:, 2] - 0.25) / 0.4) * ease((y + 1.5) / 2.0) * ease((8.6 - y) / 1.5), much)
    side = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1), axis=0)
    side = side[region[side[:, 0]] == region[side[:, 1]]]
    many = np.maximum(np.bincount(side.ravel(), minlength=len(p)), 1)
    out = np.max([np.where(mine == k, around[k + 1][0], -9.0) for k in range(4)], 0)
    free = np.where((y > ARM_END + 1) & (region == 0), 0.5, 0.0) * np.interp(out, (1.2, 2.4), (1, 0))          # threads without kinks: each place takes on something of its neighbours'
    for _ in range(60):
        s = s + free * ((np.bincount(side[:, 0], s[side[:, 1]], len(p)) + np.bincount(side[:, 1], s[side[:, 0]], len(p))) / many - s)
    # region 3, the palm above: a fine line towards each finger
    px = np.stack([np.interp(y, (3.4, d["root"][1] - 0.7), (0.35 + 0.42 * o, d["root"][0])) for d, o in zip(DIGITS, (-1.5, -0.5, 0.5, 1.5))], 1)
    q = np.where(x < px[:, 0], 1 + (x - px[:, 0]) / (px[:, 1] - px[:, 0]), 4 + (x - px[:, 3]) / (px[:, 3] - px[:, 2]))
    for k in range(3):
        q = np.where((x >= px[:, k]) & (x < px[:, k + 1]), k + 1 + (x - px[:, k]) / (px[:, k + 1] - px[:, k]), q)
    high = palm & (np.hypot(x + 2.6, y - 2.6) > 4.25) & (y > 3.0)
    rays = 0.78 * ease((-n[:, 2] - 0.20) / 0.4) * ease((y - 3.0) / 1.4) * ease((np.interp(x, [d["root"][0] for d in DIGITS], [d["root"][1] for d in DIGITS]) + 0.1 - y) / 1.3)      # it fades where the finger folds,
    for k in range(4):                                                 # and goes on along the inner side of the finger
        u, ang, r = around[k + 1]
        side = np.sign(ang) * (np.pi - np.abs(ang))                    # from the middle of the inner side
        inner = (mine == k) & (u > 0.2) & (r < 1.6) & (np.abs(ang) > 2.3)
        high |= inner
        q = np.where(inner, q + (k + 1 - 0.45 * side - np.clip(q, k + 0.55, k + 1.45)) * ease((u - 0.2) / 1.8) + (np.clip(q, k + 0.55, k + 1.45) - q), q)      # without a jump
        rays = np.where(inner, 0.72 * np.interp(u, (1.3, 2.6, sum(DIGITS[k]["bones"][:2]), sum(DIGITS[k]["bones"]) - 0.9), (0.0, 0.9, 0.7, 0.0)), rays)
    region[high], s[high] = 3, q[high]
    much = np.where(high, rays * np.interp(q, (0.4, 0.7, 4.3, 4.6), (0, 1, 1, 0)), much)
    edge = np.zeros(len(p), bool)                                      # where two regions meet nothing is drawn: the number jumps there
    edge[tri[(region[tri] != region[tri[:, :1]]).any(1)].ravel()] = True
    keep = np.where(edge, 0.0, 1.0)
    pairs = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    for _ in range(3):
        low = keep.copy()
        np.minimum.at(low, pairs[:, 0], keep[pairs[:, 1]] + 0.3)
        np.minimum.at(low, pairs[:, 1], keep[pairs[:, 0]] + 0.3)
        keep = np.minimum(low, 1.0)
    much = much * ease(keep)
    return np.stack([32.0 * region + 16.0 + np.clip(s, -12.0, 12.0), much], 1).astype(np.float32)


_BACK_OF_THUMB = np.array([-0.70, 0.0, 0.72])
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
    a[:, 2:3] = 0.30 * (spread - 0.35) - (q[:, 19:20] if q.shape[1] > 19 else 0.0)      # (the 20th, when there is one: how far the thumb lies towards the index, radians)
    a[:, 3:7] = _MORE * (spread - 0.25) * (1 - 0.6 * np.maximum(j[:, 1:, 0], 0)) + (q[:, 20:24] if q.shape[1] > 23 else 0.0)      # (and how each finger leans besides)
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


_PARENT = (0, 0, 0, 2, 3, 0, 5, 6, 0, 8, 9, 0, 11, 12, 0, 14, 15)
_UP, _ALL17, _YZX, _ZXY = np.array(_PARENT), np.arange(17), [1, 2, 0], [2, 0, 1]
_ONES = np.eye(4).ravel()


def _ways():
    """(9, 16): what `duals` makes of the nine numbers of a turn: 4 x 4 products of the parts of its quaternion, x y z w, times four."""
    out = np.zeros((9, 4, 4))
    for k in range(3):
        for i in range(4):
            out[4 * k, i, i] = 1.0 if i in (k, 3) else -1.0
    for a, c, i, j, way in ((2, 1, 0, 3, 1), (0, 2, 1, 3, 1), (1, 0, 2, 3, 1), (0, 1, 0, 1, 0), (0, 2, 0, 2, 0), (1, 2, 1, 2, 0)):
        for u, v in ((i, j), (j, i)):
            out[3 * a + c, u, v], out[3 * c + a, u, v] = 1.0, -1.0 if way else 1.0
    return out.reshape(9, 16)


_WAYS = _ways()


def duals(b):
    """float32 (17, 2, 4): the matrices of one hand as dual quaternions (x, y, z, w; the turn, then the way), as the skin is bent by them: a finger keeps its thickness at its joints, which it does
    not when matrices are mixed. From bone to bone the sign goes with the turn, or a finger that is closed by more than half a turn altogether would tear."""
    m, p = b[:, :3, :3], b[:, :3, 3]
    q = (m.reshape(-1, 9) @ _WAYS + _ONES).reshape(-1, 4, 4)            # four ways to write each turn
    q = q[_ALL17, q.reshape(-1, 16)[:, ::5].argmax(1)]                 # the one with the largest number is the exact one
    q /= np.sqrt((q * q).sum(1, keepdims=True))
    sign, near = [1.0] * len(b), (q * q[_UP]).sum(1).tolist()
    for k, up in enumerate(_PARENT):
        sign[k] = sign[up] if near[k] >= 0 else -sign[up]
    q *= np.array(sign)[:, None]
    v, w = q[:, :3], q[:, 3:]
    return np.stack([q, 0.5 * np.concatenate([w * p + p[:, _YZX] * v[:, _ZXY] - p[:, _ZXY] * v[:, _YZX], -(p * v).sum(1, keepdims=True)], 1)], 1).astype(np.float32)


# the places on a hand that must stay in the picture: (bone, where, how thick it is there), in cm
_KEYS = [(4, THUMB["tip"], 0.6), (3, THUMB["joint"], 0.9), (2, THUMB["knuckle"], 1.1), (0, (-1.6, 1.0, 0.0), 1.2), (0, (2.4, 1.2, -0.3), 1.3)]
for _k, _d in enumerate(DIGITS):
    _l = np.cumsum(_d["bones"])
    _KEYS += [(7 + 3 * _k, _d["root"] + _d["ahead"] * _l[2], 0.5), (6 + 3 * _k, _d["root"] + _d["ahead"] * _l[1], 0.7), (5 + 3 * _k, _d["root"] + _d["ahead"] * _l[0], 0.8), (0, _d["root"], 1.0)]
_KB, _KP, _KR = np.array([k[0] for k in _KEYS]), np.array([[*k[1], 1.0] for k in _KEYS], float), np.array([k[2] for k in _KEYS])
_TB = np.array([4] + [7 + 3 * k for k in range(4)] + [3] + [6 + 3 * k for k in range(4)])      # the five fingertips, then the last joints
_TP = np.array([[*THUMB["tip"], 1.0]] + [[*(d["root"] + d["ahead"] * sum(d["bones"])), 1.0] for d in DIGITS] + [[*THUMB["joint"], 1.0]]
               + [[*(d["root"] + d["ahead"] * sum(d["bones"][:2])), 1.0] for d in DIGITS])
CALM = 0.10                                          # half widths of the picture: how far hands may have to give way in what they do before they are shrunk
EDGE = 0.036                                         # share of the picture that stays free at its rim


def _straight(m):
    """The nearest turn (or mirrored turn) to a 3 x 3 that is one only nearly."""
    u, _, w = np.linalg.svd(m)
    return u @ w


def _long(v):
    return math.sqrt(float(v @ v))


def _soft(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


# A hand that does nothing is bent most at the knuckles, less at the middle joints and least at the last ones, and a little more from finger to finger towards the little one. The other way round,
# straight knuckles and hooked tips, is a claw. How far each digit is bent at its knuckle, radians, the thumb first:
REST = np.array([0.14, 0.24, 0.30, 0.37, 0.46])      # loose, long fingers
GATHER = np.array([0.26, 0.48, 0.56, 0.64, 0.72])    # a soft hollow hand, as if it held water
OPEN = np.array([0.04, 0.10, 0.17, 0.23, 0.33])      # open, and still a little curved: straight fingers side by side are a stop sign. Never bent back
LEANS = np.radians([3.5, -0.6, 2.6, -3.5])            # and each has a direction of its own, + towards the thumb: the middle and the ring finger are a pair, the index and the little one stand a little off
_NIL, _PER = np.array([-0.22, 0.03, -0.05]), np.array([1.45, 1.70, 1.15])      # what `bones` makes of a goal's joint of a finger: _NIL + _PER * it, radians
_T_NIL, _T_PER = np.array([0.0, -0.10, -0.22]), np.array([0.45, 0.85, 1.25])      # and of the thumb's
SECOND, THIRD, HOOK = 0.72, 0.60, 0.14                 # the middle joint against the knuckle, the last against the middle one; how much more than the knuckle (radians) a middle joint may ever be bent


def soft(bend, second=None, third=None):
    """The 15 joint values of a goal for five digits bent so far at the knuckle (radians, the thumb first), as a loose hand bends. second, third: the same of a moment ago, for joints that trail behind. Whatever
    comes in, no finger is hooked: the last joint has at most two thirds of the middle one, and that hardly more than the knuckle."""
    a = np.asarray(bend, float)
    m = SECOND * (a if second is None else np.asarray(second, float)) + 0.05
    l = THIRD * (SECOND * (a if third is None else np.asarray(third, float)) + 0.05)
    m = np.clip(m, 0.03, a + HOOK)
    l = np.clip(l, 0.0, 0.66 * m)
    out = np.empty((5, 3))
    out[1:] = (np.stack([a, m, l], 1)[1:] - _NIL) / _PER
    out[0] = (np.array([a[0], 0.9 * m[0], 0.9 * l[0]]) - _T_NIL) / _T_PER
    return out.ravel()


SLIM = soft((0.10, 0.10, 0.10, 0.11, 0.12))            # on its way through the wall


def unhooked(x, much=1.0):
    """15 joint values with every finger's outer joints held to what `soft` allows; much 0..1: how far. For what a spring, or a mixture of poses, has made of them."""
    if much <= 0.0:
        return x
    q = np.array(x[:15], float).reshape(5, 3)
    a = _NIL + _PER * q[1:]
    a[:, 1] = np.minimum(a[:, 1], np.maximum(a[:, 0], 0.0) + HOOK)
    a[:, 2] = np.minimum(a[:, 2], 0.66 * np.maximum(a[:, 1], 0.0))
    q[1:] += ((a - _NIL) / _PER - q[1:]) * much
    return q.ravel()


# What the hands do over sixteen bars, two at a time: (which, whether they cast, how lively, how much the fingers wave, how far they reach forwards, how close together, how open)
SCENES = (("both", True, 1.0, 1.0, 0.0, 0.0, 0.0),       # as they are, and they cast
          ("both", False, 0.8, 2.6, 0.0, 0.0, 0.90),     # open palms at the viewer, and waves run through the fingers
          ("one", True, 1.0, 1.0, 0.0, 0.0, 0.0),        # one hand alone
          ("both", False, 0.7, 1.2, 0.0, 1.0, 0.0),      # close together
          ("both", True, 1.0, 1.0, 0.0, 0.0, 0.0),
          ("both", False, 0.35, 0.4, 1.0, 0.0, 0.75),    # a slow reach at the viewer
          ("both", False, 0.0, 0.0, 0.35, 0.0, 1.0),     # stillness: two open palms
          ("both", True, 1.0, 1.6, 0.0, 0.3, 0.0))       # and into the next round
FREE = SCENES[0][1:]


def scene(bar, n, much):
    """What a hand does at this place in the music, gently from one to the next (half a bar): (there 0..1, casts, lively, waves, reach, close, open)."""
    k = math.floor(bar / 2.0)
    ease = _soft((bar - 2.0 * k) / 0.5)

    def one(k):
        who, *rest = SCENES[k % 8]
        return np.array([0.0 if who == "one" and n == (k // 8) % 2 else 1.0, *map(float, rest)])
    a, b = one(k - 1), one(k)
    free = np.array([1.0, *map(float, FREE)])
    return free + (a + (b - a) * ease - free) * much, SCENES[k % 8][1] or much < 0.5


def _posed(x):
    """What `bones` needs of a goal's numbers."""
    return np.append(x[:18], x[24])


class _One:
    """One hand: its pose, and where it is. n: 0 the left of the picture, 1 the right."""
    STIFF = np.concatenate([np.tile([10.0, 8.0, 6.5], 5), [9.0, 11.0, 8.0], [2.4, 11.0, 3.0, 3.0, 3.5, 3.0, 9.0]])      # when they are told what to do
    # When they move freely a movement comes from the arm and runs outwards: by so many seconds each part is behind its goal, the forearm first, then the wrist, the palm, the fingers from the little one
    # to the index, joint by joint, the tips last.
    BEHIND = np.concatenate([[0.62, 0.70, 0.78], *(np.array([0.54, 0.62, 0.71]) + 0.065 * (4 - i) for i in range(1, 5)), [0.62, 0.46, 0.46], [0.83, 0.38, 0.38, 0.38, 0.38, 0.38, 0.62]])
    FREE_ = 2.0 / BEHIND

    def __init__(self, n):
        self.played, self.near = False, 1.0                               # hand play moves it now; how free it is, for its thumb
        self.n, self.x, self.speed = n, np.zeros(25), np.zeros(25)        # a goal's numbers, where they are now
        self.hold, self.arm, self.whole, self.told = 0.0, (0.0,) * 4, None, None
        self.x[:15] = soft(REST)
        self.x[15:18] = 0.2, -0.35, 0.0

    @property
    def pose(self):
        """What `bones` needs. A free hand's thumb lies near the index and moves off at the height of a cast; one that is told what to do has it where it is told."""
        return np.concatenate([_posed(self.x), [self.near * (0.46 - 0.34 * min(max(self.x[15] - 0.25, 0.0), 0.6) / 0.6)], self.near * LEANS])

    def goal(self, t, since, want, life, loud, bass, play=None):
        there, _, lively, waves, reach, close, open_wide = play if play is not None else (1.0, *map(float, FREE))
        n = self.n
        loop, clock = getattr(t, "loop", 0.0), t
        sin = lambda k, more=0.0: math.sin(k * t + more) if not loop else math.sin(rate(clock, k) * clock + more)
        quiet = max(lively, 0.06)                                          # still, but not dead
        s = since                                                          # both the same: a pair is mirrored
        gather = 0.85 * _soft((s - 2.6) / 2.6) * (0.35 + 0.65 * math.sin(0.23 * t) ** 2) * (1 - 0.8 * open_wide)
        base = REST + (GATHER - REST) * gather
        base = base + (OPEN + 0.03 - base) * open_wide
        g = np.zeros(25)
        roll = (t * 0.13) % 1.0 * 4.2                                      # now and then the fingers close a little and open again one after the other, from the little one; then they rest
        amount = (0.035 + 0.07 * life) * waves * (0.3 + 0.7 * quiet) + 0.006
        fan = 0.0
        bend = np.zeros(5)
        for i in range(5):
            behind = 4 - i if i else 2                                    # from the little finger to the index; the thumb goes with the middle one
            wave = amount * math.sin(1.55 * t - 0.62 * behind) + 0.3 * amount * math.sin(0.71 * t - 0.4 * behind + (2.4 if i == 0 else 0.0))
            pulse = 0.22 * life * math.exp(-((roll - 0.7 - 0.24 * behind) / 0.34) ** 2) * (i > 0)
            go = s - 0.07 * behind                                        # a cast: they open one after the other, stay open for a breath, and sink back
            open_ = _soft(go / 0.45) * (1.0 - _soft((go - 0.95) / 1.9)) * (0.5 + 0.5 * life)
            fan = max(fan, open_)
            bend[i] = base[i] + wave + pulse * quiet
            bend[i] += (OPEN[i] - bend[i]) * open_
        g[:15] = soft(bend)
        g[24] = 0.34 - 0.20 * fan - 0.10 * open_wide                       # the thumb lies near the index
        g[15] = 0.20 + 0.05 * math.sin(0.53 * t) * life * quiet + 0.12 * open_wide + 0.62 * fan * fan      # fingers nearly together; they spread at the height of a cast alone
        g[16] = -0.46 - 0.16 * gather + (0.06 + 0.18 * life) * quiet * math.sin(0.78 * t + 0.5) - 0.08 * bass * quiet + 0.62 * open_wide * reach
        g[16] += (0.90 - g[16]) * _soft(1.4 * open_wide)                   # an open hand is raised: its palm looks at the viewer
        g[16] += (1.35 - g[16]) * fan
        g[16] = BEND * math.tanh(g[16] / BEND)
        g[17] = 0.10 * math.sin(0.61 * t + 1.0) * (0.4 + life) * quiet
        push = _soft(s / 0.35) * math.exp(-max(s - 0.35, 0.0) / 0.90) * (0.4 + 0.6 * life)
        life = life * quiet
        g[18:24] = (there if want else 0.0, max(push, 0.95 * reach), life * (0.6 * sin(0.37) + 0.3 * sin(0.83)), life * (0.6 * sin(0.49, 2.0) + 0.25 * sin(1.13)) + 0.25 * bass,
                  life * sin(0.41, 0.8), life * sin(0.29) - 5.0 * close)
        return g

    def frame(self, goal, dt, calm, said=None, told=None, acts=False):
        """said: what `live` gave for this hand; told: a mudra (stage.mapping.mudras.Told). acts: hand play has it, with an arm of its own: how it comes out of the wall is not told here."""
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
        if self.x[18] < 0.92 and not acts:                                             # on its way through the wall it is slim and in line with the arm, or the fingers would come through beside the opening
            k = _soft((self.x[18] - 0.62) / 0.30)
            goal = goal.copy()
            goal[:15], goal[15], goal[16:18] = SLIM + (goal[:15] - SLIM) * k, 0.1 + (goal[15] - 0.1) * k, goal[16:18] * k
            if self.x[18] < 0.02:
                self.x[:18], self.speed[:18] = goal[:18], 0.0
        told_ = min(max(self.hold, firm, 1.0 if acts else 0.0), 1.0)
        self.near = 1.0 - told_
        stiff = (self.FREE_ + (self.STIFF * (1 + 4 * self.hold + firm) - self.FREE_) * _soft(min(3 * told_, 1.0))) * (0.6 if calm else 1.0)
        n = max(1, math.ceil(dt * float(stiff.max()) / 0.16))
        for _ in range(n):                                                # small steps: a spring that can neither ring nor run away
            self.speed += (stiff * stiff * (goal - self.x) - 2 * stiff * self.speed) * (dt / n)
            self.x += self.speed * (dt / n)
        self.x[:15] = unhooked(np.clip(self.x[:15], -0.05, 1.25), 1.0 - told_)
        self.x[15] = min(max(self.x[15], 0.0), 1.3)


class _Still:
    """A hand held still for the helper."""

    def __init__(self, o):
        self.n, self.x, self.hold, self.arm, self.whole, self.told, self.pose, self.played = o.n, o.x.copy(), o.hold, o.arm, o.whole, o.told, o.pose, o.played


class Hands:
    def __init__(self):
        self.each, self.t, self.since, self.shown, self.v = (_One(0), _One(1)), 0.0, 9.0, 0, None
        self.casts = True                                                 # whether this place in the music has casts
        self.live = self.play = None                                                  # see the top of this file
        self.come = None                                                  # what a drop wants of them (stage.mapping.drop.Drop.come)
        self.ready, self._waits = False, 0.0                             # whether they have found their place in the picture since they were last away; how long that has taken
        self.show = None                                                  # a mudra: what stage.mapping.mudras.Player.tell gives; `live` wins
        self._wall, self._helper, self._job, self._next = {}, None, None, None
        self._have, self._between, self._pace = None, False, 1            # the helper's last result; whether the middle on the way to it is shown now
        self.tick, self._last, self.pair = 0, None, 1.0                  # frames so far; what was shown last, and when; 0 one hand .. 1 a pair
        self._way = {}                                                   # and which way its sleeve lies
        self._pin = {}                                                   # where each arm comes out of the wall
        self.beside, self._near, self._moved = 0.0, None, 0.0                                                 # how far each hand had to be moved in the last frame, to stay in the picture
        self._tips = ()
        self._fit, self._asked, self._to, self._search = None, None, None, None               # how the pair is moved and shrunk to stay in the picture: now, what for, where that goes

    def cast(self, sure=False):
        """On a beat neon sends a ring of light out as often as it likes; the hands finish one cast, and breathe, before they begin another. sure: now, whatever they do (a drop)."""
        if sure or self.casts and self.since > BREATH:
            self.since = 0.0

    @property
    def on(self):
        return self.shown > 0 and (max(o.x[18] for o in self.each) > 0.004 or self.play is not None and self.play.out)

    def _drawn(self):
        return self.each if self.shown == 2 else self.each[1:]

    def frame(self, v, dt, loud=0.0, bass=0.0, calm=False, loop=0.0, bar=0.0):
        plays = [scene(bar, n, v.get("room_act", 0.0)) for n in (0, 1)]
        self.casts = plays[0][1]
        want, life = int(round(v["room_hands"])), v["room_hand_life"]
        self.v = {k: v[k] for k in ("room_hand_big", "room_hand_reach", "room_hand_apart", "room_hand_y", "room_hand_turn")}
        self.tick += 1
        both = want == 2 or self.show is not None and self.show(0) is not None or self.live is not None and self.live(0) is not None      # a gesture, or a person, may need both
        if want:                                                          # the left one is shown until it is inside the wall; while they withdraw, as many as there were
            self.shown = 2 if both or self.shown == 2 and self.each[0].x[18] > 0.01 else 1
            pair = 1.0 if self.shown == 2 else 0.0
            self.pair = self.pair + (pair - self.pair) * (1 - math.exp(-dt / 0.35)) if self.on else pair
        if not want and not self.on:
            for o in self.each:
                o.x[18:], o.speed[:] = 0, 0
            self.ready, self._waits = False, 0.0
            return
        self.life = life
        pace = 0.66 * (0.55 + 0.75 * life) * (0.5 if calm else 1.0)
        self.t = self.t + dt * pace if not loop else Clock((self.t + dt * pace) % (loop * pace), loop * pace)
        self.since += dt
        for o in self.each:
            said, told, act = self.live(o.n) if self.live is not None else None, self.show(o.n) if self.show is not None else None, plays[o.n][0]
            acts = self.play.said(o.n) if self.play is not None and (said is None or said[1] <= 0.02) else None
            o.played = acts is not None
            if o.played:
                said, told = acts, None
            if want == 1 or said is not None or told is not None or self.play is not None:      # the only hand never leaves, and one that is told what to do, or plays, is not sent away; the one that is not wanted goes
                act = act.copy()
                act[0] = (1.0 if o.n or both else 0.0) * (self.play.there(o.n) if self.play is not None and told is None and (said is None or o.played) else 1.0)
            was = o.x[18]
            o.frame(o.goal(self.t, self.since, want, life, loud, bass, act), dt, calm, said, told, o.played)
            if self.come is not None and want and self.play is None and (said is None or said[1] <= 0.02):      # (a person's own hand is not taken away, and hands that play with the room have arms of their own)
                kind, far = self.come
                o.x[18], o.speed[18] = min(was, o.x[18], far) if kind == "in" else far, 0.0
            if not o.played and not self.ready and self._search is not None and self._waits < 1.5:      # still looking for their place: nobody sees them there, or they would slide
                o.x[18], o.speed[18] = min(o.x[18], 0.02), 0.0
        self._waits += dt if not self.ready else 0.0

    def charge(self):
        """0..1: light that gathers in the palms before a cast and leaves with it."""
        held = max((o.told[2] for o in self.each if o.told is not None), default=0.0)      # a held gesture is not a means to throw light
        return (1.0 - held) * min(1.0, 0.85 * _soft((self.since - 1.0) / 2.2) + math.exp(-self.since / 0.16))

    @staticmethod
    def _seen_as(space, root, big):
        """By how much a hand before that place has to be larger, or smaller, to look in the picture as it would before the middle of the set: two hands of one person are the same size, whichever wall each lies on."""
        def step(root):
            out = 0.9 * big * space.half(root)
            at = root + (space.eye - root) / max(_long(space.eye - root), 1e-6) * min(out, 0.6 * _long(space.eye - root))
            a, b, c, d = pixels(space, np.array([at - 0.2 * out * space.right, at + 0.2 * out * space.right, at - 0.2 * out * space.over, at + 0.2 * out * space.over])) * (1.0, space.g.size[1] / space.g.size[0])
            return 0.5 * (_long(a - b) + _long(c - d))
        there = step(root)
        return min(max(step(np.asarray(space.g.middle, float)) / there, 0.75), 1.5) if there > 1e-6 else 1.0

    def _place(self, o, space, middle, fit=(0.0, 0.0, 1.0, 1.0), x=None):
        """4 x 4 from a hand's cm to the world. It comes out of the wall beside `middle` (half widths of the picture, y up) and reaches at the viewer, spread outwards; its shape is that of a
        right hand, thumb inwards, for the one at the left; the other is its mirror image. fit: the pair's middle moved to the right and up, how much of `apart`, and of the size, is left."""
        gesture, scale, middle = middle, fit[3], (middle[0] + fit[0], middle[1] + fit[1])
        v, (come, push, across, up, roll, turn) = self.v, (o.x if x is None else x)[18:24]
        lift_, turn_, dx, dy = o.arm if x is None else (0.0,) * 4
        x_free = x is None
        side = 1.0 if o.n else -1.0
        one = 0.6 * v["room_hand_apart"]
        apart = fit[2] * (one + (v["room_hand_apart"] - one) * self.pair)
        if self.shown == 2 or self.pair > 0.01:
            apart += (max(apart, 0.62 * scale * v["room_hand_big"], self.beside) - apart) * self.pair      # two arms beside each other, not one across the other, and both clear of a 3D shape
        key = (space.number, round(middle[0], 3), round(middle[1], 3), round(side * apart, 3), v["room_hand_y"])
        if self._wall.get(o.n, (None,))[0] != key:                        # it keeps its wall, however it drifts
            at, wall = space.wall_at(middle[0] + side * apart, middle[1] + v["room_hand_y"])
            self._wall[o.n] = (key, wall, self._seen_as(space, at, v["room_hand_big"]))
        wall, seen_as = self._wall[o.n][1:]
        root, _ = space.wall_at(middle[0] + side * apart + 0.03 * across * side + dx, middle[1] + v["room_hand_y"] + 0.04 * up + dy, only=wall)
        long_ = scale * v["room_hand_big"] * space.half(root) * (1 + (seen_as - 1) * (self.pair if self.shown == 2 else 0.0))
        far = _long(space.eye - root)
        long_ /= 1.0 + 1.1 * long_ / far                                  # it comes nearer to the viewer, which makes it look larger: the size that was asked for is the one that is seen
        out = min(long_ * (0.80 + 0.9 * v["room_hand_reach"]), max((0.74 * far - 0.85 * long_) / 0.70, 0.35 * long_))      # so much of the forearm is seen; never into the viewer's face
        right, high, front = space.looks(root, "viewer", wall)
        push_, two = min(max(push, 0.0), 1.0), self.pair if self.shown == 2 else 0.0
        yaw = math.radians(47 + 34 * v["room_hand_turn"] + TURN * turn - 40 * push_) + turn_
        # Two hands: each arm comes from its own side of the picture and reaches inwards and at the viewer. Out of the middle, spread outwards, both would come from one place and read as one long arm.
        yaw += two * (math.radians(INWARDS + 22 * v["room_hand_turn"] + 0.5 * TURN * turn + 30 * push_) + turn_ - yaw)
        pitch = math.radians(8 + 6 * up + 18 * two * push_) + lift_                                 # the arm rises out of the wall, the hand falls from the wrist
        along = lambda yaw: math.cos(pitch) * (math.cos(yaw) * front + side * math.sin(yaw) * right) + math.sin(pitch) * high
        N, off = space.normals, space.off
        free, more, own = N @ root - off, np.array([out, out + long_]), np.arange(len(off)) == wall

        def room(d):                                                      # how far wrist and fingertips are clear of the walls; the wrist comes out of its own
            at = free[:, None] + (N @ d)[:, None] * more
            at[own, 0] = 9.0
            return float(at.min()) - 0.15 * long_
        a = room(along(yaw))
        b = room(along(-0.35)) if a < 0 else a
        gave = 0.0
        if a < 0 < b - a:                                                 # near a corner it would reach into the next wall: it turns inwards, as far as it must and as far as that helps
            yaw += (-0.35 - yaw) * min(-a / (b - a), 1.0) * _soft((b - a) / (0.25 * long_))
            gave = min(-a / (b - a), 1.0)
        ahead = along(yaw)
        moved = two * out * (along(math.radians(47)) - ahead)            # the hands stay where they are looked for; it is the arms that come from elsewhere, along the wall
        root = root + moved - (N[wall] @ moved) * N[wall]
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
        away = _unit(ahead + two * front)                                 # it withdraws more straight than it points, or a hand from the side would leave the picture on its way
        m[:3, 3] = root + ahead * out - away * ((1 - come) * (out + 1.2 * long_)) + (front * 0.10 * long_ * push)
        self._moved = gave                                              # how far it had to leave the way it would go: `_searching` counts that as room that is missing
        if x_whole := (o.whole if x_free else None):                      # the hand itself is told where it is and which way it looks: the arm follows
            y_, p_, r_, wx, wy, off = x_whole
            root, _ = space.wall_at(gesture[0] + wx, gesture[1] + wy)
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
            root, wall = space.wall_at(gesture[0] + at[0], gesture[1] + v["room_hand_y"] + at[1])
            long_ = scale * v["room_hand_big"] * space.half(root)
            F, k1 = space.looks(root, "viewer", wall).T, long_ / LONG
            k1 /= 1.0 + 0.9 * long_ * at[2] / _long(space.eye - root)       # as large as asked for where it stands: the hands and the way between them alike, or what touches would not
            to = F @ rel[:3, :3] @ bones(np.append(np.zeros(16), o.x[16:18]))[0, 0, :3, :3].T
            m[:3, :3] = _straight(m[:3, :3] / k * (1 - firm) + to * firm) * (k + (k1 - k) * firm)
            there = root + F[:, 2] * long_ * at[2] + F @ rel[:3, 3] * k1
            m[:3, 3] += (there + (1 - come) * (root - F[:, 2] * 1.3 * long_ - there) - m[:3, 3]) * firm
        return m

    def ahead(self, space, middle):
        """(bodies, palms, sleeves) for the show. A helper works them out for every second frame, while the render thread waits for the graphics card; a frame between two results shows the middle of
        them. When there is nothing yet, or the helper is late, it is waited for: what the hands remember from frame to frame is never touched by two threads at once."""
        if self._last is not None and self._last[:2] == (self.tick, space.number) and self._last[2] == middle:
            return self._last[3]                                         # the same frame again (it is frozen, or drawn twice)
        got, asked = self._waited()
        gap = self._last is None or self.tick - self._last[0] > 6
        if got is None or not got[0] or gap or asked is not space.g:     # a result from another place of the viewer is a frame old and good enough; one from another room is not
            got = None
        if gap:                                                          # they were not drawn for a while (blackout, another look): they start where they are now
            self._have, self._between = None, False
            self._near, self._pin, self._way = None, {}, {}
        self._next = (space, middle)
        if got is not None:
            old, self._have = self._have, got
            self._between = old is not None
            out = _middle(old, got) if self._between else got
        elif self._between and self._have is not None:                   # the middle was shown: now the result itself
            self._between, out = False, self._have
        else:                                                            # nobody has asked the helper: worked out here
            self._between, out = False, self._all(space, middle, None)
            self._have = out if out[0] else None
        self._last = (self.tick, space.number, middle, out)
        return out

    def _waited(self):
        """The helper's result, or None, and the room it was asked for. From here on the helper is at rest."""
        job, self._job = self._job, None
        if job is None:
            return None, None
        try:
            return job[1].result(), job[0].g
        except Exception:                                                # noqa: BLE001  it is worked out on the render thread then, where an error is told
            return None, None

    def _all(self, space, middle, drawn):
        b = self.bodies(space, middle, drawn)
        return (b, palms(b, space), self.sleeves(b, space, drawn)) if b else ([], [], [])

    def prepare(self):
        """The next hands, by the helper. Called when this frame's picture is on its way: from there on the render thread only waits; earlier the two would hold each other up."""
        if self._next is None or not self.on or self._between or self._job is not None or self._helper is False:
            return                                                       # (after a middle the result itself is shown first)
        (space, middle), self._next = self._next, None
        still = [_Still(o) for o in self._drawn()]                      # as they are now: the show moves on meanwhile

        def work():
            self._pace = 2                                               # everything that follows gently has two frames' way to go
            try:
                return self._all(space, middle, still)
            finally:
                self._pace = 1
        try:
            if self._helper is None:
                from concurrent.futures import ThreadPoolExecutor
                self._helper = ThreadPoolExecutor(1, thread_name_prefix="hands")
            self._job = (space, self._helper.submit(work))
        except RuntimeError:                                             # no thread to be had: the render thread does it from now on
            self._helper = False

    def _rate(self, r):
        return 1.0 - (1.0 - r) ** self._pace

    def bodies(self, space, middle=(0.0, 0.0), drawn=None):
        """[(17 bone matrices, the matrix to the world), ...]; none while they are inside the wall."""
        if not self.on:
            return []
        drawn = drawn or self._drawn()
        fit = self._fitted(space, middle)
        scale = fit[3]
        B, firm = bones(np.stack([o.pose for o in drawn])), max((o.told[2] for o in drawn if o.told is not None), default=0.0)
        if firm > 0.0:
            scale += (min(1.0, 1.25 * scale) - scale) * firm              # a gesture stands still: it needs no room for casts
        come = [min(max(2 * o.x[18] - 1, 0.0), 1.0) for o in drawn]
        arms = {i: m for i, o in enumerate(drawn) if o.played and self.play is not None and (m := self.play.body(o.n, B[i])) is not None}      # these stand as they are
        for turn in range(2):
            M = np.stack([self._place(o, space, middle, (*fit[:3], scale)) for o in drawn])
            at = self._keys(B, M)                                        # both hands at once: this runs in every frame
            cm = [_long(m[:3, 1]) for m in M]
            free = np.array([0.0 if i in arms else 1.0 for i in range(len(drawn))])      # how far the rules of the room hold for a hand
            for i, m in arms.items():
                M[i] = m
            if arms:
                at, cm = self._keys(B, M), [_long(m[:3, 1]) for m in M]
            half = [space.half(m[:3, 3]) for m in M]
            if max(come) > 0.0:
                aside = self._clear(space, at, cm) * (np.array(come) * free)[:, None]
                M[:, :3, 3] += aside
                at += aside[:, None]
            big = 1.0
            if firm > 0.0:
                lo, hi, _ = self._extent(space, at, cm)
                big = 1.0 + max((max(float((hi[k] - lo[k]).max()) / (1.0 - 2 * EDGE), 1.0) - 1.0) * self._out(o) for k, o in enumerate(drawn))
            if big < 1.005:
                break
            scale /= big * 1.01                                          # (only a gesture that is larger than the picture)
        # whatever they do just now: no finger leaves the picture. From where the last frame had to put them, one look is enough to say where they have to be now; it goes a part of the way,
        # or where the picture runs from one wall onto the next they would tremble
        steady = self._near is not None and len(self._near) == len(drawn)
        near, tall = np.array(self._near) if steady else np.zeros((len(drawn), 2)), space.g.size[0] / space.g.size[1]
        outs, over = np.array([self._out(o) for o in drawn]), np.stack([space.right, space.over])
        for again in range(1 if steady else 6):
            lo, hi, z = self._extent(space, at + ((near * np.array(half)[:, None]) @ over)[:, None], cm)
            gain = (0.5 * M[:, 2, 3] / z)[:, None] * np.array([1.0, -tall])        # what a step of a hand is in the picture
            to = self._go(lo - gain * near, hi - gain * near) / gain * (outs * free)[:, None]
            near = near + (0.7 if steady else 1.0) * (to - near)
            if firm > 0.0 and len(near) == 2:                             # hands that belong together move together
                both = np.where(np.abs(near[0]) > np.abs(near[1]), near[0], near[1])
                near = near + (both - near) * firm
        near = near * free[:, None]
        self._near = near
        M[:, :3, 3] += (near * np.array(half)[:, None]) @ over
        for i, o in enumerate(drawn):                                      # one that is in the wall is in it altogether, however the wall and the viewer stand: no finger looks out
            deep = _soft((0.30 - o.x[18]) / 0.25) if i not in arms else 0.0
            if deep > 0.0 and o.n in self._wall:
                n, w = space.normals[self._wall[o.n][1]], self._wall[o.n][1]
                out_ = float((self._keys(B[i:i + 1], M[i:i + 1])[0] @ n - space.off[w]).max()) + 1.5 * cm[i]
                M[i, :3, 3] -= n * (max(out_, 0.0) * deep)
        out = [(b, m) if i in arms else self._rooted(o, space, b, m) for i, (o, b, m) in enumerate(zip(drawn, B, M))]
        for i in arms:
            self._pin.pop(drawn[i].n, None)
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

    @property
    def openings(self):
        """Where the arms come out of the walls, as last drawn: rows as `openings` gives them."""
        return self._have[2] if self.on and self._have is not None else ()

    def fingertips(self):
        """[(x px, y px, nx, ny, steady 0..1, hand 0 | 1), ...] of the output, y down: where the drawn fingertips are and where they point. Empty without hands."""
        rows, space = self.tips()
        out = []
        for n, _, p, q, _ in rows:
            if self.each[n].x[18] < 0.03 and not self.each[n].played:       # it is in the wall
                continue
            d = (p - q) * space.g.size
            d /= np.maximum(np.hypot(*d.T), 1e-6)[:, None]
            steady = 1.0 / (1.0 + 0.5 * float(np.abs(self.each[n].speed).max()))
            out += [(float(p[k, 0] * space.g.size[0]), float(p[k, 1] * space.g.size[1]), float(d[k, 0]), float(d[k, 1]), steady, n) for k in range(5)]
        return out

    def _rooted(self, o, space, b, m):
        """The arm keeps its place in the wall while the hand moves: it turns about the wrist until it comes from there. The hand itself stays as it is."""
        k = _long(m[:3, 1])
        old, wrist = m[:3, 1] / k, m[:3, 3]
        far, wall, _ = _back(space, wrist, old)
        if wall < 0 or far <= 1e-6:                                      # no wall behind it, or the wrist itself is still inside: there is no arm to turn
            self._pin.pop(o.n, None)
            return b, m
        at = wrist - old * far
        was = self._pin.get(o.n)
        if was is None or was[0] is not space.g or was[2] != wall:
            pin = at
        else:
            pin = was[1] + self._rate(0.012 + 0.988 * _soft((0.6 - o.x[18]) / 0.4)) * (at - was[1])      # while it comes out or goes in it goes where it will, and there is no jump between the two
        new = _unit(wrist - pin)
        c = float(old @ new)
        if c < 0.82:                                                     # not further than a wrist can follow
            new = 0.82 * old + math.sqrt(1 - 0.82 ** 2) * _unit(new - c * old)
            c = 0.82
            down = float(space.normals[wall] @ new)
            if down > 0.05:
                pin = wrist - new * float(space.normals[wall] @ wrist - space.off[wall]) / down
        self._pin[o.n] = space.g, pin, wall
        hand = (m[:3, :3] @ b[0][:3, 1]) / k                             # which way the hand itself points
        free = 1.0 - (o.told[2] if o.told is not None else 0.0)          # a held gesture stays exactly as it is
        yields = _turn(hand, new, free * max(math.acos(min(max(float(hand @ new), -1.0), 1.0)) - BEND, 0.0))      # a wrist bends so far and no further: then the hand goes with the arm, which keeps its place
        if c > 0.999999 and yields is None:
            return b, m
        turn, m = _turn(old, new, math.acos(min(c, 1.0))), m.copy()
        turn = np.eye(3) if turn is None else turn
        own = m[:3, :3] / k
        m[:3, :3] = turn @ m[:3, :3]
        back = np.eye(4)
        back[:3, :3] = own.T @ turn.T @ (own if yields is None else yields @ own)      # what the arm turns, the hand turns back
        arm, b = b[1], back @ b
        b[1] = arm
        return b, m

    def sleeves(self, bodies, space, drawn=None):
        """`openings`, once a frame, for the show: a sleeve lies on the wall, so it turns after its arm only slowly."""
        out = []
        for o, body in zip(drawn or self._drawn(), bodies):
            for c, u, v, w in openings([body], space):
                n, long_, wide = space.normals[w], _long(u), _long(v)
                d, was = u / long_, self._way.get(o.n)
                if was is not None and was[0] is space.g and was[2] == w and c[3] > 0.05 and not o.played:
                    d = _unit(was[1] + self._rate(0.012) * (d - was[1]))
                self._way[o.n] = space.g, d, w
                out.append((c, d * long_, cross(n, d) * wide, w))
        return out

    @staticmethod
    def _keys(b, m):
        """(hands, places, 3): where the places that must stay in the picture are. b: (hands, 17, 4, 4), m: (hands, 4, 4)."""
        return ((b[:, _KB] @ _KP[None, :, :, None])[..., 0] @ m.transpose(0, 2, 1))[..., :3]

    @staticmethod
    def _clear(space, at, cm):
        """What is still missing to keep wrist, knuckles and fingertips out of every wall: the way to go for each hand, in the world."""
        need = np.maximum((_KR + 0.6)[None, :, None] * np.array(cm)[:, None, None] - (at @ space.normals.T - space.off), 0.0).max(1)
        return need @ space.normals

    @staticmethod
    def _out(o):
        """0..1: how far a hand has come out of the wall, for the rule that keeps it in the picture. It has to come in gently, or the hand jumps."""
        k = min(max((o.x[18] - 0.05) / 0.3, 0.0), 1.0)                     # whole as long as fingers are still seen
        return k * k * (3 - 2 * k)

    @staticmethod
    def _extent(space, at, cm):
        """(least, most) x and y in the picture for each hand, 0..1, y down, of all that must stay in it, and how far from the projector that is."""
        z = np.maximum(at[..., 2], 0.05)
        r = (_KR * np.array(cm)[:, None] * (space.g.focal * 1.1) / z)[..., None] / space.g.size      # how thick it is there, seen from the projector, nearly
        p = pixels(space, at.reshape(-1, 3)).reshape(*at.shape[:2], 2)
        return (p - r).min(1), (p + r).max(1), 0.5 * (z.min(1) + z.max(1))

    @staticmethod
    def _go(lo, hi):
        """What has to be added to be in the picture."""
        return np.where(hi - lo > 1.0 - 2 * EDGE, 0.5 - 0.5 * (lo + hi), np.maximum(EDGE - lo, 0) - np.maximum(hi - (1 - EDGE), 0))

    def _fitted(self, space, middle):
        """(the pair's middle to the right, up, how much of `apart`, how much of the size): how they find room in the projected picture and between the walls in all they do, and stay a mirrored pair. It is worked
        out when a wish or the room changes, and followed gently; that no finger leaves the picture is seen to in every frame, by moving."""
        key = (space.number, self.shown, *np.round((self.beside, *middle, *self.v.values(), self.life), 3))
        if key != self._asked and self._search is None:
            self._asked, self._search = key, self._searching(space, middle)
        early = max(o.x[18] for o in self._drawn()) < 0.35                # still in the wall: nobody sees them
        for _ in range(5 if early and not self.ready else 1 if self._to is not None or early else 99):      # one step a frame, so that no frame pays for all of it; some more while they wait for it
            if self._search is None:
                break
            got = next(self._search, None)
            if got is None:
                self._search = None
            else:
                self._to = got
        self.ready = self.ready or self._search is None
        if self._to is None:
            return np.array([0.0, 0.0, 1.0, 0.8])
        self._fit = self._to if self._fit is None or early else self._fit + (self._to - self._fit) * self._rate(0.06)
        return self._fit

    def _searching(self, space, middle, least=0.8):
        """The answer for `_fitted`, a step at a time. They look for another place first, then stand closer together, and are shrunk last and not below `least`: large hands are what counts."""
        todo = []
        for o in self._drawn():
            looks = [o.goal(t, s, 1, self.life, 0.6, b) for t, s, b in ((1.0, 3.6, 0.0), (3.1, 0.3, 0.8))]
            todo += [(o, b, x) for b, x in zip(bones(np.stack([_posed(x) for x in looks])), looks)]

        def missing(fit):
            """How much room they lack, in half widths of the picture."""
            bad, sides = 0.0, [[], []]
            for o, b, x in todo:
                m = self._place(o, space, middle, fit, x=x)
                at, cm = self._keys(b[None], m[None]), [_long(m[:3, 1])]
                aside = self._clear(space, at, cm)[0]
                bad = max(bad, 0.6 * self._moved, _long(aside) / space.half(m[:3, 3] + aside))
                (lo,), (hi,), _ = self._extent(space, at + aside, cm)
                bad = max(bad, 2 * float(np.maximum(np.maximum(EDGE - lo, hi - (1 - EDGE)), 0).max()))
                sides[o.n].append((lo[0], hi[0]))
            if sides[0] and sides[1]:                                    # and they do not reach across each other
                bad = max(bad, 2 * max(a[1] - b[0] for a, b in zip(*sides)))
            return bad

        settled, best = self._to, None
        for scale in (1.0, 0.9, least):
            for apart in (1.0, 0.5):
                for y in (0.0, 0.14, -0.14):
                    for x in (0.0, 0.12, -0.12, 0.24, -0.24, 0.36, -0.36) if self.beside == 0.0 else (0.0,):      # a shape stays in their middle
                        fit = np.array([x, y, apart, scale])
                        cost = missing(fit)
                        rank = max(cost, CALM) + 0.05 * abs(x) + 0.04 * abs(y) + 0.02 * (1 - apart) + 0.6 * (1 - scale)
                        if best is None or rank < best[0]:
                            best = rank, fit, cost
                        if cost <= CALM and x == 0.0 and y == 0.0:
                            yield fit
                            return
                        yield settled if settled is not None else best[1]      # until it is settled they stay as they are
            if best[2] <= CALM:
                break
        yield best[1]


INWARDS = -32                  # degrees: how far each arm of a pair points at the middle
BREATH = 4.2                   # seconds from one cast of the hands to the next, at least: it takes them three to open and sink back
BEND = 0.86                    # radians: as far as a wrist bends, up or down
ARM = 3.9                      # cm: how thick the forearm is, half of it


def _turn(a, b, angle):
    """3 x 3: turns by `angle` from the direction a towards b; None when there is nothing to turn."""
    x = cross(a, b)
    s = _long(x)
    if angle < 1e-6 or s < 1e-9:
        return None
    x = x / s
    K = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)


def _middle(a, b):
    """Halfway between two results of `Hands._all`, a frame or two apart."""
    if len(a[0]) != len(b[0]) or len(a[2]) != len(b[2]) or any(p[3] != q[3] for p, q in zip(a[2], b[2])):
        return b
    half = lambda p, q: 0.5 * (p + q)
    return ([(half(p[0], q[0]), half(p[1], q[1])) for p, q in zip(a[0], b[0])], [tuple(0.5 * (x + y) for x, y in zip(p, q)) for p, q in zip(a[1], b[1])],
            [(half(p[0], q[0]), half(p[1], q[1]), half(p[2], q[2]), q[3]) for p, q in zip(a[2], b[2])])


def _back(space, wrist, d):
    """(how far, which wall, how steeply) from a wrist back along the arm until it meets a wall; wall -1 when it meets none."""
    best = math.inf, -1, 0.0
    x, y, z = wrist.tolist()
    a, b, c = d.tolist()
    for w, ((nx, ny, nz), off) in enumerate(zip(space.normals.tolist(), space.off.tolist())):
        down = nx * a + ny * b + nz * c
        if down > 0.05:
            t = (nx * x + ny * y + nz * z - off) / down
            if t < best[0]:
                best = t, w, down
    return best


def openings(bodies, space):
    """Where the arms come out of the walls, a row each: the middle, how far it is open 0..1; half its length and half its width as arrows on the wall, the first one the way the arm goes; the wall."""
    out = []
    for _, m in bodies:
        long_, wrist = _long(m[:3, 1]), m[:3, 3]                         # a cm
        d = m[:3, 1] / long_
        t, w, down = _back(space, wrist, d)
        if w < 0:
            continue
        n, open_ = space.normals[w], _soft((t / long_ + 23.0) / 8.0)      # the sleeve opens first, then the hand comes through; one that is wholly in the wall leaves nothing open
        u = d - down * n
        size = _long(u)
        u = u / size if size > 1e-3 else space.right - (space.right @ n) * n
        r = 1.18 * ARM * long_
        out.append((np.append(wrist - d * t, open_), u * r * min(1.0 / down, 2.4), cross(n, u) * r, w))
    return out


def palms(bodies, space):
    """Where the viewer sees the palms, 0..1 of the projector's picture, y down: a cast leaves from there."""
    return [space.pixel((m @ (b[0] @ np.array([-0.2, 6.5, -1.4, 1.0])))[:3]) for b, m in bodies]
