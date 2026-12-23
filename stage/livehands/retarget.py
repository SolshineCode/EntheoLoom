"""From 21 points of a person's hand to the pose of the drawn one (stage.mapping.hands).

Hands differ in their proportions, so it is not places that are carried over but directions: every bone of the drawn hand points where the person's does. One thing matters more than
directions: where a fingertip meets the thumb in life, it meets it on the wall, or no mudra could be read. So a gap that closes in life is closed in the drawn hand as well, by the
few degrees that takes. Every number stays inside what the drawn hand can do without looking broken.

    fit(points, side, last)   -> Fit(pose, turn, gaps, open)
    arm(turn)                 -> Arm(pitch, yaw, roll, lift, lean): how the forearm comes and how the wrist bends, so that the palm looks where the person's looks

Axes: `turn` is a 3 x 3 from the hand's own axes (x to the little finger, y to the fingers, z out of the back) to the picture's (x right, y up, z to the camera), for a RIGHT hand; a left
hand is looked at in a mirror first, so both go through the same arithmetic."""
import math
from dataclasses import dataclass

import numpy as np

from ..mapping import hands as H

TIPS = (4, 8, 12, 16, 20)
PALM = [0, 5, 9, 13, 17]
_ROOTS = np.array([[0.0, 0.0, 0.0]] + [d["root"] for d in H.DIGITS])
_ENDS = np.array([[H.THUMB["knuckle"], H.THUMB["joint"], H.THUMB["tip"]]]
                 + [[d["root"] + d["ahead"] * sum(d["bones"][:k + 1]) for k in range(3)] for d in H.DIGITS])      # (digit, bone, 3): where each bone ends when the hand is straight
_START = np.array([H.THUMB["root"]] + [d["root"] for d in H.DIGITS])
THICK = np.array([H.THUMB["thick"][3]] + [d["thick"][3] for d in H.DIGITS])
TOUCH = 0.85 * (THICK[0] + THICK[1:])                # cm between the middles of two tips that touch, thumb to each finger
NEAR, APART = 1.9, 3.4         # cm: a gap this small in life is a touch; one this large is none
LOW, HIGH = np.r_[np.full(15, -0.05), 0.0, 0.0], np.r_[np.full(3, 1.0), np.full(12, 1.2), 1.3, 1.0]      # 15 joints, spread, the thumb's opposition
WEIGHT = np.array([1.0, 1.0, 0.8])                   # of the three bones of a digit: the last is the least well seen
STEP = 0.02


@dataclass
class Fit:
    pose: np.ndarray           # 17 numbers: 15 joints 0..1, how far the fingers are spread, how far the thumb is set against them
    turn: np.ndarray           # 3 x 3, see above
    gaps: np.ndarray           # cm from the thumb's tip to the four others', in the drawn hand's size
    curl: np.ndarray           # how far each digit is closed, 0..1, thumb first
    error: float               # degrees: how far the drawn bones point away from the person's, on average


@dataclass
class Arm:
    pitch: float
    yaw: float
    roll: float
    lift: float
    lean: float


def joints(pose):
    """(n, 5, 4, 3): where each digit begins and its bones end, in cm, for n poses of 17 numbers."""
    q = np.atleast_2d(pose)
    b = H.bones(np.c_[q[:, :16], np.zeros((len(q), 2)), q[:, 16:]])[:, 2:].reshape(len(q), 5, 3, 4, 4)
    e = np.einsum("nfkij,fkj->nfki", b[..., :3, :3], _ENDS) + b[..., :3, 3]
    return np.concatenate([np.broadcast_to(_START[:, None], (len(q), 5, 1, 3)), e], 2)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _soft(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def palm(points):
    """(turn, scale, middle) of the drawn palm laid onto the person's: the best fit of wrist and knuckles."""
    p = points[PALM]
    a, b = _ROOTS - _ROOTS.mean(0), p - p.mean(0)
    u, s, vt = np.linalg.svd(b.T @ a)
    d = np.array([1.0, 1.0, np.sign(np.linalg.det(u @ vt)) or 1.0])
    return (u * d) @ vt, float((s * d).sum() / (a * a).sum()), p.mean(0) - 0.0


def _begin(d):
    """A first guess from the bends alone. d: (5, 3, 3) directions."""
    out = np.empty(17)
    bend = lambda a, b: math.acos(min(max(float(a @ b), -1.0), 1.0))
    for i in range(1, 5):
        up = math.atan2(-d[i, 0, 2], math.hypot(d[i, 0, 0], d[i, 0, 1])) if d[i, 0, 1] > 0 else math.pi - math.atan2(-d[i, 0, 2], -d[i, 0, 1])
        out[3 * i:3 * i + 3] = (up + 0.22) / 1.45, (bend(d[i, 0], d[i, 1]) - 0.03) / 1.70, (bend(d[i, 1], d[i, 2]) + 0.05) / 1.15
    out[:3] = 0.35, (bend(d[0, 0], d[0, 1]) + 0.10) / 0.85, (bend(d[0, 1], d[0, 2]) + 0.22) / 1.25
    out[15:] = 0.4, 0.3
    return np.clip(out, LOW, HIGH)


_TRY = np.zeros((6, 17))                              # nothing; the first, second, third joint of every digit at once (no digit moves another one's); the spread; the opposition
for _k in range(3):
    _TRY[1 + _k, _k:15:3] = STEP
_TRY[4, 15] = _TRY[5, 16] = STEP
_WHO = np.arange(5)


def _slope(x, want, hold, ask):
    """(what is missing (49,), how each of the 17 numbers changes it (49, 17)): the directions of the 15 bones, and the four gaps to the thumb."""
    j = joints(x + _TRY)
    d = _unit(np.diff(j, axis=2)) * WEIGHT[None, None, :, None]
    tip = j[:, :, 3]
    way = tip[0, 1:] - tip[0, 0]
    far = np.maximum(np.linalg.norm(way, axis=1), 1e-6)
    u, pull = way / far[:, None], 1.6 * hold
    r = np.r_[(d[0] - want * WEIGHT[None, :, None]).reshape(-1), pull * (far - ask)]
    bone, end = (d[1:] - d[0]) / STEP, (tip[1:] - tip[0]) / STEP      # (5 tries, 5 digits, ...)
    jac = np.zeros((49, 17))
    dig = jac[:45].reshape(5, 9, 17)
    for k in range(3):
        dig[_WHO, :, 3 * _WHO + k] = bone[k].reshape(5, 9)
        jac[45 + _WHO[:4], 3 * _WHO[1:] + k] = pull * (u * end[k, 1:]).sum(1)
        jac[45:, k] = -pull * (u @ end[k, 0])
    dig[:, :, 15] = bone[3].reshape(5, 9)
    dig[0, :, 16] = bone[4, 0].reshape(9)
    jac[45:, 15] = pull * ((u * end[3, 1:]).sum(1) - u @ end[3, 0])
    jac[45:, 16] = -pull * (u @ end[4, 0])
    return r, jac


def fit(points, side="right", last=None, rounds=5, closed=None, touching=None):
    """points: (21, 3) in cm, x right, y up, z to the camera. last: the pose (17) found in the picture before, a good place to begin. closed, touching: (4,) 0..1, what several signs
    together say of each finger (stage.livehands.signs); without them only the gaps between the points count."""
    p = np.asarray(points, float) * (-1.0 if side == "left" else 1.0, 1.0, 1.0)
    turn, scale, _ = palm(p)
    scale = max(scale, 1e-6)
    q = (p - p[0]) @ turn / scale
    chain = q[1:].reshape(5, 4, 3)
    want = _unit(np.diff(chain, axis=1))
    gaps = np.linalg.norm(q[list(TIPS[1:])] - q[4], axis=1)
    hold = np.array([1.0 - _soft((g - NEAR) / (APART - NEAR)) for g in gaps]) if touching is None else np.array([_soft((t - 0.40) / 0.30) for t in touching])
    x = _begin(want)
    if last is not None:                                              # the better of the two beginnings
        two = joints(np.stack([x, last]))
        off = ((_unit(np.diff(two, axis=2)) - want) ** 2).sum((1, 2, 3))
        x = np.array(last, float) if off[1] < off[0] else x
    ask = np.where(gaps < NEAR, TOUCH, np.maximum(gaps - NEAR + TOUCH, TOUCH))
    if touching is not None:
        ask = TOUCH + (ask - TOUCH) * (1 - hold)

    rounds += 3 * bool((hold > 0.02).any())
    for _ in range(rounds):
        r, jac = _slope(x, want, hold, ask)
        old, x = x, np.clip(x - np.clip(np.linalg.solve(jac.T @ jac + 0.012 * np.eye(17), jac.T @ r), -0.35, 0.35), LOW, HIGH)
        if np.abs(x - old).max() < 0.012:                             # a hand that is followed gets here in two or three
            break
    if closed is not None:                                            # a finger that is surely closed is drawn closed, also where its points were guessed badly
        for i in range(4):
            k = _soft((closed[i] - 0.60) / 0.30) * (1 - hold[i])
            x[3 * i + 3:3 * i + 6] = np.maximum(x[3 * i + 3:3 * i + 6], k * 1.0 + (1 - k) * x[3 * i + 3:3 * i + 6])
    got = joints(x)
    cos = np.clip((_unit(np.diff(got, axis=2))[0] * want).sum(-1), -1, 1)
    j = x[:15].reshape(5, 3)
    curl = np.clip(np.r_[0.5 * (j[0, 1] + j[0, 2]), j[1:] @ (0.35, 0.45, 0.20)], 0, 1)
    return Fit(x, turn, gaps, curl, math.degrees(float(np.arccos(cos).mean())))


# ------------------------------------------------------------------ the forearm and the wrist

ARM = (math.radians(8.0), math.radians(30.0))        # where the free hands' forearm points: pitch, yaw outwards
LIFT, LEAN = (-1.15, 1.20), (-0.40, 0.40)            # what the wrist bends without looking broken
AWAY = math.radians(58.0)                            # the forearm comes out of the wall at the viewer: no further aside than this
BRANCH = math.radians(70.0)                          # the middle of what a forearm can turn; the seam is on the far side, where none goes


def ahead(pitch, yaw):
    return np.array([-math.cos(pitch) * math.sin(yaw), math.sin(pitch), math.cos(pitch) * math.cos(yaw)])


def _frame(a):
    back = np.array([0.0, 1.0, 0.0]) - a[1] * a
    back = back / max(np.linalg.norm(back), 1e-6)
    return np.stack([np.cross(a, back), a, back], 1)


def arm(turn, rest=ARM):
    """The forearm and the wrist that hold a hand so. The wrist bends as little as it can sideways; what it cannot do the forearm does, as in life."""
    y, z, want = turn[:, 1], turn[:, 2], ahead(*rest)
    b = math.atan2(-float(z @ want), float(y @ want)) if float(y @ want) > -0.2 or abs(float(z @ want)) > 0.05 else 0.0
    b = min(max(0.8 * b, LIFT[0]), LIFT[1])
    a = math.cos(b) * y - math.sin(b) * z                             # with this forearm the wrist bends by b and not sideways
    off = math.acos(min(max(float(a[2]), -1.0), 1.0))
    if off > AWAY:                                                    # but it stays an arm that comes out of the wall
        aside = np.array([a[0], a[1], 0.0])
        aside /= max(np.linalg.norm(aside), 1e-6)
        a = math.cos(AWAY) * np.array([0.0, 0.0, 1.0]) + math.sin(AWAY) * aside
    m = _frame(a).T @ turn
    lift, lean, roll = math.asin(min(max(-m[1, 2], -1.0), 1.0)), math.atan2(m[1, 0], m[1, 1]), math.atan2(m[0, 2], m[2, 2])
    roll = BRANCH + (roll - BRANCH + math.pi) % (2 * math.pi) - math.pi
    return Arm(math.asin(min(max(a[1], -1.0), 1.0)), math.atan2(-a[0], a[2]), roll, min(max(lift, LIFT[0]), LIFT[1]), min(max(lean, LEAN[0]), LEAN[1]))


def drawn(arm_):
    """3 x 3: how the drawn hand is turned with such an arm (the opposite of `arm`)."""
    c, s = math.cos, math.sin
    ry = np.array([[c(arm_.roll), 0, s(arm_.roll)], [0, 1, 0], [-s(arm_.roll), 0, c(arm_.roll)]])
    rx = np.array([[1, 0, 0], [0, c(arm_.lift), -s(arm_.lift)], [0, s(arm_.lift), c(arm_.lift)]])
    rz = np.array([[c(arm_.lean), -s(arm_.lean), 0], [s(arm_.lean), c(arm_.lean), 0], [0, 0, 1]])
    return _frame(ahead(arm_.pitch, arm_.yaw)) @ ry @ rx @ rz


def closed(touch, others=0.05, rounds=80, tries=30):
    """The pose (17) with the thumb's tip on these fingertips (1 index .. 4 little) and the other fingers open: what a mudra looks like at its best. It takes a while: the results are
    kept in stage.livehands.forms (python -m stage.livehands.forms writes them anew)."""
    where, rng = [i - 1 for i in touch], np.random.default_rng(1)
    pull = np.r_[np.full(15, 0.30), 0.2, 0.05]
    begin = np.full(17, others)
    begin[:3], begin[15:] = (0.30, 0.45, 0.35), (0.3, 0.2 + 0.2 * max(touch))
    for i in range(1, 5):
        if i in touch:
            begin[3 * i:3 * i + 3] = 0.45, 0.50, 0.40
        else:
            pull[3 * i:3 * i + 3] = 3.0

    def miss(q):
        tip = joints(q)[:, :, 3]
        far = np.linalg.norm(tip[:, 1:] - tip[:, :1], axis=2)[:, where]
        return np.c_[(q - begin) * pull, 9.0 * (far - TOUCH[where])]
    best, off = None, np.inf
    for n in range(tries):
        x = np.clip(begin + rng.normal(0, 0.25 * (n > 0), 17) * (pull < 3), LOW, HIGH)
        damp, r0 = 0.1, miss(x[None])[0]
        for _ in range(rounds):                                       # only what makes it better is taken
            jac = (miss(x[None] + 1e-3 * np.eye(17)) - r0).T / 1e-3
            tried = np.clip(x - np.linalg.solve(jac.T @ jac + damp * np.eye(17), jac.T @ r0), LOW, HIGH)
            r1 = miss(tried[None])[0]
            if r1 @ r1 < r0 @ r0:
                x, r0, damp = tried, r1, damp * 0.4
            else:
                damp = min(damp * 5, 1e6)
        cost = float(r0 @ r0)
        if cost < off:
            best, off = x, cost
    return best
