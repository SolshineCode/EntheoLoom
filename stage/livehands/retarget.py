"""From 21 points of a person's hand to the pose of the drawn one (stage.mapping.hands).

Hands differ in their proportions, so it is not places that are carried over but directions: every bone of the drawn hand points where the person's does. One thing matters more than
directions: where a fingertip meets the thumb in life, it meets it on the wall, or no mudra could be read. So a gap that closes in life is closed in the drawn hand as well, by the
few degrees that takes. Every number stays inside what the drawn hand can do without looking broken.

    fit(points, side, last)   -> Fit(pose, turn, gaps, open)
    arm(turn)                 -> Arm(pitch, yaw, roll, lift, lean): how the forearm comes and how the wrist bends, so that the palm looks where the person's looks

Axes: `turn` is a 3 x 3 from the hand's own axes (x to the little finger, y to the fingers, z out of the back) to the picture's (x right, y up, z to the camera), for a RIGHT hand; a left
hand is looked at in a mirror first, so both go through the same arithmetic."""
import functools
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
WEIGHT2 = (WEIGHT ** 2).tolist()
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


# The drawn hand's chains written out, with their slopes: the same numbers as stage.mapping.hands.bones, many times quicker. `quick_is_right` compares the two once; should
# that skeleton ever change, the fit goes on with `_slope_by_trial`, slower, and a test says so.
_BEND, _FROM = (-1.45, -1.70, -1.15), (0.22, -0.03, 0.05)
_EYE = np.eye(17)


def chains(x):
    """(directions of the 15 bones, [[x, y, z], ...], tips [[x, y, z], ...], slopes): slopes[i][k] = [(which of the 17 numbers, dx, dy, dz), ...] for bone k of digit i. Plain numbers:
    for so few, that is quicker than numpy."""
    x = x.tolist()
    spread, d, tips, slopes = x[15], [], [], []
    # the thumb: five turns
    m, axes, out, tip, slope = None, [], [], list(_ROOT[0]), []
    a = (0.30 * (spread - 0.35), 0.55 * x[0] - 1.15 * x[16], -0.45 * x[0], 0.10 - 0.85 * x[1], 0.22 - 1.25 * x[2])
    for i in range(5):
        ax = _TAXES[i]
        axes.append(ax if m is None else _times(m, ax))
        r = _about(ax, a[i])
        m = r if m is None else _mul(m, r)
        if i >= 2:
            e = _times(m, _TDIR[i - 2])
            out.append(e)
            for c in range(3):
                tip[c] += _TLEN[i - 2] * e[c]
    for k, e in enumerate(out):
        s_ = []
        for n, by, i, first in _TURNS:
            if k >= first:
                u = axes[i]
                s_.append((n, by * (u[1] * e[2] - u[2] * e[1]), by * (u[2] * e[0] - u[0] * e[2]), by * (u[0] * e[1] - u[1] * e[0])))
        slope.append(s_)
    d.append(out), tips.append(tip), slopes.append(slope)
    # the four fingers: one lean about z, then three bends about one axis
    for f in range(4):
        n, (A, B, more, long_) = 3 * f + 3, _FINGER[f]
        j0 = x[n]
        open_ = 1 - 0.6 * max(j0, 0.0)
        lean = more * (spread - 0.25) * open_
        cl, sl = math.cos(lean), math.sin(lean)
        with_j0, with_spread = (-0.6 * more * (spread - 0.25) if j0 > 0 else 0.0), more * open_
        th, out, tip, slope = 0.0, [], list(_ROOT[f + 1]), []
        for k in range(3):
            th += _FROM[k] + _BEND[k] * x[n + k]
            c, s_ = math.cos(th), math.sin(th)
            vx, vy, vz = c * A[0] + s_ * B[0], c * A[1] + s_ * B[1], c * A[2] + s_ * B[2]
            wx, wy, wz = c * B[0] - s_ * A[0], c * B[1] - s_ * A[1], c * B[2] - s_ * A[2]
            e = (cl * vx - sl * vy, sl * vx + cl * vy, vz)
            wx, wy = cl * wx - sl * wy, sl * wx + cl * wy
            out.append(e)
            for q in range(3):
                tip[q] += long_[k] * e[q]
            g = [(n, _BEND[0] * wx - with_j0 * e[1], _BEND[0] * wy + with_j0 * e[0], _BEND[0] * wz)]
            for q in range(1, k + 1):
                g.append((n + q, _BEND[q] * wx, _BEND[q] * wy, _BEND[q] * wz))
            g.append((15, -with_spread * e[1], with_spread * e[0], 0.0))
            slope.append(g)
        d.append(out), tips.append(tip), slopes.append(slope)
    return d, tips, slopes


def _about(axis, angle):
    x, y, z = axis
    c, s_ = math.cos(angle), math.sin(angle)
    k = 1 - c
    return ((c + x * x * k, x * y * k - z * s_, x * z * k + y * s_), (y * x * k + z * s_, c + y * y * k, y * z * k - x * s_), (z * x * k - y * s_, z * y * k + x * s_, c + z * z * k))


def _times(m, v):
    return tuple(r[0] * v[0] + r[1] * v[1] + r[2] * v[2] for r in m)


def _mul(a, b):
    return tuple(tuple(r[0] * b[0][c] + r[1] * b[1][c] + r[2] * b[2][c] for c in range(3)) for r in a)


_ROOT = [tuple(v) for v in _START.tolist()]
_FINGER = [(d["ahead"].tolist(), np.cross(H._AXES[9 + i], d["ahead"]).tolist(), math.radians(d["more"]), [float(v) for v in d["bones"]]) for i, d in enumerate(H.DIGITS)]
_THUMB = np.stack([H.THUMB["knuckle"] - H.THUMB["root"], H.THUMB["joint"] - H.THUMB["knuckle"], H.THUMB["tip"] - H.THUMB["joint"]])
_TLEN = np.linalg.norm(_THUMB, axis=1).tolist()
_TDIR = (_THUMB / np.linalg.norm(_THUMB, axis=1)[:, None]).tolist()
_TAXES = [H._AXES[n].tolist() for n in (2, 7, 8, 13, 18)]
_TURNS = ((15, 0.30, 0, 0), (0, 0.55, 1, 0), (16, -1.15, 1, 0), (0, -0.45, 2, 0), (1, -0.85, 3, 1), (2, -1.25, 4, 2))      # which number, by how much, about which axis, from which bone on
_LENGTHS = [_TLEN] + [f[3] for f in _FINGER]


@functools.lru_cache(maxsize=1)
def quick_is_right():
    """Do `chains` and the skeleton that is drawn agree?"""
    rng = np.random.default_rng(0)
    for _ in range(4):
        x = rng.uniform(LOW, HIGH)
        j = joints(x)[0]
        d, tip = chains(x)[:2]
        if np.abs(np.array(tip) - j[:, 3]).max() > 1e-3 or np.abs(np.array(d) - _unit(np.diff(j, axis=1))).max() > 1e-4:
            return False
    return True


def _slope(x, want, hold, ask):
    """What one round of Gauss-Newton needs: (J'J (17, 17), J'r (17,), the directions of the bones). r: the 15 bones' directions, weighed, and the four gaps to the thumb."""
    if not quick_is_right():
        r, jac = _by_trial(x, np.array(want), np.array(hold), np.array(ask))
        return jac.T @ jac, jac.T @ r, _directions(x)
    d, tips, slopes = chains(x)
    a, g = [[0.0] * 17 for _ in range(17)], [0.0] * 17
    pulled = [i for i in range(4) if hold[i] > 0.02]
    ends = [{} for _ in range(5)]                                     # how each tip that matters moves
    for i in range(5):
        far = i == 0 and pulled or i - 1 in pulled
        for k in range(3):
            w = WEIGHT2[k]
            e, to, rows = d[i][k], want[i][k], slopes[i][k]
            rx, ry, rz = w * (e[0] - to[0]), w * (e[1] - to[1]), w * (e[2] - to[2])
            for n, x1, y1, z1 in rows:
                g[n] += x1 * rx + y1 * ry + z1 * rz
                row = a[n]
                for n2, x2, y2, z2 in rows:                           # (the thumb's first number turns it about two axes: it is there twice)
                    row[n2] += w * (x1 * x2 + y1 * y2 + z1 * z2)
            if far:
                long_, end = _LENGTHS[i][k], ends[i]
                for n, x1, y1, z1 in rows:
                    o = end.get(n, (0.0, 0.0, 0.0))
                    end[n] = (o[0] + long_ * x1, o[1] + long_ * y1, o[2] + long_ * z1)
    for i in pulled:
        t, f = tips[0], tips[i + 1]
        way = (f[0] - t[0], f[1] - t[1], f[2] - t[2])
        far = max(math.sqrt(way[0] ** 2 + way[1] ** 2 + way[2] ** 2), 1e-6)
        pull, line = 1.6 * hold[i], {}
        for end, sign in ((ends[i + 1], pull / far), (ends[0], -pull / far)):
            for n, v in end.items():
                line[n] = line.get(n, 0.0) + sign * (way[0] * v[0] + way[1] * v[1] + way[2] * v[2])
        r = pull * (far - ask[i])
        for n, v in line.items():
            g[n] += v * r
            for n2, v2 in line.items():
                a[n][n2] += v * v2
    return np.array(a), np.array(g), d


def _by_trial(x, want, hold, ask):
    """(r (49,), J (49, 17)) by trying each number out on the skeleton itself."""
    def miss(q):
        j = joints(q)
        bone = ((_unit(np.diff(j, axis=2)) - want) * WEIGHT[None, None, :, None]).reshape(len(j), 45)
        tip = j[:, :, 3]
        return np.concatenate([bone, 1.6 * hold * (np.linalg.norm(tip[:, 1:] - tip[:, :1], axis=2) - ask)], 1)
    r = miss(np.concatenate([x[None], x[None] + STEP * _EYE]))
    return r[0], (r[1:] - r[0]).T / STEP


def _directions(x):
    return np.array(chains(x)[0]) if quick_is_right() else _unit(np.diff(joints(x)[0], axis=1))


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
    x = _begin(want) if last is None else np.array(last, float)
    ask = np.where(gaps < NEAR, TOUCH, np.maximum(gaps - NEAR + TOUCH, TOUCH))
    if touching is not None:
        ask = TOUCH + (ask - TOUCH) * (1 - hold)

    rounds += 3 * bool((hold > 0.02).any())
    to, pull, gap = want.tolist(), hold.tolist(), ask.tolist()
    for n in range(rounds + 1):
        a, g, d = _slope(x, to, pull, gap)
        if n == 0 and last is not None and ((np.array(d) - want) ** 2).sum() > 6.0:      # far off (15 bones, half a radian each): it begins anew
            x = _begin(want)
            continue
        old, x = x, np.clip(x - np.clip(np.linalg.solve(a + 0.012 * _EYE, g), -0.35, 0.35), LOW, HIGH)
        if np.abs(x - old).max() < 0.02 or n == rounds:               # a hand that is followed gets here in two or three
            break
    if closed is not None:                                            # a finger that is surely closed is drawn closed, also where its points were guessed badly
        for i in range(4):
            k = _soft((closed[i] - 0.60) / 0.30) * (1 - hold[i])
            x[3 * i + 3:3 * i + 6] = np.maximum(x[3 * i + 3:3 * i + 6], k * 1.0 + (1 - k) * x[3 * i + 3:3 * i + 6])
    cos = np.clip((np.array(d) * want).sum(-1), -1, 1)                # as it was one small step ago
    j = x[:15].reshape(5, 3)
    curl = np.empty(5)
    curl[0], curl[1:] = 0.5 * (j[0, 1] + j[0, 2]), j[1:] @ (0.35, 0.45, 0.20)
    curl = np.clip(curl, 0, 1)
    return Fit(x, turn, gaps, curl, math.degrees(float(np.arccos(cos).mean())))


# ------------------------------------------------------------------ the forearm and the wrist

ARM = (math.radians(8.0), math.radians(30.0))        # where the free hands' forearm points: pitch, yaw outwards
LIFT, LEAN = (-0.95, 0.95), (-0.40, 0.40)            # what the wrist bends without looking broken
AWAY = math.radians(46.0)                            # the forearm comes out of the wall at the viewer: no further aside than this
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
