"""Where the projector stands, from points: the 3 x 4 matrix P that takes a point of a model (its normalised space, what
the vertex buffer holds) to the projector pixel that lights it (pixels of the output's size, origin top left, y down).

Pure numpy, no OpenCV. Three fits, one residual function (`residuals`):

  free   `dlt`: 11 unknowns, 6 or more points not on one plane. It also swallows a keystone or a non-square scaler
         inside the projector (a homography after the lens is still a 3 x 4 matrix).
  lens   `fit_lens`: 9 unknowns (one focal length, the principal point, rotation, translation; square pixels, no skew).
  pose   `fit_pose`: 6 unknowns with a lens known from an earlier calibration; 4 or more points, which may be on one face.

`solve` checks the points, runs what the mode asks for and reports the leave-one-out error: for each point, where a
fit made without it puts it. That, not the RMS, says whether a calibration is any good: six points fit eleven unknowns
almost exactly whatever they are.

Camera axes are OpenCV's (x right, y down, z forward), so `P = K [R | t]` with det R = +1 for a right-handed model."""
import math

import numpy as np

MAX_POINTS = 32
FLAT = 0.05                 # third singular value of the centred points under this share of the first: one plane
SAME_MODEL = 1.0e-3         # two model points nearer than this share of the points' spread are one place
SAME_PX = 0.5               # two crosshairs nearer than this many pixels are one place
POSE_KEEPS = 1.5            # auto: a saved lens is used while its fit is within this factor of a fresh lens fit...
POSE_SLACK = 0.25           # ...plus this many pixels
TWO_WAYS = 3.0              # a flat face's mirrored reading within this factor of the other's squared error: ambiguous
TWO_WAYS_DEG = 2.0          # ...when the two readings are this many degrees apart at least
KEYSTONE = 0.5              # free fit's leave-one-out under this share of the lens fit's: keystone or scaling is on
KEYSTONE_FLOOR = 1.0        # ...and only when the lens fit is off by more than this many pixels
# A lens fit's lens is kept for later objects only when the points carry it. Measured 2026-12-14 on the synthetic
# projector of the tests (a second object posed from 4 points of one face, 1 px of noise, worst corner error; the true
# lens gives a median of 1.9 to 2.3 px): a lens from a box (7 corners, or 6, or 7 + 3 face centres, 0.5 to 1 px of
# noise) 2.2 to 3.3 px although its focal length is only known to 5 to 25 percent (focal length and distance trade
# against each other, and a later object at a like distance does not see the difference); a lens from six points on
# a face and one 0.1 off it (depth share 0.08) 4.3 to 5.4 px with a 90th percentile of 8 to 17; one 0.35 off it
# (depth share 0.27) 2.6 px when the estimate below is under 0.15 and 6 to 12 px when it is over.
# Measured again 2026-12-23, when the lens fit no longer got stuck on such points (250 tries, another second object): a lens
# from 7 corners 3.7 px; from six points on a face and one 0.35 or 0.5 off it 6 to 7.5 px, whether the estimate is under 0.15
# or over it. One point carries all the depth there and nothing checks it, so such a lens is never kept (`_checked`).
LENS_DEPTH = 0.2            # the points' third singular value must be this share of the first...
LENS_SIGMA = 0.15           # ...and the focal length's standard error under this share of it
LENS_NOISE = 0.5            # ...with the crosshairs taken to be at least this many pixels off (a fit can be too good)
# All points but one on a face leave the free fit open: a whole family of matrices fits, and noise picks one. That is seen in
# the model's points, which carry no noise: without the one point the third singular value is under this share of the first.
LONE = 0.02
# The same seen in the fit's equations, for other layouts that leave it open: the 11th singular value under this share of the
# first (0 when open; 0.05 to 0.24 for the seven corners of a box or a slab, 0.02 for those of a thin pole).
ONE_WAY = 0.005
MODES = ("auto", "free", "lens", "pose")


class PoseError(ValueError):
    """The points cannot give a pose; the message says what to do about it."""


# ------------------------------------------------------------------ the one residual function

def _h(pts):
    pts = np.asarray(pts, np.float64)
    return np.hstack([pts, np.ones((len(pts), 1))])


def project(p, pts):
    """Model points (n x 3) through P (3 x 4, or 12 numbers by rows) to pixels (n x 2)."""
    h = _h(pts) @ np.asarray(p, np.float64).reshape(3, 4).T
    return h[:, :2] / h[:, 2:3]


def _res(p, ph, px):
    h = ph @ p.T
    with np.errstate(divide="ignore", invalid="ignore"):   # a point on the projector's own plane: not finite, no noise
        return h[:, :2] / h[:, 2:3] - px


def residuals(p, pts, px):
    """Where P puts each point minus where it was placed, in pixels (n x 2). Every fit minimises this."""
    return _res(np.asarray(p, np.float64).reshape(3, 4), _h(pts), np.asarray(px, np.float64))


def _rms(p, pts, px):
    return float(math.sqrt((residuals(p, pts, px) ** 2).sum(1).mean()))


def depths(p, pts):
    """How far in front of the projector each point is (negative: behind it), in model units, for a P whose left
    3 x 3 has a positive determinant (as `dlt`, `decompose` and the fits give)."""
    p = np.asarray(p, np.float64).reshape(3, 4)
    return (_h(pts) @ p[2]) / np.linalg.norm(p[2, :3])


def compose(k, r, t):
    out = np.empty((3, 4))
    out[:, :3] = r
    out[:, 3] = t
    return np.asarray(k, np.float64) @ out


# ------------------------------------------------------------------ free fit

def _normalise(x):
    """Hartley: move the middle to the origin and scale the mean distance to sqrt(dimensions). Returns (points, T)."""
    x = np.asarray(x, np.float64)
    d = x.shape[1]
    c = x.mean(0)
    s = np.linalg.norm(x - c, axis=1).mean()
    s = math.sqrt(d) / s if s > 0 else 1.0
    t = np.eye(d + 1)
    t[:d, :d] *= s
    t[:d, d] = -s * c
    return (x - c) * s, t


def _lone(pts, share):
    """The index of a point without which all the others are on one plane (`share`: how flat that is), or None."""
    for i in range(len(pts)):
        s, _ = _spread(np.delete(pts, i, 0))
        if s[2] < share * s[0]:
            return i
    return None


def dlt(pts, px):
    """The free fit: P (3 x 4) from 6 or more points by the direct linear transform, Hartley-normalised. Scaled so the
    third row's first three numbers have length 1, signed so the left 3 x 3 has a positive determinant (then
    `depths` is positive in front of the projector)."""
    pts, px = np.asarray(pts, np.float64), np.asarray(px, np.float64)
    if len(pts) < 6:
        raise PoseError(f"add {6 - len(pts)} more point{'s' if 6 - len(pts) != 1 else ''}")
    xn, tx = _normalise(pts)
    un, tu = _normalise(px)
    xh = np.hstack([xn, np.ones((len(xn), 1))])
    a = np.zeros((2 * len(pts), 12))
    a[0::2, 0:4] = xh
    a[0::2, 8:12] = -un[:, 0:1] * xh
    a[1::2, 4:8] = xh
    a[1::2, 8:12] = -un[:, 1:2] * xh
    _, s, vt = np.linalg.svd(a)
    if s[10] < ONE_WAY * s[0] or _lone(pts, LONE) is not None:
        raise PoseError("the points do not fix where the projector is: add points on other faces")
    p = np.linalg.inv(tu) @ vt[-1].reshape(3, 4) @ tx
    n = np.linalg.norm(p[2, :3])
    if not np.isfinite(p).all() or n <= 0:
        raise PoseError("the points do not fix where the projector is: add points on other faces")
    p = p / n
    return -p if np.linalg.det(p[:, :3]) < 0 else p


def _rq(m):
    q, r = np.linalg.qr(np.flipud(m).T)
    return np.fliplr(np.flipud(r.T)), np.flipud(q.T)


def decompose(p):
    """P (any scale, either sign) as (K, R, t): K upper triangular with a positive diagonal and K[2, 2] = 1, R a
    rotation (det +1), and `K [R | t]` is P again, scaled."""
    p = np.asarray(p, np.float64).reshape(3, 4)
    if np.linalg.det(p[:, :3]) < 0:
        p = -p
    k, r = _rq(p[:, :3])
    d = np.diag(np.where(np.diag(k) < 0, -1.0, 1.0))
    k, r = k @ d, d @ r
    t = np.linalg.solve(k, p[:, 3])
    return k / k[2, 2], r, t


# ------------------------------------------------------------------ least squares

def _exp(w):
    """The rotation about the vector w by its length (Rodrigues)."""
    a = float(np.linalg.norm(w))
    k = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
    if a < 1.0e-9:
        return np.eye(3) + k
    return np.eye(3) + np.sin(a) / a * k + (1.0 - np.cos(a)) / (a * a) * k @ k      # np, not math: not finite, no exception


def _lm(fun, x0, iters=60):
    """Levenberg-Marquardt with a numeric Jacobian (Gauss-Newton, damped so a step never makes it worse). Returns
    (x, sum of squares)."""
    with np.errstate(all="ignore"):          # a trial step may overflow: its cost is not finite and it is refused
        x = np.asarray(x0, np.float64).copy()
        r = fun(x)
        cost = float(r @ r)
        lam = 1.0e-3
        n = len(x)
        for _ in range(iters):
            if cost < 1.0e-22:
                break
            jac = np.empty((len(r), n))
            for i in range(n):
                h = 1.0e-7 * max(1.0, abs(x[i]))
                e = x.copy()
                e[i] += h
                jac[:, i] = (fun(e) - r) / h
            a, g = jac.T @ jac, jac.T @ r
            d = np.diag(a).copy()
            d[d < 1.0e-12] = 1.0e-12
            better = False
            for _ in range(10):
                try:
                    step = np.linalg.solve(a + lam * np.diag(d), -g)
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue
                rn = fun(x + step)
                cn = float(rn @ rn)
                if math.isfinite(cn) and cn < cost:
                    gain = cost - cn
                    x, r, cost, lam, better = x + step, rn, cn, max(lam / 5.0, 1.0e-10), True
                    break
                lam *= 5.0
            if not better or gain <= 1.0e-10 * cost:
                break
        return x, cost


def _cost(matrix, pts, px):
    """`residuals` as one long vector, as a function of a fit's unknowns (`matrix` makes P from them)."""
    ph, px = _h(pts), np.asarray(px, np.float64)

    return lambda x: _res(matrix(x), ph, px).ravel()


def _lens_p(x, r0):
    f = np.exp(x[0])                         # np, not math: a wild trial step gives inf and is refused, not an OverflowError
    k = np.array([[f, 0.0, x[1]], [0.0, f, x[2]], [0.0, 0.0, 1.0]])
    return compose(k, _exp(x[3:6]) @ r0, x[6:9])


def _refine9(f, cx, cy, r, t, pts, px):
    r0 = np.asarray(r, np.float64)
    x0 = np.array([math.log(f), cx, cy, 0.0, 0.0, 0.0, *t], np.float64)
    x, _ = _lm(_cost(lambda x: _lens_p(x, r0), pts, px), x0)
    f = math.exp(x[0])
    rr, tt = _exp(x[3:6]) @ r0, x[6:9].copy()
    k = np.array([[f, 0.0, x[1]], [0.0, f, x[2]], [0.0, 0.0, 1.0]])
    p = compose(k, rr, tt)
    return dict(f=float(f), cx=float(x[1]), cy=float(x[2]), k=k, r=rr, t=tt, p=p, rms=_rms(p, pts, px))


def lens_sigma(fit, pts, px):
    """The standard error of a lens fit's focal length as a share of it (0.02: two percent), from the fit's own
    Jacobian and the points' scatter (taken as LENS_NOISE pixels at least); inf when the points do not fix it."""
    pts, px = np.asarray(pts, np.float64), np.asarray(px, np.float64)
    r0 = np.asarray(fit["r"], np.float64)
    x = np.array([math.log(fit["f"]), fit["cx"], fit["cy"], 0.0, 0.0, 0.0, *fit["t"]], np.float64)
    fun = _cost(lambda v: _lens_p(v, r0), pts, px)
    with np.errstate(all="ignore"):
        r = fun(x)
        jac = np.empty((len(r), 9))
        for i in range(9):
            h = 1.0e-6 * max(1.0, abs(x[i]))
            e = x.copy()
            e[i] += h
            jac[:, i] = (fun(e) - r) / h
        dof = len(r) - 9
        noise = max(math.sqrt(float(r @ r) / dof) if dof > 0 else 0.0, LENS_NOISE)
        try:
            var = float(np.linalg.inv(jac.T @ jac)[0, 0])
        except np.linalg.LinAlgError:
            return math.inf
    if not math.isfinite(var) or var < 0.0:
        return math.inf
    return noise * math.sqrt(var)


def _lens_start(p0, size):
    """(f, cx, cy, R, t) of a free fit as a lens: one focal length, no skew. None when it is not a usable start."""
    try:
        k, r, t = decompose(p0)
    except np.linalg.LinAlgError:
        return None
    f = math.sqrt(abs(k[0, 0] * k[1, 1]))
    if not (np.isfinite(k).all() and np.isfinite(t).all() and 1.0e-3 * size[0] < f < 1.0e4 * size[0]):
        return None
    return f, float(k[0, 2]), float(k[1, 2]), r, t


def refine_lens(p0, pts, px, size):
    """The lens fit refined from a free fit `p0`: dict(f, cx, cy, k, r, t, p, rms, rms_start). `rms_start` is the
    start's own error as a lens (focal lengths averaged, skew dropped); the result is never worse than that."""
    pts, px = np.asarray(pts, np.float64), np.asarray(px, np.float64)
    s = _lens_start(p0, size)
    if s is None:
        raise PoseError("the points do not fix the lens: add points on other faces")
    f, cx, cy, r, t = s
    start = _rms(compose(np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]]), r, t), pts, px)
    out = _refine9(f, cx, cy, r, t, pts, px)
    out["rms_start"] = start
    return out


def _checked(pts, px):
    """False when all points but one share a face (LONE): that one point alone then makes the lens, right or wrong."""
    try:
        dlt(pts, px)
    except (PoseError, np.linalg.LinAlgError):
        return False
    return True


def _in_front(p, pts):
    return bool(np.isfinite(p).all() and (depths(p, pts) > 0).all())


def fit_lens(pts, px, size):
    """The lens fit from 5 or more points not on one plane: dict as `refine_lens`. Two starts, the better end wins:
    the free fit read as a lens (6 or more points), and a plain lens in the middle of the picture with its own pose. An end
    that puts a point behind the lens is no answer, however well it fits."""
    pts, px = np.asarray(pts, np.float64), np.asarray(px, np.float64)
    if len(pts) < 5:
        raise PoseError(f"add {5 - len(pts)} more point{'s' if 5 - len(pts) != 1 else ''}")
    best = None
    if len(pts) >= 6:
        try:
            best = refine_lens(dlt(pts, px), pts, px, size)
            if not _in_front(best["p"], pts):
                best = None
        except (PoseError, np.linalg.LinAlgError):
            best = None
    if best is None or best["rms"] > 1.0e-6:
        f, cx, cy = float(size[0]), size[0] / 2.0, size[1] / 2.0
        try:
            r, t = solve_pose(np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]]), pts, px)
            other = _refine9(f, cx, cy, r, t, pts, px)
            other["rms_start"] = other["rms"]
            if _in_front(other["p"], pts) and (best is None or other["rms"] < best["rms"]):
                best = other
        except (PoseError, np.linalg.LinAlgError):
            pass
    if best is None:
        raise PoseError("the points do not fix the lens: add points on other faces")
    return best


# ------------------------------------------------------------------ pose with a known lens

def _spread(x):
    """Singular values of the centred points, and the axes they lie along (rows)."""
    x = np.asarray(x, np.float64)
    _, s, vt = np.linalg.svd(x - x.mean(0), full_matrices=False)
    s = np.concatenate([s, np.zeros(x.shape[1] - len(s))])
    return s, vt


def _rotation(m):
    u, _, vt = np.linalg.svd(m)
    r = u @ vt
    if np.linalg.det(r) < 0:
        r = u @ np.diag([1.0, 1.0, -1.0]) @ vt
    return r


_STARTS = None


def _start_rotations():
    global _STARTS
    if _STARTS is None:
        rng = np.random.default_rng(20261214)
        out = [np.eye(3)]
        for q in rng.normal(size=(23, 4)):
            w, x, y, z = q / np.linalg.norm(q)
            out.append(np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]))
        _STARTS = out
    return _STARTS


def _plane_start(pts, xn):
    """(R, t) from the homography of 4 or more points on or near one plane; `xn`: their pixels behind the lens."""
    n = len(pts)
    axes = _spread(pts)[1]
    c = pts.mean(0)
    e1, e2 = axes[0], axes[1]
    ab = (pts - c) @ np.array([e1, e2]).T
    an, ta = _normalise(ab)
    un, tu = _normalise(xn)
    a = np.zeros((2 * n, 9))
    ah = np.hstack([an, np.ones((n, 1))])
    a[0::2, 0:3] = ah
    a[0::2, 6:9] = -un[:, 0:1] * ah
    a[1::2, 3:6] = ah
    a[1::2, 6:9] = -un[:, 1:2] * ah
    hm = np.linalg.inv(tu) @ np.linalg.svd(a)[2][-1].reshape(3, 3) @ ta
    lam = 2.0 / (np.linalg.norm(hm[:, 0]) + np.linalg.norm(hm[:, 1]))
    if hm[2, 2] < 0:
        lam = -lam
    q1, q2, h3 = hm[:, 0] * lam, hm[:, 1] * lam, hm[:, 2] * lam
    e = np.array([e1, e2, np.cross(e1, e2)]).T
    r = _rotation(np.array([q1, q2, np.cross(q1, q2)]).T @ e.T)
    return r, h3 - r @ c


def _pose_starts(k, pts, px):
    """Rotations and translations worth refining from: the free fit behind the known lens (6 or more points that fix it),
    the plane's homography (points on or near one face), the face that all points but one lie on, read both ways, else a
    spread of rotations with the object put at the distance its size in the picture asks for."""
    n = len(pts)
    rays = np.linalg.solve(k, _h(px).T).T
    xn = rays[:, :2] / rays[:, 2:3]
    s, _ = _spread(pts)
    flat = s[2] < FLAT * s[0]
    out = []
    if n >= 6 and not flat:
        try:
            m = dlt(pts, xn)
            u, sv, vt = np.linalg.svd(m[:, :3])
            out.append((_rotation(m[:, :3]), m[:, 3] / sv.mean()))
        except (PoseError, np.linalg.LinAlgError):
            pass
    if not out and n >= 5 and not flat:
        i = _lone(pts, FLAT)
        if i is not None:
            face = np.delete(pts, i, 0)
            sf, _ = _spread(face)
            if sf[1] >= FLAT * sf[0]:
                r, t = _plane_start(face, np.delete(xn, i, 0))
                out.append((r, t))
                other = _mirrored(r, t, face)
                if other is not None:
                    out.append(other)
    if n >= 4 and s[2] < 0.2 * s[0]:
        out.append(_plane_start(pts, xn))
    if not out:
        c, uc = pts.mean(0), xn.mean(0)
        size_px = np.linalg.norm(xn - uc, axis=1).mean()
        size_m = np.linalg.norm(pts - c, axis=1).mean()
        z = size_m / size_px if size_px > 0 else 10.0
        for r in _start_rotations():
            out.append((r, z * np.array([uc[0], uc[1], 1.0]) - r @ c))
    return out


def _refine6(k, r, t, pts, px, iters=60):
    r0 = np.asarray(r, np.float64)
    x0 = np.array([0.0, 0.0, 0.0, *t], np.float64)
    x, cost = _lm(_cost(lambda x: compose(k, _exp(x[:3]) @ r0, x[3:6]), pts, px), x0, iters)
    return _exp(x[:3]) @ r0, x[3:6].copy(), cost


def _mirrored(r, t, pts):
    """The other reading of a flat face: its normal reflected about the line of sight through its centre, the centre
    where it is. From far away the two look alike; only perspective tells them apart."""
    c = pts.mean(0)
    n = r @ _spread(pts)[1][2]
    cc = r @ c + t
    v = cc / max(np.linalg.norm(cc), 1.0e-12)
    n2 = 2.0 * (n @ v) * v - n
    axis = np.cross(n, n2)
    s, co = np.linalg.norm(axis), float(n @ n2)
    if s < 1.0e-9:
        return None                                   # seen square on: the two readings are one
    rf = _exp(axis / s * math.atan2(s, co)) @ r
    return rf, cc - rf @ c


def solve_pose(k, pts, px, info=None):
    """(R, t) for a known lens K from 4 or more points, which may all be on one face. A flat set is refined from its
    mirrored reading as well and the better one is kept; `info` (a dict) gets two_ways=True when the other one fits
    within TWO_WAYS of it, so the points cannot say which is right."""
    k = np.asarray(k, np.float64)
    pts, px = np.asarray(pts, np.float64), np.asarray(px, np.float64)
    if len(pts) < 4:
        raise PoseError(f"add {4 - len(pts)} more point{'s' if 4 - len(pts) != 1 else ''}")
    starts = _pose_starts(k, pts, px)
    many = len(starts) > 3
    best = None
    for r, t in starts:
        got = _refine6(k, r, t, pts, px, 15 if many else 60)
        if (compose(k, got[0], got[1])[2] @ _h(pts).T).min() <= 0:        # a mirror answer behind the lens
            continue
        if best is None or got[2] < best[2]:
            best = got
    if best is None:
        raise PoseError("the points do not fix where the projector is: check that each is on the right spot")
    if many:
        best = _refine6(k, best[0], best[1], pts, px)
    s, _ = _spread(pts)
    if s[2] < FLAT * s[0]:
        start = _mirrored(best[0], best[1], pts)
        other = _refine6(k, start[0], start[1], pts, px) if start is not None else None
        if other is not None and (compose(k, other[0], other[1])[2] @ _h(pts).T).min() > 0:
            turn = math.degrees(math.acos(min(1.0, max(-1.0, (np.trace(other[0] @ best[0].T) - 1.0) / 2.0))))
            if turn >= TWO_WAYS_DEG:                  # else it fell back into the same answer
                if other[2] < best[2]:
                    best, other = other, best
                if info is not None and other[2] <= TWO_WAYS * best[2]:
                    info["two_ways"] = True
    return best[0], best[1]


def fit_pose(lens, pts, px):
    """The pose fit: dict(f, cx, cy, k, r, t, p, rms) with the lens as given."""
    pts, px = np.asarray(pts, np.float64), np.asarray(px, np.float64)
    f, cx, cy = float(lens["f"]), float(lens["cx"]), float(lens["cy"])
    k = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])
    info = {}
    r, t = solve_pose(k, pts, px, info)
    p = compose(k, r, t)
    return dict(f=f, cx=cx, cy=cy, k=k, r=r, t=t, p=p, rms=_rms(p, pts, px), two_ways=bool(info.get("two_ways")))


def fit_free(pts, px):
    """The free fit: dict(k, r, t, p, rms); K has two focal lengths and a skew."""
    p = dlt(pts, px)
    k, r, t = decompose(p)
    p = compose(k, r, t)
    return dict(k=k, r=r, t=t, p=p, rms=_rms(p, pts, px))


# ------------------------------------------------------------------ what the points can carry

def _shape_reason(pts, px, lens, need=None):
    """Why these points cannot be fitted (None: they can). `lens`: a lens is known, so one face is enough. `need`: how
    many points it takes (4 with a lens, else 6)."""
    need = need or (4 if lens else 6)
    n = len(pts)
    if n < need:
        return f"add {need - n} more point{'s' if need - n != 1 else ''}"
    s, _ = _spread(pts)
    scale = s[0] / math.sqrt(n) if s[0] > 0 else 0.0
    for i in range(n):
        for j in range(i + 1, n):
            if np.linalg.norm(pts[i] - pts[j]) <= SAME_MODEL * max(scale, 1.0e-12):
                return f"points {i + 1} and {j + 1} are at the same place on the model: move or delete one"
            if np.linalg.norm(px[i] - px[j]) <= SAME_PX:
                return f"points {i + 1} and {j + 1} are at the same place on the projector: move or delete one"
    sp, _ = _spread(px)
    if s[1] < FLAT * s[0] or sp[1] < FLAT * sp[0]:
        return "the points are all on one line: add points off it"
    if not lens and s[2] < FLAT * s[0]:
        return ("the points are all on one face: add a point on another face, "
                "or calibrate the lens on a box first")
    return None


def _fit(kind, pts, px, size, lens, inner=False):
    """One fit of the points as they are. `inner`: for leave-one-out, where five points may carry a lens fit."""
    reason = _shape_reason(pts, px, kind == "pose", 5 if kind == "lens" and inner else None)
    if reason is not None:
        raise PoseError(reason)
    if kind == "free":
        return fit_free(pts, px)
    if kind == "lens":
        return fit_lens(pts, px, size)
    return fit_pose(lens, pts, px)


def leave_one_out(pts, px, size, fit="lens", lens=None, only=None):
    """For each point: how far (pixels) the fit made WITHOUT it lands from where it was placed. None where the other
    points cannot carry the fit (a free fit needs 6 others, a lens fit 5, a pose fit 4). `only`: just these indices
    (the rest None)."""
    pts, px = np.asarray(pts, np.float64), np.asarray(px, np.float64)
    out = []
    for i in range(len(pts)):
        if only is not None and i not in only:
            out.append(None)
            continue
        keep = np.arange(len(pts)) != i
        try:
            sub = _fit(fit, pts[keep], px[keep], size, lens, inner=True)
            e = float(np.linalg.norm(residuals(sub["p"], pts[i:i + 1], px[i:i + 1])))
            out.append(e if math.isfinite(e) else None)
        except (PoseError, np.linalg.LinAlgError):
            out.append(None)
    return out


def _loo_summary(each):
    good = [v for v in each if v is not None]
    return dict(median=float(np.median(good)) if good else None, max=float(max(good)) if good else None, each=each)


def _points(points, size):
    if not (isinstance(size, (list, tuple)) and len(size) == 2 and all(isinstance(v, (int, float)) for v in size)
            and size[0] >= 1 and size[1] >= 1):
        raise PoseError("the output's size must be two positive numbers")
    if not isinstance(points, (list, tuple)) or len(points) > MAX_POINTS:
        raise PoseError(f"at most {MAX_POINTS} points")
    rows = []
    for q in points:
        if not isinstance(q, (list, tuple)) or len(q) != 5:
            raise PoseError("every point needs five numbers: x, y, z on the model and x, y on the projector")
        try:
            row = [float(v) for v in q]
        except (TypeError, ValueError):
            raise PoseError("every point needs five numbers: x, y, z on the model and x, y on the projector") from None
        if not all(math.isfinite(v) for v in row):
            raise PoseError("every number of a point must be finite")
        rows.append(row)
    a = np.array(rows, np.float64).reshape(-1, 5)
    return a[:, :3], a[:, 3:]


def _lens(lens):
    if lens is None:
        return None
    try:
        out = dict(f=float(lens["f"]), cx=float(lens["cx"]), cy=float(lens["cy"]))
    except (TypeError, ValueError, KeyError):
        raise PoseError("the saved lens is not readable: forget it and calibrate again") from None
    if not all(math.isfinite(v) for v in out.values()) or out["f"] <= 0:
        raise PoseError("the saved lens is not readable: forget it and calibrate again")
    return out


def _ratio(a, b):
    """The number two fits are compared by: the leave-one-out median where both have one, else the RMS."""
    if a["loo"]["median"] is not None and b["loo"]["median"] is not None:
        return a["loo"]["median"], b["loo"]["median"]
    return a["rms"], b["rms"]


def solve(points, size, lens=None, mode="auto"):
    """The pose from `points` [[x, y, z, px, py], ...] for an output of `size` (w, h), with the lens saved for that
    output ({f, cx, cy} or None).

    Returns {p: 12 numbers by rows (K [R | t]), fit: "free" | "lens" | "pose", k, r, t, lens: {f, cx, cy} | None (the
    free fit has none), lens_sure: whether a lens fit's lens is worth keeping for other objects (LENS_DEPTH,
    LENS_SIGMA, and not all points but one on a face), lens_sigma, rms, loo: {median, max, each}, residuals: pixels per point, warnings: [text], fits: {name:
    {rms, loo: {median, max}}} of every fit that was run}. Raises PoseError with what to do when the points cannot
    give it.

    `auto` takes the pose fit when a lens is saved and it fits within POSE_KEEPS times a fresh lens fit (or the
    points cannot carry a fresh one), else the lens fit, else (keystone seems to be on) the free fit."""
    if mode not in MODES:
        raise PoseError(f"mode must be one of {', '.join(MODES)}")
    pts, px = _points(points, size)
    lens = _lens(lens)
    if mode == "pose" and lens is None:
        raise PoseError("no lens is saved for this output: calibrate a box with six or more points first")
    n = len(pts)
    warnings, fits = [], {}

    def run(kind):
        if kind not in fits:
            f = _fit(kind, pts, px, size, lens)
            f["loo"] = _loo_summary(leave_one_out(pts, px, size, kind, lens))
            fits[kind] = f
        return fits[kind]

    def can(kind):
        return _shape_reason(pts, px, kind == "pose") is None

    def keystone():
        """True when the free fit is so much better that something bends the picture after the lens."""
        if n < 7 or "lens" not in fits:
            return False
        try:
            free = run("free")
        except (PoseError, np.linalg.LinAlgError):
            return False
        a, b = free["loo"]["median"], fits["lens"]["loo"]["median"]
        if a is None or b is None or not (b > KEYSTONE_FLOOR and a < KEYSTONE * b):
            return False
        warnings.append("keystone seems to be on: the free fit is much better than the lens fit. Switch keystone and "
                        "digital zoom off in the projector's menu and calibrate again (it also costs sharpness)")
        return True

    if mode == "free":
        chosen = "free"
        run("free")
    elif mode == "lens":
        chosen = "lens"
        run("lens")
        keystone()
    elif mode == "pose":
        chosen = "pose"
        run("pose")
    elif lens is not None:
        chosen = "pose"
        run("pose")
        if can("lens"):
            try:
                a, b = _ratio(run("pose"), run("lens"))
                if a > POSE_KEEPS * b + POSE_SLACK:
                    chosen = "lens"
                    warnings.append("the lens seems to have changed (zoom or focus ring, or another projector): "
                                    "this calibration found it again")
            except (PoseError, np.linalg.LinAlgError):
                pass
            if chosen == "lens" and keystone():
                chosen = "free"
    else:
        chosen = "lens"
        run("lens")
        if keystone():
            chosen = "free"
    fit = fits[chosen]
    d = depths(fit["p"], pts)
    if (d <= 0).any():
        i = int(np.argmin(d))
        raise PoseError(f"point {i + 1} would be behind the projector: it is on the wrong spot of the model or of "
                        "the object, or the picture is mirrored (rear projection, or a mirror setting in the "
                        "projector's menu)")
    if chosen == "pose" and fit.get("two_ways"):
        warnings.append("this face can be read two ways: add a point on another face")
    sigma, sure = None, False
    if chosen == "lens":
        spread, _ = _spread(pts)
        sigma = lens_sigma(fit, pts, px)
        deep = bool(spread[2] >= LENS_DEPTH * spread[0])
        sure = bool(deep and sigma <= LENS_SIGMA and _checked(pts, px))
        if not deep:
            warnings.append("the points are nearly flat, so the lens found here is a guess: it is not kept for other "
                            "objects. Add points at other depths (another face) for a lens worth keeping")
        elif not sure:
            warnings.append("these points do not fix the lens well, so it is not kept for other objects: add points, "
                            "spread over more of the object")
    res = np.linalg.norm(residuals(fit["p"], pts, px), axis=1)
    return dict(p=[float(v) for v in fit["p"].ravel()], fit=chosen,
                k=fit["k"].tolist(), r=fit["r"].tolist(), t=[float(v) for v in fit["t"]],
                lens=None if chosen == "free" else dict(f=fit["f"], cx=fit["cx"], cy=fit["cy"]),
                rms=fit["rms"], loo=fit["loo"], residuals=[float(v) for v in res], warnings=warnings,
                lens_sure=sure, lens_sigma=None if sigma is None else (float(sigma) if math.isfinite(sigma) else None),
                fits={k: dict(rms=v["rms"], loo=dict(median=v["loo"]["median"], max=v["loo"]["max"]))
                      for k, v in fits.items()})


# ------------------------------------------------------------------ edges: "this line of the model lies along that line"

MAX_EDGES = 24
EDGE_STEPS = 80


def _edges(edges):
    if not isinstance(edges, (list, tuple)) or len(edges) > MAX_EDGES:
        raise PoseError(f"at most {MAX_EDGES} edges")
    try:
        e = np.array([[float(v) for v in q] for q in edges], np.float64).reshape(-1, 10)
    except (TypeError, ValueError):
        raise PoseError("every edge needs ten numbers: its two ends on the model, and two places on the projector") from None
    if not np.isfinite(e).all():
        raise PoseError("every number of an edge must be finite")
    way = e[:, 8:10] - e[:, 6:8]
    ln = np.linalg.norm(way, axis=1)
    if (ln < 2.0).any() or (np.linalg.norm(e[:, 3:6] - e[:, :3], axis=1) < 1.0e-6).any():
        raise PoseError("an edge must have a length: pull its two ends apart")
    return e[:, :6].reshape(-1, 3), e[:, 6:8], np.stack([-way[:, 1], way[:, 0]], 1) / ln[:, None]


def edge_errors(p, edges):
    """How far each edge's two ends lie beside the line it was put on (pixels, signed): (n, 2). How far along does not count:
    a person sees where an edge runs, not where on it a point is."""
    ends, at, across = _edges(edges)
    q = project(p, ends).reshape(-1, 2, 2)
    return ((q - at[:, None]) * across[:, None]).sum(2)


def solve_edges(points, edges, size, lens=None, mode="auto", start=None):
    """`solve` with edges as well: each says that a line of the model lies along a line on the projector, [ax, ay, az, bx, by, bz,
    x1, y1, x2, y2]. The points alone give the start when they can, else `start` (a P, 12 numbers: the calibration being
    corrected, or an automatic match). A known lens is kept (6 unknowns), else the lens is found too (9). The answer is as `solve`'s,
    and has `edge_off`: how far each edge lies off when the fit is made without it."""
    if not edges:
        return solve(points, size, lens, mode)
    pts, px = _points(points, size)
    ends, at, across = _edges(edges)
    lens = _lens(lens)
    begun, why = None, None
    try:
        begun = solve(points, size, lens, mode)
    except PoseError as ex:
        why = str(ex)
    if begun is not None:
        p0, fit = np.array(begun["p"]).reshape(3, 4), begun["fit"]
        if fit == "free":
            begun["warnings"] = begun["warnings"] + ["edges are not used with the free fit"]
            return begun
        if fit == "lens":
            lens = None
    elif start is not None:
        p0 = np.asarray(start, np.float64).reshape(3, 4)
        fit = "pose" if lens is not None and mode in ("auto", "pose") else "lens"
        if mode == "free":
            raise PoseError(why)
    else:
        raise PoseError(why)
    s = _lens_start(p0, size)
    if s is None:
        raise PoseError(why or "the points do not fix where the projector is")
    f, cx, cy, r, t = s
    n, m = len(pts), len(at)
    if fit == "pose":
        k = np.array([[lens["f"], 0.0, lens["cx"]], [0.0, lens["f"], lens["cy"]], [0.0, 0.0, 1.0]])
        x0 = np.array([0.0, 0.0, 0.0, *t])
        make = lambda x: compose(k, _exp(x[:3]) @ r, x[3:6])                            # noqa: E731
    else:
        x0 = np.array([math.log(f), cx, cy, 0.0, 0.0, 0.0, *t])
        make = lambda x: _lens_p(x, r)                                                  # noqa: E731
    if 2 * (n + m) < len(x0):
        short = -(-(len(x0) - 2 * (n + m)) // 2)
        raise PoseError(f"add {short} more edge{'s' if short != 1 else ''} or point{'s' if short != 1 else ''}")
    he, hp = _h(ends), _h(pts)

    def run(x, skip_p=None, skip_e=None, steps=EDGE_STEPS):
        kp = np.arange(n) != skip_p if skip_p is not None else np.ones(n, bool)
        ke = np.arange(m) != skip_e if skip_e is not None else np.ones(m, bool)
        near = np.linalg.norm(x0[-3:])

        def off(v):
            p = make(v)
            q = he @ p.T
            d = ((q[:, :2] / q[:, 2:]).reshape(-1, 2, 2) - at[:, None]) * across[:, None]
            out = [d.sum(2)[ke].ravel()]
            if n:
                out.append(_res(p, hp[kp], px[kp]).ravel())
            out.append(1.0e-3 * (v - x0) / np.maximum(np.abs(x0), near if fit == "pose" else 1.0))   # what nothing says stays put
            return np.concatenate(out)
        return _lm(off, x, steps)[0]
    x = run(x0)
    p = make(x)
    allp = np.vstack([ends, pts]) if n else ends
    if not np.isfinite(p).all() or (depths(p, allp) <= 0).any():
        raise PoseError("part of the model would be behind the projector: check that each edge is on the right line")
    each, eoff = [], []
    for i in range(n):
        q = make(run(x, skip_p=i, steps=12)) if 2 * (n + m - 1) >= len(x0) else None
        each.append(None if q is None else float(np.linalg.norm(residuals(q, pts[i:i + 1], px[i:i + 1]))))
    for i in range(m):
        q = make(run(x, skip_e=i, steps=12)) if 2 * (n + m - 1) >= len(x0) else None
        eoff.append(None if q is None else float(np.abs(edge_errors(q, [edges[i]])).max()))
    good = [v for v in each + eoff if v is not None]
    d = edge_errors(p, edges)
    res = residuals(p, pts, px) if n else np.zeros((0, 2))
    rms = float(np.sqrt(np.concatenate([d.ravel() ** 2, (res ** 2).sum(1)]).mean()))
    kk, rr, tt = decompose(p)
    loo = dict(median=float(np.median(good)) if good else None, max=float(max(good)) if good else None, each=each)
    sure = bool(begun and begun["lens_sure"]) if fit == "lens" else False
    return dict(p=[float(v) for v in p.ravel()], fit=fit, k=kk.tolist(), r=rr.tolist(), t=[float(v) for v in tt],
                lens=dict(f=float(kk[0, 0]), cx=float(kk[0, 2]), cy=float(kk[1, 2])), rms=rms, loo=loo,
                residuals=[float(v) for v in np.linalg.norm(res, axis=1)], warnings=list(begun["warnings"]) if begun else [],
                lens_sure=sure, lens_sigma=begun["lens_sigma"] if begun else None, edge_off=eoff,
                fits={fit: dict(rms=rms, loo=dict(median=loo["median"], max=loo["max"]))})
