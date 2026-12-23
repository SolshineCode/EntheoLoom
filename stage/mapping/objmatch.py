"""Finding a known object in a webcam scan by itself: where the projector stands relative to the model. Optional: matching by hand
(points and edges, stage.mapping.objects) needs none of this, and what is found here comes back as ordinary points to correct.

A scan says for every photo pixel which projector pixel lit it, but not how far away anything is. The model's known shape supplies
that. In three steps:

  1. The thing in front of the wall: photo pixels whose projector place does not follow the wall's perspective.
  2. The camera: the model is turned every way it could stand (upright within reason) until its outline fits the thing's.
  3. With the camera placed, every photo pixel on the thing is a known spot of the model, and its projector pixel says where the
     projector must be. Camera and projector are then moved together until model and scan agree as well as they can. The wall
     behind takes part: it is flat, wherever it is, and that ties the two together far better than the object alone does.

`match` returns the pose, how well it fits, and whether another way of standing fits about as well (a plain box looks the same
from two sides). Needs OpenCV for the wall; numpy for the rest."""
import math

import numpy as np

from . import pose as P

OFF_WALL = 2.5                 # projector px off the wall's perspective: this is something else
LEAST = 400                    # photo pixels a thing must have
MAX_TRIANGLES = 15000
SAMPLES = 700                  # places the exact fit looks at
SPLAT = 4000                   # points on the model's surface that stand for its outline
SMALL = 80                     # the outline is compared on a picture this wide
KEEP = 7                       # ways of standing that are tried exactly
FIELD = (0.55, 1.6)            # the camera's focal length, in photo widths: every common webcam
DOUBT, WRONG = 1.25, 2.2       # the score (px: places, outline, and what misses) of a doubtful match, and of no match. In simulation the right
                               # model scored 0.3 to 1.1, a box 7 % too high 1.5, other shapes 2.7 and more
ALIKE = 1.6                    # another way of standing within this factor of the best one's error: it could be either


class NoMatch(ValueError):
    """Why the object was not found, and what to do."""


# ---------------------------------------------------------------------------------------------- 1. the thing

def thing(scan, lens=None):
    """(mask, straightened photo places [h, w, 2], the wall's own pixels): the biggest thing that stands off the wall in the middle
    part of the scan."""
    import cv2
    ok, px, py = scan["ok"], scan["px"], scan["py"]
    h, w = ok.shape
    ys, xs = np.mgrid[0:h, 0:w] + 0.5
    at = np.stack([xs, ys], -1)
    if lens is not None and lens.bend:
        at = lens.undo(at)
    pr = np.stack([px, py], -1)
    c, q = at[ok], pr[ok].astype(float)
    if len(c) < 4 * LEAST:
        raise NoMatch("the scan measured too little: scan again with the whole object in the webcam's picture")
    k = np.random.default_rng(0).choice(len(c), min(len(c), 6000), replace=False)
    H, _ = cv2.findHomography(c[k], q[k], cv2.RANSAC, 1.5, maxIters=4000)
    if H is None:
        raise NoMatch("no wall was found behind the object")
    off = np.full((h, w), 0.0)
    off[ok] = np.linalg.norm(cv2.perspectiveTransform(c[:, None], H)[:, 0] - q, axis=1)
    m = (off > OFF_WALL).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # faces the projector does not reach leave gaps: parts this near each other are one thing
    near = cv2.dilate(m, np.ones((max(3, w // 60) | 1,) * 2, np.uint8))
    n, lab, stat, mid = cv2.connectedComponentsWithStats(near, connectivity=8)
    lab = lab * m
    stat[:, 4] = np.bincount(lab.ravel(), minlength=n)
    if n < 2:
        raise NoMatch("nothing stands off the wall in this scan. The object needs some distance from the wall behind it")
    away = np.hypot((mid[1:, 0] - w / 2) / w, (mid[1:, 1] - h / 2) / h)
    best = 1 + int(np.argmax(stat[1:, 4] * (1 - np.minimum(away, 0.9))))
    if stat[best, 4] < LEAST:
        raise NoMatch("what stands off the wall is too small in the webcam's picture: move the webcam closer")
    clean = scan["ok"] & (off < 1.0) & (cv2.dilate((lab > 0).astype(np.uint8), np.ones((15, 15), np.uint8)) == 0)
    return lab == best, at, clean


# ---------------------------------------------------------------------------------------------- 2. how it stands

def _surface(tris, n, seed=0):
    """Points spread evenly over the model's surface."""
    a = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    rng = np.random.default_rng(seed)
    k = rng.choice(len(tris), n, p=a / a.sum())
    u = rng.random((n, 2))
    over = u.sum(1) > 1
    u[over] = 1 - u[over]
    t = tris[k]
    return np.concatenate([t[:, 0] + (t[:, 1] - t[:, 0]) * u[:, :1] + (t[:, 2] - t[:, 0]) * u[:, 1:], tris.reshape(-1, 3)[:2000]])


def _far_out(pts, n=300):
    """The points that can be the outermost ones from some side: all that a bounding box needs."""
    k = np.arange(n) + 0.5
    up, way = 1 - 2 * k / n, np.pi * (1 + 5 ** 0.5) * k            # directions spread evenly over a ball
    d = np.stack([np.sqrt(1 - up ** 2) * np.cos(way), up, np.sqrt(1 - up ** 2) * np.sin(way)], 1)
    return pts[np.unique((pts @ d.T).argmax(0))]


def _stand(yaw, pitch, roll):
    """Model axes (y up, z to the front) to camera axes (y down, z away), the object upright but for pitch and roll."""
    cy, sy, cp, sp, cr, sr = (f(v) for v in (yaw, pitch, roll) for f in (math.cos, math.sin))
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return np.diag([1.0, -1.0, -1.0]) @ rz @ rx @ ry


def _outline(q, box, size):
    """A yes/no picture `size` of projected points q in the window `box`, its small holes closed."""
    import cv2
    (x0, y0, k), (w, h) = box, size
    i, j = ((q[:, 0] - x0) * k).astype(int), ((q[:, 1] - y0) * k).astype(int)
    on = (i >= 0) & (i < w) & (j >= 0) & (j < h)
    m = np.zeros((h, w), np.uint8)
    m[j[on], i[on]] = 1
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool), on.mean()


def _place(R, pts, f, mid, want):
    """The translation that puts the turned model's outline on the wanted box (centre x, y, and size), camera focal length f."""
    q = pts @ R.T
    cx, cy, size = want
    t = np.array([0.0, 0.0, 2 * f / max(size, 1e-6)])
    for _ in range(4):
        z = q[:, 2] + t[2]
        if z.min() < 0.05 * t[2]:
            t[2] *= 1.5
            continue
        u = f * (q[:, :2] + t[:2]) / z[:, None] + mid
        lo, hi = u.min(0), u.max(0)
        t[2] *= math.sqrt(max(np.prod(hi - lo), 1e-9)) / size
        t[:2] += (np.array([cx, cy]) - (lo + hi) / 2) * t[2] / f
    return t


def standings(mask, at, pts, size, known=None, every=15.0):
    """The ways of standing whose outline fits best: [(overlap 0..1, R, t, f)], at most KEEP, no two nearly the same. `known`: the
    photo pixels the scan could measure; the others (in shadow, or turned away) speak neither for nor against."""
    where = at[mask]
    lo, hi = where.min(0), where.max(0)
    span = hi - lo
    k = SMALL / (1.3 * span.max())
    box = (*((lo + hi) / 2 - 0.65 * span.max()), k)
    small = (SMALL, SMALL)
    ref, _ = _outline(where, box, small)
    if known is None:
        sure = np.ones(small, bool)
    else:
        i, j = ((at[..., 0] - box[0]) * k).astype(int), ((at[..., 1] - box[1]) * k).astype(int)
        on = (i >= 0) & (i < SMALL) & (j >= 0) & (j < SMALL)
        all_, yes = (np.bincount((j[v] * SMALL + i[v]), minlength=SMALL ** 2) for v in (on, on & known))
        sure = ((yes >= 0.5 * all_) & (all_ > 0)).reshape(small) | ref
    want = (*((lo + hi) / 2), math.sqrt(np.prod(span)))
    mid, out, hull = np.array(size) / 2.0, [], _far_out(pts)

    def score(yaw, pitch, roll, f, right=0.0, down=0.0, bigger=0.0):
        R = _stand(yaw, pitch, roll)
        t = _place(R, hull, f, mid, (want[0] + right * want[2], want[1] + down * want[2], want[2] * math.exp(bigger)))
        z = pts @ R[2] + t[2]
        if z.min() <= 0:
            return 0.0, R, t, f
        q = f * (pts @ R[:2].T + t[:2]) / z[:, None] + mid
        m, _ = _outline(q, box, small)
        return float((m & ref).sum() / max(((m | ref) & sure).sum(), 1)), R, t, f
    f0 = 0.85 * size[0]
    for yaw in np.radians(np.arange(0, 360, every)):
        for pitch in np.radians((-10.0, 5.0, 20.0, 35.0, 50.0)):
            out.append((*score(yaw, pitch, 0.0, f0), (yaw, pitch, 0.0, f0, 0.0, 0.0, 0.0)))
    out.sort(key=lambda s: -s[0])
    best = []
    for s in out[:2 * KEEP]:                                       # climb from each: finer turns, and the lens
        cur, step, way = s, math.radians(every / 2), s[4]
        while step > math.radians(0.8):
            tries = [cur]
            for i in (0, 1, 2, 4, 5, 6):
                for sign in (-1, 1):
                    w = list(way)
                    w[i] += sign * step * (1.0 if i < 3 else 0.7)
                    tries.append((*score(*w), tuple(w)))
            for g in (0.9, 1.1):
                w = (*way[:3], min(max(way[3] * g, FIELD[0] * size[0]), FIELD[1] * size[0]), *way[4:])
                tries.append((*score(*w), w))
            top = max(tries, key=lambda v: v[0])
            if top[0] <= cur[0] + 1e-4:
                step /= 2
            else:
                cur, way = top, top[4]
        if all(math.acos(min(1.0, max(-1.0, (np.trace(cur[1] @ b[1].T) - 1) / 2))) > math.radians(6) for b in best):
            best.append(cur)
    best.sort(key=lambda s: -s[0])
    return [b[:4] for b in best[:KEEP]]


# ---------------------------------------------------------------------------------------------- 3. camera and projector together

def cast(origin, rays, tris):
    """(distance along each ray, triangle) of the first triangle hit: inf and -1 where none is. Rays n x 3, tris m x 3 x 3."""
    t_, k_ = np.full(len(rays), np.inf), np.full(len(rays), -1)
    if not len(rays) or not len(tris):
        return t_, k_
    q = (tris - origin).reshape(-1, 3)
    ahead = q[:, 2] > 1e-6
    # only the rays inside a triangle's own window need to be asked; every ray goes forward (z > 0)
    s = rays[:, :2] / rays[:, 2:]
    order = np.argsort(s[:, 0])
    sx = s[order, 0]
    w = q[:, :2] / np.maximum(q[:, 2:], 1e-6)
    lo, hi = w.reshape(-1, 3, 2).min(1) - 1e-9, w.reshape(-1, 3, 2).max(1) + 1e-9
    ok = ahead.reshape(-1, 3).all(1)
    a, b = np.searchsorted(sx, lo[:, 0]), np.searchsorted(sx, hi[:, 0], side="right")
    for m in np.nonzero(ok & (b > a))[0]:
        i = order[a[m]:b[m]]
        i = i[(s[i, 1] >= lo[m, 1]) & (s[i, 1] <= hi[m, 1])]
        if not len(i):
            continue
        p0, p1, p2 = tris[m] - origin
        e, f, d = p1 - p0, p2 - p0, rays[i]
        h = np.cross(d, f)
        det = h @ e
        with np.errstate(divide="ignore", invalid="ignore"):
            u = -(h @ p0) / det
            g = np.cross(-p0, e)
            v = d @ g / det
            t = f @ g / det
        on = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 1e-6) & (t < t_[i])
        t_[i[on]], k_[i[on]] = t[on], m
    return t_, k_


def _first(tris, rays):
    """The triangle each ray from the origin meets first, or -1. rays n x 3, triangles m x 3 x 3."""
    e, f, o = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0], tris[:, 0]
    g = np.cross(-o, e)
    out, far = np.full(len(rays), -1), np.full(len(rays), np.inf)
    each = max(1, 2_000_000 // max(len(tris), 1))
    for a in range(0, len(rays), each):
        d = rays[a:a + each]
        h = np.cross(d[:, None], f[None])
        det = (h * e).sum(2)
        with np.errstate(divide="ignore", invalid="ignore"):
            u = -(h * o).sum(2) / det
            v = (d @ g.T) / det
            t = (f * g).sum(1) / det
        t[~((u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (t > 0))] = np.inf
        k = t.argmin(1)
        best = t[np.arange(len(d)), k]
        out[a:a + each], far[a:a + each] = np.where(np.isfinite(best), k, -1), best
    return out


def _spots(tris, normals, R, t, f, mid, c, which):
    """The places of the model that photo places c show, each on the plane of its triangle (so it moves smoothly)."""
    d = np.hstack([(c - mid) / f, np.ones((len(c), 1))]) @ R       # rays and eye in the model's own axes
    eye = -R.T @ t
    n, a = normals[which], tris[which, 0]
    s = ((a - eye) * n).sum(1) / np.where(np.abs((d * n).sum(1)) < 1e-9, 1e-9, (d * n).sum(1))
    return eye + d * s[:, None]


def _projector(X, q, psize, lens):
    """Where the projector is, from places of the model and the pixels that light them: the best of the usual lenses (a face or two
    seen from the front fit any), or the saved one."""
    best = None
    k = np.random.default_rng(1).choice(len(X), min(24, len(X)), replace=False)
    lenses = [lens] if lens else [dict(f=f * psize[0], cx=psize[0] / 2, cy=y * psize[1]) for f in (0.8, 1.2, 1.8, 2.8) for y in (0.5, 1.05, -0.05)]
    for ln in lenses:
        K = np.array([[ln["f"], 0, ln["cx"]], [0, ln["f"], ln["cy"]], [0, 0, 1.0]])
        try:
            r, t = P.solve_pose(K, X[k], q[k])
        except (P.PoseError, np.linalg.LinAlgError):
            continue
        p = P.compose(K, r, t)
        if (P.depths(p, X) <= 0).any():
            continue
        e = float(np.mean(np.minimum(np.linalg.norm(P.residuals(p, X, q), axis=1), 40.0)))
        if best is None or e < best[0]:
            best = (e, dict(ln, r=r, t=t))
    return best and best[1]


def _mesh_lines(tris):
    """Every line of the mesh once: (its ends [m, 2, 3], the normals of the faces to its two sides [m, 2, 3]; a border's second one is
    turned round, so that a border always counts as outline)."""
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    corner = np.unique(np.round(tris.reshape(-1, 3), 5), axis=0, return_inverse=True)[1].reshape(-1, 3)
    pair = [[0, 1], [1, 2], [2, 0]]
    s, owner = np.sort(corner[:, pair].reshape(-1, 2), axis=1), np.repeat(np.arange(len(tris)), 3)
    k = np.lexsort((s[:, 1], s[:, 0]))
    start = np.nonzero(np.r_[True, (s[k][1:] != s[k][:-1]).any(1)])[0]
    count = np.diff(np.r_[start, len(k)])
    a = owner[k[start]]
    b = np.where(count > 1, owner[k[np.minimum(start + 1, len(k) - 1)]], -1)
    return tris[:, pair].reshape(-1, 2, 3)[k[start]], np.stack([n[a], np.where((b >= 0)[:, None], n[b], -n[a])], 1)


def _outline_of(lines, eye, apart=0.006):
    """Points along the lines where the model turns away from `eye` (model space): its outline, whatever else is inside it."""
    ends, n = lines
    side = (n * (eye - ends[:, :1])).sum(2) > 0
    e = ends[side[:, 0] != side[:, 1]]
    many = np.maximum(1, np.ceil(np.linalg.norm(e[:, 1] - e[:, 0], axis=1) / apart)).astype(int)
    k = np.repeat(np.arange(len(e)), many + 1)
    first = np.repeat(np.cumsum(many + 1) - (many + 1), many + 1)
    t = ((np.arange(len(k)) - first) / many[k])[:, None]
    return e[k, 0] + (e[k, 1] - e[k, 0]) * t


def exact(tris, c, q, size, psize, begin, lens=None, rounds=24, rim=None, away=None, skin=None, wall=None, sides=None, line=None):
    """Camera (R, t, f) and projector P moved together until every photo place c, seen on the model, is lit by its projector
    pixel q. The outline takes part: `rim` are photo places on the thing's edge, which the model must reach; `away` a picture of how
    far each photo pixel is from the thing (0 on it and where nothing is known), where the model's surface points `skin` must not be.
    `wall`: (photo places, projector pixels) of the flat wall behind. `sides`: (places, ways out) of the thing's outline to a part of
    a pixel, which the outline of the model, made of its mesh lines `line` (`_mesh_lines`), must meet: a flat face can slide
    along itself without the scan noticing, so this alone says where on its face a picture belongs.
    dict(p, off: median px, share: of the places that agree, cam, score) or None when it cannot be."""
    import cv2
    _, R0, t0, f0 = begin
    mid = np.array(size) / 2.0
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    rim = np.zeros((0, 2)) if rim is None else rim
    both = np.vstack([c, rim])

    def first(R, t, f):
        """Which triangle each photo place shows: all against all for a few, by windows for many."""
        d = np.hstack([(both - mid) / f, np.ones((len(both), 1))])
        return _first(tris + R.T @ t, d @ R) if len(tris) < 600 else cast(np.zeros(3), d, tris @ R.T + t)[1]
    which = first(R0, t0, f0)[:len(c)]
    on = which >= 0
    if on.sum() < 0.4 * len(c):
        return None
    X = _spots(tris, normals, R0, t0, f0, mid, c[on], which[on])
    fit = _projector(X, q[on], psize, lens)
    if fit is None:
        return None
    x = np.concatenate([np.zeros(3), t0, [0.0], np.zeros(3), fit["t"], [] if lens else [0.0, fit["cx"] / psize[0], fit["cy"] / psize[1]]])
    base = len(x)                                              # after it: the wall, as n / distance in the camera's axes
    if wall is not None:
        x = np.concatenate([x, np.zeros(3)])
    x0 = x.copy()

    def cam(x):
        return P._exp(x[:3]) @ R0, x[3:6], f0 * math.exp(x[6])

    def proj(x):
        f, cx, cy = (fit["f"], fit["cx"], fit["cy"]) if lens else (fit["f"] * math.exp(x[13]), x[14] * psize[0], x[15] * psize[1])
        return P.compose(np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]), P._exp(x[7:10]) @ fit["r"], x[10:13])

    def photo(v, Y):
        R, t, f = cam(v)
        z = Y @ R.T + t
        return f * z[:, :2] / np.maximum(z[:, 2:], 1e-6) + mid

    def behind(v):
        """The wall's photo places as directions, and the projector in the camera's axes: a spot there is d / (wall . d)."""
        R, t, f = cam(v)
        p = proj(v)
        A = p[:, :3] @ R.T
        return np.hstack([(wall[0] - mid) / f, np.ones((len(wall[0]), 1))]), A, p[:, 3] - A @ t

    def on_wall(v):
        d, A, b = behind(v)
        h = d @ A.T + (d @ v[base:])[:, None] * b
        return h[:, :2] / np.where(np.abs(h[:, 2:]) < 1e-9, 1e-9, h[:, 2:]) - wall[1]
    if wall is not None:                                       # the wall that fits the start best: linear in its three numbers
        d, A, b = behind(x)
        a = d @ A.T
        M = np.concatenate([(wall[1][:, i:i + 1] * b[2] - b[i]) * d for i in (0, 1)])
        y = np.concatenate([a[:, i] - wall[1][:, i] * a[:, 2] for i in (0, 1)])
        x[base:] = np.linalg.lstsq(M, y, rcond=None)[0]
        x0 = x.copy()
    # what the places cannot say (a long lens further away looks the same) is held, weakly, where it started
    hold = np.zeros(len(x))
    easy = 0.1 if wall is not None else 1.0
    hold[6] = easy
    if not lens:
        hold[13:16] = easy, 0.5 * easy, 0.5 * easy
    last, r = None, None
    for it in range(rounds):
        R, t, f = cam(x)
        hits = first(R, t, f)
        which = hits[:len(c)]
        on = which >= 0
        if on.sum() < 0.4 * len(c):
            return None
        lost = both[hits < 0]                                      # on the thing, but beside the model: the model's nearest place comes here
        if len(lost) and skin is not None:
            at = photo(x, skin)
            near = skin[np.linalg.norm(lost[:, None] - at[None], axis=2).argmin(1)]

        edge_, miss = None, 0.0
        if sides is not None:                                      # which spot of the model makes its outline, across from each place
            at, out_ = sides
            rim_ = _outline_of(line, -R.T @ t)
            u = photo(x, rim_)
            d = u[None] - at[:, None]
            along = np.abs(d[..., 0] * -out_[:, 1:] + d[..., 1] * out_[:, :1])
            out_by = np.where(along < 1.5, d[..., 0] * out_[:, :1] + d[..., 1] * out_[:, 1:], 99.0)
            k = np.abs(out_by).argmin(1)
            g = out_by[np.arange(len(at)), k]
            fine = np.abs(g) < 12.0
            edge_ = rim_[k[fine]], at[fine], out_[fine], np.sqrt(1.0 / np.maximum(1.0, np.abs(g[fine]) / max(
                1.5 * float(np.median(np.abs(g[fine]))) if fine.any() else 1.0, 0.4, 6.0 * 0.8 ** it)))
            # places far off count fully at first: on a dome only the line of its base says how it stands, the cap fits any way
            miss = float(np.mean(np.minimum(np.abs(g), 6.0)))

        def meet(v):
            if edge_ is None:
                return np.zeros(0)
            return ((photo(v, edge_[0]) - edge_[1]) * edge_[2]).sum(1) * edge_[3]

        def res(v):
            Y = _spots(tris, normals, *cam(v), mid, c[on], which[on])
            h = np.hstack([Y, np.ones((len(Y), 1))]) @ proj(v).T
            return h[:, :2] / np.where(np.abs(h[:, 2:]) < 1e-9, 1e-9, h[:, 2:]) - q[on]

        def outline(v):
            if skin is None:
                return np.zeros(0)
            u = photo(v, skin) - 0.5
            out = cv2.remap(away, u[:, 0].astype(np.float32).reshape(1, -1), u[:, 1].astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)[0].astype(float)
            part = [np.maximum(out - 1.5, 0.0) * 0.5]
            if len(lost):
                d = photo(v, near) - lost
                ln = np.linalg.norm(d, axis=1, keepdims=True)
                part.append((d * np.maximum(1 - 1.5 / np.maximum(ln, 1e-9), 0.0) * 0.5).ravel())
            return np.concatenate(part)
        r = np.linalg.norm(res(x), axis=1)
        s = max(1.5 * float(np.median(r)), 0.15)
        w = np.sqrt(1.0 / np.maximum(1.0, r / s))
        far = np.zeros(0)
        if wall is not None:
            far = np.linalg.norm(on_wall(x), axis=1)
            far = np.sqrt(1.0 / np.maximum(1.0, far / max(1.5 * float(np.median(far)), 0.15)))
        soft = min(1.0, 3.0 * s)                                    # near the end the outline, good to half a pixel, only leans
        x, _ = P._lm(lambda v: np.concatenate([(res(v) * w[:, None]).ravel(), soft * outline(v), 0.6 * soft * meet(v), hold * (v - x0),
                                                 (on_wall(v) * far[:, None]).ravel() if wall is not None else np.zeros(0)]), x, 6)
        now = float(np.median(r)) + float(np.abs(outline(x)).mean() if skin is not None else 0) + miss
        if last is not None and it > 11 and abs(last - now) < 1e-3 * max(now, 1e-2):
            break
        last = now
    r = np.linalg.norm(res(x), axis=1)
    off = float(np.median(r))
    p = proj(x)
    if not np.isfinite(p).all() or (P.depths(p, tris.reshape(-1, 3)) <= 0).any():
        return None
    edge = float(np.abs(outline(x)).mean()) if skin is not None else 0.0
    return dict(p=p, off=off, p90=float(np.percentile(r, 90)), share=float((r < max(3 * off, 1.0)).sum() / len(c)), cam=cam(x), edge=edge, miss=miss,
                score=float(np.mean(np.minimum(r, 6.0))) + 6.0 * float(1 - on.mean()) + 2 * edge + miss)


def _same_picture(a, b, pts):
    """How far apart two poses draw the model as a whole, whichever part of it lies where (pixels): a shape that looks the same
    after a turn gives for that turn no more than for itself, which is how far apart the points are."""
    k = max(2, len(pts) // 300)
    few, rest = pts[::k], pts[np.arange(len(pts)) % k != 0]     # never the same points twice: comparing a pose with itself gives the grain

    def way(p, q):
        A, B = P.project(p, few), P.project(q, rest)
        return np.percentile(np.linalg.norm(A[:, None] - B[None], axis=2).min(1), 95)
    return float(max(way(a, b), way(b, a)))


def to_the_front(p, tris, every=15):
    """A shape that is the same after a turn about its upright axis (a box from two sides, a column from all) can stand either way as
    far as a scan can tell. The answer whose front looks at the projector the most, so that "front" is the face one sees."""
    p = np.asarray(p, float).reshape(3, 4)
    corners = np.unique(np.round(np.asarray(tris, float).reshape(-1, 3), 5), axis=0)
    few = corners[:: max(1, len(corners) // 400)]

    def about(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    def same(a):
        """Every corner lands on a corner."""
        q = few @ about(a).T
        return all(np.linalg.norm(corners[None] - q[k:k + 100, None], axis=2).min(1).max() < 0.004 for k in range(0, len(q), 100))
    _, r, t = P.decompose(p)
    way = -r.T @ t                                                # to the projector, in the model's axes
    turns = [k for k in range(1, 360 // every) if same(math.radians(k * every))]
    if len(turns) == 360 // every - 1:                              # it is round: face the projector exactly
        turn = about(math.atan2(way[0], way[2]))
    else:
        turn = max([np.eye(3)] + [about(math.radians(k * every)) for k in turns], key=lambda m: round(float((m.T @ way)[2]), 9))
    return p @ np.block([[turn, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])


def match(scan, positions, lens=None, camera_lens=None, seed=0):
    """Find the model in a scan (stage.rig.scan's dict: px, py, ok, size). `positions` the model's triangles (radius 1), `lens` this
    projector's saved lens or None, `camera_lens` the webcam's bend (stage.rig.lens.Lens) or None.

    dict(p: 12 numbers, doubt: bool, off: median px between model and scan, p90, share: of the thing's places that agree, other: None or how far
    off (px) the next different way of standing is, mask). NoMatch says why not."""
    tris = np.asarray(positions, float).reshape(-1, 3, 3)
    tris = tris[np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1) > 1e-12]
    if len(tris) > MAX_TRIANGLES:
        raise NoMatch(f"this model has more than {MAX_TRIANGLES:,} triangles: match it by hand, with points and edges")
    import cv2
    mask, at, flat = thing(scan, camera_lens)
    h, w = mask.shape
    core = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & scan["ok"]
    if core.sum() < LEAST / 2:
        raise NoMatch("the object is too small in the webcam's picture: move the webcam closer")
    pts = _surface(tris, SPLAT)
    ways = standings(mask, at, pts, (w, h), scan["ok"])[:KEEP if len(tris) < 2000 else 4]
    # the outline: where the thing ends against measured wall (not against a shadow, which could hide more of it)
    ok = scan["ok"] | mask
    wall = scan["ok"] & ~mask
    beside = cv2.dilate(wall.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & mask
    ys, xs = np.nonzero(beside)
    k = np.random.default_rng(seed + 1).choice(len(xs), min(250, len(xs)), replace=False)
    rim = at[ys[k], xs[k]]
    away = cv2.distanceTransform((ok & ~mask).astype(np.uint8), cv2.DIST_L2, 5)
    if camera_lens is not None and camera_lens.bend:               # the exact fit works in the straightened view
        from ..rig.fit import straightened
        away = straightened(away, camera_lens)
    away = np.ascontiguousarray(away, np.float32)
    # the same outline to a part of a pixel: halfway from the last place on the thing to the first on the wall, along the way out
    blur = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 2.0)
    gy, gx = np.gradient(-blur)
    to_wall, which = cv2.distanceTransformWithLabels((~wall).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    wy, wx = np.nonzero(wall)
    named = np.zeros((int(which.max()) + 1, 2))
    named[which[wy, wx]] = np.stack([wx, wy], 1)
    last_ = mask & (cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0) & (to_wall < 5.0)
    ys, xs = np.nonzero(last_)
    sides = None
    # only where the nearest wall lies straight out: beside a part the projector does not reach, the light ends but not the thing
    out_way = np.stack([gx[ys, xs], gy[ys, xs]], 1)
    out_way /= np.maximum(np.linalg.norm(out_way, axis=1, keepdims=True), 1e-9)
    gap = named[which[ys, xs]] - np.stack([xs, ys], 1)
    straight = (gap * out_way).sum(1) > 0.88 * np.maximum(np.linalg.norm(gap, axis=1), 1e-9)
    deep = cv2.distanceTransform((~cv2.morphologyEx((~(scan["ok"] | mask)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)).astype(bool)).astype(np.uint8), cv2.DIST_L2, 5)
    straight &= deep[ys, xs] > 8.0                                # and well away from any broad unlit part
    ys, xs = ys[straight], xs[straight]
    if len(xs) > 40:
        k = np.random.default_rng(seed + 3).choice(len(xs), min(300, len(xs)), replace=False)
        ys, xs = ys[k], xs[k]
        way = np.stack([gx[ys, xs], gy[ys, xs]], 1)
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
        spot = np.stack([xs + 0.5, ys + 0.5], 1) + way * to_wall[ys, xs][:, None] / 2
        sides = (camera_lens.undo(spot) if camera_lens is not None and camera_lens.bend else spot), way
    line = _mesh_lines(tris)
    corners = np.unique(np.round(tris.reshape(-1, 3), 5), axis=0)
    skin = np.concatenate([pts[:400], corners[:: max(1, len(corners) // 300)]])
    ys, xs = np.nonzero(core)
    k = np.random.default_rng(seed).choice(len(xs), min(SAMPLES, len(xs)), replace=False)
    c = at[ys[k], xs[k]]
    q = np.stack([scan["px"][ys[k], xs[k]], scan["py"][ys[k], xs[k]]], 1).astype(float)
    ys, xs = np.nonzero(flat)
    back = None
    if len(xs) > 2000:
        k = np.random.default_rng(seed + 2).choice(len(xs), 300, replace=False)
        back = at[ys[k], xs[k]], np.stack([scan["px"][ys[k], xs[k]], scan["py"][ys[k], xs[k]]], 1).astype(float)
    found = [g for g in (exact(tris, c, q, (w, h), scan["size"], b, lens, rim=rim, away=away, skin=skin, wall=back, sides=sides, line=line) for b in ways) if g is not None]
    if not found:
        raise NoMatch("the model fits nothing in this scan. Is it the right model, with the right measurements?")
    found.sort(key=lambda g: g["score"])
    best = found[0]
    if best["score"] > WRONG or best["share"] < 0.5:
        raise NoMatch("the model does not fit what the scan shows. Is it the right model, with the right "
                      "measurements, and does the webcam see all of it?")
    other = next((g["off"] for g in found[1:] if g["score"] <= ALIKE * best["score"] + 0.05 and _same_picture(best["p"], g["p"], pts) > 1.5 * _same_picture(best["p"], best["p"], pts) + 6.0), None)
    return dict(p=[float(v) for v in to_the_front(best["p"], tris).ravel()], off=best["off"], p90=best["p90"], share=best["share"], other=other, mask=mask, edge=best["edge"],
                doubt=best["score"] > DOUBT, score=best["score"])
